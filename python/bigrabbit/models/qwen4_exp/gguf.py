"""The llama.cpp ``qwen4exp`` GGUF family: the config from its metadata, the dense
weights with the converter's transforms undone, the routed experts as GGUF banks and the PLE
table read from its packed rows.

The converter (llama.cpp conversion/qwen.py, conversion/qwen4exp.py) stores every zero-centred
norm as ``w + 1``, ``A_log`` as ``-exp(A_log)``, the squeezed conv kernels, the indexer projection
split into q and k, and the GDN value heads in tiled order (k-head minor). Row reorders are undone
on the packed bytes; ``ssm_out`` keeps its tiled columns and the GDN layer permutes its input
instead (``Qwen4ExpArgs.gdn_out_heads_tiled``).
"""

from __future__ import annotations

import fcntl
import glob
import os
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Iterator

import torch

from bigrabbit.distributed import get_tp_info
from bigrabbit.layers.ggml_linear import GgmlEmbedding, GgmlLinear, GgmlLMHead, swap_module
from bigrabbit.models.gguf.experts import expert_bank_format as gguf_expert_bank_format
from bigrabbit.models.gguf.experts import load_gguf_expert_banks, load_gguf_resident_experts
from bigrabbit.models.gguf.q2_0 import Q8_0, convert_experts, made_from, source_stamp
from bigrabbit.models.gguf.reader import GgufTensorInfo, gguf_tensor_index, load_gguf_metadata
from bigrabbit.models.gguf.tensors import check_scales, float_tensor, fused, matrix
from bigrabbit.models.gguf.tp import (Projection, projection_weights, rank_columns, rank_part, rank_rows,
                                      swap_projections, tensor_info)
from bigrabbit.models.gguf.types import is_quantized
from bigrabbit.utils import div_even, init_logger, torch_dtype

from .config import parse_config
from .model import Qwen4ExpForCausalLM

if TYPE_CHECKING:
    from bigrabbit.models.config import ModelConfig
    from bigrabbit.models.gguf.config import GgufConfigShim

logger = init_logger(__name__)

_ARCH = "qwen4exp"
# MTP files, preferred first: Q2_0 routed experts (the draft layer costs 0.8 GB, not 2.8; made
# from a Q8_0 file on first use), then unsloth's
_MTP_TAGS = ("experts-Q2_0", "shared-Q8_0", "Q8_0", "shared-Q4_K_M", "Q4_K_M", "shared-BF16", "BF16")

# HF config fields the family's GGUF metadata does not carry
_FAMILY_DEFAULTS = dict(hidden_act="silu", output_gate_type="sigmoid", split_ngram_parts=128,
                        norm_topk_prob=True)


def parse_gguf_config(shim: GgufConfigShim) -> ModelConfig:
    path = shim.model_path
    check_scales(path)
    index = gguf_tensor_index(path)
    if not ("blk.0.hc_attn_down.weight" in index or "blk.0.hc_attn_down_inject.weight" in index):
        raise NotImplementedError(f"{path}: no decoder layer tensors (blk.0.hc_attn_down), e.g. an MTP-only GGUF")
    md = shim.metadata

    def kv(key: str):
        return md[f"{_ARCH}.{key}"]

    head_dim = int(kv("attention.key_length"))
    n_v = int(kv("ssm.time_step_rank"))
    ngram, heads = int(kv("ple.ngram_size")), int(kv("ple.heads_per_ngram"))
    text = SimpleNamespace(
        **_FAMILY_DEFAULTS,
        hidden_size=int(kv("embedding_length")),
        # block_count also counts the MTP layers a GGUF may carry after the decoder
        num_hidden_layers=int(kv("block_count")) - int(md.get(f"{_ARCH}.nextn_predict_layers", 0)),
        num_attention_heads=int(kv("attention.head_count")),
        num_key_value_heads=int(kv("attention.head_count_kv")),
        head_dim=head_dim,
        rope_parameters={"rope_type": "default", "rope_theta": float(kv("rope.freq_base")),
                         "partial_rotary_factor": int(kv("rope.dimension_count")) / head_dim},
        max_position_embeddings=int(kv("context_length")),
        full_attention_interval=int(kv("full_attention_interval")),
        rms_norm_eps=float(kv("attention.layer_norm_rms_epsilon")),
        vocab_size=int(shim.vocab_size),
        tie_word_embeddings=bool(shim.tie_word_embeddings),
        num_experts=int(kv("expert_count")),
        num_experts_per_tok=int(kv("expert_used_count")),
        moe_intermediate_size=int(kv("expert_feed_forward_length")),
        shared_expert_intermediate_size=int(kv("expert_shared_feed_forward_length")),
        linear_num_key_heads=int(kv("ssm.group_count")),
        linear_num_value_heads=n_v,
        linear_key_head_dim=int(kv("ssm.state_size")),
        linear_value_head_dim=int(kv("ssm.inner_size")) // n_v,
        linear_conv_kernel_dim=int(kv("ssm.conv_kernel")),
        hc_count=int(kv("hyper_connection.count")),
        hc_lowrank=int(kv("hyper_connection.low_rank")),
        indexer_n_heads=int(kv("attention.indexer.head_count")),
        indexer_head_dim=int(kv("attention.indexer.key_length")),
        indexer_budget=int(kv("attention.indexer.top_k")),
        indexer_compress_ratio=max(int(r) for r in kv("attention.compress_ratios")),
        ple_layer_ids=[int(i) + 1 for i in kv("ple.layers")],  # HF counts them from one
        # the GGUF key is one n-gram head's row; HF counts all (ngram_size - 1) * heads_per_ngram heads
        ple_embed_dim=int(kv("embedding_length_per_layer_input")) * (ngram - 1) * heads,
        ple_conv_kernel_size=int(kv("ple.conv_kernel")),
        ngram_size=ngram,
        heads_per_ngram=heads,
        # The first head uses the smallest prime at or above the base.
        ngram_vocab_size_base=int(kv("ple.head_vocab_sizes")[0]),
        eos_token_id=int(kv("ple.eos_token_id")),
        # An embedded nextn block or a separate draft file can supply the MTP layer.
        mtp_num_hidden_layers=1,
    )
    vision = getattr(shim, "vision_config", None)
    if vision is not None:
        text.rope_parameters["mrope_section"] = kv("rope.dimension_sections")[:3]
    hf_like = SimpleNamespace(text_config=text, model_type="qwen4_exp", architectures=list(shim.architectures),
                              vision_config=vision, image_token_id=getattr(shim, "image_token_id", None),
                              mmproj_path=shim.mmproj_path)
    config = parse_config(hf_like, expert_quant="gguf")
    # Both families use qwen4exp in GGUF. The pre-tokenizer identifies the variant.
    placement = "overflow" if md.get("tokenizer.ggml.pre") == "qwen4" else config.preferred_kv_placement
    return replace(config, preferred_kv_placement=placement, dense_quant="gguf", lm_head_quant="gguf",
                   qwen4_args=replace(config.qwen4_args, gguf_path=path, gdn_out_heads_tiled=True,
                                      moe_tp_sum_dtype=torch.float32))


def _projection_index(path: str, config: ModelConfig) -> dict[str, GgufTensorInfo]:
    """Expose the rows of llama.cpp's merged projections under the same names as split files.
    GGML compresses each row separately, so the two views keep their packed format under TP."""
    g = config.linear_attention_group()
    qkv = 2 * g.num_key_heads * g.key_head_dim + g.num_value_heads * g.value_head_dim
    lowrank = config.qwen4_args.hc_lowrank
    splits = {
        "hc_attn_down_inject": ("hc_attn_down", lowrank, "hc_attn_inject"),
        "hc_ffn_down_inject": ("hc_ffn_down", lowrank, "hc_ffn_inject"),
        "attn_qkv_gate": ("attn_qkv", qkv, "attn_gate"),
        "ssm_beta_alpha": ("ssm_beta", g.num_value_heads, "ssm_alpha"),
    }
    physical = gguf_tensor_index(path)
    index = physical.copy()
    for name, info in physical.items():
        block, _, leaf = name.removesuffix(".weight").rpartition(".")
        if leaf in splits:
            first, cut, second = splits[leaf]
            width, rows = info.ne
            stride = info.nbytes // rows
            for part, start, end in ((first, 0, cut), (second, cut, rows)):
                key = f"{block}.{part}.weight"
                index[key] = replace(info, name=key, offset=info.offset + start * stride,
                                     ne=(width, end - start), nbytes=(end - start) * stride)
    return index


def _moe_hc_projections(blk: str, pre: str) -> list[Projection]:
    """A block's shared expert and hyper-connection projections."""
    out = [(f"{pre}.mlp.shared_expert.gate_up_proj", (f"{blk}.ffn_gate_shexp", f"{blk}.ffn_up_shexp"), 0, "col"),
           (f"{pre}.mlp.shared_expert.down_proj", (f"{blk}.ffn_down_shexp",), 0, "partial")]
    for hc, src in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
        # the merged GEMM pads its rows to 16 (GatedResidual)
        out += [(f"{pre}.{hc}.input_mix_weight_down_block_inject",
                 (f"{blk}.{src}_down", f"{blk}.{src}_inject"), 16, None),
                (f"{pre}.{hc}.input_mix_weight_up", (f"{blk}.{src}_up",), 0, None)]
    return out


def _projections(config: ModelConfig) -> list[Projection]:
    """Every projection of the target model (``models.gguf.tp.Projection``)."""
    out = [("model.hyper_connection_mixer.input_mix_weight_down", ("output_hc_down",), 0, None),
           ("model.hyper_connection_mixer.input_mix_weight_up", ("output_hc_up",), 0, None)]
    for layer in range(config.num_layers):
        blk, pre = f"blk.{layer}", f"model.layers.{layer}"
        if config.is_linear_layer(layer):
            out += [(f"{pre}.linear_attn.in_proj",
                     tuple(f"{blk}.{n}" for n in ("attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha")), 0, "col"),
                    (f"{pre}.linear_attn.out_proj", (f"{blk}.ssm_out",), 0, "row")]
        else:
            out += [(f"{pre}.self_attn.qkv_proj", tuple(f"{blk}.attn_{p}" for p in "qkv"), 0, "col"),
                    (f"{pre}.self_attn.o_proj", (f"{blk}.attn_output",), 0, "row"),
                    (f"{pre}.self_attn.indexer.index_qk_proj",
                     (f"{blk}.indexer.q_proj", f"{blk}.indexer.k_proj"), 0, None)]
        out += _moe_hc_projections(blk, pre)
        if layer in config.qwen4_args.ple_layer_ids:
            out += [(f"{pre}.ple.key_proj", (f"{blk}.ple_key",), 0, None),
                    (f"{pre}.ple.value_proj", (f"{blk}.ple_value",), 0, None)]
    return out


def _untile(t: torch.Tensor, num_k_heads: int, head_dim: int) -> torch.Tensor:
    """Tiled value heads (k-head minor) back to grouped (k-head major) along dim 0."""
    n = t.shape[0]
    idx = torch.arange(n).view(n // (num_k_heads * head_dim), num_k_heads, head_dim).transpose(0, 1).reshape(n)
    return t.index_select(0, idx)


def _projection_weights(config: ModelConfig, index: dict[str, GgufTensorInfo],
                        projections: list[Projection]) -> Iterator[tuple[str, torch.Tensor]]:
    """The state-dict entries of ``projections`` for this TP rank. The GDN input projection's
    value heads are untiled and its q, k and v split on their own; ``ssm_out`` keeps its tiled
    columns ([nv / nk][nk][dv]), so a rank's k heads are one run in each of the nv / nk tiles."""
    g = config.linear_attention_group()
    nk, dv = g.num_key_heads, g.value_head_dim

    def cut(path, split, infos, parts):
        if path.endswith("linear_attn.in_proj"):
            qkv, z, b, a = parts
            v_start = 2 * nk * g.key_head_dim
            parts = [torch.cat([qkv[:v_start], _untile(qkv[v_start:], nk, dv)]), _untile(z, nk, dv),
                     _untile(b, nk, 1), _untile(a, nk, 1)]
            qkv_sizes = [v_start // 2, v_start // 2, qkv.shape[0] - v_start]
            return rank_part(path, split, infos, parts, col_sizes=[qkv_sizes, None, None, None])
        if path.endswith("linear_attn.out_proj") and get_tp_info().size > 1:
            tp = get_tp_info()
            r, run = g.num_value_heads // nk, div_even(nk, tp.size) * dv
            return rank_part(path, split, infos, parts,
                             row_ranges=[(j * nk * dv + tp.rank * run, run) for j in range(r)])
        return rank_part(path, split, infos, parts)

    yield from projection_weights(index, projections, cut)


def _attention_floats(norm, blk: str, sa: str) -> Iterator[tuple[str, torch.Tensor]]:
    yield f"{sa}.q_norm.weight", norm(f"{blk}.attn_q_norm")
    yield f"{sa}.k_norm.weight", norm(f"{blk}.attn_k_norm")
    yield f"{sa}.indexer.q_layernorm.weight", norm(f"{blk}.indexer.q_norm")
    yield f"{sa}.indexer.k_layernorm.weight", norm(f"{blk}.indexer.k_norm")


def _moe_hc_floats(t, norm, blk: str, pre: str) -> Iterator[tuple[str, torch.Tensor]]:
    yield f"{pre}.mlp.gate.weight", float_tensor(t(f"{blk}.ffn_gate_inp"))
    yield f"{pre}.mlp.shared_expert_gate.weight", float_tensor(t(f"{blk}.ffn_gate_inp_shexp")).reshape(1, -1)
    yield f"{pre}.attn_hyper_connection.hc_norm.weight", norm(f"{blk}.hc_attn_norm")
    yield f"{pre}.mlp_hyper_connection.hc_norm.weight", norm(f"{blk}.hc_ffn_norm")


def iter_gguf_weights(model_path: str, device: torch.device, *, include_moe_experts: bool,
                      include_non_moe: bool) -> Iterator[tuple[str, torch.Tensor]]:
    """The dense state dict; the routed experts load as offload banks (setup_offload_expert_banks)."""
    if not include_non_moe:
        return
    from bigrabbit.utils import cached_load_hf_config

    shim = cached_load_hf_config(model_path)
    config = parse_gguf_config(shim)
    index = _projection_index(model_path, config)
    g = config.linear_attention_group()
    nk, dv = g.num_key_heads, g.value_head_dim

    def t(name: str) -> GgufTensorInfo:
        return tensor_info(index, name)

    def norm(name: str) -> torch.Tensor:
        return float_tensor(t(name)).float() - 1.0

    matrices = _projections(config) + [("model.embed_tokens", ("token_embd",), 0, "vocab")]
    if "output.weight" in index:
        matrices.append(("lm_head", ("output",), 0, "vocab"))
    yield from _projection_weights(config, index, matrices)
    yield "model.hyper_connection_mixer.hc_norm.weight", norm("output_hc_norm")
    md = shim.metadata
    for layer in range(config.num_layers):
        blk, pre = f"blk.{layer}", f"model.layers.{layer}"
        if config.is_linear_layer(layer):
            la = f"{pre}.linear_attn"
            conv = float_tensor(t(f"{blk}.ssm_conv1d")).float()
            v_start = 2 * nk * g.key_head_dim
            conv = torch.cat([conv[:v_start], _untile(conv[v_start:], nk, dv)])
            yield f"{la}.conv1d.weight", rank_rows(conv, [v_start // 2, v_start // 2, conv.shape[0] - v_start]).unsqueeze(1)
            yield f"{la}.dt_bias", rank_rows(_untile(float_tensor(t(f"{blk}.ssm_dt.bias")).float(), nk, 1))
            yield f"{la}.A_log", rank_rows(_untile(torch.log(-float_tensor(t(f"{blk}.ssm_a")).float()), nk, 1))
            yield f"{la}.norm.weight", float_tensor(t(f"{blk}.ssm_norm"))
        else:
            yield from _attention_floats(norm, blk, f"{pre}.self_attn")
        yield from _moe_hc_floats(t, norm, blk, pre)
        if layer in config.qwen4_args.ple_layer_ids:
            ple = f"{pre}.ple"
            for n in ("key", "query", "conv"):
                yield f"{ple}.norm_{n}.weight", norm(f"{blk}.ple_norm_{n}")
            yield f"{ple}.conv1d.weight", float_tensor(t(f"{blk}.ple_conv1d")).float().unsqueeze(1)
            for field, key in (("layer_multipliers", "layer_multipliers"), ("ngram_heads_vocab_sizes", "head_vocab_sizes"),
                               ("ngram_heads_offsets", "head_offsets")):
                yield f"{ple}.ple_embedding.{field}", torch.tensor([int(x) for x in md[f"{_ARCH}.ple.{key}"]], dtype=torch.int64)


def setup_offload_expert_banks(model_path: str, model_config, *, device, dtype, dummy: bool,
                               expert_budget=None, min_pool_slots: int = 0):
    return load_gguf_expert_banks(model_path, model_config, expert_budget=expert_budget or (lambda _: 0),
                                  min_pool_slots=min_pool_slots, dummy=dummy)


def expert_bank_format(model_config) -> str:
    return gguf_expert_bank_format(model_config.qwen4_args.gguf_path, model_config)


def _mtp_cache() -> str:
    """Where a Q2_0 MTP file goes when the source's directory is read-only."""
    return os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "bigrabbit", "mtp")


def _q2_0_name(path: str) -> str:
    """The name the converter gives the Q2_0 conversion of ``path``."""
    return os.path.basename(path).removesuffix(".gguf").removesuffix("-Q8_0") + "-experts-Q2_0.gguf"


def _q8_0_experts(path: str) -> bool:
    return {info.ggml_type for name, info in gguf_tensor_index(path).items() if name.endswith("_exps.weight")} == {Q8_0}


def _q2_0_experts(path: str) -> str:
    """The MTP file ``path`` with its Q8_0 routed experts as Q2_0, made beside it (or in the user
    cache) and reused only while it records this very source (an older conversion without that
    record is redone once); TP ranks take turns, so one converts and the others find its file."""
    here = os.path.dirname(path)
    dst = os.path.join(here if os.access(here, os.W_OK) else _mtp_cache(), _q2_0_name(path))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(f"{dst}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (os.path.exists(dst) and made_from(dst) == source_stamp(path)):
            started = time.monotonic()
            convert_experts(path, dst, {n for n in gguf_tensor_index(path) if n.endswith("_exps.weight")})
            logger.info(f"MTP experts Q8_0 -> Q2_0: {dst} from {path} in {time.monotonic() - started:.0f} s")
    return dst


def find_mtp_gguf(model_path: str) -> str:
    """The MTP GGUF beside a model: an ``mtp-*.gguf`` in ``MTP/`` next to the model file or one
    directory up, by ``_MTP_TAGS`` preference. A best file with Q8_0 routed experts is served as
    its Q2_0 conversion. A file named as the conversion of a Q8_0 file beside it is that conversion,
    reached only through its source; any other Q2_0 file is the user's and ranks as found."""
    here = os.path.dirname(os.path.abspath(model_path))
    dirs = [os.path.join(here, "MTP"), os.path.join(os.path.dirname(here), "MTP")]
    found = [f for d in dirs for f in sorted(glob.glob(os.path.join(d, "mtp-*.gguf")))]
    source_of = {os.path.join(os.path.dirname(f), _q2_0_name(f)): f for f in found}
    converted = {c for c, src in source_of.items() if c in found and _q8_0_experts(src)}
    found = [f for f in found if f not in converted]
    if not found:
        raise FileNotFoundError(f"no MTP GGUF found next to {model_path} (searched {', '.join(dirs)}); "
                                "pass --mtp-model")

    def rank(path: str) -> int:
        stem = os.path.basename(path).removesuffix(".gguf")
        return next((i for i, tag in enumerate(_MTP_TAGS) if stem.endswith(f"-{tag}")), len(_MTP_TAGS))

    best = min(found, key=rank)
    return _q2_0_experts(best) if rank(best) and _q8_0_experts(best) else best


def _mtp_source(model_path: str) -> str:
    """An embedded nextn block takes precedence over a discovered standalone MTP file."""
    md = load_gguf_metadata(model_path)
    if md.get(f"{_ARCH}.nextn_predict_layers") == 1:
        block = md[f"{_ARCH}.block_count"] - 1
        if f"blk.{block}.nextn.eh_proj.weight" in gguf_tensor_index(model_path):
            return model_path
    return find_mtp_gguf(model_path)


def _load_mtp(path: str, config: ModelConfig, device: torch.device, dtype: torch.dtype):
    """The draft layer from an MTP GGUF (llama.cpp ``nextn``), resident on ``device``. ``eh_proj``
    is ``cat([fc_embedding, fc_hidden], dim=1)``; the routed experts stay packed."""
    from bigrabbit.layers.moe import bind_resident_method

    from .mtp import Qwen4ExpMTP

    md, index = load_gguf_metadata(path), _projection_index(path, config)
    if (int(md.get(f"{_ARCH}.nextn_predict_layers", 0)) != 1
            or int(md.get(f"{_ARCH}.block_count", 0)) != config.num_layers + 1):
        raise ValueError(f"{path} is not a one-layer {_ARCH} MTP GGUF for this {config.num_layers}-layer model")
    blk, hidden = f"blk.{config.num_layers}", config.hidden_size
    projections = [
        *((f"layer.self_attn.{p}_proj", (f"{blk}.attn_{p}",), 0, "col") for p in "qkv"),
        ("layer.self_attn.o_proj", (f"{blk}.attn_output",), 0, "row"),
        ("layer.self_attn.indexer.index_q_proj", (f"{blk}.indexer.q_proj",), 0, None),
        ("layer.self_attn.indexer.index_k_proj", (f"{blk}.indexer.k_proj",), 0, None),
        *_moe_hc_projections(blk, "layer"),
        ("hyper_connection_mixer.input_mix_weight_down", (f"{blk}.nextn.hc_head_down",), 0, None),
        ("hyper_connection_mixer.input_mix_weight_up", (f"{blk}.nextn.hc_head_up",), 0, None),
    ]
    with torch.device("meta"), torch_dtype(dtype):
        mtp = Qwen4ExpMTP(config, "gguf")
        swap_projections(mtp, index, projections)
        eh = tensor_info(index, f"{blk}.nextn.eh_proj")
        if is_quantized(eh.ggml_type):
            for module in ("fc_embedding", "fc_hidden"):
                swap_module(mtp, module, GgmlLinear(hidden, [hidden], [eh.ggml_type]))

    def t(name: str) -> GgufTensorInfo:
        return tensor_info(index, name)

    def norm(name: str) -> torch.Tensor:
        return float_tensor(t(name)).float() - 1.0

    weights = dict(_projection_weights(config, index, projections))
    for i, module in enumerate(("fc_embedding", "fc_hidden")):
        part = rank_columns(f"{blk}.nextn.eh_proj", eh, matrix(eh), 2 * hidden, [(i * hidden, hidden)])
        weights.update(fused(module, [eh], [part], hidden))
    weights.update(_attention_floats(norm, blk, "layer.self_attn"))
    weights.update(_moe_hc_floats(t, norm, blk, "layer"))
    weights["pre_fc_norm_embedding.weight"] = norm(f"{blk}.nextn.enorm")
    weights["pre_fc_norm_hidden.weight"] = norm(f"{blk}.nextn.hnorm")
    weights["hyper_connection_mixer.hc_norm.weight"] = norm(f"{blk}.nextn.hc_head_norm")
    expected = mtp.state_dict()
    mtp.load_state_dict({name: w.to(device, expected[name].dtype if w.is_floating_point() else w.dtype)
                         for name, w in weights.items()})

    experts = mtp.layer.mlp.experts
    experts.expert_banks, state = load_gguf_resident_experts(path, blk, hidden, config.moe_intermediate_size, device)
    with torch.device(device):
        bind_resident_method(experts, state)
    return mtp


def _ple_table_info(config: ModelConfig) -> GgufTensorInfo:
    return gguf_tensor_index(config.qwen4_args.gguf_path)["per_layer_token_embd.weight"]


def has_mtp_gguf(model_path: str) -> bool:
    """Whether an embedded or separate MTP layer is available for default drafting."""
    try:
        _mtp_source(model_path)
        return True
    except FileNotFoundError as e:
        logger.info_rank0(f"{e}; serving autoregressively")
        return False


class Qwen4ExpGGUFForCausalLM(Qwen4ExpForCausalLM):
    """The model with every projection the GGUF stores packed swapped to a ggml module."""

    mtp_expert_formats = ("source",)  # the MTP GGUF's experts serve in the types it stores
    has_mtp_weights = staticmethod(has_mtp_gguf)

    def __init__(self, config: ModelConfig) -> None:
        self._dtype = torch.get_default_dtype()
        super().__init__(config)
        index = _projection_index(config.qwen4_args.gguf_path, config)
        swap_projections(self, index, _projections(config))
        for hc in (self.model.hyper_connection_mixer,
                   *(h for layer in self.model.layers.op_list for h in (layer.attn_hyper_connection, layer.mlp_hyper_connection))):
            hc.q8_1_out = True
        for layer in self.model.layers.op_list:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.norm.q8_1_out = True
        embed = index["token_embd.weight"]
        if is_quantized(embed.ggml_type):
            self.model.embed_tokens = GgmlEmbedding(config.vocab_size, config.hidden_size, embed.ggml_type)
        head = index.get("output.weight", embed)
        if is_quantized(head.ggml_type):
            tied = self.model.embed_tokens if config.tie_word_embeddings else None
            self.lm_head = GgmlLMHead(config.vocab_size, config.hidden_size, head.ggml_type, tied)

    def load_mtp(self, model_path: str, device: torch.device, experts_format: str):
        """Load the discovered draft for the target, or the explicit ``--mtp-model`` as stored."""
        path = _mtp_source(model_path) if model_path == self._config.qwen4_args.gguf_path else model_path
        logger.info_rank0(f"MTP GGUF: {path}")
        self.keeps_streams = True
        return _load_mtp(path, self._config, device, self._dtype)

    def _pinned_ple(self, engine_config, device):
        from bigrabbit.layers.host_table import GgmlPinnedTable
        from bigrabbit.moe.host_banks import HostBank, read_range_into

        from .weight import PleTable

        info = _ple_table_info(self._config)
        bank = HostBank((info.ne[1], info.nbytes // info.ne[1]), torch.uint8)
        read_range_into(bank.memoryview(), info.path, file_offset=info.offset, nbytes=info.nbytes)
        bank.pin()
        return PleTable(bank, torch.tensor(1.0)), lambda: GgmlPinnedTable(
            bank.tensor, info.ggml_type, info.ne[0], device, dtype=self._dtype)

    def _disk_ple(self, engine_config):
        from .weight import PleSource

        info = _ple_table_info(self._config)
        rows = info.ne[1]
        source = PleSource(paths=[info.path], files=[0], offsets=[info.offset], rows_per_shard=rows,
                           row_bytes=info.nbytes // rows, weight_scale=torch.tensor(1.0))
        return source, {"ggml_type": info.ggml_type, "head_dim": info.ne[0], "dtype": self._dtype}


__all__ = ["Qwen4ExpGGUFForCausalLM", "expert_bank_format", "find_mtp_gguf", "iter_gguf_weights",
           "parse_gguf_config", "setup_offload_expert_banks"]
