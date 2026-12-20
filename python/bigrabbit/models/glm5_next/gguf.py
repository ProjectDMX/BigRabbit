"""GLM-5.3-Flash from a llama.cpp ``glm5-next`` GGUF (unsloth ``GLM-5.3-Flash-GGUF``): the config
from its metadata, the dense weights in the file's ggml types, the routed experts as GGUF banks
and the MTP block (``blk.<layers>``, ``nextn.*``) from the same file.

The converter (llama.cpp's glm5-next writer) splits MLA's ``kv_b_proj`` into per-head
``attn_k_b`` (stored transposed) and ``attn_v_b``; they dequantize and fuse into the dense
layout the MLA absorption reads. KDA's ``A_log`` is stored as ``-exp(A_log)``. GLM's norms are
stored as they are (no ``+1``). Tensors the modules compute with in float (the mHC mixers, the
indexer's ``wk`` / ``weights_proj`` and compressor gate) are dequantized at load.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Iterator

import torch

from bigrabbit.distributed import get_tp_info
from bigrabbit.layers import BaseOP, LinearColParallelMerged, LinearRowParallel
from bigrabbit.layers.ggml_linear import GgmlEmbedding, GgmlLinear, GgmlLMHead
from bigrabbit.models.gguf.experts import expert_bank_format as gguf_expert_bank_format
from bigrabbit.models.gguf.experts import load_gguf_expert_banks, load_gguf_resident_experts
from bigrabbit.models.gguf.reader import GgufTensorInfo, gguf_tensor_index
from bigrabbit.models.gguf.tensors import check_scales, dequantized, fused, matrix
from bigrabbit.models.gguf.tp import (Projection, projection_weights, rank_rows, swap_projections,
                                      tensor_info)
from bigrabbit.models.gguf.types import is_quantized
from bigrabbit.utils import div_even, torch_dtype

from .config import parse_config
from .mlp import Glm5NextMLP
from .model import Glm5NextForCausalLM

if TYPE_CHECKING:
    from bigrabbit.models.config import ModelConfig
    from bigrabbit.models.gguf.config import GgufConfigShim

_KDA_INPUTS = ("attn_q", "attn_k", "attn_v", "ssm_beta", "ssm_f_a", "ssm_g_a")


class _Text(SimpleNamespace):
    def to_dict(self) -> dict:
        return dict(vars(self))


def parse_gguf_config(shim: GgufConfigShim) -> ModelConfig:
    path, md, arch = shim.model_path, shim.metadata, shim.model_type
    check_scales(path)

    def kv(key: str, default=None):
        value = md.get(f"{arch}.{key}", default)
        if value is None:
            raise KeyError(f"{path}: missing GGUF metadata key {arch}.{key}")
        return value

    mtp = int(kv("nextn_predict_layers", 0))
    layers = int(kv("block_count")) - mtp
    # the per-block KV head count is 1 on the MLA blocks and 0 on the KDA ones
    mla = [bool(int(n)) for n in kv("attention.head_count_kv")][:layers]
    kda_ids = [i for i, m in enumerate(mla) if not m]
    clamps = {float(c) for key in ("swiglu_clamp_exp", "swiglu_clamp_shexp")
              for c in (kv(key) if isinstance(kv(key), list) else [kv(key)])}
    if len(clamps) != 1:
        raise NotImplementedError(f"{path}: per-layer SwiGLU clamps {sorted(clamps)} are not served")
    if int(kv("expert_gating_func", 2)) != 2 or int(kv("rope.dimension_count", 0)):
        raise NotImplementedError(f"{path}: only sigmoid routing and NoPE attention are served")
    head_dim = int(kv("kda.head_dim"))
    kda_heads = gguf_tensor_index(path)[f"blk.{kda_ids[0]}.attn_q.weight"].ne[1] // head_dim
    text = _Text(
        hidden_act="silu",
        num_hidden_layers=layers,
        num_nextn_predict_layers=mtp,
        layer_types=["deepseek_sparse_attention" if m else "linear_attention" for m in mla],
        linear_attn_config={"kda_layers": kda_ids, "full_attn_layers": [i for i, m in enumerate(mla) if m],
                            "num_heads": kda_heads, "head_dim": head_dim,
                            "short_conv_kernel_size": int(kv("ssm.conv_kernel")),
                            "gate_lower_bound": float(kv("kda.gate_lower_bound"))},
        num_attention_heads=int(kv("attention.head_count")),
        q_lora_rank=int(kv("attention.q_lora_rank")),
        kv_lora_rank=int(kv("attention.kv_lora_rank")),
        qk_head_dim=int(kv("attention.key_length_mla")),
        v_head_dim=int(kv("attention.value_length_mla")),
        index_topk=int(kv("attention.indexer.top_k")),
        index_kpool=int(kv("attention.indexer.kpool")),
        index_n_heads=int(kv("attention.indexer.head_count")),
        index_head_dim=int(kv("attention.indexer.key_length")),
        index_share_for_mtp_iteration=bool(kv("attention.indexer.index_share_mtp", True)),
        hc_mult=int(kv("hyper_connection.count")),
        hc_sinkhorn_iters=int(kv("hyper_connection.sinkhorn_iterations")),
        hc_eps=float(kv("hyper_connection.epsilon")),
        max_position_embeddings=int(kv("context_length")),
        hidden_size=int(kv("embedding_length")),
        vocab_size=int(shim.vocab_size),
        intermediate_size=int(kv("feed_forward_length")),
        rms_norm_eps=float(kv("attention.layer_norm_rms_epsilon")),
        tie_word_embeddings=bool(shim.tie_word_embeddings),
        n_routed_experts=int(kv("expert_count")),
        num_experts_per_tok=int(kv("expert_used_count")),
        moe_intermediate_size=int(kv("expert_feed_forward_length")),
        norm_topk_prob=bool(kv("expert_weights_norm")),
        first_k_dense_replace=int(kv("leading_dense_block_count")),
        n_shared_experts=int(kv("expert_shared_count", 1)),
        routed_scaling_factor=float(kv("expert_weights_scale")),
        n_group=int(kv("expert_group_count", 1)),
        topk_group=int(kv("expert_group_used_count", 1)),
        swiglu_limit=clamps.pop(),
    )
    config = parse_config(SimpleNamespace(text_config=text, model_type="glm5_next",
                                          architectures=list(shim.architectures)))
    # the dense layers are swapped to ggml modules of the file's types (Glm5NextGGUFForCausalLM)
    return replace(config, expert_quant="gguf", dense_quant="gguf", shared_expert_quant=None,
                   lm_head_quant="gguf", vision_config=getattr(shim, "vision_config", None),
                   image_token_id=getattr(shim, "image_token_id", None), mmproj_path=shim.mmproj_path,
                   glm5_args=replace(config.glm5_args, gguf_path=path))


def _mla_projections(blk: str, sa: str) -> list[Projection]:
    return [(f"{sa}.q_a_proj", (f"{blk}.attn_q_a",), 0, None),
            (f"{sa}.q_b_proj", (f"{blk}.attn_q_b",), 0, "col"),
            (f"{sa}.kv_a_proj_with_mqa", (f"{blk}.attn_kv_a_mqa",), 0, None),
            (f"{sa}.o_proj", (f"{blk}.attn_output",), 0, "row"),
            (f"{sa}.indexer.wq_b", (f"{blk}.indexer.attn_q_b",), 0, None)]


def _mlp_projections(blk: str, mlp: str, suffix: str) -> list[Projection]:
    """A SwiGLU MLP's gate|up and down (``suffix`` "" for a dense block, "_shexp" for a shared expert)."""
    return [(f"{mlp}.gate_up_proj", (f"{blk}.ffn_gate{suffix}", f"{blk}.ffn_up{suffix}"), 0, "col"),
            (f"{mlp}.down_proj", (f"{blk}.ffn_down{suffix}",), 0, "row")]


def _projections(config: ModelConfig) -> list[Projection]:
    """Every projection of the target model but KDA's packed input (``_kda_in_proj``)."""
    out = []
    for layer in range(config.num_layers):
        blk, pre = f"blk.{layer}", f"model.layers.{layer}"
        sa = f"{pre}.self_attn"
        if layer in config.glm5_args.kda_layer_ids:
            out += [(f"{sa}.f_b_proj", (f"{blk}.ssm_f_b",), 0, "col"),
                    (f"{sa}.g_b_proj", (f"{blk}.ssm_g_b",), 0, "col"),
                    (f"{sa}.o_proj", (f"{blk}.attn_output",), 0, "row")]
        else:
            out += _mla_projections(blk, sa)
        dense = layer < config.first_k_dense_replace
        out += _mlp_projections(blk, f"{pre}.mlp" if dense else f"{pre}.mlp.shared_experts",
                                "" if dense else "_shexp")
    return out


def _mla_floats(t, blk: str, sa: str, config: ModelConfig) -> Iterator[tuple[str, torch.Tensor]]:
    args = config.glm5_args
    yield f"{sa}.q_a_layernorm.weight", dequantized(t(f"{blk}.attn_q_a_norm"))
    yield f"{sa}.kv_a_layernorm.weight", dequantized(t(f"{blk}.attn_kv_a_norm"))
    # per head: k [kv_lora, nope] stored transposed, then v [v, kv_lora]
    kv_b = torch.cat([dequantized(t(f"{blk}.attn_k_b")).transpose(1, 2), dequantized(t(f"{blk}.attn_v_b"))], dim=1)
    yield f"{sa}.kv_b_proj.weight", rank_rows(kv_b.reshape(-1, args.kv_lora_rank))
    ix = f"{sa}.indexer"
    yield f"{ix}.wk.weight", dequantized(t(f"{blk}.indexer.attn_k"))
    yield f"{ix}.weights_proj.weight", dequantized(t(f"{blk}.indexer.proj"))
    yield f"{ix}.k_norm.weight", dequantized(t(f"{blk}.indexer.k_norm"))
    yield f"{ix}.k_norm.bias", dequantized(t(f"{blk}.indexer.k_norm.bias"))
    yield f"{ix}.index_kpool_compress_gate", dequantized(t(f"{blk}.indexer_compressor_gate"))
    yield f"{ix}.index_kpool_compress_ape", dequantized(t(f"{blk}.indexer_compressor_ape"))


def _moe_floats(t, blk: str, mlp: str) -> Iterator[tuple[str, torch.Tensor]]:
    yield f"{mlp}.gate.weight", dequantized(t(f"{blk}.ffn_gate_inp"))
    yield f"{mlp}.gate.e_score_correction_bias", dequantized(t(f"{blk}.exp_probs_b.bias"))


def _kda_in_proj(index: dict[str, GgufTensorInfo], blk: str, path: str,
                 hidden: int) -> Iterator[tuple[str, torch.Tensor]]:
    """KDA's six input projections as one packed module's weights: q, k, v and b split across
    ranks, f_a and g_a whole on each."""
    infos = [tensor_info(index, f"{blk}.{n}") for n in _KDA_INPUTS]
    parts = [rank_rows(matrix(i)) if n < 4 else matrix(i) for n, i in enumerate(infos)]
    yield from fused(path, infos, parts, hidden)


def iter_gguf_weights(model_path: str, device: torch.device, *, include_moe_experts: bool,
                      include_non_moe: bool) -> Iterator[tuple[str, torch.Tensor]]:
    """The dense state dict; the routed experts load as offload banks (setup_offload_expert_banks)."""
    if not include_non_moe:
        return
    from bigrabbit.utils import cached_load_hf_config

    config = parse_gguf_config(cached_load_hf_config(model_path))
    index = gguf_tensor_index(model_path)

    def t(name: str) -> GgufTensorInfo:
        return tensor_info(index, name)

    yield from projection_weights(index, _projections(config) + [
        ("model.embed_tokens", ("token_embd",), 0, "vocab"), ("lm_head", ("output",), 0, "vocab")])
    yield "model.norm.weight", dequantized(t("output_norm"))
    for layer in range(config.num_layers):
        blk, pre = f"blk.{layer}", f"model.layers.{layer}"
        sa = f"{pre}.self_attn"
        yield f"{pre}.input_layernorm.weight", dequantized(t(f"{blk}.attn_norm"))
        yield f"{pre}.post_attention_layernorm.weight", dequantized(t(f"{blk}.ffn_norm"))
        for site in ("attn", "ffn"):
            for part in ("fn", "base", "scale"):
                yield f"{pre}.hc_{site}_{part}", dequantized(t(f"{blk}.hc_{site}_{part}"))
        if layer in config.glm5_args.kda_layer_ids:
            yield from _kda_in_proj(index, blk, f"{sa}.in_proj", config.hidden_size)
            for qkv in "qkv":
                yield f"{sa}.{qkv}_conv1d.weight", rank_rows(dequantized(t(f"{blk}.ssm_conv1d_{qkv}")))
            yield f"{sa}.A_log", rank_rows(torch.log(-dequantized(t(f"{blk}.ssm_a"))))
            yield f"{sa}.dt_bias", rank_rows(dequantized(t(f"{blk}.ssm_dt.bias")))
            yield f"{sa}.o_norm.weight", dequantized(t(f"{blk}.ssm_norm"))
        else:
            yield from _mla_floats(t, blk, sa, config)
        if layer >= config.first_k_dense_replace:
            yield from _moe_floats(t, blk, f"{pre}.mlp")


class _GgufMLP(Glm5NextMLP):
    """``Glm5NextMLP`` whose state dict keeps the module names (gate|up is one GGUF projection)."""

    state_dict = BaseOP.state_dict
    load_state_dict = BaseOP.load_state_dict


def _mlp(hidden: int, width: int, limit: float) -> _GgufMLP:
    # Model-dtype modules for unquantized parts; swap_projections replaces quantized ones.
    return _GgufMLP(LinearColParallelMerged(hidden, [width, width], has_bias=False),
                    LinearRowParallel(width, hidden, has_bias=False), limit)


def _swap_kda_in_proj(attn, index: dict[str, GgufTensorInfo], blk: str, hidden: int) -> None:
    tp = get_tp_info().size
    infos = [tensor_info(index, f"{blk}.{n}") for n in _KDA_INPUTS]
    sizes = [div_even(i.ne[1], tp) if n < 4 else i.ne[1] for n, i in enumerate(infos)]
    for name in ("q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj"):
        delattr(attn, name)
    attn._proj = None  # the merged float GEMM over them never runs
    attn.in_proj = GgmlLinear(hidden, sizes, [i.ggml_type for i in infos])


def _swap_vocab(model, config: ModelConfig, index: dict[str, GgufTensorInfo]) -> None:
    embed, head = index["token_embd.weight"], index["output.weight"]
    if is_quantized(embed.ggml_type):
        model.model.embed_tokens = GgmlEmbedding(config.vocab_size, config.hidden_size, embed.ggml_type)
    if is_quantized(head.ggml_type):
        model.lm_head = GgmlLMHead(config.vocab_size, config.hidden_size, head.ggml_type)


def has_nextn_weights(model_path: str) -> bool:
    """Whether the GGUF carries its MTP (``nextn``) block, so drafting with it is the default."""
    return any(".nextn." in name for name in gguf_tensor_index(model_path))


class Glm5NextGGUFForCausalLM(Glm5NextForCausalLM):
    """The model with every projection the GGUF stores packed swapped to a ggml module."""

    mtp_expert_formats = ("source",)  # the MTP block's experts serve in the types the file stores
    has_mtp_weights = staticmethod(has_nextn_weights)

    def __init__(self, config: ModelConfig) -> None:
        self._dtype = torch.get_default_dtype()
        super().__init__(config)
        index = gguf_tensor_index(config.glm5_args.gguf_path)
        for layer in range(config.num_layers):
            block = self.model.layers.op_list[layer]
            if layer < config.first_k_dense_replace:
                block.mlp = _mlp(config.hidden_size, config.intermediate_size, config.swiglu_limit)
            else:
                width = config.moe_intermediate_size * config.n_shared_experts
                block.mlp.shared_experts = _mlp(config.hidden_size, width, config.swiglu_limit)
            if layer in config.glm5_args.kda_layer_ids:
                _swap_kda_in_proj(block.self_attn, index, f"blk.{layer}", config.hidden_size)
        swap_projections(self, index, _projections(config))
        _swap_vocab(self, config, index)

    def load_mtp(self, model_path: str, device: torch.device, experts_format: str):
        """The MTP block of the model's own file."""
        self._mtp = _load_mtp(self._config.glm5_args.gguf_path, self._config, device, self._dtype)
        return self._mtp


def _load_mtp(path: str, config: ModelConfig, device: torch.device, dtype: torch.dtype):
    """The draft layer from the file's ``blk.<layers>`` block, resident on ``device``; its routed
    experts stay packed."""
    from bigrabbit.layers.moe import MoELayer, bind_resident_method

    from .mtp import Glm5NextMTP

    if config.mtp_layers != 1:
        raise ValueError(f"{path} has {config.mtp_layers} MTP blocks; MTP drafting needs one")
    index, blk, hidden = gguf_tensor_index(path), f"blk.{config.num_layers}", config.hidden_size

    def t(name: str) -> GgufTensorInfo:
        return tensor_info(index, name)

    projections = [("eh_proj", (f"{blk}.nextn.eh_proj",), 0, None),
                   *_mla_projections(blk, "layer.self_attn"),
                   *_mlp_projections(blk, "layer.mlp.shared_experts", "_shexp")]
    with torch.device("meta"), torch_dtype(dtype):
        mtp = Glm5NextMTP(config)
        moe = mtp.layer.mlp
        moe.shared_experts = _mlp(hidden, config.moe_intermediate_size * config.n_shared_experts,
                                  config.swiglu_limit)
        moe.experts = MoELayer(num_experts=config.num_experts, top_k=config.num_experts_per_tok,
                               hidden_size=hidden, intermediate_size=config.moe_intermediate_size,
                               renormalize=config.norm_topk_prob, allocate_experts=False, weight_format="gguf")
        moe.experts.swiglu_limit = config.swiglu_limit
        swap_projections(mtp, index, projections)
    weights = dict(projection_weights(index, projections))
    weights.update(_mla_floats(t, blk, "layer.self_attn", config))
    weights.update(_moe_floats(t, blk, "layer.mlp"))
    for name, src in (("enorm", "nextn.enorm"), ("hnorm", "nextn.hnorm"), ("shared_head.norm", "nextn.shared_head_norm"),
                      ("layer.input_layernorm", "attn_norm"), ("layer.post_attention_layernorm", "ffn_norm")):
        weights[f"{name}.weight"] = dequantized(t(f"{blk}.{src}"))
    expected = mtp.state_dict()
    mtp.load_state_dict({name: w.to(device, expected[name].dtype if w.is_floating_point() else w.dtype)
                         for name, w in weights.items()})
    moe.experts.expert_banks, state = load_gguf_resident_experts(path, blk, hidden, config.moe_intermediate_size, device)
    with torch.device(device):
        bind_resident_method(moe.experts, state)
    return mtp


def setup_offload_expert_banks(model_path: str, model_config, *, device, dtype, dummy: bool,
                               expert_budget=None, min_pool_slots: int = 0):
    return load_gguf_expert_banks(model_path, model_config, expert_budget=expert_budget or (lambda _: 0),
                                  min_pool_slots=min_pool_slots, dummy=dummy)


def expert_bank_format(model_config) -> str:
    return gguf_expert_bank_format(model_config.glm5_args.gguf_path, model_config)


__all__ = ["Glm5NextGGUFForCausalLM", "expert_bank_format", "iter_gguf_weights", "parse_gguf_config",
           "setup_offload_expert_banks"]
