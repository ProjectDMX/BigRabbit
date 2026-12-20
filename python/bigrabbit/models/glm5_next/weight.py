"""GLM-5.3-Flash checkpoint reader (NVFP4 routed experts and leading dense MLPs, BF16/F32 rest).

* :func:`iter_weights` -- the resident text tensors, sliced for this TP rank by the rule table
  below and renamed ``model.language_model.`` -> ``model.``.
* :func:`iter_mtp_weights` -- the MTP layer (checkpoint layer 45) as ``mtp.*``, with its BF16
  routed experts stacked TP-locally.
* :func:`load_nvfp4_expert_sources` -- the routed NVFP4 experts through the common bank reader.

Never read: the vision tower (``model.visual.*``) and the W4A4 ``input_scale`` tensors.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Set

import torch
from bigrabbit.distributed import get_tp_info
from bigrabbit.models.loader import drop_page_cache
from bigrabbit.models.nvfp4_banks import (
    Nvfp4ExpertSourceSpec,
    load_nvfp4_expert_source_banks,
    load_nvfp4_expert_source_banks_parallel,
)
from bigrabbit.runtime.shards import ShardReader
from bigrabbit.utils import cached_load_hf_config, div_even

from .config import parse_config

_TEXT = "model.language_model."

# TP rule per tensor: 0 splits the rows into equal parts, 1 the columns, None keeps it whole.
_NORMS = {"input_layernorm.weight": None, "post_attention_layernorm.weight": None}
_MHC = {f"hc_{site}_{part}": None for site in ("attn", "ffn") for part in ("fn", "base", "scale")}
_KDA = {
    "self_attn.q_proj.weight": 0,
    "self_attn.k_proj.weight": 0,
    "self_attn.v_proj.weight": 0,
    "self_attn.q_conv1d.weight": 0,
    "self_attn.k_conv1d.weight": 0,
    "self_attn.v_conv1d.weight": 0,
    "self_attn.b_proj.weight": 0,
    "self_attn.f_a_proj.weight": None,
    "self_attn.f_b_proj.weight": 0,
    "self_attn.g_a_proj.weight": None,
    "self_attn.g_b_proj.weight": 0,
    "self_attn.dt_bias": 0,
    "self_attn.A_log": 0,
    "self_attn.o_norm.weight": None,
    "self_attn.o_proj.weight": 1,
}
_MLA = {
    "self_attn.q_a_proj.weight": None,
    "self_attn.q_a_layernorm.weight": None,
    "self_attn.q_b_proj.weight": 0,
    "self_attn.kv_a_proj_with_mqa.weight": None,
    "self_attn.kv_a_layernorm.weight": None,
    "self_attn.kv_b_proj.weight": 0,
    "self_attn.o_proj.weight": 1,
    "self_attn.indexer.wq_b.weight": None,
    "self_attn.indexer.wk.weight": None,
    "self_attn.indexer.k_norm.weight": None,
    "self_attn.indexer.k_norm.bias": None,
    "self_attn.indexer.weights_proj.weight": None,
    "self_attn.indexer.index_kpool_compress_gate": None,
    "self_attn.indexer.index_kpool_compress_ape": None,
}
# NVFP4: the packed weight and its block scale split alike. The scalar weight_scale_2 becomes one
# fp16 weight_global per output row, so it splits only where the rows do.
_DENSE_MLP = {
    "mlp.gate_proj.weight": 0,
    "mlp.gate_proj.weight_scale": 0,
    "mlp.gate_proj.weight_scale_2": 0,
    "mlp.up_proj.weight": 0,
    "mlp.up_proj.weight_scale": 0,
    "mlp.up_proj.weight_scale_2": 0,
    "mlp.down_proj.weight": 1,
    "mlp.down_proj.weight_scale": 1,
    "mlp.down_proj.weight_scale_2": None,
}
_MOE = {
    "mlp.gate.weight": None,
    "mlp.gate.e_score_correction_bias": None,
    "mlp.shared_experts.gate_proj.weight": 0,
    "mlp.shared_experts.up_proj.weight": 0,
    "mlp.shared_experts.down_proj.weight": 1,
}
_MOE_NVFP4_SHARED = _MOE | {
    "mlp.shared_experts.gate_proj.weight_scale": 0,
    "mlp.shared_experts.gate_proj.weight_scale_2": 0,
    "mlp.shared_experts.up_proj.weight_scale": 0,
    "mlp.shared_experts.up_proj.weight_scale_2": 0,
    "mlp.shared_experts.down_proj.weight_scale": 1,
    "mlp.shared_experts.down_proj.weight_scale_2": None,
}
_MTP = _NORMS | _MLA | _MOE | {
    "eh_proj.weight": None,
    "enorm.weight": None,
    "hnorm.weight": None,
    "shared_head.norm.weight": None,
}


def _part(tensor: torch.Tensor, dim: int | None) -> torch.Tensor:
    """This TP rank's equal part of ``tensor`` along ``dim`` (None: the whole tensor)."""
    if dim is None:
        return tensor
    tp = get_tp_info()
    size = div_even(tensor.shape[dim], tp.size)
    return tensor.narrow(dim, tp.rank * size, size)


def _check_names(reader: ShardReader, in_scope: Callable[[str], bool], expected: Set[str]) -> None:
    """A checkpoint tensor in scope that no rule claims, or a claimed one the checkpoint lacks,
    fails the load before anything is read."""
    names = {name for file in reader.files() for name in reader.names_in(file) if in_scope(name)}
    if unknown := sorted(names - expected):
        raise ValueError(f"GLM-5.3 checkpoint has unknown text tensors: {unknown}")
    if missing := sorted(expected - names):
        raise ValueError(f"GLM-5.3 checkpoint is missing tensors: {missing}")


def _iter_parts(
    reader: ShardReader, rules: dict[str, int | None], device: torch.device, src: str, dst: str
) -> Iterator[tuple[str, torch.Tensor]]:
    """This rank's part of every ``rules`` tensor on ``device``, renamed ``src`` -> ``dst``. The
    reader maps the shards, so only the part is copied to the device."""
    for name, dim in rules.items():
        tensor = reader.get_tensor(name)
        if name.endswith(".weight_scale_2"):
            base = name.removesuffix("_scale_2")
            tensor = tensor.to(torch.float16).expand(reader.get_tensor(base).shape[0])
            name = base + "_global"
        yield name.replace(src, dst, 1), _part(tensor, dim).to(device).contiguous()


def iter_weights(
    model_path: str,
    device: torch.device,
    *,
    include_moe_experts: bool = False,
    include_non_moe: bool = True,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield this TP rank's part of every resident text tensor, in its checkpoint dtype: all but
    the routed experts and the MTP layer."""
    if include_moe_experts:
        raise ValueError(
            "GLM-5.3 serves its NVFP4 routed experts from host banks "
            "(load_nvfp4_expert_sources), never as resident weights"
        )
    if not include_non_moe:
        return
    config = parse_config(cached_load_hf_config(model_path))
    rules = {f"{_TEXT}embed_tokens.weight": 0}
    moe = _MOE_NVFP4_SHARED if config.shared_expert_quant == "nvfp4" else _MOE
    for layer in range(config.num_layers):
        attn = _KDA if layer in config.glm5_args.kda_layer_ids else _MLA
        mlp = _DENSE_MLP if layer < config.first_k_dense_replace else moe
        rules |= {f"{_TEXT}layers.{layer}.{s}": dim for s, dim in (_NORMS | _MHC | attn | mlp).items()}
    rules |= {f"{_TEXT}norm.weight": None, "lm_head.weight": 0}
    # Out of scope: the vision tower, the MTP layers (iter_mtp_weights), the routed experts (host
    # banks) and the input scales.
    mtp = range(config.num_layers, config.num_layers + config.mtp_layers)
    skip = ("model.visual.", *(f"{_TEXT}layers.{i}." for i in mtp))
    reader = ShardReader(model_path, torch.device("cpu"))
    try:
        _check_names(
            reader,
            lambda n: not (n.startswith(skip) or ".mlp.experts." in n or n.endswith(".input_scale")),
            rules.keys(),
        )
        yield from _iter_parts(reader, rules, device, _TEXT, "model.")
    finally:
        reader.close()


def has_mtp_weights(model_path: str) -> bool:
    """Whether the checkpoint ships its MTP layer (checkpoint layer ``num_layers``)."""
    prefix = f"{_TEXT}layers.{parse_config(cached_load_hf_config(model_path)).num_layers}."
    reader = ShardReader(model_path, torch.device("cpu"))
    return any(name.startswith(prefix) for file in reader.files() for name in reader.names_in(file))


def iter_mtp_weights(model_path: str, device: torch.device) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield this TP rank's part of the MTP layer (checkpoint layer ``num_layers``) as
    ``mtp.<suffix>``. Its BF16 routed experts stack into ``mtp.mlp.experts.gate_up``
    ``[E, 2*I_l, H]`` (this rank's gate rows, then its up rows) and ``mtp.mlp.experts.down``
    ``[E, H, I_l]``; each stack is filled expert by expert, so it is the only device copy."""
    config = parse_config(cached_load_hf_config(model_path))
    prefix = f"{_TEXT}layers.{config.num_layers}."
    experts = f"{prefix}mlp.experts."
    E, H = config.num_experts, config.hidden_size
    rules = {prefix + s: dim for s, dim in _MTP.items()}
    expert_names = {f"{experts}{e}.{p}_proj.weight" for e in range(E) for p in ("gate", "up", "down")}
    reader = ShardReader(model_path, torch.device("cpu"))
    try:
        _check_names(reader, lambda n: n.startswith(prefix), rules.keys() | expert_names)
        yield from _iter_parts(reader, rules, device, prefix, "mtp.")
        I = div_even(config.moe_intermediate_size, get_tp_info().size)
        gate_up = torch.empty(E, 2 * I, H, dtype=torch.bfloat16, device=device)
        for e in range(E):
            gate_up[e, :I] = _part(reader.get_tensor(f"{experts}{e}.gate_proj.weight"), 0)
            gate_up[e, I:] = _part(reader.get_tensor(f"{experts}{e}.up_proj.weight"), 0)
        yield "mtp.mlp.experts.gate_up", gate_up
        down = torch.empty(E, H, I, dtype=torch.bfloat16, device=device)
        for e in range(E):
            down[e] = _part(reader.get_tensor(f"{experts}{e}.down_proj.weight"), 1)
        yield "mtp.mlp.experts.down", down
    finally:
        reader.close()


# Routed experts of layers first_k_dense_replace..num_layers-1, banked from 0. The pattern also
# matches the MTP layer's BF16 expert weights, which stay out of the banks.
_NVFP4_SOURCE_SPEC = Nvfp4ExpertSourceSpec(
    key_pattern=re.compile(
        r"^model\.language_model\.layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<expert>\d+)\."
        r"(?P<proj>gate_proj|up_proj|down_proj)\.(?P<kind>weight|weight_scale|weight_scale_2)$"
    ),
    proj_to_role={"gate_proj": "gate", "up_proj": "up", "down_proj": "down"},
    layer_to_bank=lambda layer, config: (
        layer - config.first_k_dense_replace
        if config.first_k_dense_replace <= layer < config.num_layers
        else None
    ),
    desc="GLM-5.3 NVFP4 experts",
)


def load_nvfp4_expert_sources(
    model_path: str, model_config, *, layer_sink=None
) -> dict[str, list[torch.Tensor]]:
    return load_nvfp4_expert_source_banks(
        model_path, model_config, _NVFP4_SOURCE_SPEC,
        drop_page_cache=drop_page_cache, primary=get_tp_info().is_primary(), layer_sink=layer_sink,
    )


def load_nvfp4_expert_sources_parallel(
    model_path: str, model_config, *, workers: int = 8, chunk: int = 8 << 20, layer_sink=None
) -> dict[str, list[torch.Tensor]]:
    return load_nvfp4_expert_source_banks_parallel(
        model_path, model_config, _NVFP4_SOURCE_SPEC,
        drop_page_cache=drop_page_cache, primary=get_tp_info().is_primary(),
        workers=workers, chunk=chunk, layer_sink=layer_sink,
    )


__all__ = [
    "iter_mtp_weights",
    "iter_weights",
    "load_nvfp4_expert_sources",
    "load_nvfp4_expert_sources_parallel",
]
