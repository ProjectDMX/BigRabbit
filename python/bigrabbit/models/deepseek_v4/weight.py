"""Weight loading for DeepSeek-V4-Flash (engine path).

  - :func:`iter_weights` streams resident (non-expert) tensors keyed to engine param
    names; model's ``load_state_dict`` casts each. ``wo_a`` dequantized to bf16 to match
    the reference bf16 einsum.
  - :func:`setup_offload_expert_banks` reads the routed FP4 experts into the shared
    ``ds_fp4`` banks (:mod:`bigrabbit.models.ds_fp4_banks`).
"""

from __future__ import annotations

import json
import os

import safetensors
import torch

from bigrabbit.models.ds_fp4_banks import expert_tensor_filter, setup_offload_expert_banks
from bigrabbit.models.loader import drop_page_cache

from .args import load_args


class _ShardReader:
    def __init__(self, folder: str, weight_map: dict, device):
        self._folder = folder
        self._weight_map = weight_map
        self._device = str(device)
        self._handles: dict[str, object] = {}

    def has(self, name: str) -> bool:
        return name in self._weight_map

    def get(self, name: str) -> torch.Tensor:
        shard = self._weight_map[name]
        handle = self._handles.get(shard)
        if handle is None:
            handle = safetensors.safe_open(
                os.path.join(self._folder, shard), framework="pt", device=self._device
            ).__enter__()
            self._handles[shard] = handle
        return handle.get_tensor(name)

    def close(self) -> None:
        for shard, handle in self._handles.items():
            try:
                handle.__exit__(None, None, None)
            except Exception:
                pass
            drop_page_cache(os.path.join(self._folder, shard))
        self._handles.clear()


def _weight_map(model_path: str) -> dict:
    with open(os.path.join(model_path, "model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def _dequant_fp8_block(weight: torch.Tensor, scale: torch.Tensor, block: int = 128) -> torch.Tensor:
    """Dequantize 128x128 block-scaled FP8 (e4m3) to bf16.

    scale is e8m0 exponent codes, ``value = 2^(code-127)`` (Triton FP8 GEMM convention).
    Used for ``wo_a`` to match the reference's bf16 einsum.
    """
    n, k = weight.shape
    codes = scale.view(torch.uint8).to(torch.float32)
    s = torch.exp2(codes - 127.0)
    s = s.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)[:n, :k]
    return (weight.to(torch.float32) * s).to(torch.bfloat16)


def iter_weights(
    model_path: str,
    device,
    *,
    include_moe_experts: bool = True,
    include_non_moe: bool = True,
):
    """Stream resident (non-expert) weights as ``(name, tensor)`` keyed to engine params.

    Routed FP4 experts come from the offload cache, so ``include_moe_experts`` must be
    False (DeepSeek-V4 only runs ``--moe-backend offload``). Tensors yielded in checkpoint
    dtype (fp8 + e8m0 preserved); ``wo_a`` dequantized to bf16 to match the reference einsum.
    """
    if include_moe_experts:
        raise ValueError(
            "DeepSeek-V4 routed experts are served from the offload cache; "
            "run with --moe-backend offload (include_moe_experts must be False)."
        )
    if not include_non_moe:
        return

    args = load_args(model_path)
    reader = _ShardReader(model_path, _weight_map(model_path), device)

    def get(name: str) -> torch.Tensor:
        return reader.get(name)

    def linear(prefix: str):
        yield f"{prefix}.weight", get(f"{prefix}.weight")
        if reader.has(f"{prefix}.scale"):
            yield f"{prefix}.scale", get(f"{prefix}.scale")

    try:
        yield "embed.weight", get("embed.weight")
        yield "norm.weight", get("norm.weight")
        yield "head", get("head.weight")
        for nm in ("hc_head_fn", "hc_head_base", "hc_head_scale"):
            yield nm, get(nm)

        for L in range(args.n_layers):
            a = f"layers.{L}.attn"
            yield from linear(f"{a}.wq_a")
            yield f"{a}.q_norm.weight", get(f"{a}.q_norm.weight")
            yield from linear(f"{a}.wq_b")
            yield from linear(f"{a}.wkv")
            yield f"{a}.kv_norm.weight", get(f"{a}.kv_norm.weight")
            # wo_a: FP8 in the checkpoint, dequantized to bf16 (reference bf16 einsum).
            yield f"{a}.wo_a", _dequant_fp8_block(
                get(f"{a}.wo_a.weight"), get(f"{a}.wo_a.scale")
            )
            yield from linear(f"{a}.wo_b")
            yield f"{a}.attn_sink", get(f"{a}.attn_sink")

            ratio = args.compress_ratios[L]
            if ratio:
                c = f"{a}.compressor"
                yield f"{c}.ape", get(f"{c}.ape")
                yield f"{c}.wkv.weight", get(f"{c}.wkv.weight")
                yield f"{c}.wgate.weight", get(f"{c}.wgate.weight")
                yield f"{c}.norm.weight", get(f"{c}.norm.weight")
                if ratio == 4:
                    idx = f"{a}.indexer"
                    yield from linear(f"{idx}.wq_b")
                    yield f"{idx}.weights_proj.weight", get(f"{idx}.weights_proj.weight")
                    ic = f"{idx}.compressor"
                    yield f"{ic}.ape", get(f"{ic}.ape")
                    yield f"{ic}.wkv.weight", get(f"{ic}.wkv.weight")
                    yield f"{ic}.wgate.weight", get(f"{ic}.wgate.weight")
                    yield f"{ic}.norm.weight", get(f"{ic}.norm.weight")

            yield f"layers.{L}.attn_norm.weight", get(f"layers.{L}.attn_norm.weight")
            yield f"layers.{L}.ffn_norm.weight", get(f"layers.{L}.ffn_norm.weight")

            g = f"layers.{L}.ffn.gate"
            yield f"{g}.weight", get(f"{g}.weight")
            if L < args.n_hash_layers:
                yield f"{g}.tid2eid", get(f"{g}.tid2eid")
            else:
                yield f"{g}.bias", get(f"{g}.bias")
            for proj in ("w1", "w2", "w3"):
                yield from linear(f"layers.{L}.ffn.shared_experts.{proj}")

            for nm in (
                "hc_attn_fn", "hc_ffn_fn", "hc_attn_base",
                "hc_ffn_base", "hc_attn_scale", "hc_ffn_scale",
            ):
                yield f"layers.{L}.{nm}", get(f"layers.{L}.{nm}")
    finally:
        reader.close()


__all__ = ["iter_weights", "setup_offload_expert_banks", "expert_tensor_filter"]
