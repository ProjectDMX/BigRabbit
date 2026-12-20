"""GGUF tensors as state-dict entries: float tensors in torch order, quantized ones as packed
ggml rows grouped into the fused module's per-type segments (``layers.ggml_linear.GgmlLinear``)."""

from __future__ import annotations

from typing import Iterator

import numpy as np
import torch

from .reader import GgufTensorInfo, gguf_tensor_index
from .types import float_dtype, is_quantized, pad_rows, segment_param, segments


def float_tensor(info: GgufTensorInfo) -> torch.Tensor:
    """A float tensor in torch order (ggml dims reversed)."""
    return torch.from_numpy(np.array(info.data())).view(float_dtype(info.ggml_type)).view(*reversed(info.ne))


def packed_rows(info: GgufTensorInfo) -> torch.Tensor:
    """Packed ggml rows ``[rows, row_bytes]`` of a quantized tensor (memory-mapped, read-only)."""
    rows = int(np.prod(info.ne[1:]))
    return torch.from_numpy(info.data()).view(rows, info.nbytes // rows)


def dequantized(info: GgufTensorInfo) -> torch.Tensor:
    """Any tensor as float32 in torch order: a module that computes in float takes the packed
    rows dequantized. Trailing unit dims are dropped (some writers ship conv kernels 4-D)."""
    from bigrabbit.third_party.gguf.quants import dequantize

    ne = info.ne
    while len(ne) > 1 and ne[-1] == 1:
        ne = ne[:-1]
    if not is_quantized(info.ggml_type):
        return float_tensor(info).float().reshape(tuple(reversed(ne)))
    return torch.from_numpy(dequantize(np.array(info.data()), info.ggml_type).copy()).view(*reversed(ne)).float()


def matrix(info: GgufTensorInfo) -> torch.Tensor:
    return packed_rows(info) if is_quantized(info.ggml_type) else float_tensor(info)


def check_scales(model_path: str) -> None:
    """Refuse GGUF files carrying ``.scale`` / ``.input_scale`` tensors (NVFP4-scaled GGUF)."""
    scaled = sorted(n for n in gguf_tensor_index(model_path) if n.endswith((".scale", ".input_scale")))
    if scaled:
        raise NotImplementedError(f"{model_path}: GGUF tensors with per-tensor scales are not "
                                  f"supported (e.g. {scaled[0]})")


def fused(prefix: str, infos: list[GgufTensorInfo], parts: list[torch.Tensor], k: int,
          pad_to: int = 0) -> Iterator[tuple[str, torch.Tensor]]:
    """One fused module: float parts keep their source precision until the receiving module
    casts them; with any quantized part, one matrix per ggml-type run (packed runs followed by
    the zero rows MMQ's tail reads need). ``pad_to`` pads the output rows with zeros."""
    types = [i.ggml_type for i in infos]
    pad = (-sum(p.shape[0] for p in parts)) % pad_to if pad_to else 0
    if not any(is_quantized(t) for t in types):
        tail = [parts[0].new_zeros(pad, *parts[0].shape[1:])] if pad else []
        yield f"{prefix}.weight", torch.cat([*parts, *tail], dim=0)
        return
    segs = segments(tuple(types), tuple(p.shape[0] for p in parts))
    for i, seg in enumerate(segs):
        rows = parts[seg.first_part: seg.first_part + seg.num_parts]
        zeros = pad if i == len(segs) - 1 else 0
        if is_quantized(seg.ggml_type):
            zeros += pad_rows(seg.ggml_type, k)
        tail = [rows[0].new_zeros(zeros, rows[0].shape[1])] if zeros else []
        yield f"{prefix}.{segment_param(i)}", torch.cat([*rows, *tail], dim=0)
