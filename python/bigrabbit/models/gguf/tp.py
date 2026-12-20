"""A TP rank's share of GGUF projections and the ggml modules of the rank's shapes.

A projection is ``(module path, the GGUF tensors it fuses in order, rows to pad to, split)``. The
split is ``col`` (a rank holds its output rows), ``row`` (its input columns, cut on whole ggml
blocks; the ranks' outputs are summed), ``partial`` (``row``, but the caller sums them),
``vocab`` (``ceil(V / tp)`` rows, the last rank's zero-padded) or None (whole on every rank).
"""

from __future__ import annotations

from typing import Callable, Iterator

import torch

from bigrabbit.distributed import get_tp_info
from bigrabbit.utils import div_ceil, div_even

from .reader import GgufTensorInfo
from .tensors import fused, matrix
from .types import block_size, is_quantized, type_name, type_size

Projection = tuple[str, tuple[str, ...], int, "str | None"]


def tensor_info(index: dict[str, GgufTensorInfo], name: str) -> GgufTensorInfo:
    """``name`` or ``name.weight``."""
    return index[name if name in index else f"{name}.weight"]


def rank_rows(t: torch.Tensor, sizes: list[int] | None = None) -> torch.Tensor:
    """This TP rank's equal share of each ``sizes`` run of rows (default: all rows as one run)."""
    tp = get_tp_info()
    if tp.size == 1:
        return t
    runs = t.split(sizes or [t.shape[0]])
    return torch.cat([r.narrow(0, tp.rank * div_even(r.shape[0], tp.size), div_even(r.shape[0], tp.size)) for r in runs])


def rank_columns(path: str, info: GgufTensorInfo, t: torch.Tensor, k: int,
                 ranges: list[tuple[int, int]]) -> torch.Tensor:
    """Input columns ``[start, start + n)`` of each range, concatenated; packed rows are cut on
    whole blocks."""
    block = block_size(info.ggml_type)
    if any(s % block or n % block for s, n in ranges):
        tp = get_tp_info().size
        raise NotImplementedError(f"{path}: TP{tp} splits K={k} into {k // tp}, not a multiple of the "
                                  f"{type_name(info.ggml_type)} block {block}")
    unit = type_size(info.ggml_type) if is_quantized(info.ggml_type) else 1
    return torch.cat([t[:, s // block * unit: (s + n) // block * unit] for s, n in ranges], dim=1)


def rank_part(path: str, split: str | None, infos: list[GgufTensorInfo], parts: list[torch.Tensor], *,
              col_sizes: list | None = None, row_ranges: list[tuple[int, int]] | None = None
              ) -> tuple[list[torch.Tensor], int]:
    """This TP rank's parts of a projection and their input width. ``col_sizes``: per part, the
    runs to split on their own (None: the part as one run); ``row_ranges``: the rank's input
    columns when they are not one contiguous run."""
    tp, k = get_tp_info(), infos[0].ne[0]
    if tp.size == 1 or split is None:
        return parts, k
    if split == "col":
        return [rank_rows(p, s) for p, s in zip(parts, col_sizes or [None] * len(parts))], k
    if split == "vocab":
        rows = div_ceil(parts[0].shape[0], tp.size)
        part = parts[0][tp.rank * rows:(tp.rank + 1) * rows]
        return [torch.cat([part, part.new_zeros(rows - part.shape[0], *part.shape[1:])])], k
    local = div_even(k, tp.size)
    return [rank_columns(path, infos[0], parts[0], k, row_ranges or [(tp.rank * local, local)])], local


def projection_weights(index: dict[str, GgufTensorInfo], projections: list[Projection],
                       cut: Callable[..., tuple[list[torch.Tensor], int]] = rank_part
                       ) -> Iterator[tuple[str, torch.Tensor]]:
    """The state-dict entries of ``projections`` for this TP rank; ``cut(path, split, infos,
    parts)`` takes the rank's parts (a family wraps ``rank_part`` for its own layouts)."""
    for path, names, pad_to, split in projections:
        infos = [tensor_info(index, n) for n in names]
        parts, k = cut(path, split, infos, [matrix(i) for i in infos])
        yield from fused(path, infos, parts, k, pad_to)


def swap_projections(model, index: dict[str, GgufTensorInfo], projections: list[Projection]) -> None:
    """Swap every projection the GGUF stores with a quantized part to a ``GgmlLinear`` of this
    rank's shape."""
    from bigrabbit.layers.ggml_linear import GgmlLinear, swap_module

    tp = get_tp_info().size
    for path, names, pad_to, split in projections:
        infos = [tensor_info(index, n) for n in names]
        if any(is_quantized(i.ggml_type) for i in infos):
            k, sizes = infos[0].ne[0], [i.ne[1] for i in infos]
            if split == "col":
                sizes = [div_even(n, tp) for n in sizes]
            elif split is not None:
                k = div_even(k, tp)
            if pad_to:
                sizes[-1] += -sum(sizes) % pad_to
            swap_module(model, path, GgmlLinear(k, sizes, [i.ggml_type for i in infos], reduce=split == "row"))


__all__ = ["Projection", "projection_weights", "rank_columns", "rank_part", "rank_rows",
           "swap_projections", "tensor_info"]
