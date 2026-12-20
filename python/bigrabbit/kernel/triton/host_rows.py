# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
# Adapted from SGLang (python/sglang/srt/models/qwen4_exp.py)
"""UVA row gather for embedding tables kept in pinned host memory.

The table (e.g. Qwen3.8-Flash-Next's 47.7 GiB PLE table, DeepSeek-V4.1's two ~94 GiB Engram
tables) stays in pinned host memory and the GPU dereferences it in place over PCIe -- at its
host VA on Linux/UVA, at the mapped device address on WDDM (``kernel/pinned.device_ptr``).
One program per requested row: read the row, widen to fp32, apply the tensor-wide scale or
the row's per-32 e8m0 scales, store bf16.

Ids outside the table store zeros.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from bigrabbit.kernel.triton.e4m3_compat import e4m3_native_cx, e4m3_u8_to_f32

# Latency-bound over PCIe, so keep the block small and let many of them be in flight.
_NUM_WARPS = 1


@triton.jit
def _gather_rows_kernel(
    table_ptr,
    row_scale_ptr,
    ids_ptr,
    out_ptr,
    scale,
    num_rows,
    EMB_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
    ROW_SCALES: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(ids_ptr + row).to(tl.int64)
    in_range = (idx >= 0) & (idx < num_rows)
    idx = tl.where(in_range, idx, 0)
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < EMB_DIM
    # the table is a host allocation: rebuild the typed pointer from the raw address
    if IS_FP8:
        if e4m3_native_cx():
            base = table_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
            values = tl.load(base + idx * EMB_DIM + offsets, mask=mask, other=0.0).to(tl.float32)
        else:
            # pre-sm_89 has no fp8e4nv type: load raw bytes and decode in software
            base = table_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
            values = e4m3_u8_to_f32(tl.load(base + idx * EMB_DIM + offsets, mask=mask, other=0))
    else:
        base = table_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        values = tl.load(base + idx * EMB_DIM + offsets, mask=mask, other=0.0).to(tl.float32)
    if ROW_SCALES:
        sbase = row_scale_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
        codes = tl.load(sbase + idx * (EMB_DIM // 32) + offsets // 32, mask=mask, other=127)
        # 2^(code-127) for code 0 is subnormal and exp2 flushes it: take 2^-127 as 0.5 * 2^-126
        codes = codes.to(tl.float32)
        values = values * tl.where(codes == 0, 0.5, 1.0) * tl.exp2(tl.maximum(codes, 1.0) - 127.0)
    else:
        values = values * scale
    values = tl.where(in_range, values, 0.0)
    tl.store(
        out_ptr + row * EMB_DIM + offsets,
        values.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def gather_host_rows(
    table_ptr: int,
    num_rows: int,
    embed_dim: int,
    row_ids: torch.Tensor,
    out: torch.Tensor,
    scale: float = 1.0,
    is_fp8: bool = True,
    row_scale_ptr: int = 0,
) -> torch.Tensor:
    """Gather ``row_ids`` from the host-resident table at ``table_ptr`` into ``out``.

    ``row_ids`` is a flat device int tensor; ``out`` is ``[row_ids.numel(), embed_dim]``
    bf16 on the same device. ``table_ptr`` (and ``row_scale_ptr``, the ``[num_rows,
    embed_dim // 32]`` e8m0 scales when nonzero) are the addresses the GPU must dereference
    (``kernel/pinned.device_ptr``), not necessarily the host ``data_ptr``. Without row scales
    every value is multiplied by ``scale``.
    """
    n = row_ids.numel()
    assert out.shape == (n, embed_dim) and out.is_contiguous(), out.shape
    if n:
        _gather_rows_kernel[(n,)](
            table_ptr,
            row_scale_ptr,
            row_ids,
            out,
            float(scale),
            num_rows,
            EMB_DIM=embed_dim,
            IS_FP8=is_fp8,
            ROW_SCALES=row_scale_ptr != 0,
            BLOCK_D=triton.next_power_of_2(embed_dim),
            num_warps=_NUM_WARPS,
        )
    return out


__all__ = ["gather_host_rows"]
