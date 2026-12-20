"""Packed row formats of the DeepSeek-V4-family KV pools.

A packed row is one uint8 run: the codes of ``dim`` values, then one scale code per group of
values. Packing applies the reference rounding (``act_quant`` / ``fp4_act_quant`` with
``inplace=True``) once, so the stored values are exactly the ones the reference attends over.

==============  ============================================  ==================  =================
format          codes                                         scales              V4.1 use
==============  ============================================  ==================  =================
``fp8``         E4M3, ``dim`` bytes                           UE8M0 per 32        sliding window
``fp4``         E2M1 pairs, ``dim // 2`` bytes (even value    UE8M0 per 32        index keys
                in the low nibble)
``fp4_e4m3``    E2M1 pairs                                    E4M3 per 16         compressed KV
==============  ============================================  ==================  =================

``bf16`` rows hold the values as given (DeepSeek-V4).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from bigrabbit.kernel.triton.e4m3_compat import e4m3_u8_to_f32

from .fp8_linear import quant_groups

# kernel codes
FORMATS = {"bf16": 0, "fp8": 1, "fp4": 2, "fp4_e4m3": 3}
_GROUP = {"fp8": 32, "fp4": 32, "fp4_e4m3": 16}


def row_layout(fmt: str, dim: int) -> tuple[int, torch.dtype]:
    """``(width, dtype)`` of one ``dim``-value row stored as ``fmt``."""
    if fmt == "bf16":
        return dim, torch.bfloat16
    codes = dim if fmt == "fp8" else dim // 2
    return codes + dim // _GROUP[fmt], torch.uint8


def row_bytes(fmt: str, dim: int) -> int:
    width, dtype = row_layout(fmt, dim)
    return width * dtype.itemsize


@triton.jit
def _e4m3_code(v):
    """E4M3-grid fp32 value -> its code: v / 256 is exact in fp16, whose bits carry it."""
    h = (v * (1.0 / 256.0)).to(tl.float16).to(tl.uint16, bitcast=True)
    return (((h >> 8) & 0x80) | ((h >> 7) & 0x7F)).to(tl.uint8)


@triton.jit
def _ue8m0_code(s):
    """Power-of-two fp32 scale -> its exponent byte."""
    return ((s.to(tl.uint32, bitcast=True) >> 23) & 0xFF).to(tl.uint8)


@triton.jit
def _e2m1_code(v):
    """E2M1-grid fp32 value -> its 4-bit code."""
    bits = v.to(tl.uint32, bitcast=True)
    e = ((bits >> 23) & 0xFF).to(tl.int32)
    m = ((bits >> 22) & 1).to(tl.int32)
    mag = tl.where(e == 0, 0, tl.where(e == 126, 1, 2 * (e - 126) + m))
    return ((bits >> 28) & 0x8).to(tl.int32) | mag


@triton.jit
def _e2m1_value(nib):
    """4-bit E2M1 code -> fp32."""
    nib = nib.to(tl.int32)
    e = (nib >> 1) & 3
    m = (nib & 1).to(tl.float32)
    mag = tl.where(e == 0, 0.5 * m, tl.exp2((e - 1).to(tl.float32)) * (1.0 + 0.5 * m))
    return tl.where((nib & 8) != 0, -mag, mag)


@triton.jit
def load_rows(base, rows, mask, row_stride, R: tl.constexpr, D: tl.constexpr, FMT: tl.constexpr,
              col_stride=1):
    """Rows ``rows`` ``[R]`` of a pool at ``base`` decoded to fp32 ``[R, D]`` (zeros where
    ``mask`` is off)."""
    ptrs = base + rows.to(tl.int64)[:, None] * row_stride
    m = mask[:, None]
    if FMT == 0:
        return tl.load(ptrs + tl.arange(0, D)[None, :] * col_stride, mask=m, other=0.0).to(tl.float32)
    elif FMT == 1:
        v = e4m3_u8_to_f32(tl.load(ptrs + tl.arange(0, D)[None, :] * col_stride, mask=m, other=0))
        e = tl.load(ptrs + (D + tl.arange(0, D // 32)[None, :]) * col_stride, mask=m, other=127)
        v = tl.reshape(v, (R, D // 32, 32)) * tl.exp2(e.to(tl.float32) - 127.0)[:, :, None]
        return tl.reshape(v, (R, D))
    else:
        packed = tl.load(ptrs + tl.arange(0, D // 2)[None, :] * col_stride, mask=m, other=0)
        v = tl.reshape(tl.join(_e2m1_value(packed & 0xF), _e2m1_value(packed >> 4)), (R, D))
        if FMT == 2:
            e = tl.load(ptrs + (D // 2 + tl.arange(0, D // 32)[None, :]) * col_stride, mask=m, other=127)
            v = tl.reshape(v, (R, D // 32, 32)) * tl.exp2(e.to(tl.float32) - 127.0)[:, :, None]
        else:
            sc = tl.load(ptrs + (D // 2 + tl.arange(0, D // 16)[None, :]) * col_stride, mask=m, other=0)
            v = tl.reshape(v, (R, D // 16, 16)) * e4m3_u8_to_f32(sc)[:, :, None]
        return tl.reshape(v, (R, D))


@triton.jit
def _pack_rows_kernel(x_ptr, o_ptr, stride_x, stride_o, D: tl.constexpr, FMT: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    x = tl.load(x_ptr + row * stride_x + tl.arange(0, D)).to(tl.float32)
    out = o_ptr + row * stride_o
    if FMT == 1:
        q, s = quant_groups(tl.reshape(x, (D // 32, 32)), -448.0, 448.0, 1.0 / 448.0, False, False)
        tl.store(out + tl.arange(0, D), tl.reshape(_e4m3_code(q), (D,)))
        tl.store(out + D + tl.arange(0, D // 32), _ue8m0_code(s))
    elif FMT == 2:
        q, s = quant_groups(tl.reshape(x, (D // 32, 32)), -6.0, 6.0, 1.0 / 6.0, True, False)
        lo, hi = tl.split(tl.reshape(_e2m1_code(q), (D // 2, 2)))
        tl.store(out + tl.arange(0, D // 2), (lo | (hi << 4)).to(tl.uint8))
        tl.store(out + D // 2 + tl.arange(0, D // 32), _ue8m0_code(s))
    else:
        q, s = quant_groups(tl.reshape(x, (D // 16, 16)), -6.0, 6.0, 1.0 / 6.0, True, True)
        lo, hi = tl.split(tl.reshape(_e2m1_code(q), (D // 2, 2)))
        tl.store(out + tl.arange(0, D // 2), (lo | (hi << 4)).to(tl.uint8))
        tl.store(out + D // 2 + tl.arange(0, D // 16), _e4m3_code(s))


@triton.jit
def _unpack_rows_kernel(p_ptr, o_ptr, n_rows, stride_p, stride_o,
                        D: tl.constexpr, FMT: tl.constexpr, BLOCK_R: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    mask = rows < n_rows
    v = load_rows(p_ptr, rows, mask, stride_p, BLOCK_R, D, FMT)
    tl.store(o_ptr + rows.to(tl.int64)[:, None] * stride_o + tl.arange(0, D)[None, :],
             v.to(o_ptr.dtype.element_ty), mask=mask[:, None])


def pack_rows(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """``x`` ``[N, dim]`` -> its rows stored as ``fmt`` (``bf16``: ``x`` as bf16)."""
    if fmt == "bf16":
        return x.to(torch.bfloat16)
    n, dim = x.shape
    width, dtype = row_layout(fmt, dim)
    out = torch.empty((n, width), dtype=dtype, device=x.device)
    if n:
        x = x.contiguous()
        _pack_rows_kernel[(n,)](x, out, x.stride(0), out.stride(0), D=dim, FMT=FORMATS[fmt])
    return out


def unpack_rows(rows: torch.Tensor, fmt: str, dim: int) -> torch.Tensor:
    """Stored ``fmt`` rows ``[N, width]`` -> their values ``[N, dim]`` bf16."""
    if fmt == "bf16":
        return rows
    n = rows.shape[0]
    out = torch.empty((n, dim), dtype=torch.bfloat16, device=rows.device)
    if n:
        rows = rows.contiguous()
        BLOCK_R = 16
        _unpack_rows_kernel[(triton.cdiv(n, BLOCK_R),)](
            rows, out, n, rows.stride(0), out.stride(0), D=dim, FMT=FORMATS[fmt], BLOCK_R=BLOCK_R,
        )
    return out


__all__ = ["FORMATS", "load_rows", "pack_rows", "row_bytes", "row_layout", "unpack_rows"]
