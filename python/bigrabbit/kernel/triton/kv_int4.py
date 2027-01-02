"""INT4 K/V store: the ``quant.kv`` int4 codec -- two's-complement nibbles, two per byte,
with one BF16 scale per token and KV head -- and the scatter into the paged pool in one
kernel; and its inverse, which gathers the histories of a prefill chunk.

Mirrors ``kernel.triton.kv_int8`` and reproduces the numpy CPU reference
``quant.kv_int4_ref`` (``quantize_kv_int4`` / ``dequantize_kv_int4``) element for
element: IEEE float32 division, round-half-even, BF16 round-to-nearest-even scales,
quantization dividing by the stored (rounded) scale. The GPU parity check against the
reference runs on the maintenance window (see report.md, SKIP list).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from bigrabbit.quant.kv import INT4_MAX


@triton.jit
def _quantize_row_int4(x, x_stride, cache, cache_stride, scales, scale_stride, row, slot,
                       QMAX: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
                       BLOCK_H: tl.constexpr):
    # DIM is the full head_dim (even); the cache row holds DIM // 2 packed bytes:
    # low nibble = even head_dim index, high nibble = odd.
    halfs = tl.arange(0, DIM // 2)
    heads = tl.arange(0, BLOCK_H)
    mask = heads < HEADS
    src = x + row * x_stride + heads[:, None] * DIM + 2 * halfs[None, :]
    ve = tl.load(src, mask[:, None], other=0.0).to(tl.float32)
    vo = tl.load(src + 1, mask[:, None], other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(ve), axis=1), tl.max(tl.abs(vo), axis=1))
    # IEEE division and round-half-even reproduce the CPU reference byte for byte.
    scale = tl.where(amax == 0, 1.0, libdevice.div_rn(amax, QMAX)).to(tl.bfloat16)
    sf = scale.to(tl.float32)[:, None]
    qe = libdevice.rint(libdevice.div_rn(ve, sf))
    qo = libdevice.rint(libdevice.div_rn(vo, sf))
    qe = tl.clamp(qe, -QMAX, QMAX).to(tl.int32)
    qo = tl.clamp(qo, -QMAX, QMAX).to(tl.int32)
    byte = ((qe & 0xF) | ((qo & 0xF) << 4)).to(tl.uint8)
    tl.store(cache + slot * cache_stride + heads[:, None] * (DIM // 2) + halfs[None, :],
             byte, mask[:, None])
    tl.store(scales + slot * scale_stride + heads, scale, mask)


@triton.jit
def _store_kv_int4_kernel(k, v, slots, k_cache, v_cache, k_scale, v_scale, k_stride, v_stride,
                          cache_stride, scale_stride, QMAX: tl.constexpr, HEADS: tl.constexpr,
                          DIM: tl.constexpr, BLOCK_H: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row).to(tl.int64)
    _quantize_row_int4(k, k_stride, k_cache, cache_stride, k_scale, scale_stride, row, slot,
                       QMAX, HEADS, DIM, BLOCK_H)
    _quantize_row_int4(v, v_stride, v_cache, cache_stride, v_scale, scale_stride, row, slot,
                       QMAX, HEADS, DIM, BLOCK_H)


def store_kv_int4(k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, k_cache: torch.Tensor,
                  v_cache: torch.Tensor, k_scale: torch.Tensor, v_scale: torch.Tensor) -> None:
    """``k``/``v [rows, heads * dim]`` quantized into token rows ``out_loc`` of the packed
    uint8 ``k_cache``/``v_cache [tokens, heads, dim // 2]`` and the bf16
    ``k_scale``/``v_scale [tokens, heads]`` (low nibble = even ``head_dim`` index)."""
    _, heads, packed_dim = k_cache.shape
    assert k_cache.dtype == torch.uint8
    assert k_cache.stride(1) == packed_dim and k_cache.stride(2) == 1 and k_scale.stride(1) == 1
    assert v_cache.stride() == k_cache.stride() and v_scale.stride() == k_scale.stride()
    assert k.stride(1) == 1 and v.stride(1) == 1
    _store_kv_int4_kernel[(out_loc.numel(),)](
        k, v, out_loc, k_cache, v_cache, k_scale, v_scale, k.stride(0), v.stride(0),
        k_cache.stride(0), k_scale.stride(0), QMAX=INT4_MAX, HEADS=heads, DIM=packed_dim * 2,
        BLOCK_H=triton.next_power_of_2(heads), num_warps=4)


@triton.jit
def _restore_kv_int4_kernel(k_cache, v_cache, k_scale, v_scale, indptr, slots, prefix_lens,
                            k_out, v_out, cache_stride, scale_stride, out_stride,
                            DIM: tl.constexpr, BLOCK: tl.constexpr, WINDOW: tl.constexpr):
    request = tl.program_id(0)
    head = tl.program_id(2)
    rows = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    prefix = tl.load(prefix_lens + request)
    needed = rows < prefix
    if WINDOW > 0:
        needed = needed & (tl.program_id(1) * BLOCK + BLOCK > prefix - WINDOW + 1)
    if tl.max(needed.to(tl.int32), axis=0) > 0:
        out = tl.load(indptr + request) + rows
        slot = tl.load(slots + out, mask=needed, other=0).to(tl.int64)
        halfs = tl.arange(0, DIM // 2)[None, :]
        source = slot[:, None] * cache_stride + head * (DIM // 2) + halfs
        base = out.to(tl.int64)[:, None] * out_stride + head * DIM + 2 * halfs
        mask = needed[:, None]
        k_scale_v = tl.load(k_scale + slot * scale_stride + head, mask=needed, other=0.0)
        ks = k_scale_v.to(tl.float32)[:, None]
        packed = tl.load(k_cache + source, mask=mask, other=0).to(tl.int32)
        lo = tl.where((packed & 0xF) > 7, (packed & 0xF) - 16, packed & 0xF)
        hi = tl.where((packed >> 4) > 7, (packed >> 4) - 16, packed >> 4)
        tl.store(k_out + base, (lo.to(tl.float32) * ks).to(k_out.dtype.element_ty), mask=mask)
        tl.store(k_out + base + 1, (hi.to(tl.float32) * ks).to(k_out.dtype.element_ty), mask=mask)
        v_scale_v = tl.load(v_scale + slot * scale_stride + head, mask=needed, other=0.0)
        vs = v_scale_v.to(tl.float32)[:, None]
        packed = tl.load(v_cache + source, mask=mask, other=0).to(tl.int32)
        lo = tl.where((packed & 0xF) > 7, (packed & 0xF) - 16, packed & 0xF)
        hi = tl.where((packed >> 4) > 7, (packed >> 4) - 16, packed >> 4)
        tl.store(v_out + base, (lo.to(tl.float32) * vs).to(v_out.dtype.element_ty), mask=mask)
        tl.store(v_out + base + 1, (hi.to(tl.float32) * vs).to(v_out.dtype.element_ty), mask=mask)


def restore_kv_int4(k_cache: torch.Tensor, v_cache: torch.Tensor, k_scale: torch.Tensor,
                    v_scale: torch.Tensor, indptr: torch.Tensor, slots: torch.Tensor,
                    prefix_lens: torch.Tensor, max_len: int, k_out: torch.Tensor,
                    v_out: torch.Tensor, window: int | None) -> None:
    """Row ``i < prefix_lens[r]`` of request ``r`` is token row ``slots[indptr[r] + i]`` of
    the packed uint8 cache (shapes as in ``store_kv_int4``); its nibbles land at
    ``head_dim`` indices ``2j``/``2j+1`` of row ``indptr[r] + i`` of ``k_out``/``v_out``,
    scaled by the token's bf16 scale. Rows in blocks of 64 that no later query reaches
    through ``window`` are left out."""
    _, heads, packed_dim = k_cache.shape
    assert packed_dim * 2 == k_out.shape[-1]
    _restore_kv_int4_kernel[(prefix_lens.numel(), triton.cdiv(max_len, 64), heads)](
        k_cache, v_cache, k_scale, v_scale, indptr, slots, prefix_lens, k_out, v_out,
        k_cache.stride(0), k_scale.stride(0), k_out.stride(0), DIM=packed_dim * 2, BLOCK=64,
        WINDOW=window or 0, num_warps=4)


__all__ = ["restore_kv_int4", "store_kv_int4"]