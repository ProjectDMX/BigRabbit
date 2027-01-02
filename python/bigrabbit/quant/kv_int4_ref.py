"""CPU reference for the INT4 K/V codec (``--kv-dtype int4``) -- numpy only, no torch.

This module is the correctness ground truth for ``kernel.triton.kv_int4`` and for the
pool integration in ``kvcache.hybrid_swa_pool``: the Triton store/restore must
reproduce ``quantize_kv_int4`` / ``dequantize_kv_int4`` element for element (IEEE
float32 division, round-half-even, BF16 round-to-nearest-even scale storage). It is
import-safe on a machine without torch (loaded by file path from the mirror tests)
and runs on CPU only -- it never touches a GPU.

The codec mirrors the INT8 one in ``quant.kv``: symmetric, per token and per KV
head, K and V separately, scale in BF16, quantization divides by the stored
(rounded) scale so every copy of a page decodes identically::

    m = max(abs(x[head_dim]))
    s = BF16(m / 7)              # all-zero vector: s = 1
    q = clamp(round_half_even(x / float32(s)), -7, 7)
    read: float32(q) * float32(s)

The codes are two's-complement nibbles (representable range -8..7, clamped to
-7..7 so the step/2 round-trip bound stays symmetric), two per byte: the low
nibble is the even ``head_dim`` index, the high nibble the odd one. The packed
buffer holds ``head_dim // 2`` uint8 per token per head.

Round-trip error bound: with ``s`` the stored (BF16) scale, the quantization step,
``|x - decode(encode(x))| <= s / 2`` exactly (round-half-even), before any cast of
the decoded product to the compute dtype.
"""

from __future__ import annotations

import numpy as np

INT4_MAX = 7.0

__all__ = [
    "INT4_MAX",
    "dequantize_kv_int4",
    "encode_codes",
    "decode_codes",
    "quantize_kv_int4",
    "scale_error_bound",
    "to_bf16",
]


def to_bf16(x) -> np.ndarray:
    """Round float32 to BF16 (round-to-nearest-even, as ``.to(tl.bfloat16)`` does) and
    return the result as float32 -- the exactly representable values."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def _signed(nib: np.ndarray) -> np.ndarray:
    """Two's-complement reinterpretation of nibbles 0..15 as codes -8..7."""
    nib = nib.astype(np.int32)
    return np.where(nib > 7, nib - 16, nib)


def decode_codes(packed: np.ndarray) -> np.ndarray:
    """Packed uint8 ``[..., dim // 2]`` -> interleaved signed codes ``[..., dim]``
    (low nibble first: even ``head_dim`` index)."""
    packed = np.asarray(packed, dtype=np.uint8)
    lo = _signed(packed & np.uint8(0x0F))
    hi = _signed(packed >> np.uint8(4))
    out = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.int32)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return out


def encode_codes(codes: np.ndarray) -> np.ndarray:
    """Signed codes ``[..., dim]`` (each in -8..7) -> packed uint8 ``[..., dim // 2]``;
    the exact inverse of ``decode_codes``."""
    codes = np.asarray(codes)
    if codes.shape[-1] % 2:
        raise ValueError("code count must be even to pack into bytes")
    if codes.min() < -8 or codes.max() > 7:
        raise ValueError("codes outside the two's-complement nibble range [-8, 7]")
    lo = (codes[..., 0::2] & 0xF).astype(np.uint8)
    hi = ((codes[..., 1::2] & 0xF).astype(np.uint16) << np.uint16(4)).astype(np.uint8)
    return (lo | hi).astype(np.uint8)


def quantize_kv_int4(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``x``: float32/bf16 values as ``[..., heads, dim]`` (``dim`` even) -> ``(packed,
    scale)`` with ``packed`` uint8 ``[..., heads, dim // 2]`` and ``scale`` float32
    ``[..., heads]`` holding the stored BF16 values. Symmetric per last-but-one axis
    (token x KV head), K and V quantized through separate calls, as the pool does."""
    x = np.asarray(x, dtype=np.float32)
    if x.shape[-1] % 2:
        raise ValueError("head_dim must be even to pack into bytes")
    amax = np.max(np.abs(x), axis=-1)
    scale = np.where(amax == 0, np.float32(1.0), to_bf16(amax / np.float32(INT4_MAX)))
    scale = scale.astype(np.float32)
    # float32 IEEE division + round-half-even, matching libdevice.div_rn/rint in the kernel.
    q = np.rint(x / scale[..., None])
    q = np.clip(q, -INT4_MAX, INT4_MAX).astype(np.int32)
    return encode_codes(q), scale


def dequantize_kv_int4(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Packed uint8 ``[..., heads, dim // 2]`` with the stored BF16 ``scale``
    ``[..., heads]`` -> float32 ``[..., heads, dim]`` (the reader multiplies in
    float32, then casts to the compute dtype, as the attention kernel does)."""
    codes = decode_codes(packed).astype(np.float32)
    return codes * np.asarray(scale, dtype=np.float32)[..., None]


def scale_error_bound(scale: np.ndarray) -> np.ndarray:
    """The analytic round-trip bound ``s / 2`` of the stored scales (quantization
    step / 2, round-half-even)."""
    return np.asarray(scale, dtype=np.float32) / np.float32(2.0)