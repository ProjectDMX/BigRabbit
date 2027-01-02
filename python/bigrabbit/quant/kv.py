"""K/V cache encoding (``--kv-dtype``): ``auto`` is int8 where the pool family stores it, else
its native format; ``bf16``, ``int8`` and ``int4`` ask for a codec the pool family declares
(``BaseKVCachePool.kv_codecs``).

INT8 is symmetric per token and per KV head, K and V separately, scale in BF16::

    m = max(abs(x[head_dim]))
    s = BF16(m / 127)            # all-zero vector: s = 1
    q = clamp(round_half_even(x / float32(s)), -127, 127).int8
    read: float32(q) * float32(s)

INT4 is the same codec at half the storage: the codes are two's-complement nibbles
(range -8..7, clamped to -7..7 so the step/2 error bound stays symmetric), two per
byte (low nibble = even head_dim index), in a uint8 buffer of ``head_dim // 2``::

    m = max(abs(x[head_dim]))
    s = BF16(m / 7)              # all-zero vector: s = 1
    q = clamp(round_half_even(x / float32(s)), -7, 7)   # packed as (q[1] << 4) | (q[0] & 0xF)
    read: float32(q) * float32(s)

The CPU reference (``quant.kv_int4_ref``, numpy) and the Triton store/restore
(``kernel.triton.kv_int4``) implement exactly this; the store is
``kernel.triton.kv_int4.store_kv_int4``.

Quantization divides by the stored (rounded) scale, so GPU and host copies of the same
page decode identically; the reader applies the scale inside the attention kernel. The
store itself is ``kernel.triton.kv_int8``.
"""

from __future__ import annotations

import torch

from . import KV_OPTIONS

INT8_MAX = 127.0
INT4_MAX = 7.0
SCALE_DTYPE = torch.bfloat16


def resolve_kv_dtype(option: str, pool_cls) -> str:
    """A codec in ``pool_cls.kv_codecs`` (which names what it can store);
    ``auto`` is int8 where the pool stores it, else its native format."""
    if option not in KV_OPTIONS:
        raise ValueError(f"kv dtype must be one of {KV_OPTIONS}, got {option!r}")
    codecs = pool_cls.kv_codecs
    if option == "auto":
        return "int8" if "int8" in codecs else codecs[0]
    if option not in codecs:
        raise ValueError(
            f"{pool_cls.__name__} stores K/V as {'/'.join(codecs)} only; --kv-dtype {option} "
            "is not available for this model"
        )
    return option


def kv_storage_name(codec: str, dtype: torch.dtype) -> str:
    """What the pool stores for ``codec``: int8, int4, or the plain format in the model ``dtype``."""
    if codec in ("int8", "int4"):
        return codec
    return {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}[dtype]


__all__ = ["INT4_MAX", "INT8_MAX", "KV_OPTIONS", "SCALE_DTYPE", "resolve_kv_dtype"]
