"""K/V cache encoding (``--kv-dtype``): ``auto`` is int8 where the pool family stores it, else
its native format; ``bf16`` and ``int8`` ask for a codec the pool family declares
(``BaseKVCachePool.kv_codecs``).

INT8 is symmetric per token and per KV head, K and V separately, scale in BF16::

    m = max(abs(x[head_dim]))
    s = BF16(m / 127)            # all-zero vector: s = 1
    q = clamp(round_half_even(x / float32(s)), -127, 127).int8
    read: float32(q) * float32(s)

Quantization divides by the stored (rounded) scale, so GPU and host copies of the same
page decode identically; the reader applies the scale inside the attention kernel. The
store itself is ``kernel.triton.kv_int8``.
"""

from __future__ import annotations

import torch

from . import KV_OPTIONS

INT8_MAX = 127.0


def resolve_kv_dtype(option: str, pool_cls) -> str:
    """``"bf16"`` or ``"int8"`` for ``pool_cls`` (``kv_codecs`` names what it can store);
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
    """What the pool stores for ``codec``: int8, or the plain format in the model ``dtype``."""
    if codec == "int8":
        return codec
    return {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}[dtype]


__all__ = ["INT8_MAX", "KV_OPTIONS", "resolve_kv_dtype"]
