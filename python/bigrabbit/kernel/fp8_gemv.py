"""One-launch FP8 W8A16 decode GEMV (``csrc/jit/fp8_gemv.cuh``)."""
from __future__ import annotations

from functools import lru_cache

import torch

from .utils import load_jit


@lru_cache(maxsize=None)
def _module():
    return load_jit("fp8_gemv", cuda_files=["fp8_gemv.cuh"], cuda_wrappers=[("gemv", "&fp8_gemv::run")])


ACT = {None: 0, "silu": 1, "silu_mul": 2}


def fp8_gemv_jit(a: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, out: torch.Tensor,
                 act: str | None = None, act_scale: float = 1.0) -> None:
    """``out[m, n] = weight_scale[n] * sum_k f(a)[m, k] * weight[n, k]``: ``a`` [M <= 8, K] bf16
    contiguous, ``weight`` [N, K] e4m3 bytes (K % 16 == 0), ``weight_scale`` [N] fp32, ``out``
    [M, N] bf16. ``f`` is the identity, ``silu(a * act_scale)``, or for ``"silu_mul"`` over an
    [M, 2K] input ``silu(a[:, :K]) * a[:, K:]``."""
    _module().gemv(a, weight.view(torch.uint8), weight_scale, out, ACT[act], float(act_scale))
