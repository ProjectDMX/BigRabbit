from __future__ import annotations

import torch


def _flashinfer_supported(x: torch.Tensor) -> bool:
    from bigrabbit.kernel.backend import is_flashinfer_installed

    # FlashInfer computes row addresses from the width and ignores tensor strides.
    return x.is_contiguous() and x.dtype in (torch.float16, torch.bfloat16) and is_flashinfer_installed()


def silu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None, *, limit: float | None = None):
    """``limit`` first clips gate to ``max=limit`` and up to ``+-limit`` (GLM); flashinfer
    has no clip, so a clipped call always runs the Triton kernel."""
    if limit is None and _flashinfer_supported(x):
        from flashinfer import silu_and_mul

        return silu_and_mul(x, out=out)
    from bigrabbit.kernel.triton.activation import silu_and_mul

    return silu_and_mul(x, out=out, limit=limit)


def gelu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None):
    if _flashinfer_supported(x):
        from flashinfer import gelu_and_mul
    else:
        from bigrabbit.kernel.triton.activation import gelu_and_mul

    return gelu_and_mul(x, out=out)


def gelu_tanh_and_mul(x: torch.Tensor, out: torch.Tensor | None = None):
    """tanh-approximate GELU gate (`gelu_pytorch_tanh`) followed by elementwise mul."""
    if _flashinfer_supported(x):
        from flashinfer import gelu_tanh_and_mul
    else:
        from bigrabbit.kernel.triton.activation import gelu_tanh_and_mul

    return gelu_tanh_and_mul(x, out=out)


def swigluoai_and_mul(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
):
    """SwiGLU-OAI (``swigluoai``) over UNINTERLEAVED halves
    (gate ``x[..., :d]``, up ``x[..., d:]``): ``clamp(gate, max=limit) *
    sigmoid(alpha * gate) * (clamp(up, +-limit) + 1)``. Always the in-repo Triton
    kernel (flashinfer ships no clamped-swiglu *_and_mul)."""
    from bigrabbit.kernel.triton.activation import swigluoai_and_mul

    return swigluoai_and_mul(x, out=out, alpha=alpha, limit=limit)


__all__ = ["silu_and_mul", "gelu_and_mul", "gelu_tanh_and_mul", "swigluoai_and_mul"]


def apply_activation(x: torch.Tensor, act: str | None, scale: float = 1.0) -> torch.Tensor:
    """The input activations a projection may fold into its weight read, each one launch:
    ``None``, ``"silu"`` (``silu(x * scale)``) or ``"silu_mul"`` (``silu(x[:, :d]) * x[:, d:]``,
    through the same backend as ``silu_and_mul``)."""
    if act is None:
        return x
    if act == "silu":
        from bigrabbit.kernel.triton.activation import silu_scaled

        return silu_scaled(x, scale)
    assert act == "silu_mul", act
    return silu_and_mul(x)


def activated_forward(linear, x: torch.Tensor, act: str, scale: float = 1.0) -> torch.Tensor:
    """``linear(act(x))``; a layer that can fold the activation into its projection does so."""
    fused = getattr(linear, "forward_activated", None)
    if fused is not None:
        return fused(x, act, scale)
    return linear.forward(apply_activation(x, act, scale))
