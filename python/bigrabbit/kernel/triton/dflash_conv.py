"""DFlash2 dynamic convolution with the checkpoint's intermediate rounding."""

import torch
import triton
import triton.language as tl


@triton.jit
def _convolve(OUT, X, DYNAMIC, BASE, STARTS, H: tl.constexpr, GROUP: tl.constexpr,
              K: tl.constexpr, XS0, XS1, DS0, DS1, DS2, BS0, BS1,
              HAS_STARTS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = col < H
    start = tl.load(STARTS + row) if HAS_STARTS else 0
    output = tl.full((BLOCK,), 0, tl.float32)
    for offset in tl.static_range(K):
        value = tl.load(X + (row - offset) * XS0 + col * XS1,
                        valid & (row - offset >= start), other=0).to(tl.float32)
        base = tl.load(BASE + offset * BS0 + col * BS1, valid, other=0)
        base = base.to(X.dtype.element_ty).to(tl.float32)
        dynamic = tl.load(DYNAMIC + row * DS0 + offset * DS1 + col // GROUP * DS2,
                          valid, other=0).to(tl.float32)
        # PyTorch rounds the product and sum separately, then evaluates addcmul.
        product = (base * value).to(X.dtype.element_ty).to(tl.float32)
        output = (output + product).to(X.dtype.element_ty).to(tl.float32)
        output = tl.fma(dynamic, value, output).to(X.dtype.element_ty).to(tl.float32)
    tl.store(OUT + row * H + col, output, valid)


def grouped_dynamic_causal_conv(hidden, dynamic, base, request_starts=None):
    """Convolve packed rows without reading across their request starts.

    ``hidden`` is [T,H], ``dynamic`` [T,K,G], and ``base`` [K,H]. Each
    dynamic value covers H/G channels. Leading strides in dynamic are supported.
    """
    output = torch.empty(hidden.shape, dtype=hidden.dtype, device=hidden.device)
    rows, width = hidden.shape
    _convolve[(rows, triton.cdiv(width, 256))](
        output, hidden, dynamic, base, request_starts, width, width // dynamic.shape[2],
        base.shape[0], *hidden.stride(), *dynamic.stride(), *base.stride(),
        HAS_STARTS=request_starts is not None, BLOCK=256, num_warps=4,
        enable_fp_fusion=False,
    )
    return output
