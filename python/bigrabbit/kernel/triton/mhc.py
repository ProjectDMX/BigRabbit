"""Fused manifold-constrained Hyper-Connections (mHC) kernels.

The residual stream is ``hc_mult`` parallel copies. Per token, a ``[(2+hc)*hc]`` mix vector
splits into ``pre[hc]`` (sigmoid gate), ``post[hc]`` (2*sigmoid) and ``comb[hc,hc]`` (a row
softmax, a column normalization, then ``sinkhorn_iters - 1`` row/column normalization pairs
-> doubly stochastic). ``pre`` collapses the streams to one (``y[d] = sum_h pre[h]*x[h,d]``);
``post`` and ``comb`` re-expand the sublayer output back to ``hc_mult`` streams
(``y[q,d] = post[q]*a[d] + sum_p comb[p,q]*res[p,d]``).

In torch the split is ~40 tiny reductions per call and the combines are broadcast
(``[hc,hc,dim]``) + reduce chains that dominate the decode "tail". Here each is a single
launch with the tiny ``hc x hc`` mix in registers (the split runs one program per token).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_TL = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}


@triton.jit
def _hc_sinkhorn_kernel(
    mixes_ptr, scale_ptr, base_ptr,
    pre_ptr, post_ptr, comb_ptr,
    n,
    stride_mn, stride_pn, stride_pon, stride_cn,
    HC: tl.constexpr, ITERS: tl.constexpr, EPS: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n:
        return
    h = tl.arange(0, HC)
    m = mixes_ptr + row * stride_mn
    sc0 = tl.load(scale_ptr + 0)
    sc1 = tl.load(scale_ptr + 1)
    sc2 = tl.load(scale_ptr + 2)

    pre = tl.sigmoid(tl.load(m + h) * sc0 + tl.load(base_ptr + h)) + EPS
    tl.store(pre_ptr + row * stride_pn + h, pre)

    post = 2.0 * tl.sigmoid(tl.load(m + HC + h) * sc1 + tl.load(base_ptr + HC + h))
    tl.store(post_ptr + row * stride_pon + h, post)

    idx = h[:, None] * HC + h[None, :]  # [HC, HC] row-major within the comb block
    c = tl.load(m + 2 * HC + idx) * sc2 + tl.load(base_ptr + 2 * HC + idx)
    # softmax over the last axis (dim=-1)
    c = c - tl.max(c, axis=1)[:, None]
    c = tl.exp(c)
    c = c / tl.sum(c, axis=1)[:, None]
    c = c + EPS
    # initial column normalization (sum over rows = axis 0)
    c = c / (tl.sum(c, axis=0)[None, :] + EPS)
    for _ in range(ITERS - 1):
        c = c / (tl.sum(c, axis=1)[:, None] + EPS)
        c = c / (tl.sum(c, axis=0)[None, :] + EPS)
    tl.store(comb_ptr + row * stride_cn + idx, c)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps):
    """``mixes`` ``[n, (2+hc)*hc]`` -> ``pre[n,hc]``, ``post[n,hc]``, ``comb[n,hc,hc]`` (fp32)."""
    assert hc_mult & (hc_mult - 1) == 0, "hc_mult must be a power of two"
    mixes = mixes.contiguous().float()
    n = mixes.shape[0]
    dev = mixes.device
    pre = torch.empty(n, hc_mult, device=dev, dtype=torch.float32)
    post = torch.empty(n, hc_mult, device=dev, dtype=torch.float32)
    comb = torch.empty(n, hc_mult, hc_mult, device=dev, dtype=torch.float32)
    _hc_sinkhorn_kernel[(n,)](
        mixes, hc_scale.float().contiguous(), hc_base.float().contiguous(),
        pre, post, comb,
        n, mixes.stride(0), pre.stride(0), post.stride(0), comb.stride(0),
        HC=hc_mult, ITERS=sinkhorn_iters, EPS=eps, num_warps=1,
    )
    return pre, post, comb


@triton.jit
def _hc_pre_combine_kernel(
    x_ptr, pre_ptr, y_ptr, M, D,
    stride_xm, stride_xh, stride_pm, stride_ym,
    HC: tl.constexpr, BLOCK: tl.constexpr, OUT: tl.constexpr,
):
    m = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < D
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for h in tl.static_range(HC):
        xh = tl.load(x_ptr + m * stride_xm + h * stride_xh + offs, mask=mask, other=0.0).to(tl.float32)
        p = tl.load(pre_ptr + m * stride_pm + h).to(tl.float32)
        acc += p * xh
    tl.store(y_ptr + m * stride_ym + offs, acc.to(OUT), mask=mask)


@triton.jit
def _hc_post_combine_kernel(
    a_ptr, res_ptr, post_ptr, comb_ptr, y_ptr, M, D,
    stride_am, stride_rm, stride_rh, stride_pm, stride_cm, stride_ym, stride_yh,
    HC: tl.constexpr, BLOCK: tl.constexpr, OUT: tl.constexpr,
):
    m = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < D
    a = tl.load(a_ptr + m * stride_am + offs, mask=mask, other=0.0).to(tl.float32)
    # y[q,d] = post[q]*a[d] + sum_p comb[p,q]*res[p,d]  (reduction over comb's first axis)
    for q in tl.static_range(HC):
        acc = tl.load(post_ptr + m * stride_pm + q).to(tl.float32) * a
        for p in tl.static_range(HC):
            c = tl.load(comb_ptr + m * stride_cm + p * HC + q).to(tl.float32)
            r = tl.load(res_ptr + m * stride_rm + p * stride_rh + offs, mask=mask, other=0.0).to(tl.float32)
            acc += c * r
        tl.store(y_ptr + m * stride_ym + q * stride_yh + offs, acc.to(OUT), mask=mask)


def hc_pre_combine(x: torch.Tensor, pre: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """``y[m,d] = sum_h pre[m,h] * x[m,h,d]`` summed in fp32. ``x``: [M,HC,D], ``pre``: [M,HC]."""
    M, HC, D = x.shape
    x = x.contiguous()
    pre = pre.contiguous()
    y = torch.empty((M, D), dtype=out_dtype, device=x.device)
    BLOCK = 1024
    grid = (M, triton.cdiv(D, BLOCK))
    _hc_pre_combine_kernel[grid](
        x, pre, y, M, D, x.stride(0), x.stride(1), pre.stride(0), y.stride(0),
        HC=HC, BLOCK=BLOCK, OUT=_TL[out_dtype], num_warps=4,
    )
    return y


def hc_post_combine(a: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    """``y[m,q,d] = post[m,q]*a[m,d] + sum_p comb[m,p,q]*residual[m,p,d]``.

    ``a``: [M,D], ``residual``: [M,HC,D], ``post``: [M,HC], ``comb``: [M,HC,HC]."""
    M, HC, D = residual.shape
    out_dtype = a.dtype
    a = a.contiguous()
    residual = residual.contiguous()
    post = post.contiguous()
    comb = comb.contiguous()
    y = torch.empty((M, HC, D), dtype=out_dtype, device=a.device)
    BLOCK = 1024
    grid = (M, triton.cdiv(D, BLOCK))
    _hc_post_combine_kernel[grid](
        a, residual, post, comb, y, M, D,
        a.stride(0), residual.stride(0), residual.stride(1), post.stride(0), comb.stride(0),
        y.stride(0), y.stride(1),
        HC=HC, BLOCK=BLOCK, OUT=_TL[out_dtype], num_warps=4,
    )
    return y


__all__ = ["hc_split_sinkhorn", "hc_pre_combine", "hc_post_combine"]
