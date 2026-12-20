"""Manifold-constrained Hyper-Connections (mHC): the per-block read-in and write-back of the
``hc`` residual streams. The model owns the parameters and the final collapse of the streams."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from bigrabbit.kernel.triton.mhc import hc_post_combine, hc_pre_combine, hc_split_sinkhorn


def hc_mixes(x, fn, scale, base, norm_eps, hc_eps, sinkhorn_iters):
    """``x`` [..., hc, D] -> fp32 ``pre`` [N, hc], ``post`` [N, hc] and ``comb`` [N, hc, hc],
    N = product of the leading dims. ``norm_eps`` is the RMS eps over all ``hc*D`` values;
    ``hc_eps`` is added to ``pre``, to the softmaxed ``comb`` and to every Sinkhorn divisor.
    ``fn`` must be fp32: the mix GEMM runs in fp32."""
    xf = x.flatten(-2).float()
    rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + norm_eps)
    mixes = F.linear(xf, fn) * rsqrt
    return hc_split_sinkhorn(mixes.view(-1, mixes.size(-1)), scale, base, x.shape[-2],
                             sinkhorn_iters, hc_eps)


def hc_collapse(x, mix):
    """``x`` [..., hc, D] weighted by ``mix`` [N, hc] -> [..., D] in x's dtype (fp32 sum)."""
    *lead, hc, dim = x.shape
    return hc_pre_combine(x.reshape(-1, hc, dim), mix, x.dtype).view(*lead, dim)


def hc_pre(x, fn, scale, base, norm_eps, hc_eps, sinkhorn_iters):
    """``x`` [..., hc, D] -> ``y`` [..., D] collapsed by its own ``pre`` (see
    :func:`hc_mixes`), plus the fp32 ``post`` and ``comb``."""
    pre, post, comb = hc_mixes(x, fn, scale, base, norm_eps, hc_eps, sinkhorn_iters)
    return hc_collapse(x, pre), post, comb


def hc_post(x, residual, post, comb):
    """``x`` [..., D] (sublayer output) and ``residual`` [..., hc, D] -> [..., hc, D] in x's dtype."""
    hc, dim = residual.shape[-2:]
    y = hc_post_combine(x.reshape(-1, dim), residual.reshape(-1, hc, dim), post, comb)
    return y.view(residual.shape)
