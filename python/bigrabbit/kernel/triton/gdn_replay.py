# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ReplaySSM a84849410ab56cc2b23432969eb2ecfc42a13d9c:
#   vllm/model_executor/layers/fla/ops/fused_recurrent_replayssm.py
#   vllm/model_executor/layers/fla/ops/gdn_replayssm_spec_decode.py
"""GatedDeltaNet ReplaySSM kernels: recurrent state = checkpoint + update records.

Per value head the recurrent state is a ``[V, K]`` matrix ``S`` (``y = S @ q``). A request
keeps the checkpoint ``S_b`` covering its inputs before position ``b`` and, for every later
consumed position ``p``, the record ``(u_p, k_p, g_p)``: the delta-rule update vector, the
l2-normalized key and the log-decay. Records live in a per-request ring of ``R`` entries
addressed by absolute position, ``p & (R - 1)``, so rolling the valid range forward never
moves data. The state after the records ``[b, b + n)`` is

    S = exp(sum g) * S_b + sum_i exp(sum of the g after i) * u_i k_i^T.

``b`` lives on the GPU (``start[row]``); every fold decision reads it there. A sequence
whose next ``width`` inputs would not fit the ring (``p + width - b > R``) folds all its
records into the checkpoint, and ``b`` then becomes ``p``. Folds run as their own launch
before any kernel appends records: an appended record reuses the ring entry of the oldest
one, which every layer and head must have read first.

Precision: products and accumulations run in fp32; reconstruction uses 3xTF32 dots.
The u, k and g records are stored in fp32, so records do not introduce an extra
activation-dtype rounding between calls. Checkpoints retain their configured dtype.
Reconstruction and recurrent evaluation use different accumulation orders and need
not agree bit for bit.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from bigrabbit.kernel.gdn_precision import RECURRENCE_TL_DTYPE


@triton.jit
def _replayed_state(state, u, k, g, slot, row, start, count, i_hv, i_h, o_v, o_k,
                    mask_v, mask_k, stride_state, stride_u, stride_k, stride_g,
                    HV: tl.constexpr, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                    R: tl.constexpr, BC: tl.constexpr, COMPUTE_DTYPE: tl.constexpr):
    """One ``[BV, BK]`` tile of the state after the records ``[start, start + count)``."""
    tl.static_assert(u.dtype.element_ty == COMPUTE_DTYPE and k.dtype.element_ty == COMPUTE_DTYPE
                     and g.dtype.element_ty == COMPUTE_DTYPE,
                     "ReplaySSM records must use the recurrence compute dtype")
    p_s = state + slot.to(tl.int64) * stride_state + i_hv * V * K
    S = tl.load(p_s + o_v[:, None] * K + o_k[None, :],
                mask=mask_v[:, None] & mask_k[None, :], other=0.0).to(COMPUTE_DTYPE)
    o_c = tl.arange(0, BC)
    valid = o_c < count
    ring = (start + o_c) & (R - 1)
    row = row.to(tl.int64)
    p_g = g + row * stride_g + i_hv * R
    total = tl.sum(tl.load(p_g + ring, mask=valid, other=0.0), axis=0, dtype=COMPUTE_DTYPE)
    # Decay after each record, summed back from the last one: the terms that matter have
    # small exponents and keep their own precision (total - prefix would cancel).
    g_next = tl.load(p_g + ((ring + 1) & (R - 1)), mask=o_c + 1 < count, other=0.0)
    coef = tl.where(valid, tl.exp(tl.cumsum(g_next, axis=0, reverse=True)), 0.0)
    b_u = tl.load(u + row * stride_u + (i_hv * R + ring[None, :]) * V + o_v[:, None],
                  mask=mask_v[:, None] & valid[None, :], other=0.0).to(COMPUTE_DTYPE)
    b_k = tl.load(k + row * stride_k + (i_h * R + ring[:, None]) * K + o_k[None, :],
                  mask=valid[:, None] & mask_k[None, :], other=0.0).to(COMPUTE_DTYPE)
    return S * tl.exp(total) + tl.dot(b_u * coef[None, :], b_k, out_dtype=COMPUTE_DTYPE,
                                    input_precision="tf32x3")


@triton.jit
def _replay_kernel(qkv, a, b, A_log, dt_bias, out, state, u, k, g, start, cu_seqlens, slots,
                   rows, positions, scale, stride_qkv, stride_a, stride_b, stride_state,
                   stride_u, stride_k, stride_g, HV: tl.constexpr, H: tl.constexpr,
                   K: tl.constexpr, V: tl.constexpr, R: tl.constexpr, BK: tl.constexpr,
                   BV: tl.constexpr, BC: tl.constexpr, COMPUTE_DTYPE: tl.constexpr):
    i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tl.load(rows + i_n)
    if row < 0:  # padding: the output was allocated zeroed, records stay untouched
        return
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    pos = tl.load(positions + bos)
    b0 = tl.load(start + row)
    slot = tl.load(slots + i_n)
    i_h = i_hv // (HV // H)
    o_v = i_v * BV + tl.arange(0, BV)
    o_k = tl.arange(0, BK)
    mask_v, mask_k = o_v < V, o_k < K
    S = _replayed_state(state, u, k, g, slot, row, b0, pos - b0, i_hv, i_h, o_v, o_k,
                        mask_v, mask_k, stride_state, stride_u, stride_k, stride_g,
                        HV, H, K, V, R, BC, COMPUTE_DTYPE)

    neg_a = -tl.exp(tl.load(A_log + i_hv).to(COMPUTE_DTYPE))
    bias = tl.load(dt_bias + i_hv).to(COMPUTE_DTYPE)
    # One program per key head writes its shared key record.
    owns_k = (i_v == 0) & (i_hv % (HV // H) == 0)
    row = row.to(tl.int64)
    rec_u = u + row * stride_u + i_hv * R * V
    rec_k = k + row * stride_k + i_h * R * K
    rec_g = g + row * stride_g + i_hv * R
    for t in range(0, eos - bos):
        tok = bos + t
        p = qkv + tok * stride_qkv
        b_q = tl.load(p + i_h * K + o_k, mask=mask_k, other=0.0).to(COMPUTE_DTYPE)
        b_k = tl.load(p + H * K + i_h * K + o_k, mask=mask_k, other=0.0).to(COMPUTE_DTYPE)
        b_v = tl.load(p + 2 * H * K + i_hv * V + o_v, mask=mask_v, other=0.0).to(COMPUTE_DTYPE)
        x = tl.load(a + tok * stride_a + i_hv).to(COMPUTE_DTYPE) + bias
        b_g = neg_a * tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        b_beta = 1.0 / (1.0 + tl.exp(-tl.load(b + tok * stride_b + i_hv).to(COMPUTE_DTYPE)))
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q, dtype=COMPUTE_DTYPE) + 1e-6) * scale
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k, dtype=COMPUTE_DTYPE) + 1e-6)
        S = S * tl.exp(b_g)
        b_u = b_beta * (b_v - tl.sum(S * b_k[None, :], axis=1, dtype=COMPUTE_DTYPE))
        S = S + b_u[:, None] * b_k[None, :]
        tl.store(out + (tok * HV + i_hv) * V + o_v,
                 tl.sum(S * b_q[None, :], axis=1, dtype=COMPUTE_DTYPE).to(out.dtype.element_ty),
                 mask=mask_v)
        tl.static_assert(b_u.dtype == u.dtype.element_ty and b_k.dtype == k.dtype.element_ty
                         and b_g.dtype == g.dtype.element_ty,
                         "ReplaySSM computed updates must match the record dtype")
        ring = (pos + t) & (R - 1)
        tl.store(rec_u + ring * V + o_v, b_u, mask=mask_v)
        if owns_k:
            tl.store(rec_k + ring * K + o_k, b_k, mask=mask_k)
        if i_v == 0:
            tl.store(rec_g + ring, b_g)


@triton.jit
def _fold_kernel(state, u, k, g, start, rows, srcs, dsts, ends, widths, num_layers,
                 stride_state_layer, stride_state, stride_u_layer, stride_u, stride_k_layer,
                 stride_k, stride_g_layer, stride_g, HV: tl.constexpr, H: tl.constexpr,
                 K: tl.constexpr, V: tl.constexpr, R: tl.constexpr, BK: tl.constexpr,
                 BV: tl.constexpr, BC: tl.constexpr, WIDTH: tl.constexpr,
                 COMPUTE_DTYPE: tl.constexpr):
    i_v, i_x, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    entry, layer = i_x // num_layers, (i_x % num_layers).to(tl.int64)
    row = tl.load(rows + entry)
    if row < 0:
        return
    if WIDTH < 0:
        width = tl.load(widths + entry)
    else:
        width = WIDTH
    end = tl.load(ends + entry)
    b0 = tl.load(start + row)
    if (width > 0) & (end + width - b0 <= R):
        return  # the next ``width`` inputs still fit: nothing to fold
    src = tl.load(srcs + entry)
    dst = tl.load(dsts + entry)
    state = state + layer * stride_state_layer
    i_h = i_hv // (HV // H)
    o_v = i_v * BV + tl.arange(0, BV)
    o_k = tl.arange(0, BK)
    mask_v, mask_k = o_v < V, o_k < K
    S = _replayed_state(state, u + layer * stride_u_layer, k + layer * stride_k_layer,
                        g + layer * stride_g_layer, src, row, b0, end - b0, i_hv, i_h, o_v, o_k,
                        mask_v, mask_k, stride_state, stride_u, stride_k, stride_g,
                        HV, H, K, V, R, BC, COMPUTE_DTYPE)
    p_s = state + dst.to(tl.int64) * stride_state + i_hv * V * K
    tl.store(p_s + o_v[:, None] * K + o_k[None, :], S.to(state.dtype.element_ty),
             mask=mask_v[:, None] & mask_k[None, :])


@triton.jit(do_not_specialize=["n"])  # one compile for every batch size
def _advance_kernel(start, stats, rows, ends, widths, n, R: tl.constexpr, WIDTH: tl.constexpr,
                    BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    row = tl.load(rows + o, mask=o < n, other=-1)
    live = row >= 0
    end = tl.load(ends + o, mask=live, other=0)
    if WIDTH < 0:
        width = tl.load(widths + o, mask=live, other=0)
    else:
        width = WIDTH
    b0 = tl.load(start + row, mask=live, other=0)
    fold = live & (end + width - b0 > R)
    tl.store(start + row, end, mask=fold)
    tl.store(stats, tl.load(stats) + tl.sum(fold.to(tl.int64), axis=0))
    tl.store(stats + 1, tl.load(stats + 1) + tl.sum(tl.where(fold, end - b0, 0).to(tl.int64), axis=0))


@triton.jit
def _conv_kernel(x, weight, window, out, cu_seqlens, rows, positions, stride_x, stride_window,
                 D, W, stride_t, KW: tl.constexpr, BKW: tl.constexpr, BD: tl.constexpr):
    i_n, i_d, i_t = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tl.load(rows + i_n)
    if row < 0:
        return
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    count = tl.load(cu_seqlens + i_n + 1) - tl.load(cu_seqlens + i_n)
    pos = tl.load(positions + bos)
    o_d = i_d * BD + tl.arange(0, BD)
    mask_d = o_d < D
    o_j = tl.arange(0, BKW)
    tap = o_j < KW
    w = tl.load(weight + o_d[:, None] * KW + o_j[None, :],
                mask=mask_d[:, None] & tap[None, :], other=0.0).to(tl.float32)
    ring = window + row.to(tl.int64) * stride_window
    # Positions are independent (one reads ring slots of inputs before ``pos`` and writes its
    # own; W >= KW - 1 + T keeps those apart), so the programs of a sequence interleave them.
    for t in range(i_t, count, stride_t):
        # Inputs before ``pos`` come from the ring; this call's own inputs from ``x``.
        p = pos + t - (KW - 1) + o_j
        own = p >= pos
        x_own = tl.load(x + (bos + p - pos)[None, :] * stride_x + o_d[:, None],
                        mask=mask_d[:, None] & (tap & own)[None, :], other=0.0)
        x_old = tl.load(ring + ((p + W) % W)[None, :] * D + o_d[:, None],
                        mask=mask_d[:, None] & (tap & ~own)[None, :], other=0.0)
        acc = tl.sum((x_own.to(tl.float32) + x_old.to(tl.float32)) * w, axis=1)
        tl.store(out + (bos + t) * D + o_d, (acc / (1.0 + tl.exp(-acc))).to(out.dtype.element_ty),
                 mask=mask_d)
        tl.store(ring + ((pos + t) % W) * D + o_d,
                 tl.load(x + (bos + t) * stride_x + o_d, mask=mask_d), mask=mask_d)


_BV = 32


def gdn_replay(
    qkv: torch.Tensor,        # [tokens, 2*H*K + HV*V] post-conv q|k|v, activation dtype
    a: torch.Tensor,          # [tokens, HV] raw decay input
    b: torch.Tensor,          # [tokens, HV] raw beta input
    A_log: torch.Tensor,      # [HV] fp32
    dt_bias: torch.Tensor,    # [HV] fp32
    state: torch.Tensor,      # [slots, HV, V, K] checkpoints
    u: torch.Tensor,          # [rows, HV, R, V] update-vector records
    k: torch.Tensor,          # [rows, H, R, K] normalized-key records
    g: torch.Tensor,          # [rows, HV, R] fp32 log-decay records
    start: torch.Tensor,      # [rows] int32 checkpoint position b per record row
    cu_seqlens: torch.Tensor,  # [n+1] int32 input offsets per sequence
    slots: torch.Tensor,      # [n] int32 checkpoint slot per sequence
    rows: torch.Tensor,       # [n] int32 record row per sequence; < 0 = padding
    positions: torch.Tensor,  # [tokens] int32 absolute position of each input
    scale: float,
) -> torch.Tensor:
    """Gated delta rule over each sequence's inputs ``[p, p + T)`` (``p`` = position of its
    first input), starting from its checkpoint plus the records ``[b, p)``. Returns
    ``[tokens, HV, V]`` and writes the records of ``[p, p + T)``; needs ``p + T - b <= R``.
    Padding rows get zero output and write nothing."""
    HV, R, V = u.shape[1:]
    H, K = k.shape[1], k.shape[3]
    out = qkv.new_zeros(qkv.shape[0], HV, V)
    grid = (triton.cdiv(V, _BV), slots.shape[0], HV)
    _replay_kernel[grid](
        qkv, a, b, A_log, dt_bias, out, state, u, k, g, start, cu_seqlens, slots, rows,
        positions, scale, qkv.stride(0), a.stride(0), b.stride(0), state.stride(0), u.stride(0),
        k.stride(0), g.stride(0), HV=HV, H=H, K=K, V=V, R=R, BK=triton.next_power_of_2(K),
        BV=_BV, BC=max(16, R), COMPUTE_DTYPE=RECURRENCE_TL_DTYPE, num_warps=4,
    )
    return out


def gdn_replay_advance(
    start: torch.Tensor,   # [rows] int32
    stats: torch.Tensor,   # [2] int64 (folds, folded records), accumulated
    rows: torch.Tensor,    # [n] int32; < 0 = padding
    ends: torch.Tensor,    # [n] int32 position the fold would reach
    widths: torch.Tensor | int,  # [n] int32 inputs to make room for, or one width for all
    ring: int,             # R
) -> None:
    """Move ``b`` to ``end`` wherever ``end + width - b > R`` -- the test gdn_replay_fold
    applies -- after that fold, before any kernel reads ``b`` again."""
    n = rows.shape[0]
    fixed = widths if isinstance(widths, int) else -1
    # All real rows fit the record table. A user-specified graph may include more padding rows.
    block = triton.next_power_of_2(max(start.numel(), n, 16))
    _advance_kernel[(1,)](start, stats, rows, ends, widths if fixed < 0 else rows, n, R=ring,
                          WIDTH=fixed, BLOCK=block)


def gdn_replay_fold(
    state: torch.Tensor,  # [layers, slots, HV, V, K]
    u: torch.Tensor,      # [layers, rows, HV, R, V]
    k: torch.Tensor,      # [layers, rows, H, R, K]
    g: torch.Tensor,      # [layers, rows, HV, R]
    start: torch.Tensor,  # [rows] int32
    rows: torch.Tensor,   # [n] int32 record row; < 0 = padding
    src: torch.Tensor,    # [n] int32 source checkpoint slot
    dst: torch.Tensor,    # [n] int32 destination slot
    ends: torch.Tensor,   # [n] int32 position the state is taken at
    widths: torch.Tensor | int,  # [n] int32, or one width for all
) -> None:
    """For every layer, write into ``dst`` the state after the records ``[b, end)``
    following the checkpoint in ``src``. ``width == 0`` always does it (export);
    ``width > 0`` only when ``end + width - b > R`` (fold). Records and ``b`` are unchanged."""
    num_layers, _, HV, R, V = u.shape
    H, K = k.shape[2], k.shape[4]
    fixed = widths if isinstance(widths, int) else -1
    grid = (triton.cdiv(V, _BV), rows.shape[0] * num_layers, HV)
    _fold_kernel[grid](
        state, u, k, g, start, rows, src, dst, ends, widths if fixed < 0 else rows, num_layers,
        state.stride(0), state.stride(1), u.stride(0), u.stride(1), k.stride(0), k.stride(1),
        g.stride(0), g.stride(1), HV=HV, H=H, K=K, V=V, R=R, BK=triton.next_power_of_2(K),
        BV=_BV, BC=max(16, R), WIDTH=fixed, COMPUTE_DTYPE=RECURRENCE_TL_DTYPE, num_warps=4,
    )


def gdn_replay_conv(
    x: torch.Tensor,           # [tokens, D] raw conv inputs
    weight: torch.Tensor,      # [D, KW] depthwise conv weight
    window: torch.Tensor,      # [rows, W, D] raw conv inputs by absolute position, p % W
    cu_seqlens: torch.Tensor,  # [n+1] int32
    rows: torch.Tensor,        # [n] int32; < 0 = padding
    positions: torch.Tensor,   # [tokens] int32
) -> torch.Tensor:
    """Causal depthwise conv + silu for inputs at positions ``[p, p + T)`` whose earlier
    ``KW - 1`` inputs are read from the window, which then receives this call's inputs.
    Needs ``W >= KW - 1 + T``. The target conv state is never touched."""
    D, KW = weight.shape
    out = x.new_zeros(x.shape[0], D)
    BD = 256
    sequences = cu_seqlens.shape[0] - 1
    stride_t = triton.cdiv(x.shape[0], sequences)  # programs per sequence; longer ones loop
    _conv_kernel[(sequences, triton.cdiv(D, BD), stride_t)](
        x, weight, window, out, cu_seqlens, rows, positions, x.stride(0), window.stride(0), D,
        window.shape[1], stride_t, KW=KW, BKW=triton.next_power_of_2(KW), BD=BD, num_warps=4,
    )
    return out


__all__ = ["gdn_replay", "gdn_replay_advance", "gdn_replay_conv", "gdn_replay_fold"]
