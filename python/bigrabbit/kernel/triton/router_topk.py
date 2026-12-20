"""Softmax router top-k in one launch: softmax over the experts, the top-k by
iterative argmax, optional renormalization, and padding rows marked -1."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_topk_kernel(
    logits_ptr, weights_ptr, ids_ptr, non_padded_ptr, num_experts, stride_l,
    TOPK: tl.constexpr, BLOCK_E: tl.constexpr, RENORM: tl.constexpr, HAS_PADDING: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < num_experts
    x = tl.load(logits_ptr + row * stride_l + offs, mask=mask, other=float("-inf")).to(tl.float32)
    # Padding rows of a graph warm-up carry NaN logits: rank them last so the selection
    # below always lands on a real expert, never on BLOCK_E. Once the finite logits run
    # out (masked experts, NaN rows) the remaining picks repeat lane 0 with weight 0, which
    # is what torch's zero-probability picks amount to.
    x = tl.where(x != x, float("-inf"), x)
    e = tl.exp(x - tl.max(x, 0))
    p = e / tl.sum(e, 0)
    total = 0.0
    for k in tl.static_range(TOPK):
        v = tl.max(x, 0)
        idx = tl.min(tl.where(x == v, offs, BLOCK_E), 0)
        w = tl.sum(tl.where(offs == idx, p, 0.0), 0)
        tl.store(weights_ptr + row * TOPK + k, w)
        tl.store(ids_ptr + row * TOPK + k, idx)
        x = tl.where(offs == idx, float("-inf"), x)
        p = tl.where(offs == idx, 0.0, p)
        total += w
    if RENORM:
        for k in tl.static_range(TOPK):
            w = tl.load(weights_ptr + row * TOPK + k)
            tl.store(weights_ptr + row * TOPK + k, w / total)
    if HAS_PADDING:
        if row >= tl.load(non_padded_ptr):
            for k in tl.static_range(TOPK):
                tl.store(ids_ptr + row * TOPK + k, -1)


def softmax_topk(
    gating_output: torch.Tensor, topk: int, renormalize: bool,
    num_token_non_padded: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(weights fp32 [M, topk], ids int32 [M, topk])`` of the softmax router for CUDA logits
    ``[M, E]`` with ``E <= 4096``; rows at or past ``num_token_non_padded`` get ids of -1."""
    rows, num_experts = gating_output.shape
    weights = torch.empty((rows, topk), dtype=torch.float32, device=gating_output.device)
    ids = torch.empty((rows, topk), dtype=torch.int32, device=gating_output.device)
    if rows == 0:
        return weights, ids
    _softmax_topk_kernel[(rows,)](
        gating_output, weights, ids,
        num_token_non_padded if num_token_non_padded is not None else weights,
        num_experts, gating_output.stride(0),
        TOPK=topk, BLOCK_E=triton.next_power_of_2(num_experts), RENORM=renormalize,
        HAS_PADDING=num_token_non_padded is not None, num_warps=4,
    )
    return weights, ids
