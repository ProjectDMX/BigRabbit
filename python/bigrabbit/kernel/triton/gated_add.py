"""``out = routed + shared * sigmoid(gate)`` in one launch (the MoE block's output combine),
with the three bf16 roundings of the torch chain it replaces."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _round_bf16(x):
    """Round-to-nearest-even to bf16, kept in fp32; a to(bf16).to(f32) pair is folded away."""
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _add_gated_kernel(routed_ptr, shared_ptr, gate_ptr, stride_r, stride_s, stride_g, hidden,
                      BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < hidden
    gate = tl.load(gate_ptr + row * stride_g).to(tl.float32)
    scale = _round_bf16(1.0 / (1.0 + tl.exp(-gate)))
    routed = tl.load(routed_ptr + row * stride_r + offs, mask=mask, other=0.0).to(tl.float32)
    shared = tl.load(shared_ptr + row * stride_s + offs, mask=mask, other=0.0).to(tl.float32)
    gated = _round_bf16(shared * scale)
    tl.store(routed_ptr + row * stride_r + offs, (routed + gated).to(routed_ptr.dtype.element_ty), mask=mask)


def add_gated_supports(routed: torch.Tensor) -> bool:
    """The fused combine reproduces the bf16 rounding chain only; other dtypes keep the torch ops."""
    return routed.is_cuda and routed.dtype == torch.bfloat16


def add_gated_(routed: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """In place: ``routed += shared * sigmoid(gate)`` for bf16 ``routed``/``shared`` [M, H] and
    ``gate`` [M, 1]; sigmoid, product and sum each round to bf16, as the separate ops did."""
    rows, hidden = routed.shape
    assert routed.dtype == torch.bfloat16, f"add_gated_ rounds as bf16 ops do; got {routed.dtype}"
    assert shared.shape == routed.shape and gate.shape == (rows, 1), (routed.shape, shared.shape, gate.shape)
    assert routed.stride(1) == 1 and shared.stride(1) == 1, "add_gated_ needs unit-stride rows"
    block = min(triton.next_power_of_2(hidden), 1024)
    _add_gated_kernel[(rows, triton.cdiv(hidden, block))](
        routed, shared, gate, routed.stride(0), shared.stride(0), gate.stride(0), hidden,
        BLOCK=block, num_warps=4,
    )
    return routed
