"""ggml's q8_1 activation blocks written by the kernel that produces the activation.

A ggml vector GEMV reads its input as q8_1 blocks (fp16 scale, fp16 sum, 32 int8). A producer that
already holds its output tile stores those blocks too, so the GEMV skips its own quantize launch.
The arithmetic is ggml-cuda's ``quantize_q8_1`` exactly, so the GEMV result is unchanged: ggml is
built with ``-use_fast_math`` (approximate, flush-to-zero division and products), and its block
sum is a 32-lane xor butterfly, reproduced here as pairwise halves.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

QK8_1 = tl.constexpr(32)
BLOCK_BYTES = tl.constexpr(36)  # half2 ds, then 32 int8


def q8_1_rows(rows: int, k: int, device: torch.device) -> torch.Tensor:
    """An uninitialized ``[rows, row bytes]`` buffer in ``quantize_q8_1``'s padded row layout."""
    from bigrabbit.kernel import ggml

    return torch.empty(rows, ggml.q8_1_row_bytes(k), dtype=torch.uint8, device=device)


@triton.jit
def _div(a, b):
    return tl.inline_asm_elementwise("div.approx.ftz.f32 $0, $1, $2;", "=r,r,r", [a, b],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _mul(a, b):
    # a separate rounding, as in ggml, never contracted into the following add
    return tl.inline_asm_elementwise("mul.rn.ftz.f32 $0, $1, $2;", "=r,r,r", [a, b],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def store_q8_1(q_ptr, blocks, x, valid, NB: tl.constexpr):
    """Store ``NB`` q8_1 blocks of the ``32 * NB`` values ``x`` (fp32, already rounded to the
    activation dtype) as blocks ``blocks [NB]`` counted from ``q_ptr``; ``valid [NB]`` masks
    whole blocks."""
    v = tl.reshape(x, [NB, QK8_1])
    amax = tl.max(tl.abs(v), axis=1)
    d = _div(amax, tl.full([NB], 127.0, tl.float32))
    q = tl.where(amax[:, None] == 0.0, 0.0, libdevice.round(_div(v, tl.broadcast_to(d[:, None], [NB, QK8_1]))))
    s = _mul(tl.broadcast_to(d[:, None], [NB, QK8_1]), q)
    s = tl.sum(tl.reshape(s, [NB, 2, 16]), axis=1)
    s = tl.sum(tl.reshape(s, [NB, 2, 8]), axis=1)
    s = tl.sum(tl.reshape(s, [NB, 2, 4]), axis=1)
    s = tl.sum(tl.reshape(s, [NB, 2, 2]), axis=1)
    s = tl.sum(tl.reshape(s, [NB, 2, 1]), axis=1)
    s = tl.reshape(s, [NB])
    block = q_ptr + blocks * BLOCK_BYTES
    ds = block.to(tl.pointer_type(tl.float16))
    tl.store(ds, d.to(tl.float16), mask=valid)
    tl.store(ds + 1, s.to(tl.float16), mask=valid)
    qs = (block[:, None] + 4 + tl.arange(0, QK8_1)[None, :]).to(tl.pointer_type(tl.int8))
    tl.store(qs, q.to(tl.int8), mask=valid[:, None])


__all__ = ["QK8_1", "q8_1_rows", "store_q8_1"]
