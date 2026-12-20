"""Selected chunk boundaries written in the recurrent state pool's precision."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class RecurrentCheckpoints:
    """Write the state before each packed token offset to its destination slot.

    The request offsets partition the token offsets and slots by sequence. Token
    offsets count from the start of the packed input, on interior chunk boundaries
    of the corresponding sequence. Each slot has the final state's contiguous
    head layout. The spacing between slots may include other layers.
    """

    states: torch.Tensor
    request_offsets: torch.Tensor
    token_offsets: torch.Tensor
    slots: torch.Tensor


def checkpoint_args(checkpoints: RecurrentCheckpoints | None):
    if checkpoints is None:
        return None, None, None, None, 0
    return (checkpoints.states, checkpoints.request_offsets, checkpoints.token_offsets,
            checkpoints.slots, checkpoints.states.stride(0))


@triton.jit
def _store_tile(ptr, tile, i_v, k_start: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                BV: tl.constexpr, V_FIRST: tl.constexpr):
    v = i_v * BV + tl.arange(0, BV)
    k = k_start + tl.arange(0, 64)
    if V_FIRST:
        tl.store(ptr + v[:, None] * K + k[None, :], tile, (v[:, None] < V) & (k[None, :] < K))
    else:
        tl.store(ptr + k[:, None] * V + v[None, :], tile, (k[:, None] < K) & (v[None, :] < V))


@triton.jit
def store_state(ptr, i_v, h1, h2, h3, h4, K: tl.constexpr, V: tl.constexpr,
                BV: tl.constexpr, V_FIRST: tl.constexpr):
    _store_tile(ptr, h1, i_v, 0, K, V, BV, V_FIRST)
    if K > 64:
        _store_tile(ptr, h2, i_v, 64, K, V, BV, V_FIRST)
    if K > 128:
        _store_tile(ptr, h3, i_v, 128, K, V, BV, V_FIRST)
    if K > 192:
        _store_tile(ptr, h4, i_v, 192, K, V, BV, V_FIRST)


@triton.jit
def store_checkpoints(pool, request_offsets, token_offsets, slots, slot_stride, request,
                      token, head, i_v, h1, h2, h3, h4, K: tl.constexpr, V: tl.constexpr,
                      BV: tl.constexpr, V_FIRST: tl.constexpr):
    if pool is not None:
        first = tl.load(request_offsets + request)
        end = tl.load(request_offsets + request + 1)
        for entry in range(first, end):
            if tl.load(token_offsets + entry) == token:
                slot = tl.load(slots + entry).to(tl.int64)
                store_state(pool + slot * slot_stride + head * K * V, i_v, h1, h2, h3, h4,
                            K, V, BV, V_FIRST)
