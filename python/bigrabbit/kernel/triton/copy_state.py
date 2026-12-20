"""Copy selected state slots without materializing a batch of all layers' states."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_state_slots(states, src, dst, layer_stride: tl.constexpr, slot_stride: tl.constexpr,
                      width: tl.constexpr, BLOCK: tl.constexpr):
    row, layer = tl.program_id(1), tl.program_id(2)
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    source = tl.load(src + row).to(tl.int64)
    target = tl.load(dst + row).to(tl.int64)
    base = states + layer * layer_stride + offsets
    values = tl.load(base + source * slot_stride, offsets < width)
    tl.store(base + target * slot_stride, values, offsets < width)


def copy_state_slots(states: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> None:
    """Copy ``states[:, src]`` into ``states[:, dst]`` in place. States are CUDA
    ``[layers, slots, ...]`` with contiguous trailing dimensions and either slot-major or
    layer-major storage. Source and destination slots are disjoint; destinations are unique.
    ``src`` and ``dst`` are equal-length, nonempty contiguous CUDA integer vectors.
    """
    width = math.prod(states.shape[2:])
    _copy_state_slots[(triton.cdiv(width, 1024), src.numel(), states.shape[0])](
        states, src, dst, states.stride(0), states.stride(1), width, BLOCK=1024)
