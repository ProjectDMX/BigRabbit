"""Pure GPU-memory budget policy shared by startup auto-sizing and runtime rebuild.

No torch/GPU side effects: every function here is integer/byte arithmetic over already-
measured quantities, so it is unit-testable without a device.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable

from bigrabbit.utils import div_ceil

if TYPE_CHECKING:
    import torch


def expert_cache_bytes(sources: dict[str, "list[torch.Tensor]"], pool_of_layer, floor: int,
                       block: int = 1) -> Callable[[int], int]:
    """``slots -> bytes`` of an expert cache that many slots large, split into pools the way
    the cache splits them (``split_slots``). A pool's layers share one row size, and a pool of
    few wide layers may first take ``floor`` slots, more than its share of the layers: pricing
    every slot at the mean row size would undercount it. One pool: the same price.
    ``block`` rounds each pool's bank up to whole blocks, as a shared runtime maps them."""
    from bigrabbit.moe.pool_policy import split_slots

    pools = (list(pool_of_layer) if pool_of_layer is not None
             else [0] * len(next(iter(sources.values()))))
    first = {}
    for layer, p in enumerate(pools):
        first.setdefault(p, layer)
    rows = [[t[first[p]][0].numel() * t[first[p]].element_size() for t in sources.values()]
            for p in range(len(first))]
    layers = [pools.count(p) for p in range(len(first))]
    return lambda slots: sum(div_ceil(n * row, block) * block
                             for n, bank in zip(split_slots(slots, layers, floor), rows)
                             for row in bank)


def net_cache_budget_bytes(
    memory_ratio: float, baseline_free: int, weights_bytes: int, fixed_cache_size: int
) -> int:
    """Net GPU bytes available for the MoE + KV pools: ``memory_ratio`` of the pre-model
    baseline minus weights and fixed (non-paged) cache. The ``(1-memory_ratio)`` remainder
    is the CUDA-graph/activation headroom. Single source of truth for startup auto-sizing
    and the runtime-rebuild fit check."""
    return int(memory_ratio * baseline_free) - weights_bytes - fixed_cache_size


def prefill_release_blocks(estimated: float, measured: float | None, available: int,
                           granularity: int, *, wave: bool) -> int:
    """Blocks needed for the requested tile. An OOM gives no measured lower bound."""
    target = estimated if measured is None else max(estimated, measured)
    shortfall = max(0, math.ceil(target - available))
    if wave:  # Only 15/16 of returned memory counts towards _wave_room.
        shortfall = div_ceil(shortfall * 16, 15)
    return div_ceil(shortfall, granularity)


def max_pages(need: Callable[[int], int], budget: int) -> int:
    """Largest page count whose monotone byte cost ``need`` fits ``budget`` (0 if none)."""
    low, high = 0, 1
    while need(high) <= budget:
        low, high = high, 2 * high
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (mid, high) if need(mid) <= budget else (low, mid)
    return low
