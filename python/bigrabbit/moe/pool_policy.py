"""How the expert slot cache splits into pools when layers store experts in different layouts."""

from __future__ import annotations

from typing import Hashable, Sequence

import numpy as np

_ORDERS: dict[tuple[tuple[int, ...], int], np.ndarray] = {}


def split_slots(total: int, layers: Sequence[int], floor: int) -> list[int]:
    """Slots of each pool out of ``total``: a pool below ``floor`` first, then the pool with the
    fewest slots per layer. Slots are handed out one at a time in a fixed order, so a larger
    total never gives a pool fewer slots: owned, lent and recalled slots split consistently."""
    if len(layers) == 1:
        return [total]
    return np.bincount(_order(tuple(layers), floor, total)[:total], minlength=len(layers)).tolist()


def _order(layers: tuple[int, ...], floor: int, total: int) -> np.ndarray:
    """Pool of each handed-out slot, in hand-out order, at least ``total`` long. Pool p's k-th
    slot (from 0) goes out with the key (k >= floor, k / layers[p], p); a pool's keys only grow,
    so the order is all keys sorted. Sorted once per (layers, floor) and cached: a loan's sizing
    splits dozens of totals, and handing slots out one at a time cost ~3 ms a call."""
    order = _ORDERS.get((layers, floor))
    if order is None or len(order) < total:
        n = max(total, 2 * (0 if order is None else len(order)), 1)
        k = np.arange(n, dtype=np.float64)
        pool = np.repeat(np.arange(len(layers)), n)
        ratio = np.concatenate([k / count for count in layers])
        order = pool[np.lexsort((pool, ratio, np.tile(k >= floor, len(layers))))][:n]
        _ORDERS[(layers, floor)] = order
    return order


def plan_pools(layouts: Sequence[Hashable], slot_bytes: dict[Hashable, int], min_slots: int,
               budget_bytes: int) -> list[int]:
    """Pool of each layer. A layout (the bank row shapes a layer stores experts in) gets its own
    pool iff its layers' share of the expert budget holds ``min_slots`` of its slots. The other
    layouts either join the nearest wider standing pool, or, if no wider layout stands, the widest
    narrower one (whose rows then widen to them), or share one pool of their own holding exactly
    ``min_slots``: whichever leaves the layout with the most layers more slots per layer.
    Pools are numbered widest first."""
    counts = {g: list(layouts).count(g) for g in dict.fromkeys(layouts)}
    order = sorted(counts, key=lambda g: -slot_bytes[g])
    stands = [g for g in order
              if budget_bytes * counts[g] >= min_slots * slot_bytes[g] * len(layouts)]
    if not stands:
        return [0] * len(layouts)
    pool_of = {g: i for i, g in enumerate(stands)}
    rest = [g for g in order if g not in pool_of]
    for g in rest:
        wider = [s for s in stands if slot_bytes[s] >= slot_bytes[g]]
        pool_of[g] = pool_of[wider[-1] if wider else stands[0]]
    if rest and max(counts, key=counts.get) in stands:
        # slots per layer when every pool gets the same per layer; a pool is as wide as its widest
        width = {p: max(slot_bytes[g] for g in counts if pool_of[g] == p) for p in pool_of.values()}
        merged = budget_bytes / sum(counts[g] * width[pool_of[g]] for g in counts)
        split = ((budget_bytes - min_slots * max(slot_bytes[g] for g in rest))
                 / sum(counts[g] * slot_bytes[g] for g in stands))
        if split > merged and all(split * counts[g] >= min_slots for g in stands):
            pools = sorted([[g] for g in stands] + [rest], key=lambda p: -max(slot_bytes[g] for g in p))
            pool_of = {g: i for i, p in enumerate(pools) for g in p}
    return [pool_of[g] for g in layouts]
