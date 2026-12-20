"""CPU future-aware lower bound with relaxed post-call bypass.

Reads observe the cache at call start. After all reads finish, residency may
change among previous residents and current selections; selected misses may be
bypassed. No unrequested prefetch is allowed. Engine constraints on in-flight
pins and admissions are relaxed by this counterfactual.
"""

from collections import defaultdict, deque
from heapq import heapify, heappop, heappush


def opt_counts(calls, num_experts, pool_of_layer, pool_sizes):
    """Count start-of-call misses and post-call admissions from empty pools.

    ``calls`` contains ``(layer_id, flat_expert_ids)`` pairs. Expert IDs are
    logical IDs in ``[0, num_experts)`` with ``-1`` padding. Arrays or CPU tensors
    may supply ``tolist()``. Each pool has fixed capacity in expert slots.

    After each call, retain the nearest-next-use owners from the old cache plus
    current selections, up to capacity. Discard owners with no future use;
    ties retain lower flat owner ID. Loads count selected misses retained after
    this decision and can therefore differ from misses.

    Call indices and round numbers start at zero; round ``end_call`` is
    inclusive. A complete round is a contiguous ordered layer cycle 0..L-1.
    Partial cycles contribute to total counts but have no round entry.
    """
    selected_calls = []
    future = defaultdict(deque)
    for call_index, (layer, raw_ids) in enumerate(calls):
        layer = int(layer)
        raw_ids = raw_ids.tolist() if hasattr(raw_ids, "tolist") else raw_ids
        experts = sorted({int(expert) for expert in raw_ids if int(expert) >= 0})
        selected = tuple(layer * num_experts + expert for expert in experts)
        selected_calls.append((layer, pool_of_layer[layer], selected))
        for owner in selected:
            future[owner].append(call_index)

    caches = [set() for _ in pool_sizes]
    victim_heaps = [[] for _ in pool_sizes]
    call_counts = []
    round_counts = []
    round_start = None
    round_expected = 0
    round_misses = round_loads = 0
    total_misses = total_loads = 0
    horizon = len(selected_calls)
    num_layers = len(pool_of_layer)

    def next_use(owner):
        return future[owner][0] if future[owner] else horizon

    for call_index, (layer, pool_id, selected) in enumerate(selected_calls):
        cache = caches[pool_id]
        heap = victim_heaps[pool_id]
        capacity = pool_sizes[pool_id]
        missing = [owner for owner in selected if owner not in cache]
        for owner in selected:
            future[owner].popleft()
            if future[owner]:
                cache.add(owner)
                heappush(heap, (-next_use(owner), -owner))
            else:
                cache.discard(owner)

        while len(cache) > capacity:
            negative_next, negative_owner = heappop(heap)
            owner = -negative_owner
            if owner in cache and -negative_next == next_use(owner):
                cache.remove(owner)
        if len(heap) > 2 * capacity:
            heap[:] = [(-next_use(owner), -owner) for owner in cache]
            heapify(heap)

        misses = len(missing)
        loads = sum(owner in cache for owner in missing)
        total_misses += misses
        total_loads += loads
        call_counts.append(
            {"call": call_index, "layer": layer, "pool": pool_id,
             "misses": misses, "loads": loads}
        )

        if layer == 0:
            round_start = call_index
            round_expected = 0
            round_misses = round_loads = 0
        if round_start is not None:
            if layer != round_expected:
                round_start = None
            else:
                round_misses += misses
                round_loads += loads
                round_expected += 1
                if round_expected == num_layers:
                    round_counts.append(
                        {"round": len(round_counts), "start_call": round_start,
                         "end_call": call_index, "misses": round_misses,
                         "loads": round_loads}
                    )
                    round_start = None

    return {
        "calls": call_counts,
        "rounds": round_counts,
        "misses": total_misses,
        "loads": total_loads,
    }
