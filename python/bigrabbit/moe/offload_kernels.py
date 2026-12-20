from __future__ import annotations

import os
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from flashlib.kernels.slot_cache import lru_ensure

# Hybrid backend: which of a step's missing experts to fetch (when capped below the miss
# count). "recency" (default) fetches the experts most-recently active before this step
# (LRU on the expert -> prioritizes recurring misses, lowering the steady miss rate);
# "lowest_id" fetches the smallest expert ids (the original, routing-blind heuristic).
_HYBRID_FETCH_BY_RECENCY = (
    os.getenv("BIGRABBIT_HYBRID_FETCH", "recency").strip().lower() != "lowest_id"
)

# Hybrid backend: a CPU-computed miss is admitted for the next step only if the expert was
# also active in this many preceding forwards.
_ADMIT_FORWARDS = 16
_CACHE_HALF_LIFE = 16


def ensure_experts(
    cache, layer_id: int, expert_ids: torch.Tensor, *, layer_distance: bool = False
) -> None:
    """Admit distinct routed experts once, then rewrite every route to its slot."""
    prefill = not layer_distance and cache._prefill_wave_active
    id_of_slot, usage, cache_size = cache.pool_state(layer_id)
    if not expert_ids.is_cuda:
        if prefill:
            cache._ensure_resident_layer_cpu(
                layer_id, expert_ids, cache.evict_slots, cache.src_indices, cache.num_indices
            )
            return
        lru_ensure(
            expert_ids,
            cache.slot_for_id.view(-1),
            id_of_slot,
            usage,
            cache.step,
            expert_ids,
            cache.src_indices,
            cache.evict_slots,
            cache.num_indices,
            stats=cache.lru_stats[layer_id] if cache.collect_stats else None,
            id_base=layer_id * cache.num_experts,
        )
        return
    block_e = triton.next_power_of_2(cache.num_experts)
    block_c = triton.next_power_of_2(cache_size)
    pool_layers = cache._pool_layers[cache.pool_of_layer[layer_id]]
    _ensure_experts_kernel[(1,)](
        expert_ids,
        expert_ids,
        cache.slot_for_id,
        id_of_slot,
        usage,
        cache.step,
        cache.evict_slots,
        cache.src_indices,
        cache.num_indices,
        cache.lru_stats[layer_id],
        layer_id,
        layer_id,
        0,
        0,
        expert_ids.numel(),
        cache.expert_count,
        cache._prefill_wave_owned[cache.pool_offsets[cache.pool_of_layer[layer_id]]:],
        cache._prefill_wave_limits[cache.pool_of_layer[layer_id]],
        cache._usable_device[cache.pool_of_layer[layer_id]:cache.pool_of_layer[layer_id] + 1],
        num_layers=cache.num_layers,
        pool_layers=pool_layers,
        num_experts=cache.num_experts,
        cache_size=cache_size,
        BLOCK_E=block_e,
        BLOCK_C=block_c,
        COLLECT_STATS=cache.collect_stats,
        PROTECT_ID_RANGE=False,
        ZERO_DISTANCE_IS_FULL_CYCLE=True,
        FULL_LAYER_QUERY=False,
        LAYER_DISTANCE=layer_distance and expert_ids.numel() * pool_layers > cache_size,
        PREFILL=prefill,
        FREQUENCY=cache.cache_policy == "lrfu",
        num_warps=8 if block_c >= 2048 else 4,
    )


def ensure_resident_experts(
    cache,
    layer_id: int,
    protected_start_layer: int,
    protected_end_layer: int,
    expert_ids: torch.Tensor,
    out_indices: torch.Tensor,
    evict_slots: torch.Tensor,
    src_indices: torch.Tensor,
    num_indices: torch.Tensor,
) -> None:
    """Admit one resident layer under the prefill rule (see ``_ExpertGroup``).

    The caller owns all tensors and supplies a protected resident-layer range, so
    this launch neither allocates nor exposes cache slots outside the cache module.
    """

    id_of_slot, usage, cache_size = cache.pool_state(layer_id)
    block_e = triton.next_power_of_2(cache.num_experts)
    block_c = triton.next_power_of_2(cache_size)
    _ensure_experts_kernel[(1,)](
        expert_ids,
        out_indices,
        cache.slot_for_id,
        id_of_slot,
        usage,
        cache.step,
        evict_slots,
        src_indices,
        num_indices,
        cache.joint_prefill_lru_stats[layer_id],
        layer_id,
        0,  # next_layer: only the decode distance rule reads it
        protected_start_layer * cache.num_experts,
        protected_end_layer * cache.num_experts,
        expert_ids.numel(),
        cache.expert_count,
        cache._prefill_wave_owned[cache.pool_offsets[cache.pool_of_layer[layer_id]]:],
        cache._prefill_wave_limits[cache.pool_of_layer[layer_id]],
        cache._usable_device[cache.pool_of_layer[layer_id]:cache.pool_of_layer[layer_id] + 1],
        num_layers=cache.num_layers,
        pool_layers=cache._pool_layers[cache.pool_of_layer[layer_id]],
        num_experts=cache.num_experts,
        cache_size=cache_size,
        BLOCK_E=block_e,
        BLOCK_C=block_c,
        COLLECT_STATS=True,
        PROTECT_ID_RANGE=True,
        ZERO_DISTANCE_IS_FULL_CYCLE=False,
        FULL_LAYER_QUERY=True,
        LAYER_DISTANCE=True,
        PREFILL=True,
        FREQUENCY=cache.cache_policy == "lrfu",
        num_warps=8 if block_c >= 2048 else 4,
    )


class HybridRoutes(NamedTuple):
    """One layer's routes split between the GPU and the CPU, each [bs, top_k]."""

    gpu_slots: torch.Tensor  # cache slot of each route; a CPU route is -1, or 0 with clamp
    gpu_w: torch.Tensor  # router weights, 0 for a CPU route
    cpu_ids: torch.Tensor  # expert ids, -1 for a GPU route


def ensure_experts_hybrid(
    cache,
    layer_id: int,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
    clamp: bool = False,
    ring: tuple | None = None,
    fetch_all: bool = False,
    wait=None,
) -> HybridRoutes:
    """Capped-fetch variant of ``ensure_experts`` (hybrid backend).

    Only some missing experts receive a slot and a copy plan.
    The layer pool's hybrid costs (µs: c_pcie, t_pcie, c_cpu, t_cpu)
    pick how many, else at most ``cache.hybrid_max_fetch``. The other misses are computed
    on the CPU; admission follows the selected policy within the copy budget
    (``cache.admit_*``). ``num_indices`` = fetch count (copy_missing); ``num_missing_full``
    = miss count (stats).

    The same launch splits the routes: ``expert_ids`` becomes the GPU slots in place, and
    ``clamp`` gives CPU routes slot 0 instead of -1 for GEMM kernels that read every slot.
    With ``ring`` from ``CpuMoeExecutor.kernel_submit``, the same kernel also dispatches
    CPU work, including small activation transfers, only when needed."""
    frequency = cache.cache_policy == "lrfu"
    cache._hybrid_round_pending = True
    weights = weights.contiguous()
    routes = HybridRoutes(expert_ids, torch.empty_like(weights), torch.empty_like(expert_ids))
    id_of_slot, usage, cache_size = cache.pool_state(layer_id)
    pool = cache.pool_of_layer[layer_id]
    index = cache.cost_of_layer[layer_id]
    costs = None if fetch_all else cache._costs(index)
    block_c = triton.next_power_of_2(cache_size)
    warps = 16 if frequency and block_c >= 8192 else 8 if block_c >= 2048 else 4
    _ensure_experts_hybrid_kernel[(1,)](
        expert_ids,
        cache.slot_for_id,
        id_of_slot,
        usage,
        cache.step,
        cache.active_mask,
        cache.evict_slots,
        cache.src_indices,
        cache.num_indices,
        cache.num_missing_full,
        cache.expert_recency,
        cache.hybrid_round,
        cache.expert_count,
        cache.decode_freq,
        cache.admit_in_flight[cache.pool_offsets[pool]:],
        cache.evicted_at,
        cache._usable_device[pool:pool + 1],
        weights,
        routes.cpu_ids,
        routes.gpu_w,
        *(ring or (expert_ids,) * 5 + (None, None)),
        ring[5].numel() if ring and ring[5] is not None else 0,
        wait,
        cache.admit_slots,
        cache.admit_src,
        cache.admit_num,
        # Unused pointers still need a tensor; STATS keeps the kernel off them.
        *(cache.hybrid_stats if cache.collect_stats else (expert_ids,) * 2),
        weights if cache._row_cost is None else cache._row_cost[index],
        layer_id,
        expert_ids.numel(),
        cache.num_experts if fetch_all else int(cache.hybrid_max_fetch),
        # Without costs the admissions are not capped.
        *(costs or (0.0, 1.0, 0.0, 1.0)),
        cache.fetch_contention,
        cache.cpu_contention,
        cache.num_layers,
        cache.num_experts,
        BLOCK_E=triton.next_power_of_2(cache.num_experts),
        MIN_LOG_C=(triton.next_power_of_2(cache._pool_floor)).bit_length() - 1,
        MAX_LOG_C=block_c.bit_length() - 1,
        BLOCK_R=32 * warps,
        BLOCK_F=triton.next_power_of_2(cache.num_experts + 1),
        capacity=cache_size,
        BY_RECENCY=_HYBRID_FETCH_BY_RECENCY,
        CLAMP=clamp,
        COST=costs is not None,
        ROW_COST=costs is not None and cache._row_cost is not None,
        ADMIT_FORWARDS=_ADMIT_FORWARDS,
        FREQUENCY=cache.cache_policy == "lrfu",
        STATS=cache.collect_stats,
        RING=ring is not None,
        num_warps=warps,
    )
    return routes


def finish_hybrid_round(cache) -> None:
    total = cache.num_layers * cache.num_experts
    _finish_hybrid_round_kernel[(triton.cdiv(max(total, cache.cache_size), 256),)](
        cache.expert_count, cache.admit_in_flight, cache.hybrid_round,
        total, cache.cache_size,
        DECAY=2.0 ** (-1.0 / _CACHE_HALF_LIFE), BLOCK=256,
    )


def release_prefill_wave(cache) -> None:
    for pool, (offset, capacity) in enumerate(zip(cache.pool_offsets, cache.pool_sizes)):
        _release_prefill_wave_kernel[(triton.cdiv(capacity, 256),)](
            cache.slot_for_id, cache.id_of_slot[offset:], cache.usage[offset:],
            cache.admit_in_flight[offset:], cache._prefill_wave_owned[offset:],
            cache._usable_device[pool:pool + 1], capacity, BLOCK=256,
        )


@triton.jit(
    do_not_specialize=["capacity"],
    do_not_specialize_on_alignment=["owner_ptr", "usage_ptr", "pending_ptr", "owned_ptr", "usable_ptr"],
)
def _release_prefill_wave_kernel(slot_ptr, owner_ptr, usage_ptr, pending_ptr, owned_ptr,
                                 usable_ptr, capacity, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = off < capacity
    owned = tl.load(owned_ptr + off, mask=valid, other=False)
    owner = tl.load(owner_ptr + off, mask=owned, other=-1)
    tl.store(slot_ptr + owner, -1, mask=owned & (owner >= 0))
    tl.store(owner_ptr + off, -1, mask=owned)
    tl.store(usage_ptr + off, 0, mask=owned & (off < tl.load(usable_ptr)))
    tl.store(pending_ptr + off, False, mask=owned)
    tl.store(owned_ptr + off, False, mask=valid)


@triton.jit(do_not_specialize=["slots"])
def _finish_hybrid_round_kernel(count_ptr, pending_ptr, round_ptr, total, slots,
                                DECAY: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(count_ptr + off, mask=off < total, other=0.0)
    tl.store(count_ptr + off, count * DECAY, mask=off < total)
    tl.store(pending_ptr + off, False, mask=off < slots)
    if tl.program_id(0) == 0:
        tl.store(round_ptr, tl.load(round_ptr) + 1)


def materialize_layer(cache, layer_id: int) -> None:
    _materialize_layer_gpu(cache, layer_id)


@triton.jit
def _add_expert_uses(count_ptr, active, off, mask):
    mask &= active
    count = tl.load(count_ptr + off, mask=mask, other=0.0)
    count += active.to(tl.float32)
    tl.store(count_ptr + off, count, mask=mask)
    return count


@triton.jit(do_not_specialize=["n"])
def _count_routes_kernel(ids_ptr, freq_ptr, count_ptr, recency_ptr, round_ptr, n,
                         num_experts: tl.constexpr, COUNT_USES: tl.constexpr, BLOCK_E: tl.constexpr):
    off_e = tl.arange(0, BLOCK_E)
    active = tl.full((BLOCK_E,), False, tl.int1)
    for start in tl.range(0, n, BLOCK_E):
        expert = tl.load(ids_ptr + start + off_e, mask=start + off_e < n, other=-1)
        valid = (expert >= 0) & (expert < num_experts)
        tl.atomic_add(freq_ptr + expert, 1, mask=valid, sem="relaxed")
        if COUNT_USES:
            active |= tl.histogram(expert, num_bins=BLOCK_E, mask=valid) > 0
    if COUNT_USES:
        _add_expert_uses(count_ptr, active, off_e, off_e < num_experts)
        tl.store(recency_ptr + off_e, tl.load(round_ptr), mask=active & (off_e < num_experts))


def count_routes(cache, layer_id: int, expert_ids: torch.Tensor, record_use: bool = False) -> None:
    """Count token routes and, for resident decode, distinct cache-policy uses."""
    ids = expert_ids.reshape(-1)
    _count_routes_kernel[(1,)](
        ids, cache.decode_freq[layer_id], cache.expert_count[layer_id],
        cache.expert_recency[layer_id], cache.hybrid_round, ids.numel(),
        num_experts=cache.num_experts, COUNT_USES=record_use,
        BLOCK_E=triton.next_power_of_2(cache.num_experts),
    )


def reset_cache(cache) -> None:
    _reset_cache_gpu(cache)


def _materialize_layer_gpu(cache, layer_id: int) -> None:
    id_of_slot, usage, cache_size = cache.pool_state(layer_id)
    block = triton.next_power_of_2(max(cache.num_experts, cache_size))
    _materialize_layer_kernel[(1,)](
        cache.slot_for_id,
        id_of_slot,
        usage,
        cache.step,
        cache.evict_slots,
        cache.src_indices,
        cache.num_indices,
        layer_id,
        cache.num_experts,
        cache_size,
        BLOCK=block,
    )


def _reset_cache_gpu(cache) -> None:
    block = 256
    total_ids = cache.num_layers * cache.num_experts
    grid = (triton.cdiv(max(total_ids, cache.cache_size), block),)
    _reset_cache_kernel[grid](
        cache.slot_for_id,
        cache.id_of_slot,
        cache.usage,
        cache.step,
        cache.active_mask,
        cache.num_indices,
        total_ids,
        cache.num_experts,
        cache.cache_size,
        BLOCK=block,
    )


@triton.jit(do_not_specialize=["cache_size"])
def _reset_cache_kernel(
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    active_mask_ptr,
    num_indices_ptr,
    total_ids: tl.constexpr,
    num_experts: tl.constexpr,
    cache_size,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(slot_for_id_ptr + off, -1, mask=off < total_ids)
    tl.store(id_of_slot_ptr + off, -1, mask=off < cache_size)
    tl.store(usage_ptr + off, 0, mask=off < cache_size)
    tl.store(active_mask_ptr + off, 0, mask=off < num_experts)
    if tl.program_id(0) == 0:
        tl.store(step_ptr, 0)
        tl.store(num_indices_ptr, 0)


@triton.jit
def _select_layer_victim(owner, usage, eligible, off_c, next_layer,
                         num_layers: tl.constexpr, num_experts: tl.constexpr,
                         ZERO_FULL: tl.constexpr):
    usage_max: tl.constexpr = 9223372036854775807
    empty = eligible & (owner < 0)
    has_empty = tl.sum(empty.to(tl.int32)) > 0
    distance = owner // num_experts - next_layer
    if ZERO_FULL:
        distance = tl.where(distance <= 0, distance + num_layers, distance)
    else:
        distance = tl.where(distance < 0, distance + num_layers, distance)
    farthest = tl.max(tl.where(eligible & (owner >= 0), distance, -1), axis=0)
    primary = tl.where(has_empty, empty, eligible & (owner >= 0) & (distance == farthest))
    candidate_usage = tl.where(primary, tl.where(has_empty, 0, usage), usage_max)
    oldest = tl.min(candidate_usage, axis=0)
    slot_key = tl.where(primary & (candidate_usage == oldest), off_c, off_c.shape[0])
    victim = tl.argmin(slot_key, axis=0).to(tl.int32)
    return victim, tl.sum(tl.where(off_c == victim, owner, 0))


@triton.jit(
    do_not_specialize=[
        "layer_id",
        "next_layer",
        "protected_id_start",
        "protected_id_end",
        "num_active",
        "wave_limit",
        "cache_size",
    ],
    do_not_specialize_on_alignment=[
        "num_indices_ptr", "stats_ptr", "usable_ptr", "id_of_slot_ptr", "usage_ptr", "wave_owned_ptr",
    ],
)
def _ensure_experts_kernel(
    expert_ids_ptr,
    out_indices_ptr,
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    evict_slots_ptr,
    src_indices_ptr,
    num_indices_ptr,
    stats_ptr,
    layer_id,
    next_layer,
    protected_id_start,
    protected_id_end,
    num_active,
    expert_count_ptr,
    wave_owned_ptr,
    wave_limit,
    usable_ptr,
    num_layers: tl.constexpr,
    pool_layers: tl.constexpr,
    num_experts: tl.constexpr,
    cache_size,
    BLOCK_E: tl.constexpr,
    BLOCK_C: tl.constexpr,
    COLLECT_STATS: tl.constexpr,
    PROTECT_ID_RANGE: tl.constexpr,
    ZERO_DISTANCE_IS_FULL_CYCLE: tl.constexpr,
    FULL_LAYER_QUERY: tl.constexpr,
    LAYER_DISTANCE: tl.constexpr,
    PREFILL: tl.constexpr,
    FREQUENCY: tl.constexpr,
):
    """One-launch admission under the prefill, layer-distance or LRU rule.

    PREFILL (resident groups and overlap prefill): a miss takes an empty slot, then a page
    the wave already borrowed, then, while the wave may borrow more, the coldest page (oldest
    use, or fewest routes under FREQUENCY); next_layer is not read.
    Layer distance (decode): evicts the page whose layer runs furthest after next_layer;
    distance zero counts as a full cycle when ZERO_DISTANCE_IS_FULL_CYCLE, because the current
    layer's non-query experts have just missed their turn.
    """
    usage_max: tl.constexpr = 9223372036854775807
    base = layer_id * num_experts
    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)

    # Build a distinct active set in the fixed expert domain.  This avoids a KxK
    # dedup matrix while accepting arbitrary routed-query length K.
    off_e = tl.arange(0, BLOCK_E)
    expert_lane = off_e < num_experts
    if FULL_LAYER_QUERY:
        active = expert_lane
        use_distance = LAYER_DISTANCE
    else:
        active = tl.zeros((BLOCK_E,), dtype=tl.int1)
        routes = 0
        for start in tl.range(0, num_active, BLOCK_E):
            expert = tl.load(
                expert_ids_ptr + start + off_e,
                mask=start + off_e < num_active,
                other=-1,
            )
            # Graph padding rows carry -1 and must not join the query.
            valid = (start + off_e < num_active) & (expert >= 0)
            routes += tl.sum(valid.to(tl.int32))
            active = active | (tl.histogram(expert, BLOCK_E, mask=valid) > 0)
        active = active & expert_lane
        use_distance = LAYER_DISTANCE and routes * pool_layers > cache_size

    slot = tl.load(
        slot_for_id_ptr + base + off_e, mask=expert_lane, other=-1
    )
    hit = active & (slot >= 0)
    missing = active & (slot < 0)
    missing_rank = tl.cumsum(missing.to(tl.int32)) - 1
    num_missing = tl.sum(missing.to(tl.int32))
    tl.store(num_indices_ptr, num_missing.to(tl.int64))

    # A hard-pinned hit remains pinned.  Ordinary hits receive this call's epoch.
    hit_usage = tl.load(usage_ptr + slot, mask=hit, other=usage_max)
    tl.store(usage_ptr + slot, step, mask=hit & (hit_usage != usage_max))

    if num_missing > 0:
        off_c = tl.arange(0, BLOCK_C)
        cache_lane = off_c < cache_size
        if PREFILL:
            usable = tl.load(usable_ptr)
            cache_lane &= off_c < usable
            wave_limit = tl.minimum(wave_limit, usable)
        owner = tl.load(id_of_slot_ptr + off_c, mask=cache_lane, other=-1)
        usage = tl.load(
            usage_ptr + off_c, mask=cache_lane, other=usage_max
        ).to(tl.int64)

        # Hits from this query cannot be evicted even if their usage store has not
        # become visible to the vector reload yet.
        owner_expert = tl.maximum(owner % num_experts, 0)
        owner_active = (
            (owner >= base) & (owner < base + num_experts)
            & tl.gather(active, owner_expert, axis=0)
        )
        protected = tl.zeros((BLOCK_C,), dtype=tl.int1)
        if PROTECT_ID_RANGE:
            protected = (owner >= protected_id_start) & (owner < protected_id_end)
        eligible = (
            cache_lane & (~owner_active) & (~protected) & (usage != usage_max)
        )
        if PREFILL:
            owned = tl.load(wave_owned_ptr + off_c, mask=cache_lane, other=False)
            borrowed = tl.sum(owned.to(tl.int32), axis=0)
            if FREQUENCY:
                cold_key = tl.load(expert_count_ptr + owner, mask=eligible & (owner >= 0), other=0.0)
            else:
                cold_key = usage

        for rank in tl.range(num_missing):
            if PREFILL:
                grow = borrowed < wave_limit
                empty = eligible & (owner < 0) & (owned | grow)
                recycle = eligible & owned
                tier = tl.where(empty, 0, tl.where(recycle, 1, tl.where(eligible & grow, 2, 3)))
                best_tier = tl.min(tier, axis=0)
                candidates = eligible & (tier == best_tier) & (best_tier < 3)
                key = tl.where(best_tier < 2, 0, cold_key)
                least = tl.min(tl.where(candidates, key, float("inf") if FREQUENCY else usage_max), axis=0)
                victim = tl.min(tl.where(candidates & (key == least), off_c, BLOCK_C), axis=0)
                old_id = tl.sum(tl.where(off_c == victim, owner, 0))
                borrowed += tl.sum(((off_c == victim) & (~owned)).to(tl.int32), axis=0)
                owned |= off_c == victim
                tl.store(wave_owned_ptr + victim, True)
            elif use_distance:
                victim, old_id = _select_layer_victim(
                    owner, usage, eligible, off_c, next_layer,
                    num_layers, num_experts, ZERO_DISTANCE_IS_FULL_CYCLE,
                )
            else:
                candidate_usage = tl.where(eligible, usage, usage_max)
                oldest = tl.min(candidate_usage, axis=0)
                slot_key = tl.where(eligible & (candidate_usage == oldest), off_c, BLOCK_C)
                victim = tl.argmin(slot_key, axis=0).to(tl.int32)
                old_id = tl.sum(tl.where(off_c == victim, owner, 0))
            if old_id >= 0:
                tl.store(slot_for_id_ptr + old_id, -1)

            expert = tl.sum(
                tl.where((missing_rank == rank) & missing, off_e, 0)
            ).to(tl.int32)
            tl.store(id_of_slot_ptr + victim, base + expert)
            tl.store(slot_for_id_ptr + base + expert, victim)
            tl.store(usage_ptr + victim, step)
            tl.store(evict_slots_ptr + rank, victim)
            tl.store(src_indices_ptr + rank, expert)
            slot = tl.where(missing & (missing_rank == rank), victim, slot)
            eligible = eligible & (off_c != victim)

    # In-place decode rewrite is safe: every query read above precedes these stores.
    if FULL_LAYER_QUERY:
        tl.store(out_indices_ptr + off_e, slot, mask=expert_lane)
    else:
        for start in tl.range(0, num_active, BLOCK_E):
            mask = start + off_e < num_active
            expert = tl.load(expert_ids_ptr + start + off_e, mask=mask, other=0)
            resident_slot = tl.where(expert >= 0, tl.gather(slot, tl.maximum(expert, 0), axis=0), -1)
            tl.store(out_indices_ptr + start + off_e, resident_slot, mask=mask)

    if COLLECT_STATS:
        stat_lane = tl.arange(0, 4)
        stat_value = tl.where(
            stat_lane == 0,
            tl.sum(active.to(tl.int32)),
            tl.where(stat_lane == 1, num_missing, 1),
        )
        tl.atomic_add(
            stats_ptr + stat_lane,
            stat_value.to(tl.int64),
            mask=stat_lane < 3,
        )


@triton.jit
def _materialize_layer_kernel(
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    evict_slots_ptr,
    src_indices_ptr,
    num_indices_ptr,
    layer_id: tl.constexpr,
    num_experts: tl.constexpr,
    cache_size: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    expert_mask = off < num_experts
    slot_mask = off < cache_size
    slot = off

    base = layer_id * num_experts
    old_id = tl.load(id_of_slot_ptr + slot, mask=slot_mask, other=-1)
    # Flat ids make "belongs to this layer" a range check instead of a field compare.
    same_layer = slot_mask & (old_id >= base) & (old_id < base + num_experts)
    tl.store(id_of_slot_ptr + slot, -1, mask=same_layer)
    tl.store(usage_ptr + slot, 0, mask=same_layer)

    old_valid = expert_mask & (old_id >= 0) & (~same_layer)
    tl.store(slot_for_id_ptr + old_id, -1, mask=old_valid)

    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)
    tl.store(id_of_slot_ptr + slot, base + off, mask=expert_mask)
    tl.store(slot_for_id_ptr + base + off, slot, mask=expert_mask)
    tl.store(usage_ptr + slot, step, mask=expert_mask)
    tl.store(evict_slots_ptr + off, slot, mask=expert_mask)
    tl.store(src_indices_ptr + off, off, mask=expert_mask)  # layer-local row
    tl.store(num_indices_ptr, num_experts)


@triton.jit
def _select_hybrid_victims(
    slot_for_id_ptr, id_of_slot_ptr, usage_ptr, active_mask_ptr,
    expert_count_ptr, admit_in_flight_ptr, evicted_at_ptr,
    evict_slots_ptr, src_indices_ptr, admit_slots_ptr, admit_src_ptr, stats_ptr,
    score, count, off_e, admission_candidates, base, step, window, cache_size,
    num_missing, num_fetch, recurring, c_pcie, t_pcie, c_cpu, t_cpu,
    num_experts: tl.constexpr, BLOCK_C: tl.constexpr, capacity,
    COST: tl.constexpr, FREQUENCY: tl.constexpr, STATS: tl.constexpr,
):
    num_admit = 0
    off_c = tl.arange(0, BLOCK_C)
    c_mask = (off_c < cache_size) & (off_c < capacity)
    if FREQUENCY:
        usage = tl.load(usage_ptr + off_c, mask=c_mask, other=9223372036854775807)
        pending = tl.load(admit_in_flight_ptr + off_c, mask=c_mask, other=True)
        allowed = c_mask & (~pending) & (usage != 9223372036854775807)
        owners = tl.load(id_of_slot_ptr + off_c, mask=allowed, other=-1)
        local = owners - base
        mine = allowed & (owners >= base) & (local < num_experts)
        active = mine & (tl.load(active_mask_ptr + local, mask=mine, other=0) != 0)
        allowed &= ~active
        owner_count = tl.load(expert_count_ptr + owners, mask=allowed & (owners >= 0), other=0.0)
        key = tl.where(owners < 0, -1, owner_count.to(tl.int32, bitcast=True))
        key = tl.where(allowed, key, 2147483647)
    else:
        u = tl.load(usage_ptr + off_c, mask=c_mask, other=9223372036854775807).to(tl.int64)
        age_eligible = c_mask & (u <= tl.maximum(step - window, 0))
        oid = tl.load(id_of_slot_ptr + off_c, mask=age_eligible, other=-1)
        local = oid - base
        mine = age_eligible & (oid >= base) & (local < num_experts)
        owner_active = mine & (tl.load(active_mask_ptr + local, mask=mine, other=0) != 0)
        allowed = age_eligible & (~owner_active)
        key = tl.where(allowed, u, 9223372036854775807)
    free = tl.sum(allowed.to(tl.int32))
    num_fetch = tl.minimum(num_fetch, free)
    num_cpu = num_missing - num_fetch
    budget = num_cpu
    if COST:
        # Admission copies share the link with this layer's fetch copy: they get only the
        # link time the CPU work leaves after the fetch.
        t_cpu_layer = tl.where(num_cpu > 0, c_cpu + num_cpu * t_cpu, 0.0)
        t_fetch_layer = tl.where(num_fetch > 0, c_pcie + num_fetch * t_pcie, 0.0)
        budget = tl.floor(tl.maximum(t_cpu_layer - t_fetch_layer, 0.0) / t_pcie).to(tl.int32)
        if FREQUENCY:
            # A lone recurring miss can cost less than one copy forever. With the
            # link idle, one admission can overlap the following layers until join.
            budget = tl.maximum(budget, (num_fetch == 0).to(tl.int32))
    admit_cap = tl.minimum(tl.minimum(num_cpu, free - num_fetch), budget)
    admit_cap = tl.minimum(admit_cap, tl.maximum(recurring - num_fetch, 0))
    if FREQUENCY:
        admission_count = tl.where(admission_candidates, count.to(tl.int32, bitcast=True), -1)
        score_high, score_low = (score >> 32).to(tl.int32), score.to(tl.uint32)
        i = 0
        take = True
        while (i < num_fetch + admit_cap) & take:
            # Integer warp reductions preserve every bit of the nonnegative counts.
            least = tl.min(key, axis=0)
            victim = tl.min(tl.where(key == least, off_c, 2147483647), axis=0)
            if i < num_fetch:
                best_high = tl.max(score_high, axis=0)
                best_low = tl.max(tl.where(score_high == best_high, score_low, 0), axis=0)
                expert_key = (best_high.to(tl.int64) << 32) | best_low.to(tl.int64)
                e = (num_experts - 1 - expert_key % num_experts).to(tl.int32)
                score_high = tl.where(off_e == e, -1, score_high)
            else:
                best_count = tl.max(admission_count, axis=0)
                e = tl.min(tl.where(admission_count == best_count, off_e, 2147483647), axis=0)
                take = best_count > least
            admission_count = tl.where(off_e == e, -1, admission_count)
            if take:
                tl.store(evict_slots_ptr + i, victim)
                tl.store(src_indices_ptr + i, e)
                num_admit += (i >= num_fetch).to(tl.int32)
                key = tl.where(off_c == victim, 2147483647, key)
            i += 1

        # Victims are distinct, so publish their mappings together after selection.
        tl.debug_barrier()
        planned = off_e < num_fetch + num_admit
        victim = tl.load(evict_slots_ptr + off_e, mask=planned, other=0)
        expert = tl.load(src_indices_ptr + off_e, mask=planned, other=0)
        old_id = tl.load(id_of_slot_ptr + victim, mask=planned, other=-1)
        old_valid = planned & (old_id >= 0)
        tl.store(slot_for_id_ptr + old_id, -1, mask=old_valid)
        if STATS:
            previous = tl.load(usage_ptr + victim, mask=old_valid, other=0)
            tl.store(evicted_at_ptr + old_id, step, mask=old_valid)
            replaced = tl.sum((old_valid & (previous > tl.maximum(step - window, 0))).to(tl.int32))
            tl.store(stats_ptr + 5, tl.load(stats_ptr + 5) + replaced)
        tl.store(id_of_slot_ptr + victim, base + expert, mask=planned)
        tl.store(usage_ptr + victim, step, mask=planned)
        tl.store(slot_for_id_ptr + base + expert, victim, mask=planned & (off_e < num_fetch))
        admitted = planned & (off_e >= num_fetch)
        tl.store(admit_slots_ptr + off_e - num_fetch, victim, mask=admitted)
        tl.store(admit_src_ptr + off_e - num_fetch, expert, mask=admitted)
        tl.store(admit_in_flight_ptr + victim, True, mask=admitted)
    else:
        for i in tl.range(num_fetch + admit_cap):
            victim = tl.argmin(key, axis=0).to(tl.int32)
            old_id = tl.load(id_of_slot_ptr + victim)
            if old_id >= 0:
                tl.store(slot_for_id_ptr + old_id, -1)
                if STATS:
                    tl.store(evicted_at_ptr + old_id, step)
            e = tl.argmax(score, axis=0).to(tl.int32)
            score = tl.where(off_e == e, -1, score)
            tl.store(id_of_slot_ptr + victim, base + e)
            tl.store(usage_ptr + victim, step)
            if i < num_fetch:
                tl.store(slot_for_id_ptr + base + e, victim)
                tl.store(evict_slots_ptr + i, victim)
                tl.store(src_indices_ptr + i, e)
            else:
                tl.store(admit_slots_ptr + i - num_fetch, victim)
                tl.store(admit_src_ptr + i - num_fetch, e)
            key = tl.where(off_c == victim, 9223372036854775807, key)
        num_admit = admit_cap
    return num_fetch, num_admit


@triton.jit
def _load_routes(ids_ptr, offsets, num_active, num_experts: tl.constexpr):
    # Padded verify rows route to -1 and must not index the preceding layer's slots.
    ids = tl.load(ids_ptr + offsets, mask=offsets < num_active, other=-1)
    return ids, (ids >= 0) & (ids < num_experts)


# Automatic sizing changes pool lengths and offsets across starts. Only the scan
# block sizes affect the program's layout. Keep the exact capacity in its masks.
@triton.jit(
    do_not_specialize=["layer_id", "num_active", "max_fetch", "window", "capacity"],
    do_not_specialize_on_alignment=[
        "usable_ptr", "done_ptr", "ready_ptr", "id_of_slot_ptr", "usage_ptr", "admit_in_flight_ptr",
    ],
)
def _ensure_experts_hybrid_kernel(
    expert_ids_ptr,
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    active_mask_ptr,
    evict_slots_ptr,
    src_indices_ptr,
    num_indices_ptr,
    num_missing_full_ptr,
    expert_recency_ptr,
    hybrid_round_ptr,
    expert_count_ptr,
    decode_freq_ptr,
    admit_in_flight_ptr,
    evicted_at_ptr,
    usable_ptr,
    weights_ptr,
    cpu_ids_ptr,
    gpu_w_ptr,
    ring_ids_ptr,
    ring_w_ptr,
    done_ptr,
    ready_ptr,
    cpu_any_ptr,
    x_ptr,
    ring_x_ptr,
    x_size,
    wait_ptr,
    admit_slots_ptr,
    admit_src_ptr,
    admit_num_ptr,
    stats_ptr,
    stats_layer_ptr,
    cpu_row_cost_ptr,
    layer_id,
    num_active,
    max_fetch,
    c_pcie,
    t_pcie,
    c_cpu,
    t_cpu,
    contention,
    cpu_contention,
    window,
    num_experts: tl.constexpr,
    BLOCK_E: tl.constexpr,
    MIN_LOG_C: tl.constexpr,
    MAX_LOG_C: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_F: tl.constexpr,
    capacity,
    BY_RECENCY: tl.constexpr,
    CLAMP: tl.constexpr,
    COST: tl.constexpr,
    ROW_COST: tl.constexpr,
    ADMIT_FORWARDS: tl.constexpr,
    FREQUENCY: tl.constexpr,
    STATS: tl.constexpr,
    RING: tl.constexpr,
):
    """Split routes with the existing fetch costs and the selected victim policy.

    Both policies admit only recurring misses. LRU retains whole-forward
    protection; frequency protects current readers and unfinished side copies,
    and admission must improve the resident count. CPU routes are split before
    their admissions become hits. ``ROW_COST`` prices a CPU miss by how many
    of this step's rows pick it (``cpu_row_cost_ptr[r]``, r <= 8, linear past
    8) and replaces ``t_cpu`` by the mean over the misses: the CPU kernel
    decodes an expert's weights once for its rows.
    """
    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)
    base = layer_id * num_experts

    # ---- Phase 1: active + missing over experts ----
    # Routes scatter into the active mask, so no step scales as routes x experts or
    # routes x slots; each barrier orders this CTA's global writes before its reads.
    off_e = tl.arange(0, BLOCK_E)
    e_mask = off_e < num_experts
    off_r = tl.arange(0, BLOCK_R)
    tl.store(active_mask_ptr + off_e, 0, mask=e_mask)
    tl.debug_barrier()
    # A verify window can exceed the largest captured batch. Count every route
    # before selecting victims, even when the batch takes multiple passes.
    for start in tl.range(0, num_active, BLOCK_R):
        ids, valid = _load_routes(expert_ids_ptr, start + off_r, num_active, num_experts)
        tl.atomic_add(active_mask_ptr + ids, 1, mask=valid)
    tl.debug_barrier()
    rows = tl.load(active_mask_ptr + off_e, mask=e_mask, other=0)
    is_active = rows != 0
    count = tl.full((BLOCK_E,), 0.0, tl.float32)
    if FREQUENCY:
        count = _add_expert_uses(expert_count_ptr + base, is_active, off_e, e_mask)
    slot = tl.load(slot_for_id_ptr + base + off_e, mask=e_mask, other=-1)
    is_missing = is_active & (slot == -1) & e_mask
    num_missing = tl.sum(is_missing.to(tl.int32))
    if ROW_COST:
        row_cost = tl.load(cpu_row_cost_ptr + tl.minimum(rows, 8), mask=is_missing, other=0.0)
        row_cost = tl.where(rows > 8, row_cost * rows.to(tl.float32) / 8.0, row_cost)
        t_cpu = tl.sum(row_cost) / tl.maximum(num_missing, 1).to(tl.float32)
    if wait_ptr is not None:
        # Sustained DMA can overprice short copies. After a timely result,
        # try the standalone CPU price until a wait exceeds the savings.
        retry = tl.load(wait_ptr + 1)
        if retry < 0:
            t_cpu *= cpu_contention
            cpu_contention = 1.0
    # Cap the fetches; the overflow misses are computed on the CPU (left non-resident).
    if COST:
        max_fetch = 0
        if num_missing > 0:
            # Choices depend on distinct experts, not duplicate or padded routes.
            f = tl.arange(0, BLOCK_F)
            rest = num_missing - f
            fetch_us = tl.where(rest == 0, t_pcie * contention, t_pcie)
            t_gpu = tl.where(f > 0, c_pcie + f * fetch_us, 0.0)
            cpu_us = tl.where(f == 0, t_cpu * cpu_contention, t_cpu)
            t_rest = tl.where(rest > 0, c_cpu + rest * cpu_us, 0.0)
            cost = tl.where(rest >= 0, tl.maximum(t_gpu, t_rest), 3.0e38)
            max_fetch = tl.argmin(cost, axis=0).to(tl.int32)
    num_fetch = tl.minimum(num_missing, max_fetch)
    if wait_ptr is not None:
        if num_fetch < num_missing and retry > 0:
            num_fetch = num_missing
    num_admit = num_missing * 0
    if STATS and num_missing > 0:
        lost = tl.load(evicted_at_ptr + base + off_e, mask=is_missing, other=0)
        missed_again = tl.sum((is_missing & (lost > 0) & (lost >= step - window)).to(tl.int64))
        tl.store(stats_ptr + 6, tl.load(stats_ptr + 6) + missed_again)
    is_hit = is_active & (slot >= 0)
    tl.store(usage_ptr + slot, step, mask=is_hit)

    # Fetch-selection priority: encode (recency desc, id asc) into one strictly-ordered
    # score so argmax has no ties (rec deltas are multiples of num_experts; the id term
    # spans only [0, num_experts), so it can only break exact-recency ties).
    rec = tl.load(expert_recency_ptr + base + off_e, mask=e_mask, other=-1).to(tl.int64)
    recency_step = tl.load(hybrid_round_ptr) if FREQUENCY else step
    recency_window = 1 if FREQUENCY else window
    seen = (rec >= 0) & (rec >= recency_step - ADMIT_FORWARDS * recency_window)
    admission_candidates = is_missing & seen
    recurring = tl.sum(admission_candidates.to(tl.int32))
    if BY_RECENCY:
        score = tl.where(
            is_missing, (rec + 1) * num_experts + (num_experts - 1 - off_e), -1
        ).to(tl.int64)
    else:
        score = tl.where(is_missing, num_experts - 1 - off_e, -1).to(tl.int64)

    # ---- Phase 2: select victims for fetches, then admissions ----
    admit_slots_ptr += layer_id * num_experts
    admit_src_ptr += layer_id * num_experts
    if num_missing > 0 and (not FREQUENCY or num_fetch > 0 or recurring > 0):
        # Graph replays see slot loans and recalls without scanning the address range.
        usable = tl.load(usable_ptr)
        for shift in tl.static_range(MIN_LOG_C, MAX_LOG_C + 1):
            if (usable <= (1 << shift)) & (usable > (0 if shift == MIN_LOG_C else (1 << shift) // 2)):
                num_fetch, num_admit = _select_hybrid_victims(
                    slot_for_id_ptr, id_of_slot_ptr, usage_ptr, active_mask_ptr,
                    expert_count_ptr, admit_in_flight_ptr, evicted_at_ptr,
                    evict_slots_ptr, src_indices_ptr, admit_slots_ptr, admit_src_ptr, stats_ptr,
                    score, count, off_e, admission_candidates, base, step, window, usable,
                    num_missing, num_fetch, recurring, c_pcie, t_pcie, c_cpu, t_cpu,
                    num_experts=num_experts, BLOCK_C=1 << shift, capacity=capacity,
                    COST=COST, FREQUENCY=FREQUENCY, STATS=STATS,
                )
    if wait_ptr is not None:
        # Protected slots can prevent a retry from moving any extra work.
        if num_fetch > max_fetch:
            tl.store(wait_ptr + 1, retry - 1)
            tl.store(wait_ptr + 3, tl.load(wait_ptr + 3) + 1)
        # Only back off when the exposed wait exceeds the cost of moving the rest.
        full = c_pcie + num_missing * t_pcie * contention
        partial = tl.where(num_fetch > 0, c_pcie + num_fetch * t_pcie, 0.0)
        tl.store(wait_ptr + 2, (tl.maximum(full - partial, 0.0) * 1000.0).to(tl.int64))
    tl.store(num_missing_full_ptr, num_missing.to(tl.int64))
    tl.store(num_indices_ptr, num_fetch.to(tl.int64))
    tl.store(admit_num_ptr + layer_id, num_admit.to(tl.int64))

    # ---- Phase 3: rewrite expert_ids -> slot id (hit/fetched) or -1 (overflow -> CPU) ----
    # and split the routes: a CPU route keeps its expert id and gets GPU weight 0.
    tl.debug_barrier()
    has_cpu = num_missing > num_fetch
    for start in tl.range(0, num_active, BLOCK_R):
        offsets = start + off_r
        ids, valid = _load_routes(expert_ids_ptr, offsets, num_active, num_experts)
        live = offsets < num_active
        s = tl.load(slot_for_id_ptr + base + ids, mask=valid, other=-1)
        on_gpu = s >= 0
        cpu_ids = tl.where(on_gpu, -1, ids)
        tl.store(cpu_ids_ptr + offsets, cpu_ids, mask=live)
        w = tl.load(weights_ptr + offsets, mask=live, other=0.0)
        tl.store(gpu_w_ptr + offsets, tl.where(on_gpu, w, 0.0), mask=live)
        if RING:
            if has_cpu:
                tl.store(ring_ids_ptr + offsets, cpu_ids, mask=live)
                tl.store(ring_w_ptr + offsets, w, mask=live)
        if CLAMP:
            s = tl.maximum(s, 0)
        tl.store(expert_ids_ptr + offsets, s, mask=live)
        tl.atomic_add(decode_freq_ptr + base + ids, 1, mask=valid, sem="relaxed")
    if RING:
        tl.store(cpu_any_ptr, has_cpu)
        if has_cpu:
            if x_ptr is not None:
                for start in tl.range(0, x_size, 2048):
                    x = start + tl.arange(0, 2048)
                    tl.store(ring_x_ptr + x, tl.load(x_ptr + x, mask=x < x_size), mask=x < x_size)
            tl.store(done_ptr, 0)
            tl.inline_asm_elementwise("fence.sc.sys;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)
            tl.debug_barrier()
            tl.store(ready_ptr, 1)
    tl.debug_barrier()
    admit_mask = off_e < num_admit
    admit_slot = tl.load(admit_slots_ptr + off_e, mask=admit_mask, other=0)
    admit_e = tl.load(admit_src_ptr + off_e, mask=admit_mask, other=0)
    tl.store(slot_for_id_ptr + base + admit_e, admit_slot, mask=admit_mask)

    # stats_ptr also tracks recent replacements and repeated misses; stats_layer_ptr: first four
    # per layer, [num_layers, 4]
    if STATS:
        n_active = tl.sum((is_active & e_mask).to(tl.int64))
        tl.store(stats_ptr + 0, tl.load(stats_ptr + 0) + num_missing)
        tl.store(stats_ptr + 1, tl.load(stats_ptr + 1) + num_fetch)
        tl.store(stats_ptr + 2, tl.load(stats_ptr + 2) + n_active)
        tl.store(stats_ptr + 3, tl.load(stats_ptr + 3) + 1)
        tl.store(stats_ptr + 4, tl.load(stats_ptr + 4) + num_admit)
        row = stats_layer_ptr + layer_id * 4
        tl.store(row + 0, tl.load(row + 0) + num_missing)
        tl.store(row + 1, tl.load(row + 1) + num_fetch)
        tl.store(row + 2, tl.load(row + 2) + n_active)
        tl.store(row + 3, tl.load(row + 3) + 1)

    # Recurrence needs prior uses even when fetches use lowest-ID order.
    if BY_RECENCY or FREQUENCY:
        step_vec = tl.zeros((BLOCK_E,), dtype=tl.int64) + recency_step
        tl.store(expert_recency_ptr + base + off_e, step_vec, mask=is_active & e_mask)


@triton.jit
def start_wait(state):
    tl.store(state + 2, tl.load(state + 2) + tl.extra.cuda.globaltimer())


@triton.jit
def _merge_cpu_kernel(gpu, host, active, state, n, BLOCK: tl.constexpr):
    if tl.load(active):
        if state is not None:
            if tl.program_id(0) == 0:
                late = tl.extra.cuda.globaltimer() > tl.load(state + 2)
                interval = tl.where(late, tl.minimum(2 * tl.load(state) + 1, 32), 0)
                tl.store(state, interval)
                tl.store(state + 1, tl.where(late, interval, -1))
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = off < n
        tl.store(gpu + off, tl.load(gpu + off, mask) + tl.load(host + off, mask), mask)


def merge_cpu(gpu, host, active, wait):
    _merge_cpu_kernel[(triton.cdiv(gpu.numel(), 1024),)](gpu, host, active, wait, gpu.numel(), 1024)
