"""Triton moe_align_block_size (provenance: moe_align<-vllm/redesign).

Optional pure-triton drop-in producing the same buffers as the vendored
sgl/CUDA ``moe_align_block_size``:

    moe_align_block_size(topk_ids, block_size, num_experts)
        -> (sorted_token_ids, expert_ids, num_tokens_post_pad)

Semantics (large-batch path of the sgl CUDA kernel, which is the only branch the
required shapes exercise, since num_experts+1 > 64):

  * effective_E = num_experts + 1  (fused.py's call convention: one extra sentinel
    expert slot). Buffer sizes mirror fused.py exactly so shapes match the vendored op.
  * count[e]   = #tokens routed to expert e   (e in [0, effective_E))
  * cumsum[0]=0, cumsum[i] = cumsum[i-1] + ceil(count[i-1]/block)*block
  * num_tokens_post_pad = cumsum[effective_E]
  * expert_ids[cumsum[i]/block : cumsum[i+1]/block) = i
  * sorted_token_ids: tokens scattered into [cumsum[e], cumsum[e]+count[e]); the
    order *within* an expert region is nondeterministic (atomicAdd), exactly like
    the reference. Unwritten slots hold the sentinel value ``numel``.

Two paths, mirroring the sgl CUDA kernel's small/large split:

  * small (numel <= 1024 and the histogram fits device shared memory): ONE fused single-CTA launch
    (_moe_align_small). Histogram/cumsum/expert_ids are fused in one CTA
    (tl.histogram + tl.cumsum); cumsum spills through global scratch across one
    tl.debug_barrier() so the scatter can gather per-token bases; rank via
    atomic_add. Single launch vs sgl's 2 -- launch overhead dominates here.
  * large (prefill or oversized histogram): 4 parallel launches, data-dependent chain
    count -> cumsum -> {expert_ids, scatter}:
      1. _fill_and_count  (fixed BLOCK_SIZE=256, H100-tuned): sentinel-fill
         sorted_token_ids, zero fill_counter, atomic-histogram topk_ids -> counts.
         Large expert banks use the existing per-route global atomic counter instead.
      2. _cumsum_experts  (1 CTA): parallel padded prefix-sum (tl.cumsum). (A prior
         version scanned experts serially on one lane -> O(E) latency-bound,
         ~6x native at 256 experts.)
      3. _fill_expert_ids (fixed BLOCK_SIZE=256, H100-tuned): parallel binary search
         over cumsum.
      4. _scatter         (fixed BLOCK_SIZE=256, H100-tuned): pos = cumsum[e] +
         atomic_add(fill_counter[e]).

No triton.autotune anywhere in this module: all launch configs below are fixed,
chosen from a one-time H100 sweep (see comments at each launch site), matching
the upstream (vLLM/sglang) style of hardcoding/heuristics instead of autotuning.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

_SMALL_CAP = 1024  # route-count ceiling for the fused single-CTA path


@triton.jit(do_not_specialize=["numel", "sentinel"])
def _moe_align_small(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    cumsum_ptr,        # scratch [effective_E+1]: spills cumsum across the barrier
    fill_counter_ptr,  # scratch [effective_E]: scatter rank counters
    numel,
    sentinel,
    effective_E: tl.constexpr,
    block_size: tl.constexpr,
    N_PAD: tl.constexpr,   # next_pow2(numel)
    HIST: tl.constexpr,    # next_pow2(effective_E+1) -> top bin is a spare for invalid ids
    FILL: tl.constexpr,
):
    tn = tl.arange(0, N_PAD)
    tmask = tn < numel
    e = tl.load(topk_ids_ptr + tn, mask=tmask, other=-1)
    valid = tmask & (e >= 0) & (e < effective_E)
    e_h = tl.where(valid, e, HIST - 1)  # invalid ids -> spare bin (>= effective_E)

    counts = tl.histogram(e_h, HIST)
    le = tl.arange(0, HIST)
    m_e = le < effective_E
    cnt = tl.where(m_e, counts, 0)
    nblk = (cnt + block_size - 1) // block_size
    excl_blk = tl.cumsum(nblk, 0) - nblk
    npp = tl.sum(nblk, 0) * block_size

    tl.store(cumsum_ptr + le, excl_blk * block_size, mask=m_e)
    tl.store(cumsum_ptr + effective_E, npp)
    tl.store(num_tokens_post_pad_ptr, npp)
    tl.store(fill_counter_ptr + le, 0, mask=m_e)

    # expert_ids: each expert lane writes its own padded block range (register-only)
    for j in tl.range(0, tl.max(nblk, 0)):
        tl.store(expert_ids_ptr + excl_blk + j, le, mask=m_e & (j < nblk))

    # sentinel-fill sorted[0:npp) (pre-barrier so the scatter stores win below)
    fo = tl.arange(0, FILL)
    for s in tl.range(0, npp, FILL):
        tl.store(sorted_token_ids_ptr + s + fo, sentinel, mask=s + fo < npp)

    tl.debug_barrier()  # cumsum/fill_counter stores visible; sentinel ordered before scatter

    base = tl.load(cumsum_ptr + e, mask=valid, other=0)
    rank = tl.atomic_add(fill_counter_ptr + e, 1, mask=valid)
    tl.store(sorted_token_ids_ptr + base + rank, tn, mask=valid)


@triton.jit(do_not_specialize=["numel", "sorted_numel", "sentinel"])
def _fill_and_count(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    counts_ptr,
    fill_counter_ptr,
    numel,             # #valid flattened tokens
    sorted_numel,      # len(sorted_token_ids) == max_num_tokens_padded
    sentinel,          # == numel
    effective_E: tl.constexpr,
    HIST: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # (a) sentinel-fill sorted_token_ids (covers padding slots the scatter never touches)
    tl.store(sorted_token_ids_ptr + offs, sentinel, mask=offs < sorted_numel)
    # (b) zero the scatter fill-counter (read in the scatter kernel after a barrier)
    tl.store(fill_counter_ptr + offs, 0, mask=offs < effective_E)
    # (c) per-program register histogram, then one merged atomic per touched bin
    #     (vs one scattered atomic per element -- far fewer, conflict-free atomics)
    e = tl.load(topk_ids_ptr + offs, mask=offs < numel, other=-1)
    valid = (offs < numel) & (e >= 0) & (e < effective_E)
    e_h = tl.where(valid, e, HIST - 1)  # invalid -> spare top bin (>= effective_E)
    h = tl.histogram(e_h, HIST)
    le = tl.arange(0, HIST)
    tl.atomic_add(counts_ptr + le, h, mask=(le < effective_E) & (h > 0))


@triton.jit
def _cumsum_experts(
    counts_ptr,
    cumsum_ptr,
    num_tokens_post_pad_ptr,
    effective_E: tl.constexpr,
    block_size: tl.constexpr,
    E_PADDED: tl.constexpr,
):
    # Bound register pressure independently of the physical cache's expert count.
    CHUNK: tl.constexpr = min(E_PADDED, 1024)
    lanes = tl.arange(0, CHUNK)
    total_tok = 0
    for start in range(0, effective_E, CHUNK):
        lane = start + lanes
        m = lane < effective_E
        c = tl.load(counts_ptr + lane, mask=m, other=0)
        nblk = tl.where(m, (c + block_size - 1) // block_size, 0)
        excl = tl.cumsum(nblk, axis=0) - nblk
        tl.store(cumsum_ptr + lane, total_tok + excl * block_size, mask=m)
        total_tok += tl.sum(nblk, axis=0) * block_size
    tl.store(cumsum_ptr + effective_E, total_tok)
    tl.store(num_tokens_post_pad_ptr, total_tok)


@triton.jit
def _cumsum_experts_adaptive(
    counts_ptr,
    cumsum_ptr,
    num_tokens_post_pad_ptr,
    tasks64_ptr,
    tasks16_ptr,
    task_counts_ptr,
    effective_E: tl.constexpr,
    block_size: tl.constexpr,
    E_PADDED: tl.constexpr,
    TAIL64: tl.constexpr = False,
):
    # A whole physical expert bank in one vector spills thousands of bytes per thread;
    # the driver then retains a device-wide stack allocation even after calibration.
    # Carry just three totals between bounded scans, retaining the same expert order.
    CHUNK: tl.constexpr = min(E_PADDED, 1024)
    lanes = tl.arange(0, CHUNK)
    total_rows = 0
    total64 = 0
    total16 = 0
    for start in range(0, effective_E, CHUNK):
        lane = start + lanes
        align_mask = lane < effective_E
        c = tl.load(counts_ptr + lane, mask=align_mask, other=0)
        nblk = tl.where(align_mask, (c + block_size - 1) // block_size, 0)
        row_start = total_rows + (tl.cumsum(nblk, axis=0) - nblk) * block_size
        tl.store(cumsum_ptr + lane, row_start, mask=align_mask)
        total_rows += tl.sum(nblk, axis=0) * block_size

        expert_mask = lane < effective_E - 1
        count = tl.where(expert_mask, c, 0)
        full64 = count // 64
        remainder = count - full64 * 64
        tail64 = (remainder >= 49) & TAIL64
        n64 = full64 + tail64.to(tl.int32)
        n16 = tl.where(tail64, 0, (remainder + 15) // 16)
        offset64 = total64 + tl.cumsum(n64, axis=0) - n64
        offset16 = total16 + tl.cumsum(n16, axis=0) - n16
        total64 += tl.sum(n64, axis=0)
        total16 += tl.sum(n16, axis=0)

        for index in range(0, tl.max(n64, axis=0)):
            mask = expert_mask & (index < n64)
            output = offset64 + index
            tl.store(tasks64_ptr + output * 2, row_start + index * 64, mask=mask)
            tl.store(tasks64_ptr + output * 2 + 1, lane, mask=mask)
        for index in tl.static_range(0, 4):
            mask = expert_mask & (index < n16)
            output = offset16 + index
            tl.store(tasks16_ptr + output * 2, row_start + full64 * 64 + index * 16,
                     mask=mask)
            tl.store(tasks16_ptr + output * 2 + 1, lane, mask=mask)

    tl.store(cumsum_ptr + effective_E, total_rows)
    tl.store(num_tokens_post_pad_ptr, total_rows)
    tl.store(task_counts_ptr, total64)
    tl.store(task_counts_ptr + 1, total16)


@triton.jit
def _fill_expert_ids(
    cumsum_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    block_size: tl.constexpr,
    effective_E: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # expert_ids[b] = expert owning block b = largest e with block_offset[e] <= b, where
    # block_offset[e] = cumsum[e] / block_size. Resolved for every block index in
    # parallel by a binary search over the small monotone cumsum array (O(log E) vs the
    # old serial per-block fill).
    pid = tl.program_id(0)
    b = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total_blk = tl.load(num_tokens_post_pad_ptr) // block_size
    mask = b < total_blk
    lo = b - b
    hi = lo + effective_E
    for _ in tl.static_range(STEPS):
        mid = (lo + hi) // 2
        off = tl.load(cumsum_ptr + mid, mask=mask, other=0) // block_size
        go = off <= b
        lo = tl.where(go, mid + 1, lo)
        hi = tl.where(go, hi, mid)
    tl.store(expert_ids_ptr + b, lo - 1, mask=mask)


@triton.jit(do_not_specialize=["numel"])
def _scatter(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    cumsum_ptr,
    fill_counter_ptr,
    numel,
    effective_E: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    e = tl.load(topk_ids_ptr + offs, mask=mask, other=-1)
    valid = mask & (e >= 0) & (e < effective_E)
    rank = tl.atomic_add(fill_counter_ptr + e, 1, mask=valid)
    base = tl.load(cumsum_ptr + e, mask=valid, other=0)
    pos = base + rank
    tl.store(sorted_token_ids_ptr + pos, offs, mask=valid)


@triton.jit(do_not_specialize=["numel", "sorted_numel"])
def _fill_and_count_routes(
    topk_ids_ptr, sorted_token_ids_ptr, counts_ptr, fill_counter_ptr,
    numel, sorted_numel, effective_E: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    # One atomic per route: the few routes of a gated call do not pay a per-program
    # histogram over every expert.
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(sorted_token_ids_ptr + offs, numel, mask=offs < sorted_numel)
    tl.store(fill_counter_ptr + offs, 0, mask=offs < effective_E)
    e = tl.load(topk_ids_ptr + offs, mask=offs < numel, other=-1)
    tl.atomic_add(counts_ptr + e, 1, mask=(offs < numel) & (e >= 0) & (e < effective_E))


@triton.jit
def _candidate_work(counts, valid_routes, work_block):
    blocks = tl.sum((counts + work_block - 1) // tl.maximum(work_block, 1), axis=0)
    return tl.where(work_block == 0, valid_routes, blocks)


@triton.jit(do_not_specialize=["w0", "w1", "w2", "w3", "a0", "a1", "a2", "a3",
                               "lo0", "lo1", "lo2", "lo3", "hi0", "hi1", "hi2", "hi3"])
def _select_align(
    counts_ptr,
    row_offsets_ptr,
    block_offsets_ptr,
    num_blocks_ptr,
    selected_ptr,
    enabled_ptr,
    rows_ptr,
    outside_ptr,
    w0, w1, w2, w3,  # work unit: 0 = valid routes, else aligned blocks of this size
    a0, a1, a2, a3,  # alignment block, 0 = the candidate reads routes unaligned
    b0, b1, b2, b3,  # predicted time = base + slope * work
    s0, s1, s2, s3,
    lo0, lo1, lo2, lo3,  # work range the prediction was measured over
    hi0, hi1, hi2, hi3,
    effective_E: tl.constexpr,
    E_PADDED: tl.constexpr,
    CANDIDATES: tl.constexpr,
    FLAG_OUTSIDE: tl.constexpr,
):
    lane = tl.arange(0, E_PADDED)
    m = lane < effective_E
    c = tl.load(counts_ptr + lane, mask=m, other=0)
    v = tl.sum(c, axis=0)
    work = _candidate_work(c, v, w0)
    best = b0 + s0 * work.to(tl.float32)
    sel = 0
    align = a0
    outside = (work < lo0) | (work > hi0)
    if CANDIDATES > 1:
        work = _candidate_work(c, v, w1)
        cost = b1 + s1 * work.to(tl.float32)
        take = cost < best
        sel = tl.where(take, 1, sel)
        align = tl.where(take, a1, align)
        outside = tl.where(take, (work < lo1) | (work > hi1), outside)
        best = tl.minimum(cost, best)
    if CANDIDATES > 2:
        work = _candidate_work(c, v, w2)
        cost = b2 + s2 * work.to(tl.float32)
        take = cost < best
        sel = tl.where(take, 2, sel)
        align = tl.where(take, a2, align)
        outside = tl.where(take, (work < lo2) | (work > hi2), outside)
        best = tl.minimum(cost, best)
    if CANDIDATES > 3:
        work = _candidate_work(c, v, w3)
        cost = b3 + s3 * work.to(tl.float32)
        take = cost < best
        sel = tl.where(take, 3, sel)
        align = tl.where(take, a3, align)
        outside = tl.where(take, (work < lo3) | (work > hi3), outside)
    if FLAG_OUTSIDE:
        # Sticky until the owner resets it: the routes left the measured range.
        tl.store(outside_ptr, 1, mask=outside)
    # An unaligned winner still gets unit blocks so the shared scatter stays in bounds.
    block = tl.maximum(align, 1)
    nblk = tl.where(m, (c + block - 1) // block, 0)
    excl = tl.cumsum(nblk, axis=0) - nblk
    total = tl.sum(nblk, axis=0)
    tl.store(row_offsets_ptr + lane, excl * block, mask=m)
    tl.store(block_offsets_ptr + lane, excl, mask=m)
    tl.store(block_offsets_ptr + effective_E, total)
    tl.store(num_blocks_ptr, tl.where(align > 0, total, 0))
    tl.store(selected_ptr, sel)
    cand = tl.arange(0, 4)
    chosen = cand == sel
    tl.store(enabled_ptr + cand, chosen.to(tl.int32), mask=cand < CANDIDATES)
    # Aligned candidates skip all work on a negative row count.
    tl.store(rows_ptr + cand, tl.where(chosen & (align > 0), total * block, -1),
             mask=cand < CANDIDATES)


def _histogram_fits(effective_experts: int, device: torch.device) -> bool:
    histogram_bytes = 4 * triton.next_power_of_2(effective_experts + 1)
    return histogram_bytes <= torch.cuda.get_device_properties(device).shared_memory_per_block_optin


def _count_routes(topk_ids, sorted_ids, counts, fill_counter, numel, sorted_numel, effective_experts):
    n_big = max(sorted_numel, numel, effective_experts)
    if _histogram_fits(effective_experts, topk_ids.device):
        _fill_and_count[(triton.cdiv(n_big, 256),)](
            topk_ids, sorted_ids, counts, fill_counter, numel, sorted_numel, numel,
            effective_experts, triton.next_power_of_2(effective_experts + 1),
            BLOCK_SIZE=256, num_warps=8, num_stages=3,
        )
    else:
        _fill_and_count_routes[(triton.cdiv(n_big, 1024),)](
            topk_ids, sorted_ids, counts, fill_counter, numel, sorted_numel, effective_experts,
            BLOCK_SIZE=1024, num_warps=4,
        )


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def uses_large_moe_align(num_routes: int) -> bool:
    """Return whether the route count requires the four-stage path."""
    return num_routes > _SMALL_CAP


def _alignment_capacities(
    num_routes: int,
    block_size: int,
    num_experts: int,
) -> tuple[int, int, int]:
    effective_E = num_experts + 1
    if num_routes < effective_E:
        sorted_capacity = num_routes * block_size
    else:
        sorted_capacity = num_routes + effective_E * (block_size - 1)
    expert_id_capacity = _div_ceil(sorted_capacity, block_size)
    return effective_E, sorted_capacity, expert_id_capacity


def moe_align_workspace_int32_elements(
    num_routes: int,
    block_size: int,
    num_experts: int,
) -> int:
    """Return the caller-owned int32 capacity for this aligner's shape path."""
    if num_routes <= 0 or block_size <= 0 or num_experts <= 0:
        raise ValueError("num_routes, block_size, and num_experts must be positive")
    effective_E, sorted_capacity, expert_id_capacity = _alignment_capacities(
        num_routes,
        block_size,
        num_experts,
    )
    elements = (
        sorted_capacity
        + expert_id_capacity
        + 2 * effective_E
        + 2
    )
    if uses_large_moe_align(num_routes):
        elements += effective_E
    return elements


def _alignment_buffers_from_storage(
    *,
    alignment_storage: torch.Tensor,
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    num_routes = topk_ids.numel()
    required = moe_align_workspace_int32_elements(
        num_routes,
        block_size,
        num_experts,
    )
    if (
        alignment_storage.dtype != torch.int32
        or alignment_storage.device != topk_ids.device
        or not alignment_storage.is_contiguous()
        or alignment_storage.numel() < required
    ):
        raise ValueError(
            "alignment_storage must be contiguous int32 on the route device "
            f"with at least {required} elements"
        )
    if (
        alignment_storage.untyped_storage().data_ptr()
        == topk_ids.untyped_storage().data_ptr()
    ):
        raise ValueError("alignment_storage must not share storage with topk_ids")
    effective_E, sorted_capacity, expert_id_capacity = _alignment_capacities(
        num_routes,
        block_size,
        num_experts,
    )
    storage = alignment_storage.flatten()[:required]
    offset = 0
    sorted_token_ids = storage[offset : offset + sorted_capacity]
    offset += sorted_capacity
    expert_ids = storage[offset : offset + expert_id_capacity]
    offset += expert_id_capacity
    num_tokens_post_pad = storage[offset : offset + 1]
    offset += 1
    fill_counter = storage[offset : offset + effective_E]
    offset += effective_E
    cumsum = storage[offset : offset + effective_E + 1]
    offset += effective_E + 1
    counts = None
    if uses_large_moe_align(num_routes):
        counts = storage[offset : offset + effective_E]
    return (
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        fill_counter,
        cumsum,
        counts,
    )


def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    *,
    alignment_storage: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert topk_ids.dtype == torch.int32
    assert topk_ids.is_contiguous()
    device = topk_ids.device
    numel = topk_ids.numel()
    effective_E, max_num_tokens_padded, max_num_m_blocks = _alignment_capacities(
        numel,
        block_size,
        num_experts,
    )

    counts = None
    if alignment_storage is None:
        sorted_token_ids = torch.empty(
            (max_num_tokens_padded,), dtype=torch.int32, device=device
        )
        expert_ids = torch.empty(
            (max_num_m_blocks,), dtype=torch.int32, device=device
        )
        num_tokens_post_pad = torch.empty(
            (1,), dtype=torch.int32, device=device
        )
        fill_counter = torch.empty(
            (effective_E,), dtype=torch.int32, device=device
        )
        cumsum = torch.empty(
            (effective_E + 1,), dtype=torch.int32, device=device
        )
    else:
        (
            sorted_token_ids,
            expert_ids,
            num_tokens_post_pad,
            fill_counter,
            cumsum,
            counts,
        ) = _alignment_buffers_from_storage(
            alignment_storage=alignment_storage,
            topk_ids=topk_ids,
            block_size=block_size,
            num_experts=num_experts,
        )

    if 0 < numel <= _SMALL_CAP and _histogram_fits(effective_E, device):
        # Fixed via H100 sweep (9-config grid; this num_warps ladder -- w2 at
        # numel<=64, w4@128, w8@256, w16@1024 -- won every decode shape, within 5%
        # of a live tuned search; forced-fixed beat live-tuned by 25-38% on the
        # atomic-heavy kernels because do_bench noise picks bad winners).
        num_warps = triton.next_power_of_2(min(16, max(2, numel // 32)))
        _moe_align_small[(1,)](
            topk_ids,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum,
            fill_counter,
            numel,
            numel,          # sentinel
            effective_E,
            block_size,
            triton.next_power_of_2(numel),
            triton.next_power_of_2(effective_E + 1),
            1024,           # FILL
            num_warps=num_warps,
            num_stages=3,
        )
        return sorted_token_ids, expert_ids, num_tokens_post_pad

    if counts is None:
        # The prefix kernel consumes each count before overwriting its slot.
        counts = cumsum[:effective_E]
    counts.zero_()
    sorted_numel = max_num_tokens_padded
    _count_routes(
        topk_ids, sorted_token_ids, counts, fill_counter, numel, sorted_numel, effective_E,
    )

    _cumsum_experts[(1,)](
        counts,
        cumsum,
        num_tokens_post_pad,
        effective_E,
        block_size,
        triton.next_power_of_2(effective_E),
    )

    grid_eids = lambda meta: (triton.cdiv(max(max_num_m_blocks, 1), meta["BLOCK_SIZE"]),)
    # Same fixed-config rationale as _fill_and_count above.
    _fill_expert_ids[grid_eids](
        cumsum,
        expert_ids,
        num_tokens_post_pad,
        block_size,
        effective_E,
        effective_E.bit_length(),
        BLOCK_SIZE=256,
        num_warps=4,
        num_stages=3,
    )

    grid3 = lambda meta: (triton.cdiv(max(numel, 1), meta["BLOCK_SIZE"]),)
    # Same fixed-config rationale as _fill_and_count above.
    _scatter[grid3](
        topk_ids,
        sorted_token_ids,
        cumsum,
        fill_counter,
        numel,
        effective_E,
        BLOCK_SIZE=256,
        num_warps=8,
        num_stages=3,
    )

    return sorted_token_ids, expert_ids, num_tokens_post_pad


def moe_align_select(
    topk_ids: torch.Tensor,
    num_experts: int,
    candidates,
    selected: torch.Tensor,
    outside: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pick one of up to four candidates from the current routes and align for it.

    ``candidates`` are ``(work_block, align_block, base, slope, low, high)``: the
    device predicts ``base + slope * work`` per candidate, where work is the valid
    route count (``work_block == 0``) or the number of ``work_block``-row
    blocks after per-expert padding, and keeps the first minimum, whose index
    it writes to the int32 ``selected[0]``.  The selected candidate's routes
    are aligned at its ``align_block`` (0: none).  When the winner's work falls
    outside ``[low, high]``, a given int32 ``outside[0]`` is set to 1.

    Returns ``(sorted_ids, expert_ids, enabled, rows)``.  The two route
    buffers have the capacity of the largest alignment block; ``enabled[i]``
    is 1 only for the selected candidate and ``rows[i]`` is its padded row
    count, or -1 for every candidate that must not run.
    """
    if not 1 <= len(candidates) <= 4:
        raise ValueError("moe_align_select takes one to four candidates")
    numel = topk_ids.numel()
    caps = [_alignment_capacities(numel, max(c[1], 1), num_experts) for c in candidates]
    effective_E = num_experts + 1
    sorted_capacity = max(c[1] for c in caps)
    block_capacity = max(c[2] for c in caps)
    sizes = (1, len(candidates), len(candidates), sorted_capacity, block_capacity,
             effective_E, effective_E, effective_E + 1, effective_E + 1)
    (num_blocks, enabled, rows, sorted_ids, expert_ids, counts, fill_counter, row_offsets,
     block_offsets) = torch.empty(sum(sizes), dtype=torch.int32, device=topk_ids.device).split(sizes)
    counts.zero_()
    n_big = max(sorted_capacity, numel, effective_E)
    _fill_and_count_routes[(triton.cdiv(n_big, 1024),)](
        topk_ids, sorted_ids, counts, fill_counter, numel, sorted_capacity, effective_E,
        BLOCK_SIZE=1024, num_warps=4,
    )
    padded = list(candidates) + [candidates[0]] * (4 - len(candidates))
    _select_align[(1,)](
        counts, row_offsets, block_offsets, num_blocks, selected, enabled, rows,
        selected if outside is None else outside,
        *(int(c[i]) for i in (0, 1) for c in padded),
        *(float(c[i]) for i in (2, 3) for c in padded),
        *(int(c[i]) for i in (4, 5) for c in padded),
        effective_E, triton.next_power_of_2(effective_E), len(candidates), outside is not None,
        num_warps=8,
    )
    # Block offsets make the ordinary owner search block-size independent.
    _fill_expert_ids[(triton.cdiv(block_capacity, 256),)](
        block_offsets, expert_ids, num_blocks, 1, effective_E, effective_E.bit_length(),
        BLOCK_SIZE=256, num_warps=4, num_stages=3,
    )
    _scatter[(triton.cdiv(numel, 256),)](
        topk_ids, sorted_ids, row_offsets, fill_counter, numel, effective_E,
        BLOCK_SIZE=256, num_warps=8, num_stages=3,
    )
    return sorted_ids, expert_ids, enabled, rows


def moe_align_block_size_adaptive(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    tasks64: torch.Tensor,
    tasks16: torch.Tensor,
    task_counts: torch.Tensor,
    *,
    alignment_storage: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the four-stage large align and fill adaptive task queues in place.

    This callback is defined for the ordinary aligner's four-stage route range
    and BM16 alignment.  ``num_experts`` is the physical expert-row count; the
    align output retains its extra sentinel expert while both task queues
    exclude it.  The three output buffers must use the fixed capacities
    supplied by ``bigrabbit.kernel.nowag.cuda_ops.adaptive_task_capacities``.
    """
    if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
        raise ValueError("topk_ids must be contiguous int32")
    if not topk_ids.is_cuda:
        raise ValueError("topk_ids must be a CUDA tensor")
    numel = topk_ids.numel()
    if not uses_large_moe_align(numel):
        raise ValueError("adaptive align requires the four-stage route range")
    if block_size != 16:
        raise ValueError("adaptive align requires block_size=16")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")

    active_experts = min(numel, num_experts)
    capacity64 = max(1, numel // 64)
    capacity16 = max(
        1,
        min(
            numel,
            4 * num_experts,
            (numel + 15 * active_experts) // 16,
        ),
    )
    expected = (
        (tasks64, (capacity64, 2), "tasks64"),
        (tasks16, (capacity16, 2), "tasks16"),
        (task_counts, (2,), "task_counts"),
    )
    for tensor, shape, name in expected:
        if (
            tensor.dtype != torch.int32
            or not tensor.is_contiguous()
            or tensor.device != topk_ids.device
            or tuple(tensor.shape) != shape
        ):
            raise ValueError(
                f"{name} must be contiguous int32{shape} on the route device"
            )

    device = topk_ids.device
    effective_E, max_num_tokens_padded, max_num_m_blocks = _alignment_capacities(
        numel,
        block_size,
        num_experts,
    )
    if alignment_storage is None:
        sorted_token_ids = torch.empty(
            (max_num_tokens_padded,), dtype=torch.int32, device=device
        )
        expert_ids = torch.empty(
            (max_num_m_blocks,), dtype=torch.int32, device=device
        )
        num_tokens_post_pad = torch.empty(
            (1,), dtype=torch.int32, device=device
        )
        fill_counter = torch.empty(
            (effective_E,), dtype=torch.int32, device=device
        )
        cumsum = torch.empty(
            (effective_E + 1,), dtype=torch.int32, device=device
        )
        counts = torch.zeros(
            (effective_E,), dtype=torch.int32, device=device
        )
    else:
        (
            sorted_token_ids,
            expert_ids,
            num_tokens_post_pad,
            fill_counter,
            cumsum,
            counts,
        ) = _alignment_buffers_from_storage(
            alignment_storage=alignment_storage,
            topk_ids=topk_ids,
            block_size=block_size,
            num_experts=num_experts,
        )
        assert counts is not None
        counts.zero_()

    sorted_numel = max_num_tokens_padded
    _count_routes(
        topk_ids, sorted_token_ids, counts, fill_counter, numel, sorted_numel, effective_E,
    )

    _cumsum_experts_adaptive[(1,)](
        counts,
        cumsum,
        num_tokens_post_pad,
        tasks64,
        tasks16,
        task_counts,
        effective_E,
        block_size,
        triton.next_power_of_2(effective_E),
    )

    grid_eids = lambda meta: (
        triton.cdiv(max(max_num_m_blocks, 1), meta["BLOCK_SIZE"]),
    )
    _fill_expert_ids[grid_eids](
        cumsum,
        expert_ids,
        num_tokens_post_pad,
        block_size,
        effective_E,
        effective_E.bit_length(),
        BLOCK_SIZE=256,
        num_warps=4,
        num_stages=3,
    )

    grid3 = lambda meta: (triton.cdiv(max(numel, 1), meta["BLOCK_SIZE"]),)
    _scatter[grid3](
        topk_ids,
        sorted_token_ids,
        cumsum,
        fill_counter,
        numel,
        effective_E,
        BLOCK_SIZE=256,
        num_warps=8,
        num_stages=3,
    )
    return sorted_token_ids, expert_ids, num_tokens_post_pad


def moe_align_block_size_adaptive_tail64(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    tasks64: torch.Tensor,
    tasks16: torch.Tensor,
    task_counts: torch.Tensor,
    *,
    alignment_storage: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run large align and fold residuals of 49..63 rows into BM64."""
    if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
        raise ValueError("topk_ids must be contiguous int32")
    if not topk_ids.is_cuda:
        raise ValueError("topk_ids must be a CUDA tensor")
    numel = topk_ids.numel()
    if not uses_large_moe_align(numel):
        raise ValueError("adaptive align requires the four-stage route range")
    if block_size != 16:
        raise ValueError("adaptive align requires block_size=16")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")

    from bigrabbit.kernel.nowag.cuda_ops import adaptive_tail64_task_capacities

    capacity64, capacity16 = adaptive_tail64_task_capacities(
        num_routes=numel,
        num_experts=num_experts,
    )
    expected = (
        (tasks64, (capacity64, 2), "tasks64"),
        (tasks16, (capacity16, 2), "tasks16"),
        (task_counts, (2,), "task_counts"),
    )
    for tensor, shape, name in expected:
        if (
            tensor.dtype != torch.int32
            or not tensor.is_contiguous()
            or tensor.device != topk_ids.device
            or tuple(tensor.shape) != shape
        ):
            raise ValueError(
                f"{name} must be contiguous int32{shape} on the route device"
            )

    device = topk_ids.device
    effective_E, max_num_tokens_padded, max_num_m_blocks = (
        _alignment_capacities(numel, block_size, num_experts)
    )
    if alignment_storage is None:
        sorted_token_ids = torch.empty(
            (max_num_tokens_padded,), dtype=torch.int32, device=device
        )
        expert_ids = torch.empty(
            (max_num_m_blocks,), dtype=torch.int32, device=device
        )
        num_tokens_post_pad = torch.empty(
            (1,), dtype=torch.int32, device=device
        )
        fill_counter = torch.empty(
            (effective_E,), dtype=torch.int32, device=device
        )
        cumsum = torch.empty(
            (effective_E + 1,), dtype=torch.int32, device=device
        )
        counts = torch.zeros(
            (effective_E,), dtype=torch.int32, device=device
        )
    else:
        (
            sorted_token_ids,
            expert_ids,
            num_tokens_post_pad,
            fill_counter,
            cumsum,
            counts,
        ) = _alignment_buffers_from_storage(
            alignment_storage=alignment_storage,
            topk_ids=topk_ids,
            block_size=block_size,
            num_experts=num_experts,
        )
        assert counts is not None
        counts.zero_()

    sorted_numel = max_num_tokens_padded
    _count_routes(
        topk_ids, sorted_token_ids, counts, fill_counter, numel, sorted_numel, effective_E,
    )

    _cumsum_experts_adaptive[(1,)](
        counts,
        cumsum,
        num_tokens_post_pad,
        tasks64,
        tasks16,
        task_counts,
        effective_E,
        block_size,
        triton.next_power_of_2(effective_E),
        TAIL64=True,
    )

    grid_eids = lambda meta: (
        triton.cdiv(max(max_num_m_blocks, 1), meta["BLOCK_SIZE"]),
    )
    _fill_expert_ids[grid_eids](
        cumsum,
        expert_ids,
        num_tokens_post_pad,
        block_size,
        effective_E,
        effective_E.bit_length(),
        BLOCK_SIZE=256,
        num_warps=4,
        num_stages=3,
    )

    grid3 = lambda meta: (triton.cdiv(max(numel, 1), meta["BLOCK_SIZE"]),)
    _scatter[grid3](
        topk_ids,
        sorted_token_ids,
        cumsum,
        fill_counter,
        numel,
        effective_E,
        BLOCK_SIZE=256,
        num_warps=8,
        num_stages=3,
    )
    return sorted_token_ids, expert_ids, num_tokens_post_pad


__all__ = [
    "moe_align_block_size",
    "moe_align_block_size_adaptive",
    "moe_align_block_size_adaptive_tail64",
    "moe_align_select",
    "moe_align_workspace_int32_elements",
    "uses_large_moe_align",
]
