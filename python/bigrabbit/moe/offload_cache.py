from __future__ import annotations

import math
import os
from bisect import bisect_left
from copy import copy
from dataclasses import dataclass, field
from itertools import islice
from statistics import median
from typing import TYPE_CHECKING, Iterator, Sequence

import numpy as np
import torch
from flashlib.kernels.slot_cache import N_STATS, Stat

# Fuse the per-bank expert copies into a single multi-bank launch (one per copy_missing
# instead of one per bank). Set BIGRABBIT_FUSED_COPY=0 to force the legacy per-bank path
# (kept for A/B profiling). Falls back to per-bank automatically if a bank's row bytes or
# base address are not 16-byte aligned.
_FUSED_COPY = os.getenv("BIGRABBIT_FUSED_COPY", "1").strip().lower() not in {"0", "false", "no", "off"}

# Resident group copies run beside the active group's GEMMs: two blocks per bank still
# fill PCIe (Flash-Next: 111 ms per two layers, as with eight) while slowing the
# concurrent 8K-row tile by ~4% instead of ~30%; one block drops PCIe ~10%.
_RESIDENT_COPY_BLOCKS_PER_BANK = 2
# Only the admission stream runs beside the expert GEMM. Its blocks must fit
# alongside the compute blocks. Demand copies precede the GEMM on its stream.
_HYBRID_COPY_THREADS = 256


def short_prefill_rows(num_experts: int, top_k: int) -> float:
    """Prefill rows below which a chunk loads only its routed experts into the slot cache
    instead of streaming the whole layer."""
    return num_experts * math.log(2 * num_experts) / top_k

# Resident group admission hard-pins its existing hits before filling misses.
# Each full-layer ensure gives newly admitted pages a finite epoch; end-of-group
# converts the complete working set back to a finite tie-break epoch.
_RESIDENT_PINNED_USAGE = (1 << 63) - 1

from bigrabbit.moe.expert_format import _BANK_SCHEMAS, _OPTIONAL_BANKS
from bigrabbit.moe.pool_policy import split_slots
from bigrabbit.runtime.streaming import WeightStream
from bigrabbit.utils import div_ceil, init_logger

if TYPE_CHECKING:
    from bigrabbit.moe.offload_kernels import HybridRoutes

logger = init_logger(__name__)

# vLLM's marlin grouped-GEMM hands the full [cache_size] slot cache as its expert
# dimension; moe_align_block_size requires round_up(experts, 32) < 1024, i.e. <= 992.
MARLIN_MAX_CACHE_SIZE = 992


@dataclass(frozen=True)
class ResidentExpertStage:
    """Opaque execution stage backed by one stable resident expert working set: the model runs
    layers ``[start_layer, end_layer)`` while the cache's expert layers ``experts`` stay
    resident. The first stage also runs the leading model layers that have no experts."""

    index: int
    start_layer: int
    end_layer: int
    experts: tuple[int, int]


class ResidentExpertSession:
    """Own one resident-wave cache lifecycle without exposing slots or CUDA events."""

    def __init__(
        self,
        cache: OffloadMoeCache,
        stages: tuple[ResidentExpertStage, ...],
    ) -> None:
        self._cache = cache
        self._stages = stages
        self._closed = False

    @property
    def stage_count(self) -> int:
        return len(self._stages)

    def stage(self, index: int) -> ResidentExpertStage:
        if self._closed:
            raise RuntimeError("resident expert session is closed")
        try:
            return self._stages[index]
        except IndexError as exc:
            raise ValueError(f"resident stage index {index} is out of range") from exc

    def _group(self, index: int) -> _ExpertGroup:
        return _ExpertGroup(self._cache, *self.stage(index).experts)

    def _active(self, index: int) -> bool:
        return self._cache._weights.current == self._group(index)

    def begin(self, index: int) -> ResidentExpertStage:
        """One resident stage can span several static tiles: only its first begin loads it."""
        self._cache._weights.begin(self._group(index))
        return self._stages[index]

    def hint_next(self, index: int) -> bool:
        weights = self._cache._weights
        if index < 1 or not self._active(index - 1):
            raise ValueError("resident next-stage hint must be consecutive")
        return weights.hint_next(self._group(index))

    def complete(
        self,
        index: int,
        *,
        next_start_layer: int | None,
    ) -> int | None:
        """Release one stage and resolve its sequential successor."""
        if not self._active(index):
            raise RuntimeError("completed resident stage is not active")
        weights = self._cache._weights
        prefetched = weights.prefetched is not None
        if prefetched and next_start_layer != self._stages[index + 1].start_layer:
            raise RuntimeError("prefetched resident stage does not match execution progress")
        weights.complete()
        if prefetched:
            return index + 1
        if next_start_layer is None:
            return None
        next_index = index + 1
        if (
            next_index < self.stage_count
            and self._stages[next_index].start_layer == next_start_layer
        ):
            return next_index
        raise RuntimeError(
            f"resident stage {index} cannot advance to layer {next_start_layer}"
        )

    def close(self) -> None:
        weights = self._cache._weights
        if weights.current is not None or weights.prefetched is not None:
            raise RuntimeError("cannot close a resident expert session with active work")
        self._closed = True
        self._cache._close_resident_wave()

    def cancel(self) -> None:
        if self._closed:
            return
        self._cache._weights.cancel()
        self._closed = True
        self._cache._close_resident_wave()


@dataclass(frozen=True)
class _ExpertGroup:
    """Expert layers ``[start, end)`` as one weight group; item ``i`` is layer ``start + i``.
    A miss outside the group takes, in order, an empty slot, a page this wave already
    borrowed, or (while the wave may borrow more) the coldest page: least recently used, or
    least routed under LRFU."""

    cache: OffloadMoeCache = field(compare=False)
    start: int
    end: int

    def prepare(self, slot: int, ahead: bool) -> int | None:
        return self.cache._prepare_group(self, slot, ahead)

    def copy(self, slot: int, offset: int) -> None:
        self.cache._copy_group_layer(slot, offset, self.start + offset)

    def activate(self, slot: int) -> None:
        self.cache._activate_group(self.start, self.end)

    def release(self, slot: int) -> None:
        self.cache._release_group(self.start, self.end)


@dataclass
class OffloadMoeCache:
    num_layers: int
    num_experts: int
    cache_size: int
    device: torch.device
    # The model layer of each expert layer and the model's layer count. Resident stages name
    # model layers, the cache its expert layers; the last stage runs to the model's last layer.
    moe_layer_ids: tuple[int, ...]
    model_layers: int
    cache_policy: str = "lrfu"
    prefill_overlap: bool = False
    # Wave batching requests this many consecutive expert layers per resident group.
    # All prefill and decode routes share one canonical slot pool; an admitted
    # group pins its full G*E working set in that pool across tiles, reuses
    # completed borrowed pages, then unpins (without discarding) it after the
    # group's queued compute completes.  Zero selects the ordinary prefill layouts.
    prefill_group_size: int = 0
    # Accepted CLI setting; both values reuse resident hits in their physical slots.
    prefill_hit_d2d: bool = False
    # "bf16" (default, dense expert weights) or one of the NVFP4 bank layouts:
    # "nvfp4" (native ModelOpt rows, BigRabbit Triton kernels), "nvfp4_marlin"
    # (Marlin-tiled, vLLM W4A16 GEMM, sm_80-99) or "nvfp4_b12x" (flashinfer SM12x
    # W4A16). The format names its bank layout (_BANK_SCHEMAS) and which kernels
    # may read the banks; the cache machinery itself is layout-agnostic.
    quant_format: str = "bf16"
    # Decode mode + bank layout; per-layer CPU routing is cpu_layer_ids. "gpu":
    # GPU-tiled banks, all decode on GPU (stream misses over PCIe into the slot
    # cache, GEMM on GPU). "cpu": native (CPU-readable) banks + a CPU executor;
    # decode computes experts on the CPU (the slot cache only backs the prefill
    # double buffer). "hybrid": native banks + a CPU executor + a full slot cache;
    # each layer fetches a capped subset of its misses over PCIe (``hybrid_max_fetch``
    # / ``hybrid_costs`` below; the GPU computes those plus the hits) and the
    # CPU absorbs the overflow misses, then the partials merge. The CPU executor is
    # attached (set_cpu_executor) for cpu/hybrid, set whenever >=1 layer decodes on the CPU.
    decode_target: str = "gpu"
    # hybrid only: max experts fetched over PCIe per (layer, decode step); the rest
    # of that step's misses are computed on the CPU. 0 -> never fetch (CPU does every
    # miss, the GPU cache stays cold); large -> behaves like pure offload.
    hybrid_max_fetch: int = 1
    # hybrid only: the benched (c_pcie, t_pcie, c_cpu, t_cpu) in µs -- fixed and per-expert
    # cost of a PCIe fetch and of the CPU's misses. When set they replace the fixed cap: each
    # step fetches the count that finishes the two sides soonest, and they cap how many CPU
    # misses are admitted for the next step (None: all are). The same for every pool;
    # price_hybrid's per-pool measurements replace it.
    hybrid_costs: tuple[float, float, float, float] | None = None
    # hybrid only: a short prefill chunk computes the misses few of its rows pick on the CPU
    # instead of copying them (needs hybrid_costs; prefill_cpu_split).
    hybrid_prefill_cpu: bool = False
    # Expert pool of each layer (None: one pool). Layers whose banks differ in row shape keep
    # their slots in separate pools; a layer's slot ids, LRU and bank views are its pool's.
    pool_of_layer: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        policy_ids = {"lru": 0, "lrfu": 1}
        assert self.cache_policy in policy_ids
        assert self.decode_target in ("gpu", "cpu", "hybrid"), self.decode_target
        assert self.quant_format in _BANK_SCHEMAS, f"unknown quant_format {self.quant_format!r}"
        # Attached by the engine for decode_target == "cpu" (CpuMoeExecutor); None
        # for the GPU decode path.
        self.cpu_executor = None
        # MoE layer ids whose decode runs on the CPU executor; the rest use the GPU
        # offload/PCIe path. Set by the engine after construction (empty = all-GPU,
        # all layers = the plain --moe-backend cpu case).
        self.cpu_layer_ids: frozenset = frozenset()
        # hybrid only, per pool and CPU layout, from price_hybrid: (c_pcie, t_pcie, c_cpu, t_cpu) µs (None: the
        # uniform hybrid_costs), and µs of a CPU expert picked by r rows at index r = 1..8
        # (None: t_cpu for any rows).
        self._pool_costs: list[tuple[float, float, float, float]] | None = None
        self._row_cost: list[torch.Tensor] | None = None
        self.fetch_contention = self.cpu_contention = 1.0
        self.wait_state = None
        self.pool_of_layer = tuple(self.pool_of_layer or (0,) * self.num_layers)
        self.cost_of_layer = self.pool_of_layer
        assert len(self.pool_of_layer) == self.num_layers, (len(self.pool_of_layer), self.num_layers)
        assert len(self.moe_layer_ids) == self.num_layers, (len(self.moe_layer_ids), self.num_layers)
        self.num_pools = max(self.pool_of_layer) + 1
        # The CPU-device reference paths below address one pool.
        assert self.num_pools == 1 or self.device.type == "cuda", "expert pools need a CUDA cache"
        self._pool_layers = [self.pool_of_layer.count(p) for p in range(self.num_pools)]
        self._pool_mask = torch.tensor(
            [[p == q for q in self.pool_of_layer] for p in range(self.num_pools)],
            device=self.device).unsqueeze(-1)
        # num_experts floor + nvfp4_marlin slot cap, shared with the runtime-rebuild path.
        self.validate_rebuild(self.cache_size)
        assert self.prefill_group_size >= 0, "prefill_group_size must be >= 0"
        assert not self.prefill_overlap or self.cache_size >= self.required_slots, (
            "Prefill overlap does not fit its expert working set: "
            f"cache_size={self.cache_size}, required_slots={self.required_slots}"
        )
        self._set_pool_sizes()
        self.cache_policy_id = policy_ids[self.cache_policy]
        self.slot_for_id = torch.full(
            (self.num_layers, self.num_experts),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        # Reverse map, in the flat id space flashlib's slot_cache works in:
        # id == layer_id * num_experts + expert, so one array replaces the (layer,
        # expert) pair and evicting a slot needs no decode.
        self.id_of_slot = torch.full(
            (self.cache_size,),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self.usage = torch.zeros(
            (self.cache_size,), dtype=torch.int64, device=self.device
        )
        self.step = torch.zeros((), dtype=torch.int64, device=self.device)
        self.active_mask = torch.zeros((self.num_experts,), dtype=torch.int32, device=self.device)
        # flashlib lru_ensure accepts arbitrary query length K and requires both
        # output plans to hold min(K, C) rows.  C is therefore the fixed upper
        # bound even when the logical expert domain E is smaller.
        self._allocate_lru_plan_buffers()
        self._allocate_joint_group_mask_buffers()
        self._allocate_resident_prefetch_plan_buffers()
        self.num_indices = torch.zeros((1,), dtype=torch.int64, device=self.device)
        # Resident admission queries a layer's immutable logical ids and writes
        # the physical slots into a separate reusable output.
        self._joint_expert_ids: torch.Tensor | None = None
        self._joint_admit_ids: torch.Tensor | None = None
        if self.prefill_overlap or self.prefill_group_size:
            self._joint_expert_ids = torch.arange(
                self.num_experts, dtype=torch.int32, device=self.device
            )
            self._joint_admit_ids = torch.empty_like(self._joint_expert_ids)
        # hybrid only: full missing count BEFORE the per-step fetch cap (num_indices holds
        # the capped count that copy_missing actually fetches). The difference is what the
        # CPU computes this step. Written by the hybrid ensure kernel.
        self.num_missing_full = torch.zeros((1,), dtype=torch.int64, device=self.device)
        # Last target use: LRU counts cache calls, LRFU counts completed forwards.
        # Resident-group decode must share LRFU's history with ordinary decode.
        self.expert_recency = torch.full(
            (self.num_layers, self.num_experts), -1, dtype=torch.int64, device=self.device
        )
        self.hybrid_round = torch.zeros((), dtype=torch.int64, device=self.device)
        # Counts survive eviction. Side-copy slots stay protected until the forward joins.
        self.expert_count = torch.zeros(
            (self.num_layers, self.num_experts), dtype=torch.float32, device=self.device
        )
        self.admit_in_flight = torch.zeros_like(self.usage, dtype=torch.bool)
        self.evicted_at = torch.zeros_like(self.expert_recency)
        self._hybrid_round_pending = False
        self._resident_wave_active = False
        self._prefill_wave_active = False
        self._prefill_wave_owned = torch.zeros_like(self.usage, dtype=torch.bool)
        self._prefill_wave_limits = [0] * self.num_pools
        # hybrid only: per layer, the CPU misses the ensure kernel admitted for the next step
        # (slot, layer-local row) and their count. Per layer because a layer's admission copy
        # may still read them while later layers write theirs.
        self.admit_slots = torch.zeros(
            (self.num_layers, self.num_experts), dtype=torch.int32, device=self.device
        )
        self.admit_src = torch.zeros_like(self.admit_slots)
        self.admit_num = torch.zeros((self.num_layers,), dtype=torch.int64, device=self.device)
        self._admit_stream: torch.cuda.Stream | None = None
        self._admit_pending = False
        # Host source banks (one [num_experts, ...] tensor per layer, so layers can
        # carry independent host attributes -- see layer_residency) and their GPU
        # slot caches, keyed by the format's bank schema (attached by
        # set_bank_sources). Each pool's slot cache is one tensor per bank.
        self.bank_schema = _BANK_SCHEMAS[self.quant_format]
        self.bank_sources: dict[str, list[torch.Tensor]] = {}
        self.pool_caches: list[dict[str, torch.Tensor]] = []
        # With a shared runtime the banks live on its physical blocks at addresses for every
        # slot the cache may ever use; only each pool's first usable slots are mapped. Slots
        # past them are never chosen (usage pinned at the maximum); runtime memory nobody needs
        # is lent as more of them and recalled, newest loan first, when the runtime needs it.
        self.slot_units = None  # one Units per pool
        # Prefill activations borrow the top owned slots of each pool (reserve_prefill): up to
        # _prefill_slots[p] of them, _claimed[p] given up now. _prefill_steps[k] is the claim
        # that frees the arena's first k+1 byte runs: (claimed per pool, arena bytes).
        self._prefill_slots: list[int] = []
        self._prefill_steps: list[tuple[list[int], int]] = []
        self.prefill_claim_bytes = 0  # arena bytes the current claim covers
        self.prefill_claims = self.prefill_returns = 0  # claims opened and handed back
        self.profile: list[int] = []  # flat expert ids to load into empty slots, hottest first
        # Per-layer host residency (HostResidency values). The GPU movement paths
        # (fused gather, prefill DMA) require "pinned"; other residency classes
        # are not supported here and are rejected by set_bank_sources.
        self.layer_residency: list[str] = []
        # marlin/b12x per-expert global scales ([L*E], GPU resident, see set_alphas).
        self.gate_up_alpha: torch.Tensor | None = None
        self.down_alpha: torch.Tensor | None = None
        # Joint cannot derive per-slot scales from the globally mutable inverse
        # map while later group layers are admitted on the copy stream.  Keep one
        # stable full-slot scale view per resident group position instead.
        self._joint_gate_up_alpha_slots: torch.Tensor | None = None
        self._joint_down_alpha_slots: torch.Tensor | None = None
        # Format-wide read-only tensors (the NoWAG codebook), never replicated per
        # slot. Keep both views alive: GPU compute reads ``shared`` while cpu/hybrid
        # reads the host tensors directly from the persistent CPU worker pool.
        self.shared: dict[str, torch.Tensor] = {}
        self.host_shared: dict[str, torch.Tensor] = {}
        # Decode miss-rate counters (the /v1/stats window counts read them). Accumulated
        # on-device (no per-step host sync); read via ``cumulative_stats_snapshot``. Graph-safe:
        # the ``+=`` is captured into the decode graph and re-executes with each replay's REAL
        # routing. The only graph artifact is a one-off warm-up increment at capture time
        # (<0.1% over a session).
        self.collect_stats = True
        # [num_layers, N_STATS] -- ensure_experts passes lru_stats[layer_id] straight to
        # the kernel, which accumulates in the same launch. The stat_* tensors below are
        # the hybrid path's: views of one buffer its kernel accumulates into the same way.
        self.lru_stats = torch.zeros(
            (self.num_layers, N_STATS), dtype=torch.int64, device=self.device
        )
        # (missing, fetched, active, calls, admitted, replaced-recent, missed-again)
        stat_buf = torch.zeros(7 + 4 * self.num_layers, dtype=torch.int64, device=self.device)
        self.hybrid_stats = (stat_buf[:7], stat_buf[7:])
        # hybrid only: stat_fetched counts the experts actually fetched over PCIe (<= stat_missing).
        # The CPU computes stat_missing - stat_fetched of them, and stat_admitted of those are
        # copied in off the critical path for the next step.
        (self.stat_missing, self.stat_fetched, self.stat_active, self.stat_calls,
         self.stat_admitted, self.stat_replaced_recent, self.stat_missed_again) = stat_buf[:7].unbind()
        # Per-layer counterparts of the scalars above (indexed by MoE-layer id). Same
        # device-side accumulation (graph-safe: layer_id is a static index per graph node),
        # so one req's per-layer miss rate is readable via decode_miss_stats_per_layer().
        per_layer = stat_buf[7:].view(self.num_layers, 4)
        self.stat_missing_layer, self.stat_fetched_layer = per_layer[:, 0], per_layer[:, 1]
        self.stat_active_layer, self.stat_steps_layer = per_layer[:, 2], per_layer[:, 3]
        # How often decode routed to each (layer, expert): counted from the raw expert ids
        # before the decode kernels rewrite them to slots; the saved profile ranks by it.
        self.decode_freq = torch.zeros(
            (self.num_layers, self.num_experts), dtype=torch.int64, device=self.device
        )
        # Fused multi-bank copy descriptor (built by set_bank_sources/_build_copy_plan).
        # Source pointers are per layer (_copy_src_ptrs[layer_id] -> [num_banks] device
        # tensor); dst/feat are per pool.
        self._copy_fused_ok = False
        self._copy_dst_ptrs: list[torch.Tensor] = []
        self._copy_src_ptrs: list[torch.Tensor] | None = None
        self._copy_feat_bytes: list[torch.Tensor] = []
        # The layer whose misses ensure_experts/materialize_layer staged last; consumed
        # by copy_missing to pick the per-layer source (part of the same pending-copy
        # state as evict_slots/src_indices/num_indices).
        self._pending_src_layer: int | None = None
        self.prefill_copy_stream: torch.cuda.Stream | None = None
        # Resident groups being read and prefetched (prefill overlap only).
        self._weights: WeightStream | None = None
        self._prefill_buffer_layer: list[int | None] = []
        self.prefill_hit_rows = 0
        self.prefill_total_rows = 0
        self.prefill_layer_prepares = 0
        self.prefill_h2d_bytes = 0
        self._expert_row_bytes = 0
        # Joint's total is statically E rows per admitted layer, so keep it on
        # the host.  Dynamic misses accumulate in lru_ensure's existing stats
        # output, avoiding a separate device add after every admission.
        self.joint_prefill_total_rows = 0
        self.joint_prefill_lru_stats = torch.zeros(
            (self.num_layers, N_STATS), dtype=torch.int64, device=self.device
        )

    def _set_pool_sizes(self) -> None:
        """Split ``cache_size`` into the pools; every slot is usable until a runtime owns them."""
        self.pool_sizes = split_slots(self.cache_size, self._pool_layers, self._pool_floor)
        self.pool_offsets = [sum(self.pool_sizes[:p]) for p in range(self.num_pools)]
        self._owned, self._usable = list(self.pool_sizes), list(self.pool_sizes)
        self._usable_device = torch.tensor(self._usable, dtype=torch.int32, device=self.device)
        self._claimed = [0] * self.num_pools

    @property
    def _pool_floor(self) -> int:
        return (2 if self.prefill_overlap and not self.prefill_group_size else 1) * self.num_experts

    @property
    def owned_slots(self) -> int:
        """Execution-minimum slots; usable slots past them are reclaimable loans."""
        return sum(self._owned)

    @property
    def resident_bytes(self) -> int:
        tensors = [t for pool in self.pool_caches for t in pool.values()]
        if self.slot_units is not None:
            return self.slot_units[0].blocks.held_bytes(tensors)
        return sum(t.numel() * t.element_size() for t in tensors)

    @property
    def owned_bytes(self) -> int:
        return self._owned_physical_bytes if self.slot_units is not None else self.resident_bytes

    @property
    def usable_slots(self) -> int:
        return sum(self._usable)

    @property
    def expert_row_bytes(self) -> int:
        """Bytes one slot holds, the mean over layers."""
        return self._expert_row_bytes

    @property
    def _stageable(self) -> list[int]:
        """Owned slots a resident group may use: the prefill's claim is not among them."""
        return [owned - claimed for owned, claimed in zip(self._owned, self._claimed)]

    def _pool_range(self, layer_id: int) -> tuple[int, int, int]:
        """(pool, first global slot, slot count) of a layer's pool."""
        p = self.pool_of_layer[layer_id]
        return p, self.pool_offsets[p], self.pool_sizes[p]

    def pool_state(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        """(id_of_slot, usage, slot count) of a layer's pool, whose slots are pool-local."""
        _, lo, size = self._pool_range(layer_id)
        return self.id_of_slot[lo:lo + size], self.usage[lo:lo + size], size

    def _pairs(self, pool: int) -> list[tuple[list[torch.Tensor], torch.Tensor]]:
        """(per-layer sources, pool cache) per bank in schema order."""
        return [(self.bank_sources[n], self.pool_caches[pool][n]) for n in self.bank_schema]

    def _pools_fit(self, layers) -> bool:
        """Whether the working sets of ``layers`` fit their pools' owned slots together. Owned
        slots are mapped for good and the same on every TP rank, so ranks plan the same stages;
        a loan may be recalled by one rank alone, and the rest of the addresses are unmapped."""
        used = [0] * self.num_pools
        for layer in layers:
            used[self.pool_of_layer[layer]] += self.num_experts
        return all(u <= owned for u, owned in zip(used, self._stageable))

    def measure_hybrid_us(self) -> list[list[float]]:
        """One copy timing per pool, one CPU timing per weight layout in it."""
        from bigrabbit.moe.benchbw import measure_cpu_us

        layouts = list(zip(self.pool_of_layer, self.cpu_executor.layer_layout))
        prices = {}
        copies = []
        hi = min(8, self.num_experts)
        rng = torch.Generator(device=self.device)
        for p in range(self.num_pools):
            layer = self.pool_of_layer.index(p)
            slots = torch.arange(hi, dtype=torch.int32, device=self.device)
            src = torch.randperm(self.num_experts, generator=rng, device=self.device)[:hi].to(torch.int32)
            count = torch.empty(1, dtype=torch.int64, device=self.device)

            def time_us(n: int) -> float:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                count.fill_(n)
                start.record()
                for _ in range(10):
                    self._copy_missing_plan(layer, slots, src, count)
                end.record()
                end.synchronize()
                return start.elapsed_time(end) * 100  # ms per 10 copies -> µs per copy

            time_us(hi)  # warm the kernel
            samples = [(time_us(1), time_us(hi)) for _ in range(15)]
            slope = median((many - one) / (hi - 1) for one, many in samples)
            if slope <= 0:
                slope = median(many for _, many in samples) / hi
            fixed = max(0.0, median(one for one, _ in samples) - slope)
            prices[layouts[layer]] = p
            copies.append([fixed, slope])
        # GGUF can pad different weight types into the same physical slots.
        # Keep the first layout at the pool index and append any others.
        for layout in layouts:
            prices.setdefault(layout, len(prices))
        self.cost_of_layer = tuple(prices[layout] for layout in layouts)
        return [copies[p] + measure_cpu_us(self.cpu_executor, layouts.index((p, kind)))
                for p, kind in prices]

    def price_hybrid(self, contention: float, cpu_contention: float, pools: list[list[float]], ranks: int) -> None:
        """Apply the measured shares of standalone bandwidth only to per-expert work."""
        if ranks == 1:
            # Rows × layers: retry interval, remaining splits, deadline, bypass count.
            self.wait_state = torch.zeros((self.cpu_executor.max_tokens, self.num_layers, 4),
                                          device=self.device, dtype=torch.int64)
        self.fetch_contention = contention
        self.cpu_contention = cpu_contention
        self._pool_costs = [(fixed, us / contention, cpu_fixed, cpu_us / cpu_contention)
                            for fixed, us, cpu_fixed, cpu_us, *_ in pools]
        self._row_cost = [torch.tensor([0.0, *(t / cpu_contention for t in pool[3:])],
                                       dtype=torch.float32, device=self.device) for pool in pools]

    def alternate_capture(self, batch, ranks: int):
        """A single target request can fetch every miss and skip CPU dispatch."""
        # LRFU has room for the current layer without any in-flight admissions.
        # Independent replay timers cannot make a joint decision across TP ranks.
        if (self._pool_costs is None or self.cache_policy != "lrfu"
                or not hasattr(self.cpu_executor, "output_dtype")
                or ranks != 1 or batch.size != 1 or batch.draft_experts is not None):
            return None
        gpu = copy(batch)
        gpu.fetch_all_experts = True
        return gpu

    def _costs(self, index: int) -> tuple[float, float, float, float] | None:
        return self._pool_costs[index] if self._pool_costs else self.hybrid_costs

    def prefill_cpu_split(self, layer_id: int, topk_ids: torch.Tensor):
        """Split a short prefill chunk's routes: ``(gpu_ids, cpu_ids)``, each ``topk_ids`` with
        the other side's routes at -1, or None to copy every routed expert. The CPU takes the
        k missing experts the fewest rows route to; k makes the slower of the CPU work and the
        copy of the other misses soonest done, by the hybrid costs (µs). All on the device: no
        host sync."""
        rows, top_k = topk_ids.shape
        index = self.cost_of_layer[layer_id]
        costs = self._costs(index)
        if (not self.hybrid_prefill_cpu or costs is None
                or rows >= short_prefill_rows(self.num_experts, top_k)):
            return None
        c_pcie, t_pcie, c_cpu, t_cpu = costs
        ids = topk_ids.flatten().long()
        picks = torch.zeros(self.num_experts, dtype=torch.int64, device=ids.device)
        picks.index_add_(0, ids, torch.ones_like(ids))
        miss = (picks > 0) & (self.slot_for_id[layer_id] < 0)
        if self._row_cost is None:
            cost = picks * t_cpu
        else:  # benched up to 8 rows, linear past them, as the hybrid ensure kernel prices it
            cost = self._row_cost[index][picks.clamp(max=8)] * torch.where(picks > 8, picks / 8, 1.0)
        cost, order = torch.where(miss, cost, math.inf).sort()
        k = torch.arange(self.num_experts + 1, device=ids.device)
        m = miss.sum()
        cpu_us = torch.cat([cost.new_zeros(1), cost.cumsum(0)])
        cpu_us = cpu_us * torch.where(k == m, self.cpu_contention, 1.0) + c_cpu * (k > 0)
        pcie_us = (m - k) * torch.where(k == 0, t_pcie * self.fetch_contention, t_pcie) + c_pcie * (k < m)
        n_cpu = torch.where(k <= m, torch.maximum(cpu_us, pcie_us), math.inf).argmin()
        on_cpu = torch.empty_like(miss)
        on_cpu[order] = k[:-1] < n_cpu
        to_cpu = on_cpu[topk_ids.long()]
        return torch.where(to_cpu, -1, topk_ids), torch.where(to_cpu, topk_ids, -1)

    def hybrid_cost_report(self) -> dict | None:
        """The hybrid costs for logs and status (None without costs): the split of many misses
        (``fetch_fraction``, where the fixed costs vanish) and the costs in µs, the first
        pool's and ``by_pool``."""
        first = self._costs(0)
        if first is None:
            return None
        c_pcie, t_pcie, c_cpu, t_cpu = first
        costs = dict(zip(("c_pcie", "t_pcie", "c_cpu", "t_cpu"), (round(c, 1) for c in first)))
        prices = self._pool_costs or [first] * self.num_pools
        shared = [[round(c, 1) for c in price] for price in prices]
        standalone = [[round(pcie * self.fetch_contention, 1), round(cpu * self.cpu_contention, 1)]
                      for _, pcie, _, cpu in prices]
        costs["by_pool"] = shared[:self.num_pools]
        costs["standalone_by_pool"] = standalone[:self.num_pools]
        costs["pcie_contention"] = self.fetch_contention
        costs["cpu_contention"] = self.cpu_contention
        rows = [[round(c, 1) for c in t.tolist()[1:]] for t in self._row_cost or ()]
        costs["t_cpu_by_rows_by_pool"] = rows[:self.num_pools]
        costs["t_cpu_by_rows"] = rows[0] if rows else None
        if len(prices) > self.num_pools:
            costs["by_layout"] = []
            for i in range(len(prices)):
                layers = [l for l, index in enumerate(self.cost_of_layer) if index == i]
                costs["by_layout"].append(dict(
                    pool=self.pool_of_layer[layers[0]], layout=self.cpu_executor.layer_layout[layers[0]],
                    layers=layers, costs=shared[i], standalone=standalone[i], t_cpu_by_rows=rows[i]))
        return {"fetch_fraction": round(t_cpu / (t_pcie + t_cpu), 3), "costs_us": costs}

    def pool_report(self) -> list[dict[str, int]]:
        """Layers, owned slots and slot bytes of every pool, for the status."""
        return [{"layers": n, "slots": owned,
                 "slot_bytes": sum(t[0].numel() * t.element_size() for t in caches.values())}
                for n, owned, caches in zip(self._pool_layers, self._owned, self.pool_caches)]

    def _allocate_lru_plan_buffers(self) -> None:
        self.evict_slots = torch.empty(
            (self.cache_size,), dtype=torch.int32, device=self.device
        )
        self.src_indices = torch.empty(
            (self.cache_size,), dtype=torch.int32, device=self.device
        )

    def _allocate_joint_group_mask_buffers(self) -> None:
        self._joint_group_lower_mask: torch.Tensor | None = None
        self._joint_group_upper_mask: torch.Tensor | None = None
        if self.prefill_overlap or self.prefill_group_size:
            self._joint_group_lower_mask = torch.empty(
                (self.cache_size,), dtype=torch.bool, device=self.device
            )
            self._joint_group_upper_mask = torch.empty_like(
                self._joint_group_lower_mask
            )

    def _allocate_resident_prefetch_plan_buffers(self) -> None:
        """Allocate copy plans that never alias decode's pending LRU plan: one set per
        ready-event set, so the next group plans while the active group still copies."""
        self._resident_prefetch_evict_slots: torch.Tensor | None = None
        self._resident_prefetch_src_indices: torch.Tensor | None = None
        self._resident_prefetch_num_indices: torch.Tensor | None = None
        if not (self.prefill_overlap or self.prefill_group_size):
            return
        count = self.prefill_buffer_count
        self._resident_prefetch_evict_slots = torch.empty(
            (2, count, self.num_experts), dtype=torch.int32, device=self.device
        )
        self._resident_prefetch_src_indices = torch.empty_like(
            self._resident_prefetch_evict_slots
        )
        self._resident_prefetch_num_indices = torch.zeros(
            (2, count, 1), dtype=torch.int64, device=self.device
        )

    def _resident_plan(self, slot: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(evict slots, source rows, counts) of one weight-stream plan slot."""
        return (
            self._resident_prefetch_evict_slots[slot],
            self._resident_prefetch_src_indices[slot],
            self._resident_prefetch_num_indices[slot],
        )

    @property
    def effective_prefill_group_size(self) -> int:
        """Actual resident layer count after honoring the total HBM slot budget."""
        stages = self._resident_stage_ranges()
        return max((end - start for start, end in stages), default=0)

    def _resident_stage_ranges(
        self, max_layers: int | None = None
    ) -> tuple[tuple[int, int], ...]:
        if self.prefill_group_size == 0 and not self.prefill_overlap:
            return ()
        size = self.prefill_group_size or 1
        group_size = min(size, max_layers or size)
        ranges: list[tuple[int, int]] = []
        start = 0
        while start < self.num_layers:
            end = start
            used = [0] * self.num_pools
            while end < self.num_layers and end - start < group_size:
                p = self.pool_of_layer[end]
                if used[p] + self.num_experts > self._stageable[p]:
                    break
                used[p] += self.num_experts
                end += 1
            if end == start:
                break
            ranges.append((start, end))
            start = end
        return tuple(ranges)

    @property
    def required_slots(self) -> int:
        """The smallest cache this mode runs with: one expert layer for a resident group,
        two layers for plain prefill overlap, one otherwise. The engine sizes against this,
        not against the group it happened to pick first; the stages re-pack to whatever
        size results. Every pool needs it."""
        return self.num_pools * self._pool_floor

    @staticmethod
    def startup_slots(num_experts: int, prefill_group_size: int, capacity: int) -> int:
        """Slots owned until the experts are sized: two prefill buffers and a decode layer, as
        the startup probes run real prefill waves."""
        return min(capacity, (2 * (prefill_group_size or 2) + 1) * num_experts)

    @property
    def prefill_buffer_count(self) -> int:
        if self.prefill_group_size:
            return self.effective_prefill_group_size
        return 2

    def resident_stages(
        self, max_layers: int | None = None
    ) -> tuple[ResidentExpertStage, ...]:
        """Return the cache-owned execution stages for one resident wave.

        The cache registration already names the expert working set of every
        offloaded layer.  Keep the capacity arithmetic here so schedulers never
        infer it from a model's expert count.  ``max_layers`` may only shrink the
        startup group size: buffers and events are sized for it.
        """
        ranges = self._resident_stage_ranges(max_layers)
        if not ranges or ranges[-1][1] != self.num_layers:
            raise RuntimeError("resident expert stages do not fit in the cache")
        ids = self.moe_layer_ids + (self.model_layers,)
        return tuple(
            ResidentExpertStage(index, ids[start] if start else 0, ids[end], (start, end))
            for index, (start, end) in enumerate(ranges)
        )

    def preferred_group_size(self) -> int:
        """The largest group size whose every next stage can prefetch beside the active one.
        If none fits every pair, keep the full grouping and let each transition use whatever
        overlap its two groups allow."""
        def prefetch_fits(size: int) -> bool:
            stages = self._resident_stage_ranges(size)
            return all(self._pools_fit([*range(a, b), *range(c, d)])
                       for (a, b), (c, d) in zip(stages, stages[1:]))

        group = self.effective_prefill_group_size
        return next((g for g in range(group, 0, -1) if prefetch_fits(g)), group)

    def open_resident_wave(self, max_layers: int | None = None) -> ResidentExpertSession:
        """Open an opaque cache-residency lifecycle for one execution wave."""
        if self._weights is None:  # a rebuild too small for overlap turns it off
            raise RuntimeError("resident expert waves require MoE prefill overlap")
        if self._active_group is not None or self._prefetched_group is not None:
            raise RuntimeError("another resident expert wave is already active")
        session = ResidentExpertSession(self, self.resident_stages(max_layers))
        self._begin_prefill_wave(())
        self._resident_wave_active = True
        return session

    def _close_resident_wave(self) -> None:
        self._resident_wave_active = False
        self._release_prefill_wave()

    def _release_prefill_wave(self) -> None:
        if not self._prefill_wave_active:
            return
        self._wait_admission_copies()
        if self.device.type == "cuda":
            from bigrabbit.moe.offload_kernels import release_prefill_wave

            release_prefill_wave(self)
        else:
            owned = self._prefill_wave_owned
            owners = self.id_of_slot[owned]
            self.slot_for_id.view(-1)[owners[owners >= 0].long()] = -1
            self.id_of_slot[owned] = -1
            self.admit_in_flight[owned] = False
            for offset, usable in zip(self.pool_offsets, self._usable):
                usage = self.usage[offset:offset + usable]
                usage[owned[offset:offset + usable]] = 0
            owned.zero_()
        self._prefill_wave_active = False

    def _begin_prefill_wave(self, layers: Sequence[int]) -> None:
        self._wait_admission_copies()
        if not self._prefill_wave_active:
            self._prefill_wave_limits = [0] * self.num_pools
            self._prefill_wave_active = True
        rows = [0] * self.num_pools
        for layer in layers:
            rows[self.pool_of_layer[layer]] += self.num_experts
        self._prefill_wave_limits = [
            max(limit, min(needed, usable))
            for limit, needed, usable in zip(self._prefill_wave_limits, rows, self._usable)
        ]

    def set_bank_sources(
        self,
        sources: dict[str, list[torch.Tensor]],
        layer_residency: list[str] | None = None,
        blocks=None,
        owned: int | None = None,
    ) -> None:
        """Attach the host (CPU pinned) expert source banks and allocate a GPU slot
        cache per bank, following the format's bank schema.

        Every bank is a list of ``num_layers`` tensors, one ``[num_experts, ...]``
        per layer (independent allocations, so each layer can carry its own host
        attributes); each slot cache mirrors the bank's row shape and dtype as one
        unified GPU pool. The row layouts are produced by the weight loaders /
        repackers (see ``_BANK_SCHEMAS`` and :mod:`bigrabbit.moe.nvfp4_backends`)
        -- the cache machinery is layout-agnostic and just moves rows.

        With ``blocks`` (a shared runtime's PhysicalBlocks) each slot cache is an address range
        on them of which the first ``owned`` slots are mapped for good.

        ``layer_residency`` labels each layer with a ``HostResidency`` value
        (default: all pinned). Non-pinned layers have no device address, so the
        GPU movement paths cannot serve them and they are rejected here
        (platform-specific residency policies are not implemented).
        """
        from bigrabbit.moe.host_banks import HostResidency

        optional = _OPTIONAL_BANKS.get(self.quant_format, ())
        self.bank_schema = _BANK_SCHEMAS[self.quant_format] + tuple(
            name for name in optional if name in sources
        )
        assert set(sources) == set(self.bank_schema), (
            f"banks {sorted(sources)} do not match the {self.quant_format!r} "
            f"schema {self.bank_schema}"
        )
        residency = layer_residency or [HostResidency.PINNED.value] * self.num_layers
        assert len(residency) == self.num_layers, (len(residency), self.num_layers)
        if any(r != HostResidency.PINNED.value for r in residency):
            raise NotImplementedError(
                "non-pinned host bank layers need platform-specific movement "
                "paths that are not implemented; only pinned layers are served"
            )
        self.layer_residency = list(residency)
        first = [self.pool_of_layer.index(p) for p in range(self.num_pools)]
        for name in self.bank_schema:
            per_layer = sources[name]
            assert len(per_layer) == self.num_layers, (name, len(per_layer))
            for layer_id, source in enumerate(per_layer):
                head = per_layer[first[self.pool_of_layer[layer_id]]]
                assert source.is_contiguous(), f"bank {name!r} layer {layer_id} must be contiguous"
                assert source.size(0) == self.num_experts, (name, layer_id, source.shape)
                assert source.shape == head.shape and source.dtype == head.dtype, (
                    name, layer_id, source.shape, source.dtype,
                )
            self.bank_sources[name] = list(per_layer)
        self.pool_caches = [{} for _ in range(self.num_pools)]
        banks = [[] for _ in range(self.num_pools)]
        for p, size in enumerate(self.pool_sizes):
            for name in self.bank_schema:
                head = self.bank_sources[name][first[p]]
                # Zero, not empty: inactive routes read slot 0 with zero weight, and
                # 0 * uninitialized NaN would still poison the output (mapped blocks are zeroed).
                if blocks is None:
                    self.pool_caches[p][name] = torch.zeros(
                        (size, *head.shape[1:]), dtype=head.dtype, device=self.device)
                else:
                    from bigrabbit.kvcache.runtime_pool import slot_rows

                    region = f"experts.{name}" + (f".p{p}" if self.num_pools > 1 else "")
                    view, bank = slot_rows(blocks, region, (1, size, *head.shape[1:]), head.dtype)
                    self.pool_caches[p][name] = view[0]
                    banks[p].append(bank)
        if blocks is not None:
            from bigrabbit.kvcache.runtime_pool import Units

            self.slot_units = [Units(pool_banks) for pool_banks in banks]
            self._owned, self._usable = [0] * self.num_pools, [0] * self.num_pools
            self._usable_device.zero_()
            self.usage[:] = _RESIDENT_PINNED_USAGE
            # The effective group size depends on these slots, so use the count
            # priced by the runtime planner before any blocks were mapped.
            assert owned is not None
            self.own(owned)
        # Mean over layers: the bytes one slot holds on average.
        self._expert_row_bytes = sum(
            t[0].numel() * t.element_size() for per_layer in self.bank_sources.values()
            for t in per_layer
        ) // self.num_layers
        self._build_copy_plan()
        if self.prefill_overlap:
            self._init_prefill_events()

    def _build_copy_plan(self) -> None:
        """Precompute the fused multi-bank copy descriptor (base addrs + per-row bytes).

        Built once here (and on :meth:`rebuild`, which reallocates the slot caches);
        the addresses are fixed for the cache's lifetime so the descriptor tensors are
        CUDA-graph safe. Disabled (-> per-bank fallback) if any bank's row bytes or base
        address is not 16-byte aligned, or via BIGRABBIT_FUSED_COPY=0.
        """
        self._copy_fused_ok = False
        self._copy_dst_ptrs: list[torch.Tensor] = []
        self._copy_src_ptrs: list[torch.Tensor] | None = None
        self._copy_feat_bytes: list[torch.Tensor] = []
        if not _FUSED_COPY or self.device.type != "cuda" or not self.pool_caches:
            return
        from bigrabbit.kernel.pinned import device_ptr

        layer_src_ptrs = [[] for _ in range(self.num_layers)]
        for per_layer in self.bank_sources.values():
            for layer_id, source in enumerate(per_layer):
                # The kernel dereferences these on the GPU, so store each host bank's
                # device alias (== data_ptr() under UVA identity; differs on
                # Windows/WDDM).
                src_dev = device_ptr(source)
                if src_dev % 16 != 0:
                    return
                layer_src_ptrs[layer_id].append(src_dev)
        for p in range(self.num_pools):
            dst_ptrs, feats = [], []
            for _, cache in self._pairs(p):
                feat = math.prod(cache.shape[1:]) * cache.element_size()
                if feat % 16 != 0 or cache.data_ptr() % 16 != 0:
                    return  # leave fused disabled; copy_missing uses the per-bank path
                dst_ptrs.append(cache.data_ptr())
                feats.append(feat)
            dst = torch.tensor(dst_ptrs, dtype=torch.int64, device=self.device)
            feat_t = torch.tensor(feats, dtype=torch.int64, device=self.device)
            self._copy_dst_ptrs.append(dst)
            self._copy_feat_bytes.append(feat_t)
        self._copy_src_ptrs = [
            torch.tensor(ptrs, dtype=torch.int64, device=self.device)
            for ptrs in layer_src_ptrs
        ]
        self._copy_fused_ok = True

    def validate_rebuild(self, cache_size: int) -> None:
        """Pure geometry validation of a rebuild target (no GPU side effects).

        Raises ``ValueError`` if ``cache_size`` is below the policy working-set floor
        or above the marlin slot cap. Called by :meth:`rebuild` and by the engine's
        pre-teardown check, so an invalid target rejects with the old cache intact.
        """
        if cache_size < self.num_pools * self.num_experts:
            raise ValueError(
                "the expert cache must hold at least num_experts slots per expert pool: "
                f"got total_slots={cache_size}, num_experts={self.num_experts}, "
                f"pools={self.num_pools}"
            )
        if self.quant_format == "nvfp4_marlin" and cache_size > MARLIN_MAX_CACHE_SIZE:
            raise ValueError(
                f"decode expert cache size {cache_size} exceeds the marlin backend's slot limit of "
                f"{MARLIN_MAX_CACHE_SIZE} (vLLM moe_align_block_size caps padded experts at "
                "1024); reduce moe_cache_size or force --nvfp4-backend triton"
            )

    def rebuild(self, cache_size: int) -> None:
        """Resize the GPU slot cache + bookkeeping to ``cache_size`` IN PLACE.

        Keeps the CPU/pinned ``bank_sources`` and the GPU-resident alphas; never
        reloads banks. Drops prefill events and plans, frees the old GPU tensors,
        then reallocates. Slots cold-start after rebuild. Object identity is preserved so attached layers and
        ``ctx.moe_offload_cache`` stay valid.
        """
        assert self.bank_sources, "set_bank_sources must run before rebuild"
        self.validate_rebuild(cache_size)
        # 1. Drop prefill events and plans before reallocating the canonical pool.
        self.prefill_copy_stream = None
        self._weights = None
        self._prefill_buffer_layer = []
        self._joint_gate_up_alpha_slots = None
        self._joint_down_alpha_slots = None
        # 2. Drop old GPU tensors (free-before-alloc).
        self.pool_caches = []
        self.cache_size = cache_size
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        if self.prefill_overlap and cache_size < self.required_slots:
            logger.warning(
                f"Disabling MoE prefill overlap on rebuild: cache_size {cache_size} "
                f"< required expert slots {self.required_slots}."
            )
            self.prefill_overlap = False
        # 3. Reallocate the slot cache from the retained host sources.
        self._set_pool_sizes()
        first = [self.pool_of_layer.index(p) for p in range(self.num_pools)]
        self.pool_caches = [
            {name: torch.zeros((size, *self.bank_sources[name][first[p]].shape[1:]),
                               dtype=self.bank_sources[name][first[p]].dtype, device=self.device)
             for name in self.bank_schema}
            for p, size in enumerate(self.pool_sizes)
        ]
        self._build_copy_plan()  # slot caches were reallocated -> refresh fused-copy addrs
        # 4. Reallocate cache_size-shaped bookkeeping; reset the slot map (cold start).
        self.slot_for_id.fill_(-1)
        self.id_of_slot = torch.full(
            (self.cache_size,), -1, dtype=torch.int32, device=self.device
        )
        self.usage = torch.zeros(
            (self.cache_size,), dtype=torch.int64, device=self.device
        )
        self.admit_in_flight = torch.zeros_like(self.usage, dtype=torch.bool)
        self._allocate_lru_plan_buffers()
        self._allocate_joint_group_mask_buffers()
        self._allocate_resident_prefetch_plan_buffers()
        self.step.zero_()
        self.active_mask.zero_()
        self.num_indices.zero_()
        self.num_missing_full.zero_()
        self.expert_recency.fill_(-1)
        self.hybrid_round.zero_()
        if self.wait_state is not None:
            self.wait_state.zero_()
        self.expert_count.zero_()
        self.evicted_at.zero_()
        self._hybrid_round_pending = False
        self._resident_wave_active = False
        self._prefill_wave_active = False
        self._prefill_wave_owned = torch.zeros_like(self.usage, dtype=torch.bool)
        self._prefill_wave_limits = [0] * self.num_pools
        self.stat_missing.zero_()
        self.stat_active.zero_()
        self.stat_calls.zero_()
        self.stat_fetched.zero_()
        self.stat_admitted.zero_()
        self.stat_replaced_recent.zero_()
        self.stat_missed_again.zero_()
        self.stat_missing_layer.zero_()
        self.stat_active_layer.zero_()
        self.stat_fetched_layer.zero_()
        self.stat_steps_layer.zero_()
        self.decode_freq.zero_()
        self.prefill_hit_rows = 0
        self.prefill_total_rows = 0
        self.prefill_layer_prepares = 0
        self.prefill_h2d_bytes = 0
        self.joint_prefill_total_rows = 0
        self.joint_prefill_lru_stats.zero_()
        # 5. Prefill overlap was re-evaluated against the new size above.
        if self.prefill_overlap:
            self._init_prefill_events()


    def set_alphas(
        self, gate_up_alpha: torch.Tensor | None, down_alpha: torch.Tensor | None
    ) -> None:
        """Attach the marlin/b12x per-expert global scales (``[L*E]``, GPU resident).

        These are kernel-preprocessed scalars, far too small to bother offloading;
        the forward path looks them up per slot with :meth:`alphas_for_slots` /
        :meth:`alphas_for_layer` (pure device-side lookups, CUDA-graph safe).
        ``(None, None)`` is a no-op so callers can pass a format's (possibly
        absent) alphas through unconditionally.
        """
        if gate_up_alpha is None and down_alpha is None:
            return
        assert gate_up_alpha is not None and down_alpha is not None
        total = self.num_layers * self.num_experts
        assert gate_up_alpha.shape == down_alpha.shape == (total,)
        self.gate_up_alpha = gate_up_alpha.to(self.device)
        self.down_alpha = down_alpha.to(self.device)
        self._init_joint_alpha_slots()

    def _init_joint_alpha_slots(self) -> None:
        """Allocate stable per-group-position slot scales when joint needs them."""
        if not (self.prefill_overlap or self.prefill_group_size) or self.gate_up_alpha is None:
            self._joint_gate_up_alpha_slots = None
            self._joint_down_alpha_slots = None
            return
        shape = (self.prefill_buffer_count, self.cache_size)
        self._joint_gate_up_alpha_slots = torch.empty(
            shape, dtype=self.gate_up_alpha.dtype, device=self.device
        )
        self._joint_down_alpha_slots = torch.empty(
            shape, dtype=self.down_alpha.dtype, device=self.device
        )

    def set_shared(self, shared: dict[str, torch.Tensor]) -> None:
        """Install the format's shared tensors once on the host and cache device."""
        self.host_shared = {name: t.contiguous() for name, t in shared.items()}
        self.shared = {name: t.to(self.device) for name, t in self.host_shared.items()}

    def set_cpu_executor(self, executor) -> None:
        """Attach the CPU MoE executor (``decode_target`` in {"cpu", "hybrid"}).

        The executor owns the persistent worker pool, the pinned activation/result
        IO buffers, and the ``cudaLaunchHostFunc`` submit/sync plumbing. It reads
        experts straight from this cache's host ``bank_sources`` (no extra copy).
        """
        assert self.decode_target in ("cpu", "hybrid"), (
            "set_cpu_executor requires decode_target in {'cpu','hybrid'}"
        )
        self.cpu_executor = executor

    def is_cpu_layer(self, layer_id: int) -> bool:
        """Whether ``layer_id`` decodes on the CPU executor (vs the GPU offload path)."""
        return layer_id in self.cpu_layer_ids

    def alphas_for_slots(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Per-slot global scales for a decode call, or ``None`` when the format
        keeps no GPU-resident alphas (bf16 / triton-nvfp4). Slots of other layers
        yield garbage values, but only slots routed to -- and those belong to
        ``layer_id`` -- are ever read by the grouped GEMM."""
        if self.gate_up_alpha is None:
            return None
        id_of_slot, _, _ = self.pool_state(layer_id)
        idx = layer_id * self.num_experts + (
            id_of_slot.clamp(min=0).long() % self.num_experts
        )
        return self.gate_up_alpha[idx], self.down_alpha[idx]

    def alphas_for_resident_layer_slots(
        self, layer_id: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Stable full-slot scales for one active joint resident layer."""
        if self.gate_up_alpha is None:
            return None
        group = self._active_group
        if group is None:
            raise RuntimeError("no joint resident expert group is active")
        start, end = group.start, group.end
        if not start <= layer_id < end:
            raise RuntimeError(
                f"layer {layer_id} is outside resident group [{start}, {end})"
            )
        assert self._joint_gate_up_alpha_slots is not None
        assert self._joint_down_alpha_slots is not None
        buffer_id = layer_id - start
        return (
            self._joint_gate_up_alpha_slots[buffer_id],
            self._joint_down_alpha_slots[buffer_id],
        )

    def alphas_for_layer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Global scales for a full-layer prefill (overlap or materialize), where
        position == expert id (contiguous slices, no gather); ``None`` when the
        format keeps no GPU-resident alphas."""
        if self.gate_up_alpha is None:
            return None
        lo = layer_id * self.num_experts
        hi = lo + self.num_experts
        return self.gate_up_alpha[lo:hi], self.down_alpha[lo:hi]

    def bank_views(self, layer_id: int, n: int | None = None) -> tuple[torch.Tensor, ...]:
        """Per-bank views of the layer's pool in registration order: its full slot cache
        (decode), or its first ``n`` slots (materialized layer)."""
        assert self.pool_caches, "set_bank_sources must register the banks first"
        caches = self.pool_caches[self.pool_of_layer[layer_id]]
        if n is None:
            return tuple(caches[name] for name in self.bank_schema)
        return tuple(caches[name][:n] for name in self.bank_schema)

    def _init_prefill_events(self) -> None:
        assert self.pool_caches, "set_bank_sources must register the banks first"
        count = self.prefill_buffer_count
        self._prefill_buffer_layer = [None] * count
        self._init_joint_alpha_slots()
        if self.device.type == "cuda":
            self.prefill_copy_stream = torch.cuda.Stream(device=self.device)
        self._weights = WeightStream(self.prefill_copy_stream, count)
        if self.prefill_group_size and self.device.type == "cuda":
            self._prepare_resident_kernels()

    @property
    def _active_group(self) -> _ExpertGroup | None:
        return self._weights.current if self._weights is not None else None

    @property
    def _prefetched_group(self) -> _ExpertGroup | None:
        return self._weights.prefetched if self._weights is not None else None

    def begin_prefill(self) -> None:
        self._begin_prefill_wave(())

    def _prepare_resident_kernels(self) -> None:
        """The capacity probes load individual experts. Waves admit whole layers."""
        evict, src, count = (t[0] for t in self._resident_plan(0))
        for pool in range(self.num_pools):
            layer = self.pool_of_layer.index(pool)
            count.zero_()  # Load the copy kernel without transferring a layer.
            self._copy_group_layer(0, 0, layer)
            self._begin_prefill_wave((layer,))
            self._ensure_layered_resident_layer(layer, layer, layer + 1, evict, src, count)
        self.count_decode_routes(0, self._joint_expert_ids[:0], record_use=True)
        self.reset()
        self.joint_prefill_lru_stats.zero_()

    def _prepare_group(self, group: _ExpertGroup, slot: int, ahead: bool) -> int | None:
        """Map ``group``'s layers into the canonical pool and plan their missing rows into plan
        ``slot``. Existing hits are protected before the first miss is assigned; misses recycle
        the wave's completed borrowed pages before borrowing cold pages. A prefetch (``ahead``)
        must fit beside the active group, else nothing changes and None is returned."""
        start, end = group.start, group.end
        layers = range(start, end)
        if ahead:
            active = self._active_group
            layers = [*range(active.start, active.end), *layers]
            if not self._pools_fit(layers):
                return None
        self._begin_prefill_wave(layers)
        plan = self._resident_plan(slot)
        self._pin_resident_group_pages(start, end)
        for offset, layer_id in enumerate(range(start, end)):
            evict_slots, src_indices, num_indices = (t[offset] for t in plan)
            self._ensure_layered_resident_layer(
                layer_id, start, end, evict_slots, src_indices, num_indices)
            if self.device.type != "cuda":
                joint_stats = self.joint_prefill_lru_stats[layer_id]
                joint_stats[Stat.ACTIVE] += self.num_experts
                joint_stats[Stat.MISS] += num_indices[0]
                joint_stats[Stat.CALLS] += 1
            self.joint_prefill_total_rows += self.num_experts
            self.prefill_layer_prepares += 1
        # Admission gives newly mapped pages finite recency. Restore the persistent pin
        # before any decode admission can mutate the shared maps.
        self._pin_resident_group_pages(start, end)
        return end - start

    def _copy_group_layer(self, slot: int, offset: int, layer_id: int) -> None:
        plan = (t[offset] for t in self._resident_plan(slot))
        if self.device.type == "cuda":
            self._copy_missing_plan(layer_id, *plan, blocks_per_bank=_RESIDENT_COPY_BLOCKS_PER_BANK)
        else:
            self._copy_joint_missing_cpu(layer_id, *plan)

    def _activate_group(self, start_layer: int, end_layer: int) -> None:
        """Bind a prepared group's slots and scales for direct reads."""
        self._begin_prefill_wave(range(start_layer, end_layer))
        self._prefill_buffer_layer = [None] * self.prefill_buffer_count
        for buffer_id, layer_id in enumerate(range(start_layer, end_layer)):
            self._prepare_joint_slot_alphas(buffer_id, layer_id)
            self._prefill_buffer_layer[buffer_id] = layer_id

    def _release_group(self, start_layer: int, end_layer: int) -> None:
        """Unpin the slots mapped to a group's layers at a finite epoch, keeping them mapped: the
        next admission may recycle these completed borrowed pages. Mapped slots only, as a
        failed preparation may leave rows without one."""
        self._mask_group_pages(start_layer, end_layer)
        # A device step as masked_fill_'s value would read it back to the host.
        torch.where(self._joint_group_lower_mask, self.step, self.usage, out=self.usage)

    def _pin_resident_group_pages(self, start_layer: int, end_layer: int) -> None:
        self._mask_group_pages(start_layer, end_layer)
        self.usage.masked_fill_(
            self._joint_group_lower_mask, _RESIDENT_PINNED_USAGE
        )

    def _mask_group_pages(self, start_layer: int, end_layer: int) -> None:
        """Mark the slots mapped to layers ``[start_layer, end_layer)``."""
        group_id_start = start_layer * self.num_experts
        group_id_end = end_layer * self.num_experts
        assert self._joint_group_lower_mask is not None
        assert self._joint_group_upper_mask is not None
        torch.ge(
            self.id_of_slot,
            group_id_start,
            out=self._joint_group_lower_mask,
        )
        torch.lt(
            self.id_of_slot,
            group_id_end,
            out=self._joint_group_upper_mask,
        )
        self._joint_group_lower_mask.logical_and_(self._joint_group_upper_mask)

    def _ensure_layered_resident_layer(
        self,
        layer_id: int,
        protected_start_layer: int,
        protected_end_layer: int,
        evict_slots: torch.Tensor,
        src_indices: torch.Tensor,
        num_indices: torch.Tensor,
    ) -> None:
        """Build one layered resident copy plan without exposing cache policy."""
        assert self._joint_expert_ids is not None
        assert self._joint_admit_ids is not None
        if self.device.type == "cuda":
            from bigrabbit.moe.offload_kernels import ensure_resident_experts

            ensure_resident_experts(
                self,
                layer_id,
                protected_start_layer,
                protected_end_layer,
                self._joint_expert_ids,
                self._joint_admit_ids,
                evict_slots,
                src_indices,
                num_indices,
            )
            return

        self._joint_admit_ids.copy_(self._joint_expert_ids)
        self._ensure_resident_layer_cpu(
            layer_id,
            self._joint_admit_ids,
            evict_slots,
            src_indices,
            num_indices,
            protected_start_layer=protected_start_layer,
            protected_end_layer=protected_end_layer,
        )

    def _ensure_resident_layer_cpu(
        self,
        layer_id: int,
        expert_ids: torch.Tensor,
        evict_slots: torch.Tensor,
        src_indices: torch.Tensor,
        num_indices: torch.Tensor,
        *,
        protected_start_layer: int | None = None,
        protected_end_layer: int | None = None,
    ) -> None:
        """Pure-Torch reference for resident admission on a CPU cache.

        Layered admission supplies its protected range.
        Prefill recycles its bounded borrowed working pages before cold residents.
        """
        causal = protected_start_layer is not None
        frequency = self.cache_policy == "lrfu"
        counts = self.expert_count.reshape(-1).tolist() if frequency else None
        pool, offset, _ = self._pool_range(layer_id)
        owned = self._prefill_wave_owned.tolist()
        borrowed = sum(owned[offset:offset + self._usable[pool]])
        limit = min(self._prefill_wave_limits[pool], self._usable[pool])
        flat = expert_ids.reshape(-1)
        seen: list[int] = []
        for expert in flat.tolist():
            expert = int(expert)
            if expert == -1 and not causal:
                continue
            if not 0 <= expert < self.num_experts:
                raise ValueError(
                    f"expert id {expert} is outside [0, {self.num_experts})"
                )
            if expert not in seen:
                seen.append(expert)

        step = int(self.step.item()) + 1
        self.step.fill_(step)
        protected = {
            slot
            for slot, usage in enumerate(self.usage.tolist())
            if usage == _RESIDENT_PINNED_USAGE
        }
        owners = [int(value) for value in self.id_of_slot.tolist()]
        if causal:
            protected_id_start = protected_start_layer * self.num_experts
            protected_id_end = protected_end_layer * self.num_experts
            protected.update(
                slot
                for slot, owner in enumerate(owners)
                if protected_id_start <= owner < protected_id_end
            )
        missing: list[int] = []
        for expert in seen:
            slot = int(self.slot_for_id[layer_id, expert].item())
            if slot >= 0:
                slot += offset
                if int(self.usage[slot].item()) != _RESIDENT_PINNED_USAGE:
                    self.usage[slot] = step
                protected.add(slot)
            else:
                missing.append(expert)
        missing.sort()

        usage = [int(value) for value in self.usage.tolist()]

        def victim_key(slot: int) -> tuple[int, float, int]:
            owner = owners[slot]
            if owner < 0:
                return (0, 0.0, slot)
            if owned[slot]:
                return (1, 0.0, slot)
            return (2, counts[owner] if counts is not None else usage[slot], slot)

        for index, expert in enumerate(missing):
            candidates = [
                slot
                for slot in range(offset, offset + self._usable[pool])
                if slot not in protected and (owned[slot] or borrowed < limit)
            ]
            if not candidates:
                raise RuntimeError("joint working set exceeds canonical expert pool")
            victim = min(candidates, key=victim_key)
            borrowed += not owned[victim]
            owned[victim] = True
            self._prefill_wave_owned[victim] = True
            old_id = owners[victim]
            if old_id >= 0:
                self.slot_for_id.view(-1)[old_id] = -1
            flat_id = layer_id * self.num_experts + expert
            self.id_of_slot[victim] = flat_id
            self.slot_for_id[layer_id, expert] = victim - offset
            self.usage[victim] = step
            evict_slots[index] = victim - offset
            src_indices[index] = expert
            owners[victim] = flat_id
            usage[victim] = step
            protected.add(victim)

        num_indices.fill_(len(missing))
        if not causal and self.collect_stats:
            self.lru_stats[layer_id, Stat.ACTIVE] += len(seen)
            self.lru_stats[layer_id, Stat.MISS] += len(missing)
            self.lru_stats[layer_id, Stat.CALLS] += 1
        for index in range(flat.numel()):
            raw_id = int(flat[index].item())
            if raw_id >= 0:
                flat[index] = self.slot_for_id[layer_id, raw_id]

    def _copy_joint_missing_cpu(self, layer_id: int, evict_slots: torch.Tensor,
                                src_indices: torch.Tensor, num_indices: torch.Tensor) -> None:
        """Copy staged joint misses with ordinary Torch CPU indexing."""
        count = int(num_indices.item())
        if count == 0:
            return
        dst = evict_slots[:count].long()
        src = src_indices[:count].long()
        for per_layer, cache in self._pairs(self.pool_of_layer[layer_id]):
            cache.index_copy_(0, dst, per_layer[layer_id].index_select(0, src))

    def _prepare_joint_slot_alphas(self, buffer_id: int, layer_id: int) -> None:
        """Scatter one layer's immutable logical scales into its physical slots."""
        if self._joint_gate_up_alpha_slots is None:
            return
        assert self._joint_down_alpha_slots is not None
        assert self.gate_up_alpha is not None and self.down_alpha is not None
        slots = self.slot_for_id[layer_id]
        if self.device.type == "cuda":
            torch._assert_async(
                (slots >= 0).all(),
                "joint alpha mapping found a missing expert slot",
            )
        elif not bool((slots >= 0).all()):
            raise RuntimeError("joint alpha mapping found a missing expert slot")
        slots = slots.clamp_min(0).long()
        lo = layer_id * self.num_experts
        hi = lo + self.num_experts
        gate_up_slots = self._joint_gate_up_alpha_slots[buffer_id]
        down_slots = self._joint_down_alpha_slots[buffer_id]
        gate_up_slots.zero_()
        down_slots.zero_()
        gate_up_slots[slots] = self.gate_up_alpha[lo:hi]
        down_slots[slots] = self.down_alpha[lo:hi]

    def prefetch_prefill_layer(self, layer_id: int) -> None:
        """Prepare a canonical mapped current/next layer for ordinary overlap prefill."""
        if not self.prefill_overlap or layer_id >= self.num_layers:
            return
        if layer_id < 0:
            raise ValueError(f"Invalid prefill layer id: {layer_id}")
        group = self._active_group
        if group is None:
            self._weights.begin(_ExpertGroup(self, layer_id, layer_id + 1))
            return
        if group.start <= layer_id < group.end or self.prefill_group_size or self._resident_wave_active:
            return
        nxt = _ExpertGroup(self, layer_id, layer_id + 1)
        if self._prefetched_group != nxt:
            self._weights.hint_next(nxt)

    def wait_prefill_layer(self, layer_id: int) -> tuple[torch.Tensor, ...]:
        """Ready canonical pool banks; logical experts use ``map_prefill_experts``."""
        assert self.prefill_overlap
        self.prefetch_prefill_layer(layer_id)
        self._wait_resident_group_layer(layer_id)
        return self.bank_views(layer_id)

    def _wait_resident_group_layer(self, layer_id: int) -> None:
        group = self._active_group
        if group is None:
            raise RuntimeError("no joint resident expert group is active")
        if not group.start <= layer_id < group.end:
            raise RuntimeError(
                f"layer {layer_id} is outside resident group [{group.start}, {group.end})"
            )
        buffer_id = layer_id - group.start
        if self._prefill_buffer_layer[buffer_id] != layer_id:
            raise RuntimeError(f"joint resident layer {layer_id} was not admitted")
        self._weights.wait(buffer_id)

    @property
    def captured_drafts_safe(self) -> bool:
        """Whether a captured self-draft may replay now.

        Captured offload drafts admit experts, which would unpin an open resident
        group; its eager path maps the group's layers instead. Hybrid drafts only
        look slots up.
        """
        return self.decode_target == "hybrid" or self._active_group is None

    def wait_resident_copies(self) -> None:
        """Order direct slot reads after an open resident group's H2D copies."""
        if self._active_group is not None and self.prefill_copy_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.prefill_copy_stream)

    def has_resident_prefill_layer(self, layer_id: int) -> bool:
        """Whether joint currently protects ``layer_id`` in the canonical pool."""
        group = self._active_group
        return group is not None and group.start <= layer_id < group.end

    def map_prefill_experts(self, layer_id: int, expert_ids: torch.Tensor) -> None:
        """Map raw expert ids in place to canonical physical slot ids.

        This public operation is valid only for a fully admitted layer in the
        active joint resident group. Padded routes retain -1. Missing mappings are
        implementation errors; they never trigger a gather or a fallback allocation.
        """
        self._wait_resident_group_layer(layer_id)
        padding = expert_ids == -1
        if expert_ids.device.type == "cuda":
            mapped = torch.index_select(
                self.slot_for_id[layer_id],
                0,
                expert_ids.masked_fill(padding, 0).reshape(-1),
            )
            expert_ids.copy_(mapped.view_as(expert_ids).masked_fill_(padding, -1))
            return

        raw_ids = expert_ids.long()
        in_range = padding | ((raw_ids >= 0) & (raw_ids < self.num_experts))
        if not bool(in_range.all()):
            raise ValueError(
                f"joint prefill expert ids must be in [0, {self.num_experts}) or -1 for padding"
            )
        mapped = self.slot_for_id[layer_id][raw_ids.masked_fill(padding, 0)]
        if not bool(((mapped >= 0) | padding).all()):
            raise RuntimeError(
                f"joint resident layer {layer_id} is missing an expert mapping"
            )
        expert_ids.copy_(mapped.masked_fill_(padding, -1))

    def release_prefill_layer(self, layer_id: int) -> None:
        if not self.prefill_overlap or self.prefill_group_size or self._resident_wave_active:
            return
        group = self._active_group
        if group is not None and group.start <= layer_id < group.end:
            self._weights.complete()

    def ensure_experts(self, layer_id: int, expert_ids: torch.Tensor) -> None:
        from bigrabbit.moe.offload_kernels import ensure_experts

        self._begin_prefill_wave((layer_id,))
        self._pending_src_layer = layer_id
        ensure_experts(self, layer_id, expert_ids)

    def count_decode_routes(
        self, layer_id: int, expert_ids: torch.Tensor, *, record_use: bool = False
    ) -> None:
        """Count one decode step's target routes of a layer (raw expert ids, before slots)."""
        from bigrabbit.moe.offload_kernels import count_routes

        if expert_ids.is_cuda:
            record_use = record_use and self.cache_policy == "lrfu"
            count_routes(self, layer_id, expert_ids, record_use)
            self._hybrid_round_pending |= record_use

    def ensure_decode_experts(
        self, layer_id: int, expert_ids: torch.Tensor, *, record_use: bool = True
    ) -> None:
        """Admit ordinary decode routes using causal layer-distance eviction.

        By default the routes are target decode and count under LRFU, since a prefill
        borrow ranks residents by those counts; drafts pass ``record_use=False``."""
        from bigrabbit.moe.offload_kernels import ensure_experts

        self.count_decode_routes(layer_id, expert_ids, record_use=record_use)
        self._pending_src_layer = layer_id
        ensure_experts(self, layer_id, expert_ids, layer_distance=True)

    def ensure_experts_hybrid(
        self, layer_id: int, expert_ids: torch.Tensor, weights: torch.Tensor,
        clamp: bool = False, ring: tuple | None = None, *, fetch_all: bool = False, wait=None,
    ) -> HybridRoutes:
        """Split hybrid routes under the selected expert cache policy.

        Like :meth:`ensure_experts` but assigns slots to (and schedules copies for) only
        the misses ``hybrid_costs`` or ``hybrid_max_fetch`` picks; the others are left
        non-resident for this step and computed on the CPU, and some are admitted for the
        next (:meth:`copy_admitted`). ``num_indices`` holds the fetch count (for
        ``copy_missing``); ``num_missing_full`` the miss count (for stats). All device-side /
        fixed-shape, so it is CUDA-graph safe. Returns the routes split between GPU and CPU
        (:class:`bigrabbit.moe.offload_kernels.HybridRoutes`)."""
        from bigrabbit.moe.offload_kernels import ensure_experts_hybrid

        self._pending_src_layer = layer_id
        return ensure_experts_hybrid(self, layer_id, expert_ids, weights, clamp, ring, fetch_all, wait)

    def copy_admitted(self, layer_id: int) -> None:
        """Copy the misses ``layer_id`` admitted this step on a side stream, after its fetch.

        It overlaps the rest of the forward; ``join_admissions`` ends it there."""
        if self._admit_stream is None:
            self._admit_stream = torch.cuda.Stream(device=self.device)
        self._admit_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self._admit_stream):
            self._copy_missing_plan(
                layer_id,
                self.admit_slots[layer_id],
                self.admit_src[layer_id],
                self.admit_num[layer_id:layer_id + 1],
                num_threads=_HYBRID_COPY_THREADS,
            )
        self._admit_pending = True

    def join_admissions(self) -> None:
        """End of a forward: the next step's ensure maps and hits the admitted slots, and a
        capture must join its side stream, so wait for the admission copies here."""
        self._wait_admission_copies()
        if self.cache_policy == "lrfu" and self._hybrid_round_pending:
            from bigrabbit.moe.offload_kernels import finish_hybrid_round

            finish_hybrid_round(self)
            self._hybrid_round_pending = False
        if not self._resident_wave_active and self._active_group is None and self._prefetched_group is None:
            self._release_prefill_wave()

    def _wait_admission_copies(self) -> None:
        if self._admit_pending:
            torch.cuda.current_stream(self.device).wait_stream(self._admit_stream)
            self._admit_pending = False

    def materialize_layer(self, layer_id: int) -> None:
        from bigrabbit.moe.offload_kernels import materialize_layer

        self._pending_src_layer = layer_id
        materialize_layer(self, layer_id)

    def abort_forward(self) -> None:
        """After device synchronization, discard mappings published before their copies."""
        if self.cpu_executor is not None:
            self.cpu_executor.drain()
        self._admit_pending = False
        self._pending_src_layer = None
        self.reset()

    def reset(self) -> None:
        from bigrabbit.moe.offload_kernels import reset_cache

        reset_cache(self)
        for off, usable, size in zip(self.pool_offsets, self._usable, self.pool_sizes):
            self.usage[off + usable:off + size] = _RESIDENT_PINNED_USAGE
        for off, owned, claimed in zip(self.pool_offsets, self._owned, self._claimed):
            self.usage[off + owned - claimed:off + owned] = _RESIDENT_PINNED_USAGE
        if self._weights is not None:
            self._weights.forget()
        if self._resident_prefetch_num_indices is not None:
            self._resident_prefetch_num_indices.zero_()
        # Per-expert recency is not cache_size-shaped, so reset_cache leaves it alone; wipe
        # it here so a new sequence starts with cold hybrid fetch priorities.
        self.expert_recency.fill_(-1)
        self.hybrid_round.zero_()
        if self.wait_state is not None:
            self.wait_state.zero_()
        self.expert_count.zero_()
        self.evicted_at.zero_()
        self.admit_in_flight.zero_()
        self._hybrid_round_pending = False
        self._resident_wave_active = False
        self._prefill_wave_active = False
        self._prefill_wave_owned.zero_()
        self._prefill_wave_limits = [0] * self.num_pools

    def _split(self, total: int) -> list[int]:
        return split_slots(total, self._pool_layers, self._pool_floor)

    def own(self, count: int) -> None:
        """Pin the execution minimum inside the common physical cache budget."""
        assert not self.lent_slots, "slots are owned before any is lent"
        target = self._split(self.owned_slots + count)
        for units, off, lo, hi in zip(self.slot_units, self.pool_offsets, self._owned, target):
            units.pin(np.arange(lo, hi))
            self.usage[off + lo:off + hi] = 0
        self._owned, self._usable = target, list(target)
        self._owned_physical_bytes = self.resident_bytes
        for p, usable in enumerate(target):
            self._usable_device[p] = usable

    def decode_order(self) -> list[int]:
        """Experts decode routed to, as flat ids (layer * num_experts + expert), most often
        first: what the next start loads before any miss."""
        freq = self.decode_freq.view(-1).cpu()
        ids = torch.nonzero(freq).flatten()
        return ids[freq[ids].argsort(descending=True, stable=True)].tolist()

    def fill(self) -> int:
        """Load the profile into every pool's usable slots; returns how many experts."""
        return sum(self._fill(p, 0, usable) for p, usable in enumerate(self._usable))

    def _fill(self, pool: int, lo: int, hi: int) -> int:
        """Copy the profile's experts of the pool's layers that are not resident into its empty
        slots [lo, hi), hottest first, and mark them used now; returns how many."""
        if not self.profile or hi <= lo:
            return 0
        # A loan often returns only a handful of slots. Read the map once
        # instead of comparing a scalar tensor for every profiled expert.
        resident = self.slot_for_id.view(-1).tolist()
        missing = (f for f in self.profile if resident[f] < 0
                   and self.pool_of_layer[f // self.num_experts] == pool)
        selected = list(islice(missing, hi - lo))
        if not selected:
            return 0
        flat = torch.tensor(selected, dtype=torch.int64)
        slots = torch.arange(lo, lo + len(flat), dtype=torch.int32)
        layers = flat // self.num_experts
        for layer in layers.unique().tolist():
            mine = layers == layer
            self._copy_missing_plan(
                layer, slots[mine].to(self.device),
                (flat[mine] % self.num_experts).to(self.device, torch.int32),
                torch.tensor([int(mine.sum())], dtype=torch.int64, device=self.device))
        flat, slots = flat.to(self.device), slots.to(self.device)
        self.slot_for_id.view(-1)[flat] = slots
        slots = slots.long() + self.pool_offsets[pool]
        self.id_of_slot[slots] = flat.to(torch.int32)
        self.usage[slots] = self.step
        return len(flat)

    @property
    def lent_slots(self) -> int:
        return self.usable_slots - self.owned_slots

    def lent_units(self) -> dict:
        """Units -> ids of the slots lent from the runtime."""
        return {units: np.arange(owned, usable) for units, owned, usable
                in zip(self.slot_units, self._owned, self._usable) if usable > owned}

    def slots_bytes(self, slots: int) -> int:
        """Bytes ``slots`` slots take, split over the pools as this cache splits them."""
        from bigrabbit.engine.cache_budget import expert_cache_bytes

        return expert_cache_bytes(self.bank_sources, self.pool_of_layer, self._pool_floor)(slots)

    def available_loan_slots(self, keep_bytes: int = 0, *, limit: int | None = None) -> int:
        """Expert slots that fit after retaining the requests' near-term growth room."""
        from bigrabbit.engine.cache_budget import expert_cache_bytes, max_pages

        blocks = self.slot_units[0].blocks
        banks = sum(len(units.banks) for units in self.slot_units)
        room = max(0, (blocks.spare - -(-keep_bytes // blocks.granularity) - 1 - banks)
                   * blocks.granularity)
        usable = self.usable_slots
        price = expert_cache_bytes(self.bank_sources, self.pool_of_layer, self._pool_floor)
        base = price(usable)
        count = self.cache_size - usable
        if limit is not None:
            count = min(count, limit)
        if price(usable + count) <= room + base:
            return count
        return max_pages(lambda n: price(usable + n) - base, room)

    def lend(self, count: int, *, fill: bool = True) -> int:
        """Map up to ``count`` more slots from free runtime blocks and let the LRU fill them;
        returns how many it took (all or nothing)."""
        count = min(count, self.cache_size - self.usable_slots)
        if count <= 0:
            return 0
        target = self._split(self.usable_slots + count)
        blocks = self.slot_units[0].blocks
        if not blocks.acquire([(units, np.arange(lo, hi)) for units, lo, hi
                               in zip(self.slot_units, self._usable, target) if hi > lo]):
            return 0
        stream = blocks.stream
        stream.wait_stream(torch.cuda.current_stream(self.device))  # after their zeroing
        with torch.cuda.stream(stream):
            for p, (off, lo, hi) in enumerate(zip(self.pool_offsets, self._usable, target)):
                self.usage[off + lo:off + hi] = 0
                if fill:
                    self._fill(p, lo, hi)
        self._usable = target
        with torch.cuda.stream(stream):
            for p, usable in enumerate(target):
                self._usable_device[p] = usable
        return count

    def recall_blocks(self, deficit: int) -> int:
        """Batch the recalls whose blocks will all be taken by this claim."""
        from bigrabbit.engine.cache_budget import expert_cache_bytes

        g = self.slot_units[0].blocks.granularity
        step = div_ceil(g, max(length for units in self.slot_units for *_, length in units.banks))
        # Each expert bank holds a contiguous prefix. Its partially used last
        # block stays live, so round each bank separately, as at startup.
        price = expert_cache_bytes(self.bank_sources, self.pool_of_layer, self._pool_floor, block=g)
        usable = self.usable_slots
        held = price(usable)
        limit = div_ceil(self.lent_slots, step)
        need = deficit * g
        # If even all loans fall short, a smaller retry may take an arbitrary
        # prefix of the releases. Keep their original idle order in that case.
        if held - price(self.owned_slots) < need:
            for _ in range(limit):
                self.recall(step)
            return limit
        steps = bisect_left(range(limit), need, key=lambda n: held - price(usable - n * step))
        # Only the last step can leave a surplus. Release it separately so
        # its blocks stay newer than every block the claim must take.
        if steps > 1 and held - price(max(self.owned_slots, usable - steps * step)) > need:
            self.recall((steps - 1) * step)
            self.recall(step)
            return steps
        self.recall(steps * step)
        return steps

    def recall(self, count: int) -> int:
        """Give back up to ``count`` loaned slots, newest first: their experts stop being hits
        on the engine stream, and their blocks return once the work queued so far is done."""
        count = min(count, self.lent_slots)
        if count <= 0:
            return 0
        target, stream = self._split(self.usable_slots - count), self.slot_units[0].blocks.stream
        if self.prefill_copy_stream is not None:
            stream.wait_stream(self.prefill_copy_stream)
        returned = [(p, lo, hi) for p, (lo, hi) in enumerate(zip(target, self._usable)) if hi > lo]
        with torch.cuda.stream(stream):
            for p, lo, hi in returned:
                off, slot = self.pool_offsets[p], self.slot_for_id
                slot.masked_fill_(self._pool_mask[p] & (slot >= lo) & (slot < hi), -1)
                self.id_of_slot[off + lo:off + hi] = -1
                self.usage[off + lo:off + hi] = _RESIDENT_PINNED_USAGE
        for p, lo, hi in returned:
            self.slot_units[p].release(np.arange(lo, hi))
        self._usable = target
        with torch.cuda.stream(stream):
            for p, usable in enumerate(target):
                self._usable_device[p] = usable
        return count

    def prefill_target(self, nbytes: int) -> int | None:
        """The fewest owned slots whose part past the execution minimum holds ``nbytes`` of
        whole blocks; None when the slot addresses or the free physical blocks cannot."""
        blocks = self.slot_units[0].blocks
        holds = lambda total: self._arena_blocks(self._split(total)) * blocks.granularity >= nbytes
        low, high = self.owned_slots, self.cache_size
        if not holds(high):
            return None
        while low < high:  # more slots never hold fewer blocks
            mid = (low + high) // 2
            low, high = (low, mid) if holds(mid) else (mid + 1, high)
        plan = {units: np.arange(owned, target) for units, owned, target
                in zip(self.slot_units, self._owned, self._split(low)) if target > owned}
        return low if blocks.fits(plan) else None

    def _arena_blocks(self, target: list[int]) -> int:
        """Whole blocks inside the slots between the owned ones and ``target``, per bank."""
        g = self.slot_units[0].blocks.granularity
        return sum(max(0, (offset + hi * stride + length - stride) // g
                          - -(-(offset + lo * stride) // g))
                   for units, lo, hi in zip(self.slot_units, self._owned, target)
                   for _, offset, stride, length in units.banks)

    def reserve_prefill(self, nbytes: int) -> list[int]:
        """Own slots past the execution minimum until their blocks hold ``nbytes`` of prefill
        activations and set them aside. Returns the physical blocks the arena maps, in the
        order a growing claim frees them: only blocks inside the claimed slots of a bank,
        none shared with a slot that stays. Without room for them, nothing is owned or returned."""
        target = self.prefill_target(nbytes)
        if target is None:
            return []
        minimum = list(self._owned)
        self.own(target - self.owned_slots)
        self._prefill_slots = [owned - low for owned, low in zip(self._owned, minimum)]
        return self._prefill_handles()

    def _prefill_handles(self) -> list[int]:
        blocks = self.slot_units[0].blocks
        g = blocks.granularity
        self._claimed, self.prefill_claim_bytes = [0] * self.num_pools, 0
        # A bank's chunks wholly inside slots [lo, owned): they start at ceil(lo's start / g)
        # and end before the chunk the top slot shares with the next one.
        start = [[(offset + owned * stride + length - stride) // g
                  for _, offset, stride, length in units.banks]
                 for units, owned in zip(self.slot_units, self._owned)]
        order = sorted(((j + 1) / n, p) for p, n in enumerate(self._prefill_slots)
                       for j in range(n))
        claimed, handles, self._prefill_steps = [0] * self.num_pools, [], []
        for _, p in order:
            claimed[p] += 1
            lo = self._owned[p] - claimed[p]
            for b, (region, offset, stride, _) in enumerate(self.slot_units[p].banks):
                first = -(-(offset + lo * stride) // g)
                handles += [blocks.handles[int(region.block[c])] for c in range(first, start[p][b])]
                start[p][b] = min(first, start[p][b])
            self._prefill_steps.append((list(claimed), len(handles) * g))
        return handles

    def claim_prefill(self, nbytes: int) -> int:
        """Give up enough reserved slots for ``nbytes`` of the arena, on the engine stream
        after the copies that may still write them; a claim only grows. Returns the arena
        bytes now claimed (all of it when ``nbytes`` exceeds the reserve)."""
        claimed, covered = next((s for s in self._prefill_steps if s[1] >= nbytes),
                                self._prefill_steps[-1])
        if covered <= self.prefill_claim_bytes:
            return self.prefill_claim_bytes
        stream = torch.cuda.current_stream(self.device)
        for side in (self.prefill_copy_stream, self._admit_stream):
            if side is not None:
                stream.wait_stream(side)
        for p, (off, owned, old, new) in enumerate(zip(self.pool_offsets, self._owned,
                                                       self._claimed, claimed)):
            if new > old:
                lo, hi = owned - new, owned - old
                slot = self.slot_for_id
                slot.masked_fill_(self._pool_mask[p] & (slot >= lo) & (slot < hi), -1)
                self.id_of_slot[off + lo:off + hi] = -1
                self.usage[off + lo:off + hi] = _RESIDENT_PINNED_USAGE
                # A prefill wave's release zeroes the usage of the slots it borrowed: it must
                # not unpin claimed ones. Their admission copies finished (waited above).
                self._prefill_wave_owned[off + lo:off + hi] = False
                self.admit_in_flight[off + lo:off + hi] = False
        self.prefill_claims += not self.prefill_claim_bytes
        self._claimed, self.prefill_claim_bytes = list(claimed), covered
        return covered

    def return_prefill(self) -> None:
        """Hand the claimed slots back empty; misses refill them. Side-stream copies into
        them start after the prefill work already queued on the engine stream."""
        stream = torch.cuda.current_stream(self.device)
        for side in (self.prefill_copy_stream, self._admit_stream):
            if side is not None:
                side.wait_stream(stream)
        for off, owned, claimed in zip(self.pool_offsets, self._owned, self._claimed):
            self.usage[off + owned - claimed:off + owned] = 0
        self._claimed, self.prefill_claim_bytes = [0] * self.num_pools, 0
        self.prefill_returns += 1

    def decode_counters(self) -> torch.Tensor:
        """Cumulative device counters sampled at each end of a decode window."""
        if self.decode_target == "hybrid":
            return torch.stack((self.stat_active, self.stat_missing, self.stat_fetched,
                                self.stat_admitted, self.stat_replaced_recent,
                                self.stat_missed_again))
        # Offload fetches every miss, before its GEMM.
        active, misses = self.lru_stats[:, :2].sum(0)
        zero = torch.zeros_like(misses)
        return torch.stack((active, misses, misses, zero, zero, zero))

    def prefill_status(self) -> dict:
        return dict(prefill_reserved_slots=sum(self._prefill_slots),
                    prefill_claimed_slots=sum(self._claimed),
                    prefill_claimed_per_pool=list(self._claimed),
                    prefill_claimed_bytes=self.prefill_claim_bytes,
                    prefill_claims=self.prefill_claims, prefill_returns=self.prefill_returns)

    def reset_stats(self) -> None:
        self.prefill_hit_rows = 0
        self.prefill_total_rows = 0
        self.prefill_layer_prepares = 0
        self.prefill_h2d_bytes = 0
        self.joint_prefill_total_rows = 0
        self.joint_prefill_lru_stats.zero_()
        self.lru_stats.zero_()
        self.stat_missing.zero_()
        self.stat_active.zero_()
        self.stat_calls.zero_()
        self.stat_fetched.zero_()
        self.stat_admitted.zero_()
        if self.wait_state is not None:
            self.wait_state[:, :, 3].zero_()
        self.stat_replaced_recent.zero_()
        self.stat_missed_again.zero_()
        self.stat_missing_layer.zero_()
        self.stat_active_layer.zero_()
        self.stat_fetched_layer.zero_()
        self.stat_steps_layer.zero_()

    def cumulative_stats_snapshot(self) -> dict[str, int]:
        """Read exact cumulative MoE counters at an explicit idle/statistics boundary."""
        if self.decode_target == "hybrid":
            active = int(self.stat_active.item())
            missing = int(self.stat_missing.item())
            calls = int(self.stat_calls.item())
        else:
            active, missing, calls = (int(x) for x in self.lru_stats.sum(0))
        fetched = int(self.stat_fetched.item())
        admitted = int(self.stat_admitted.item())
        joint_miss_rows = int(
            self.joint_prefill_lru_stats[:, Stat.MISS].sum().item()
        )
        joint_rows = self.joint_prefill_total_rows
        joint_hits = joint_rows - joint_miss_rows
        return {
            "decode_active_rows": active,
            "decode_missing_rows": missing,
            "decode_supplied_rows": missing,
            "decode_layer_calls": calls,
            "decode_fetched_rows": fetched,
            "decode_admitted_rows": admitted,
            "decode_cpu_backoffs": int(self.wait_state[:, :, 3].sum()) if self.wait_state is not None else 0,
            "decode_replaced_recent_rows": int(self.stat_replaced_recent.item()),
            "decode_missed_again_rows": int(self.stat_missed_again.item()),
            "prefill_hit_rows": self.prefill_hit_rows + joint_hits,
            "prefill_rows": self.prefill_total_rows + joint_rows,
            "prefill_layer_prepares": self.prefill_layer_prepares,
            "prefill_h2d_bytes_total": self.prefill_h2d_bytes_total(),
            "expert_row_bytes": self._expert_row_bytes,
        }

    def prefill_h2d_bytes_total(self) -> int:
        """H2D bytes after completed prefill ensure/copy lifecycles are idle.

        Hybrid routed prefill and resident groups accumulate misses on device.
        Read only at an idle statistics boundary after copying every staged plan,
        never in the scheduler hot path or with abandoned uncopied plans.
        """
        joint_miss_rows = int(
            self.joint_prefill_lru_stats[:, Stat.MISS].sum().item()
        )
        if self.decode_target == "hybrid":
            joint_miss_rows += int(self.lru_stats[:, Stat.MISS].sum().item())
        return self.prefill_h2d_bytes + joint_miss_rows * self._expert_row_bytes

    def decode_miss_stats_per_layer(self) -> dict:
        """Per-MoE-layer realized decode stats for one (reset_stats-delimited) window.

        Requires the call sites passing ``layer_id``. Returns python
        lists indexed by MoE-layer id: missing/active experts per step and the realized
        miss_rate (missing/active) -- i.e. how cacheable each layer's routing actually was
        under the running LRU. Reads device tensors once (no per-step host sync)."""
        if self.decode_target == "hybrid":
            steps = self.stat_steps_layer.tolist()
            missing = self.stat_missing_layer.tolist()
            active = self.stat_active_layer.tolist()
        else:
            cols = self.lru_stats.t().tolist()
            active, missing, steps = cols[Stat.ACTIVE], cols[Stat.MISS], cols[Stat.CALLS]
        fetched = self.stat_fetched_layer.tolist()
        per_layer = []
        for L in range(self.num_layers):
            s, m, a, f = steps[L], missing[L], active[L], fetched[L]
            per_layer.append({
                "layer": L,
                "steps": s,
                "active_per_step": (a / s) if s else 0.0,
                "missing_per_step": (m / s) if s else 0.0,
                "miss_rate": (m / a) if a else 0.0,
                "fetched_per_step": (f / s) if s else 0.0,
            })
        return {"per_layer": per_layer}

    def copy_missing(self) -> None:
        assert self.pool_caches, "set_bank_sources must register the banks first"
        layer_id = self._pending_src_layer
        assert layer_id is not None, "no staged misses (ensure_experts/materialize_layer first)"
        self._copy_missing_plan(
            layer_id,
            self.evict_slots,
            self.src_indices,
            self.num_indices,
        )

    def _copy_missing_plan(
        self,
        layer_id: int,
        evict_slots: torch.Tensor,
        src_indices: torch.Tensor,
        num_indices: torch.Tensor,
        blocks_per_bank: int = 8,
        num_threads: int = 1024,
    ) -> None:
        """Copy one explicit plan without touching decode's pending-plan state."""
        assert self.pool_caches, "set_bank_sources must register the banks first"
        pool = self.pool_of_layer[layer_id]
        if self._copy_fused_ok:
            from bigrabbit.kernel.fast_index_copy import fast_index_copy_multi_jit

            # One launch copies the missing rows for every bank (instead of one launch per
            # bank). evict_slots/src_indices/num_indices are shared across banks;
            # src_indices holds layer-local expert rows, resolved against this layer's
            # source pointers (layer_id is a static int per captured graph node).
            fast_index_copy_multi_jit(
                self._copy_dst_ptrs[pool],
                self._copy_src_ptrs[layer_id],
                self._copy_feat_bytes[pool],
                evict_slots,
                src_indices,
                num_indices,
                num_threads=num_threads,
                blocks_per_bank=blocks_per_bank,
            )
            return

        from bigrabbit.kernel import fast_index_copy_jit

        for per_layer, cache in self._pairs(pool):
            fast_index_copy_jit(
                cache,
                evict_slots,
                per_layer[layer_id],
                src_indices,
                num_indices,
            )


def iter_offload_moe_layers(model) -> Iterator:
    from bigrabbit.layers import OffloadMoELayer

    # A model whose MoE blocks are bespoke nn.Modules (not OffloadMoELayer) declares its
    # offload layers explicitly via this hook (e.g. DeepSeek-V4-Flash); attach_offload_moe_cache
    # then sets .offload_cache on each yielded layer just like the OffloadMoELayer walk.
    hook = getattr(model, "_iter_offload_moe_layers", None)
    if hook is not None:
        yield from hook()
        return
    yield from iter_moe_layers(model, OffloadMoELayer)


def iter_moe_layers(model, layer_cls) -> Iterator:
    """Every ``layer_cls`` instance under ``model``, in model order."""
    from bigrabbit.layers import BaseOP

    if isinstance(model, layer_cls):
        yield model

    if not isinstance(model, BaseOP):
        return

    for value in model.__dict__.values():
        if isinstance(value, BaseOP):
            yield from iter_moe_layers(value, layer_cls)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from iter_moe_layers(item, layer_cls)


def attach_offload_moe_cache(model, cache: OffloadMoeCache) -> list:
    layers = list(iter_offload_moe_layers(model))
    for layer in layers:
        layer.offload_cache = cache
    return layers
