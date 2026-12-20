"""DeepSeek-V4-family paged KV pools (sglang-style management, BigRabbit byte layout).

The layout is the model's DSV4 attention group (window + compressed tiers, see
:class:`~bigrabbit.models.config.CompressedTier`). Buffer families, sized from a budget (the
cost model) not ``num_requests``:

* ``window_pool[L]``  -- all layers; the 128-sliding KV ring, page-granular.
* ``cmp_pool[L]``     -- layers owning compressed attention KV; one row per block.
* ``idx_pool[L]``     -- layers owning indexer keys.
* ``state_ring[L]`` / ``indexer_state_ring[L]`` -- tiers with a compress carry; the
  per-window-page ring (fp32, ``kv|score`` split), with index ``-1`` a permanent scratch slot.

Each window/compressed/indexer row is stored in its format (``kernel.triton.dsv4.kv_format``:
bf16 values, or FP8/FP4 codes with their scales, rounded once on the way in); only the
compress-state ring is fp32.

``state_loc`` is DERIVED from a window slot, never stored:
    state_loc = where(ws < 0, -1, (ws // P) * ring_size + ws % ring_size)
``ring_size | P`` so distinct pages map to disjoint ring blocks.

On a shared runtime (``--runtime-cache-gib``) every buffer sits on the runtime's blocks: a full
page's window-map entries and its rows of every tier map with the page (``banks``); a window
page's rows of every layer and its carry blocks map with the window page (``slot_units``, one
unit per window page). Window pages are chosen on the host and page 0 of both is the dummy;
the scratch rows of every tier and ring stay mapped.
"""

from __future__ import annotations

import math

import torch

from bigrabbit.kernel.triton.dsv4.kv_format import pack_rows, row_bytes, row_layout
from bigrabbit.utils import align_ceil, init_logger

from .base import BaseKVCachePool
from .dsv4_cost_model import (
    DSV4PoolSizes,
    carry_bytes,
    dsv4_kv_unit_bytes,
    dsv4_pool_sizes,
    dsv4_window_unit_bytes,
)
from .runtime_pool import Units, banked, upload


logger = init_logger(__name__)


# LIFO free-list allocator for the window tier: one allocated unit spans ``page_unit = P``
# slots, so a unit base is always a multiple of ``P`` (the spec's ``G*P`` page-base
# invariant). The cmp/idx tiers have no allocator -- their rows are ``full_loc // ratio``
# pure arithmetic.
class FreeListAllocator:
    def __init__(
        self,
        capacity: int,
        device: torch.device,
        page_unit: int = 1,
    ) -> None:
        assert capacity % page_unit == 0, (
            f"capacity {capacity} must be a multiple of page_unit {page_unit}"
        )
        self._capacity = int(capacity)
        self._page_unit = int(page_unit)
        self._device = device
        # Unit base slots: [0, page_unit, 2*page_unit, ...]. LIFO -> pop the tail.
        self._free = self._fresh_free()

    def _fresh_free(self) -> torch.Tensor:
        n_units = self._capacity // self._page_unit
        return torch.arange(n_units, dtype=torch.int64, device=self._device) * self._page_unit

    def alloc(self, n_units: int) -> torch.Tensor:
        """Return ``n_units`` unit base slots (each a multiple of ``page_unit``)."""
        if n_units < 0:
            raise ValueError(f"n_units must be non-negative, got {n_units}")
        if n_units > self._free.numel():
            raise RuntimeError(
                f"FreeListAllocator out of slots: requested {n_units} units, "
                f"have {self._free.numel()} (capacity {self._capacity}, unit {self._page_unit})"
            )
        if n_units == 0:
            return self._free[:0].clone()
        taken = self._free[-n_units:].clone()
        self._free = self._free[:-n_units]
        return taken

    def free(self, units: torch.Tensor) -> None:
        """Return previously-allocated unit base slots to the pool (LIFO recycle)."""
        if units.numel() == 0:
            return
        units = units.to(device=self._device, dtype=torch.int64).reshape(-1)
        self._free = torch.cat([self._free, units])

    def available(self) -> int:
        """Free capacity in slots (units * page_unit)."""
        return int(self._free.numel()) * self._page_unit

    @property
    def capacity(self) -> int:
        return self._capacity

    def reset(self) -> None:
        self._free = self._fresh_free()



class CompressStateRing:
    """Per-layer fp32 compress-state ring: ``[n_slots + 1, 2*(1+overlap)*head_dim]``.

    Last row (index ``-1``) is a permanent scratch slot, re-cleared on every
    write. Last dim is split ``kv | score``; ``set_state`` writes both halves.
    """

    def __init__(
        self,
        n_slots: int,
        ring_size: int,
        overlap: bool,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        buffer: torch.Tensor | None = None,
    ) -> None:
        self.ring_size = ring_size
        self.head_dim = head_dim
        self._item_size = (1 + int(overlap)) * head_dim  # width of kv (== width of score)
        last_dim = 2 * self._item_size
        # +1 trailing scratch row at index -1 (``buffer``: zeroed runtime storage of that shape).
        if buffer is None:
            buffer = torch.zeros((n_slots + 1, last_dim), dtype=dtype, device=device)
        self.buffer = buffer
        self.n_slots = n_slots
        self._clear_scratch()

    def _clear_scratch(self) -> None:
        self.buffer[-1, : self._item_size].zero_()
        self.buffer[-1, self._item_size :].fill_(float("-inf"))

    @property
    def item_size(self) -> int:
        return self._item_size

    def get(self, state_loc: torch.Tensor) -> torch.Tensor:
        """Gather ``kv_score`` rows at ``state_loc`` (``-1`` -> scratch row)."""
        return self.buffer[state_loc]

    def set(self, state_loc: torch.Tensor, kv_score: torch.Tensor) -> None:
        """Scatter ``kv_score`` rows to ``state_loc`` then re-clear the scratch row."""
        self.buffer[state_loc] = kv_score
        self._clear_scratch()

    def get_blocks(self, page_base: torch.Tensor) -> torch.Tensor:
        """Batched per-row carry-block read. ``page_base`` is ``[B]`` (the ring block base
        row per row, == ``(window_slot // P) * ring_size``). Returns ``[B, ring_size, 2*item]``
        — each row's whole rolling carry block. Distinct pages -> disjoint blocks (isolation)."""
        rows = page_base[:, None] + torch.arange(self.ring_size, device=page_base.device)
        return self.buffer[rows]

    def set_blocks(self, page_base: torch.Tensor, blocks: torch.Tensor) -> None:
        """Batched per-row carry-block write: ``buffer[base+arange(ring_size)] = blocks[row]``.
        ``page_base`` ``[B]``, ``blocks`` ``[B, ring_size, 2*item]``. Re-clears scratch."""
        rows = page_base[:, None] + torch.arange(self.ring_size, device=page_base.device)
        self.buffer[rows] = blocks
        self._clear_scratch()


class DSV4PagedKVCache(BaseKVCachePool):
    shared_runtime = True

    def __init__(
        self,
        sizes: DSV4PoolSizes,
        group,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        n_scratch: int = 1,
        runtime=None,
    ) -> None:
        assert dtype == torch.bfloat16, "the DSV4 family computes in bf16; rows keep their own format"
        self.group = group
        self.sizes = sizes
        self.runtime = runtime
        self._device = device
        self._dtype = dtype
        self.P = group.sliding_window
        self._n_layers = len(group.layer_ids)
        self.head_dim = group.head_dim
        # The window's row format (``kernel.triton.dsv4.kv_format``) and each layer's tiers
        # (None where it owns none).
        self.window_format = group.window_format
        self.cmp_tier = [None] * self._n_layers
        self.idx_tier = [None] * self._n_layers
        for tier in group.compressed:
            self.cmp_tier[tier.layer] = tier
        for tier in group.index:
            self.idx_tier[tier.layer] = tier
        # Scratch rows appended to each compressed tier BEYOND the allocator's capacity (never
        # handed out): batched decode routes each row whose compressed block did NOT complete
        # this step to its own scratch row ``scratch_base + row`` (a discarded write), so the
        # masked per-row scatter is graph-safe (no host sync, no -1 index, no cross-row
        # collision). One per running request row.
        self.n_scratch = int(n_scratch)

        # Logical full-loc currency: ONE mapping from the virtual full-token index space to window
        # slots; compressed rows derive arithmetically (full_loc // ratio), the carry ring off the
        # window slot. Unmapped = -1. The trailing row is a PERMANENT -1 sentinel, so a fancy-index
        # gather at -1 lands on it and returns -1 (gather-safe); scatter paths must never see a
        # negative (index_copy_ raises OOB, it does not wrap).
        for tier in group.compressed + group.index:
            assert self.P % tier.ratio == 0, f"P={self.P} must be divisible by ratio {tier.ratio}"
        self._paged_params: tuple[int, bool] | None = None  # (_init_paged_state args, for rebuild)
        self._alloc_buffers()

    def _alloc_buffers(self) -> None:
        """(Re)allocate every physical buffer for the CURRENT ``self.sizes``. Shared by __init__
        and the in-place ``rebuild`` (identity-preserving, like HybridSWAKVCache.rebuild -- the
        CacheManager/engine/ctx all hold THIS object)."""
        sizes, device = self.sizes, self._device
        # The ONE slot map (table_idx, pos) -> full loc: the shared page_table, attached by the
        # engine policy. Window slots come from ``full_to_window``; cmp/idx rows are arithmetic.
        if not hasattr(self, "full_loc_map"):
            self.full_loc_map: torch.Tensor | None = None
        if self.runtime is not None:
            self._alloc_runtime()
            return
        self.full_to_window = torch.full(
            (sizes.full_token + 1,), -1, dtype=torch.int64, device=device
        )

        # Window KV: every layer.
        width, row_dtype = row_layout(self.window_format, self.head_dim)
        self.window_pool: list[torch.Tensor] = [
            torch.zeros(sizes.n_win_slots, width, device=device, dtype=row_dtype)
            for _ in range(self._n_layers)
        ]
        # Compressed tiers by owning layer (None on the others): the attention KV with its
        # compressor's ring, and the indexer keys with their own compressor's ring.
        self.cmp_pool, self.state_ring, self.cmp_scratch_base = self._alloc_tiers(self.group.compressed, "cmp")
        self.idx_pool, self.indexer_state_ring, self.idx_scratch_base = self._alloc_tiers(self.group.index, "idx")

    def _alloc_runtime(self) -> None:
        P, win_pages = self.P, self.sizes.n_win_pages
        self._pinned: list = []  # the scratch rows of every tier and ring
        self.full_to_window, self.banks, _ = self._runtime_rows(
            "dsv4_window_map", P, 1, torch.int64, 0)
        width, row_dtype = row_layout(self.window_format, self.head_dim)
        view, window_banks = banked(self.runtime, "dsv4_window",
                                    (1, self._n_layers, win_pages, P, width), row_dtype)
        self.window_pool = [view[0, layer].view(win_pages * P, width)
                            for layer in range(self._n_layers)]
        self._ring_banks: list = []
        self.cmp_pool, self.state_ring, self.cmp_scratch_base = self._alloc_tiers(self.group.compressed, "cmp")
        self.idx_pool, self.indexer_state_ring, self.idx_scratch_base = self._alloc_tiers(self.group.index, "idx")
        self.slot_units = Units(window_banks + self._ring_banks)
        self.slot_units.pin([0])  # the dummy window page

    def _runtime_rows(self, name, rows_per_page, width, dtype, scratch):
        """``[pages * rows_per_page + scratch, width]`` rows (flat when ``width`` is 1), their
        page banks, and the first scratch row, which starts a block of its own and stays
        mapped."""
        rt, pages = self.runtime, self.sizes.full_token // self.P
        nbytes = width * dtype.itemsize
        base = align_ceil(pages * rows_per_page, rt.granularity // math.gcd(rt.granularity, nbytes))
        view, banks = banked(rt, name, (1, 1, base + scratch, width), dtype)
        if scratch:
            self._pin([(region, offset + base * nbytes, scratch * nbytes, scratch * nbytes)
                       for region, offset, _, _ in banks], 0)
        rows = view[0, 0, : base + scratch if scratch else pages * rows_per_page]
        page_banks = [(region, offset, stride * rows_per_page, length * rows_per_page)
                      for region, offset, stride, length in banks]
        return (rows.view(-1) if width == 1 else rows), page_banks, base

    def _runtime_ring(self, tier, name) -> "CompressStateRing":
        """A tier's carry ring: one block per window page, then the block holding the ring's
        scratch row."""
        win_pages = self.sizes.n_win_pages
        last_dim = 2 * (1 + int(tier.overlap)) * tier.dim
        view, banks = banked(self.runtime, f"{name}_ring",
                             (1, 1, win_pages + 1, tier.carry, last_dim), torch.float32)
        self._pin(banks, win_pages)
        self._ring_banks += banks
        return CompressStateRing(
            n_slots=win_pages * tier.carry, ring_size=tier.carry, overlap=tier.overlap,
            head_dim=tier.dim, device=self._device,
            buffer=view[0, 0].view(-1, last_dim)[: win_pages * tier.carry + 1],
        )

    def _pin(self, banks, unit) -> None:
        units = Units(banks)
        units.pin([unit])
        self._pinned.append(units)

    def _alloc_tiers(self, tiers, kind) -> tuple[list, list, list]:
        pools: list = [None] * self._n_layers
        rings: list = [None] * self._n_layers
        scratch: list = [None] * self._n_layers
        for tier in tiers:
            rows = self.sizes.full_token // tier.ratio
            width, row_dtype = row_layout(tier.format, tier.dim)
            if self.runtime is not None:
                name = f"dsv4_{kind}{tier.layer}"
                pools[tier.layer], page_banks, scratch[tier.layer] = self._runtime_rows(
                    name, self.P // tier.ratio, width, row_dtype, self.n_scratch)
                self.banks += page_banks
                if tier.carry:
                    rings[tier.layer] = self._runtime_ring(tier, name)
                continue
            scratch[tier.layer] = rows
            pools[tier.layer] = torch.zeros(
                rows + self.n_scratch, width, device=self._device, dtype=row_dtype
            )
            if tier.carry:
                rings[tier.layer] = CompressStateRing(
                    n_slots=self.sizes.n_win_pages * tier.carry,
                    ring_size=tier.carry,
                    overlap=tier.overlap,
                    head_dim=tier.dim,
                    device=self._device,
                )
        return pools, rings, scratch

    # ----- full-loc translation (gather-only -1 safety; see field comment) -----
    def translate_full_to_window(self, full_locs: torch.Tensor) -> torch.Tensor:
        # int64 gather indices: the shared page_table stores full locs as int32. -1 stays -1
        # without reading past the map (a runtime map has no sentinel row).
        locs = full_locs.to(dtype=torch.int64)
        return torch.where(locs < 0, -1, self.full_to_window[locs.clamp_min(0)])

    @staticmethod
    def cmp_rows(full_locs: torch.Tensor, ratio: int) -> torch.Tensor:
        return torch.div(full_locs.to(dtype=torch.int64), ratio, rounding_mode="floor")

    def bind_window_pages(self, full_page_base: int, window_page_base: int) -> None:
        assert full_page_base % self.P == 0 and window_page_base % self.P == 0
        self.full_to_window[full_page_base : full_page_base + self.P] = torch.arange(
            window_page_base, window_page_base + self.P, dtype=torch.int64, device=self._device
        )

    def unbind_window_pages(self, full_locs: torch.Tensor) -> None:
        self.full_to_window[full_locs[full_locs >= 0]] = -1

    # ----- generic swa_pool duck-type (the CacheManager plug-in surface) -----
    # ShadowRadix layering: the shared page_table is the virtual full-token coordinate; this pool
    # projects it into the physical tiers. The window tier is the managed "second currency" --
    # token-face signatures (what the generic CacheManager speaks), PAGE-ATOMIC internals (window
    # pages are 1:1 page-bound to full pages; the per-page state ring requires it). alloc_swa
    # receives whole ascending pages (allocate_paged's _page_to_token expansion) and free paths
    # are page-complete by construction (padded finish tails, align_down frontiers, page-aligned
    # tree nodes) -- asserted here, not assumed.
    swa_paged = True

    @property
    def sliding_window_size(self) -> int:
        return self.P

    @property
    def prefill_chunk_budget(self) -> int:
        return self._chunk_budget

    # ----- engine-facing rebuild surface -----
    # The tier buffers are bound into per-forward model scratch, invalid after a realloc.
    needs_rebind_on_rebuild = True

    @classmethod
    def config_overrides(cls, config) -> dict:
        """A non-naive prefix cache keeps the window tier (``swa_radix``). The cmp/idx tiers
        hold one decode scratch row per running request, so no graph batch exceeds
        ``max_running_req``."""
        overrides = {}
        if config.cache_type != "naive":
            overrides["cache_type"] = "swa_radix"
        mr = config.max_running_req
        if mr is None:  # a shared runtime settles it later and applies these again
            return overrides
        if config.cuda_graph_max_bs is not None and config.cuda_graph_max_bs > mr:
            overrides["cuda_graph_max_bs"] = mr
        if config.cuda_graph_bs is not None and any(bs > mr for bs in config.cuda_graph_bs):
            overrides["cuda_graph_bs"] = [bs for bs in config.cuda_graph_bs if bs <= mr]
        return overrides

    @classmethod
    def runtime_banks(cls, config) -> list[tuple[int, int]]:
        """(banks, bytes of one page in each) on a shared runtime: a full page's window-map
        entries and its rows of every compressed tier."""
        group = config.model_config.dsv4_group()
        P = group.sliding_window
        return [(1, P * 8)] + [(1, P // t.ratio * row_bytes(t.format, t.dim))
                               for t in group.compressed + group.index]

    @staticmethod
    def _window_banks(group) -> list[tuple[int, int]]:
        P = group.sliding_window
        return ([(len(group.layer_ids), P * row_bytes(group.window_format, group.head_dim))]
                + [(1, t.carry * carry_bytes(t)) for t in group.compressed + group.index if t.carry])

    @classmethod
    def runtime_window_banks(cls, config) -> list[tuple[int, int]]:
        """(banks, bytes of one window page in each): every layer's window rows and each carry
        ring's block."""
        return cls._window_banks(config.model_config.dsv4_group())

    @classmethod
    def runtime_request_window(cls, config) -> int:
        """Window pages one running request holds, one token a step."""
        from bigrabbit.kvcache.window import request_window

        P = config.model_config.dsv4_group().sliding_window
        return request_window(P, P, 1) // P

    @classmethod
    def runtime_scratch_banks(cls, config) -> list[tuple[int, int]]:
        """One row of every compressed tier per request, and each carry ring's scratch block
        (one per pool, never more than one per request)."""
        group = config.model_config.dsv4_group()
        tiers = group.compressed + group.index
        return ([(1, row_bytes(t.format, t.dim)) for t in tiers]
                + [(1, t.carry * carry_bytes(t)) for t in tiers if t.carry])

    @classmethod
    def runtime_sizes(cls, group, num_pages: int, runtime) -> DSV4PoolSizes:
        """The address space on ``runtime``: ``num_pages`` full pages (the dummy included) and
        as many window pages as the whole runtime could hold, plus the dummy."""
        window_page = sum(n * b for n, b in cls._window_banks(group))
        return dsv4_pool_sizes(num_pages, 0.0, P=group.sliding_window,
                               n_win_pages=runtime.capacity_bytes // window_page + 1)

    def attach_page_table(self, page_table: torch.Tensor) -> None:
        # The model reads full locs through full_loc_map; under the shared route that IS the
        # page table. The attention backend re-allocates its decode snapshot on re-capture.
        self.full_loc_map = page_table

    def unit_bytes(self) -> tuple[int, int]:
        # No measurable flat buffer (owned paged pool): the full (cmp/idx + mapping) and window
        # (sliding KV + state rings) per-token costs come from the per-tier cost model.
        return dsv4_kv_unit_bytes(self.group, self.P), dsv4_window_unit_bytes(self.group, self.P)

    def rebuild(self, num_pages: int, runtime) -> None:
        """Re-create the pool for ``num_pages`` pages (the dummy included) on a shared runtime's
        new blocks."""
        self.runtime = runtime
        self._rebuild(self.runtime_sizes(self.group, num_pages, runtime))

    def _rebuild(self, sizes) -> None:
        """In-place resize to ``sizes`` (identity-preserving; free-before-alloc). The manager's
        tree/page bookkeeping reset is the scheduler's generic cache_manager.rebuild; the engine
        re-attaches the page table via attach_page_table afterwards."""
        import gc

        assert self._paged_params is not None, "rebuild before _init_paged_state"
        self.sizes = sizes
        self.window_pool = self.cmp_pool = self.idx_pool = None
        self.state_ring = self.indexer_state_ring = None
        self.full_to_window = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._alloc_buffers()
        self._init_paged_state(*self._paged_params)

    def _init_paged_state(self, max_running_req: int, radix: bool) -> None:
        """Build the pool-owned window free-list + the tail dummy binding. The LAST full page and
        LAST window page are the reserved dummy region: page_table's dummy row points at
        ``full_token - P`` (== the generic ``fill_(num_tokens)`` convention with num_tokens = the
        allocatable token count), permanently bound so graph-padded rows scatter to a real slot."""
        from .dsv4_cost_model import dsv4_reserved_window_pages
        P = self.P
        self._paged_params = (int(max_running_req), bool(radix))
        if self.runtime is not None:
            # The host's copy of the map (window page of each full page, -1 unbound) and its free
            # window pages, lowest next. The dummy page's map entries stay 0 as mapped (zeroed),
            # so padding rows read and write window page 0. Claims bind the window a chunk needs,
            # so no chunk cap.
            self._win_host = torch.full((self.sizes.full_token // P,), -1, dtype=torch.int64)
            self._win_free_host = list(range(self.sizes.n_win_pages - 1, 0, -1))
            self._chunk_budget = None
            return
        self.full_to_window.fill_(-1)
        self._win_alloc = FreeListAllocator(self.sizes.n_win_slots - P, self._device, page_unit=P)
        self.bind_window_pages(self.sizes.full_token - P, self.sizes.n_win_slots - P)
        # Chunk cap: a batched prefill holds the whole chunk's window live at once (sliding frees
        # only between chunks; peak ~2x the chunk), so reserve the concurrent working set and
        # halve the rest -- the same formula the bespoke manager used.
        n_win_pages = (self.sizes.n_win_slots // P) - 1
        reserved = dsv4_reserved_window_pages(max_running_req, radix)
        self._chunk_budget = max(P, (n_win_pages - reserved) // 2 * P)

    @property
    def swa_num_tokens(self) -> int:
        # Allocatable window slots + 1: the generic capacity convention reserves slot 0 as a
        # sentinel (cap == swa_num_tokens - 1); DSV4's reserved unit is its dummy window page
        # (the tail one; page 0 on a shared runtime), already excluded from the free-list, so +1
        # re-encodes the same cap.
        return (self.sizes.n_win_slots - self.P) + 1

    def window_pages(self) -> tuple[int, int]:
        return self.P, (self.swa_num_tokens - 1) // self.P

    def swa_available_size(self) -> int:
        if self.runtime is not None:  # free ids; their memory is taken when bound
            return len(self._win_free_host) * self.P
        return int(self._win_alloc.available())

    def alloc_swa(self, full_indices: torch.Tensor) -> None:
        """Bind one window page per incoming FULL page. ``full_indices`` must be whole ascending
        pages (the ``_page_to_token`` expansion); the in-page offsets are preserved
        (``window_slot = wbase + pos % P``), which the state ring's page-block layout requires."""
        n = int(full_indices.numel())
        if n == 0:
            return
        if self.runtime is not None:
            raise RuntimeError("a shared runtime binds window pages through a claim")
        P = self.P
        assert n % P == 0, f"alloc_swa needs whole pages, got {n} slots"
        fi = full_indices.to(device=self._device, dtype=torch.int64).view(-1, P)
        fbases = fi[:, 0]
        assert torch.equal(fi, fbases[:, None] + torch.arange(P, device=self._device)), (
            "alloc_swa pages must be contiguous ascending"
        )
        wbases = self._win_alloc.alloc(fbases.numel())  # raises when exhausted (caller gated)
        offsets = torch.arange(P, dtype=torch.int64, device=self._device)
        self.full_to_window[(fbases[:, None] + offsets).flatten()] = (
            wbases[:, None] + offsets
        ).flatten()

    def free_swa(self, full_indices: torch.Tensor) -> None:
        """Return the window pages backing these FULL locs and unbind the mapping. Page-atomic:
        the incoming locs must cover each touched page completely (guaranteed by the padded
        finish tails / aligned frontiers / page-aligned tree values). Idempotent over already
        unbound (slid/tombstoned) pages."""
        if full_indices.numel() == 0:
            return
        if self.runtime is not None:
            return self._unbind_host(full_indices.to(torch.int64))
        P = self.P
        fi = full_indices.to(device=self._device, dtype=torch.int64)
        fi = fi[fi >= 0]
        if fi.numel() == 0:
            return
        fbases, counts = torch.unique(
            torch.div(fi, P, rounding_mode="floor") * P, return_counts=True
        )
        assert bool((counts == P).all()), (
            f"free_swa got partial pages (counts {counts[counts != P].tolist()[:4]})"
        )
        ws = self.full_to_window[fbases]
        live = ws[ws >= 0]
        offsets = torch.arange(P, dtype=torch.int64, device=self._device)
        self.full_to_window[(fbases[:, None] + offsets).flatten()] = -1
        if live.numel():
            self._win_alloc.free(torch.div(live, P, rounding_mode="floor") * P)

    # Shared runtime: the cache manager claims window pages through these; a unit is a page.
    def next_slots(self, n: int) -> torch.Tensor | None:
        """The window pages the next binding of ``n`` pages takes (not yet held)."""
        free = self._win_free_host
        return torch.tensor(free[len(free) - n:], dtype=torch.int64) if n <= len(free) else None

    def bind_slots(self, full: torch.Tensor, pages: torch.Tensor) -> None:
        """Record ``next_slots`` as bound to the whole pages ``full`` (their locations, page by
        page) once their memory is held."""
        P = self.P
        del self._win_free_host[len(self._win_free_host) - len(pages):]
        self._win_host[full[::P] // P] = pages
        slots = (pages[:, None] * P + torch.arange(P)).flatten()
        self.full_to_window.index_copy_(0, upload(full, self._device), upload(slots, self._device))

    def _unbind_host(self, full: torch.Tensor) -> None:
        pages = full[:: self.P] // self.P
        win = self._win_host[pages]
        win = win[win > 0]  # pages never bound, or released already
        self._win_host[pages] = -1
        self.full_to_window.index_fill_(0, upload(full, self._device), -1)
        self._win_free_host.extend(win.tolist())
        self._win_free_host.sort(reverse=True)  # lowest page next: windows pack into few blocks
        self.slot_units.release(win.numpy())

    def paged_views(self) -> list[torch.Tensor]:
        """Per-layer ``[pages, rows per page, dim]`` views of the compressed and indexer rows,
        which follow the full page: a P-token page owns ``P // ratio`` rows."""
        P, pages = self.P, self.sizes.full_token // self.P
        views = []
        for layer in range(self._n_layers):
            for pool, tier in ((self.cmp_pool[layer], self.cmp_tier[layer]),
                               (self.idx_pool[layer], self.idx_tier[layer])):
                if pool is not None:
                    views.append(pool[: pages * P // tier.ratio].view(pages, P // tier.ratio, -1))
        return views

    def window_views(self) -> list[torch.Tensor]:
        """Per-layer ``[window pages, ...]`` views of the window KV and of both compressor
        state rings (a window page owns one ring block), excluding the rings' scratch row."""
        n = self.sizes.n_win_pages
        views = [pool.view(n, self.P, -1) for pool in self.window_pool]
        for rings in (self.state_ring, self.indexer_state_ring):
            views += [r.buffer[:-1].view(n, r.ring_size, -1) for r in rings if r is not None]
        return views

    def window_units(self, full_locs: torch.Tensor) -> torch.Tensor:
        """Window page of each P-token page of ``full_locs``, on the locations' device."""
        firsts = full_locs[:: self.P].to(torch.int64)
        if not full_locs.is_cuda and self.runtime is not None:
            return self._win_host[firsts // self.P]
        return torch.div(self.full_to_window[firsts], self.P, rounding_mode="floor")

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor) -> torch.Tensor:
        return self.full_to_window[kv_indices.to(dtype=torch.int64)]

    # ----- state_loc derivation (vectorized, LongTensor in/out) -----
    @staticmethod
    def state_loc(window_slot: torch.Tensor, ring_size: int, P: int) -> torch.Tensor:
        pages = torch.div(window_slot, P, rounding_mode="floor")
        loc = pages * ring_size + (window_slot % ring_size)
        return torch.where(window_slot < 0, torch.full_like(loc, -1), loc)

    # ----- compress-state ring accessors -----
    def get_state(self, layer_id: int, state_loc: torch.Tensor) -> torch.Tensor:
        ring = self.state_ring[layer_id]
        assert ring is not None, f"layer {layer_id} has no compress-state ring"
        return ring.get(state_loc)

    def set_state(self, layer_id: int, state_loc: torch.Tensor, kv_score: torch.Tensor) -> None:
        ring = self.state_ring[layer_id]
        assert ring is not None, f"layer {layer_id} has no compress-state ring"
        ring.set(state_loc, kv_score)

    # ----- specialized writes -----
    # Rows arrive as values and are stored in their tier's format (rounded once, here).
    def store_window(self, k: torch.Tensor, layer_id: int, window_slot: torch.Tensor) -> None:
        self.window_pool[layer_id].index_copy_(0, window_slot, pack_rows(k, self.window_format))

    def store_compressed(self, kv: torch.Tensor, layer_id: int, cmp_slot: torch.Tensor) -> None:
        pool = self.cmp_pool[layer_id]
        assert pool is not None, f"layer {layer_id} owns no compressed pool"
        pool.index_copy_(0, cmp_slot, pack_rows(kv, self.cmp_tier[layer_id].format))

    def store_indexer(self, k: torch.Tensor, layer_id: int, idx_slot: torch.Tensor) -> None:
        pool = self.idx_pool[layer_id]
        assert pool is not None, f"layer {layer_id} owns no indexer pool"
        pool.index_copy_(0, idx_slot, pack_rows(k, self.idx_tier[layer_id].format))

    def total_bytes(self) -> int:
        n = self.full_to_window.numel() * self.full_to_window.element_size()
        n += sum(t.numel() * t.element_size() for t in self.window_pool)
        n += sum(t.numel() * t.element_size() for t in self.cmp_pool if t is not None)
        n += sum(t.numel() * t.element_size() for t in self.idx_pool if t is not None)
        n += sum(
            r.buffer.numel() * r.buffer.element_size()
            for r in self.state_ring
            if r is not None
        )
        n += sum(
            r.buffer.numel() * r.buffer.element_size()
            for r in self.indexer_state_ring
            if r is not None
        )
        return int(n)

    # ----- BaseKVCachePool interface -----
    def k_cache(self, index: int) -> torch.Tensor:
        return self.window_pool[index]

    def v_cache(self, index: int) -> torch.Tensor:  # MLA: K == V (single latent)
        return self.window_pool[index]

    def store_kv(self, k, v, out_loc, layer_id) -> None:
        # Thin window-write shim for ABC compat; DSV4 writes via the specialized
        # setters above. K == V (single latent), so the window slot is out_loc.
        self.store_window(k, layer_id, out_loc)

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def num_layers(self) -> int:
        return self._n_layers


__all__ = ["CompressStateRing", "DSV4PagedKVCache"]
