"""Claim the memory for one prompt or continuation at a time, within a batch budget."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import torch

from bigrabbit.core import Req
from bigrabbit.utils import align_down, div_ceil

from .cache import Transfer

if TYPE_CHECKING:
    from bigrabbit.core import SamplingParams
    from bigrabbit.kvcache.radix_cache import CacheHandle
    from bigrabbit.mm import ImagePrompt

    from .cache import CacheManager
    from .geometry import Geometry, WaveLoan
    from .table import TableManager


def write_tokens(table: TableManager, row: int, start: int, ids: torch.Tensor) -> None:
    if torch.cuda.is_available():
        ids = ids.pin_memory()
    table.token_pool[row, start:start + ids.numel()].copy_(ids, non_blocking=True)


class ChunkedReq(Req):
    def _alloc_ids_buf(self) -> None:
        pass  # never sampled; keep input_ids a view of the pending prompt

    def append_host(self, next_token: torch.Tensor) -> None:
        raise NotImplementedError("ChunkedReq should not be sampled")

    def complete_one(self) -> None:
        """Mark this chunk's fully-computed KV boundary without sampling."""
        self.cached_len = self.device_len

    @property
    def can_decode(self) -> bool:
        return False  # avoid being added to decode manager


@dataclass
class PendingReq:
    uid: int
    input_ids: torch.Tensor
    sampling_params: SamplingParams
    chunked_req: ChunkedReq | None = None
    mm_input: ImagePrompt | None = None
    cache_group: str = ""
    # Order the scheduler received the request in; a paused request keeps it.
    arrival: int = 0
    # A paused request being recomputed: its tokens are the prompt and committed outputs.
    paused: Req | None = None
    # Its prompt was admitted before (it gave way mid-prefill): not reported again.
    readmitted: bool = False
    # When it was paused (monotonic): its pause lasts until its recompute starts.
    paused_since: float | None = None
    # Highest already-computed position lost on a pause; later prompt tokens are new work.
    recompute_until: int = 0

    @property
    def input_len(self) -> int:
        return len(self.input_ids)

    @property
    def output_len(self) -> int:
        if self.paused is not None:
            return self.paused.max_device_len - self.input_len
        return self.sampling_params.max_tokens

    @property
    def prompt_len(self) -> int:
        return self.paused.prompt_len if self.paused is not None else self.input_len


@dataclass
class PrefillAdder:
    token_budget: int
    chunk_token_limit: int | None
    reserved_size: int
    cache_manager: CacheManager
    table_manager: TableManager
    # A shared runtime could not take even one page for a prompt's NEXT chunk this pass.
    stalled: bool = False
    # Fixed pools allocate after the batch is chosen, so account for earlier admissions here.
    reserved_swa: int = 0
    incremental_window_prefill: bool = False
    # Shared runtime: pages the resident requests' next tokens may take, kept free beside a new
    # request's claim; None while nothing else holds memory (the head may enter at its minimum).
    growth: int | None = None
    park_tried: bool = False
    physical_tile: int = 0
    loan: WaveLoan | None = None
    wave: Geometry | None = None
    prefill_bytes: Callable[[int, Geometry | None], int] | None = None
    admitted_rows: int = 0

    @property
    def _shared(self) -> bool:
        return getattr(self.cache_manager, "page_units", None) is not None

    def _reserve_park(self, req: PendingReq, handle: CacheHandle) -> CacheHandle | None:
        # Keep the resume point while leasing. Polling the copies to make room can change
        # the match, so check the final match against the grant before starting a restore.
        cache = self.cache_manager
        resume = handle.restore or handle.node
        if resume is not None:
            cache.hold(resume)
        try:
            if cache.lease_park(req.uid, cache.park_size(req, handle)):
                handle = cache.match_req(req)
                if cache.lease_park(req.uid, cache.park_size(req, handle)):
                    return handle
            return None
        finally:
            if resume is not None:
                cache.unhold(resume)

    def _start(self, req: PendingReq, park: bool) -> Req | Transfer | None:
        cache = self.cache_manager
        handle = cache.match_req(req)
        if park:
            handle = self._reserve_park(req, handle)
            if handle is None:
                return None
        restore = cache.start_restore(req, handle, self.growth, self.table_manager)
        if restore is not Transfer.READY:
            if self._shared and self.growth is None:
                self.growth = 0  # the restore may already hold memory
            return restore
        resource = self._try_allocate_one(req, handle)
        if resource is None:
            return None
        table_idx, linear_slot_idx = resource
        first = self._add_one_req(
            pending_req=req,
            cache_handle=handle,
            table_idx=table_idx,
            cached_len=handle.cached_len,
            linear_slot_idx=linear_slot_idx,
            restore_src=handle.state,
            state_captures=cache.plan_captures(req, handle),
        )
        if first is not None:
            cache.admitted(req, handle)
            return first
        # No aligned chunk this pass. A shared claim took nothing on failure.
        cache.unlock(handle)
        if table_idx is not None:
            self.table_manager.free(table_idx)
        if linear_slot_idx is not None:
            cache.linear_state_pool.free(linear_slot_idx)
        return None

    def _try_allocate_one(self, req: PendingReq, handle: CacheHandle) -> tuple[int | None, int | None] | None:
        extend_len = req.input_len - handle.cached_len
        estimated_len = extend_len + req.output_len
        if self._shared:
            # A lone prompt can fill the last page and stop before it needs another.
            # Beside other requests, reserve up to one more page for growth.
            extend_len = min(extend_len, self.token_budget)
            extra = 0 if self.growth is None and self.table_manager.empty else self.cache_manager.page_size
            estimated_len = min(estimated_len, extend_len + extra)

        if estimated_len + self.reserved_size > self.cache_manager.available_size:
            return None
        self.cache_manager.lock(handle)
        if estimated_len + self.reserved_size > self.cache_manager.available_size:
            return self.cache_manager.unlock(handle)

        # A request needs one private live state; snapshots are allocated only when produced.
        private = getattr(self.cache_manager, "private_states", self.cache_manager.state_cache)
        if private and not self._shared:  # a shared runtime claims it with the first chunk
            pool = self.cache_manager.linear_state_pool
            if pool.num_free_slots < 1 and self.cache_manager.state_cache:
                self.cache_manager.ensure_mamba_slots(1)
            if pool.num_free_slots < 1:
                return self.cache_manager.unlock(handle)

        # The first window and its decode step must fit in whole pages.
        if self.cache_manager.swa_paged:
            ps = self.cache_manager.page_size
            need_swa = div_ceil(
                min(max(extend_len, 1), self.cache_manager.sliding_window_size) + 1, ps
            ) * ps
            if self.cache_manager.swa_available_size - self.reserved_swa < need_swa:
                return self.cache_manager.unlock(handle)

        if self._shared:  # the row and state are claimed with the first chunk's pages
            return None, None
        linear_slot_idx = None
        if private:
            linear_slot_idx = self.cache_manager.linear_state_pool.alloc(1)[0]
        table_idx = self.table_manager.allocate()
        self._seat(table_idx, req, handle)

        return table_idx, linear_slot_idx

    def _seat(self, table_idx: int, req: PendingReq, handle: CacheHandle) -> None:
        if handle.cached_len:
            write_tokens(self.table_manager, table_idx, 0, req.input_ids[:handle.cached_len])
            matched = handle.get_matched_indices()
            self.cache_manager.write_row(table_idx, handle.cached_len - matched.numel(), matched)

    def _fit(self, pending: PendingReq, start: int, size: int, alignment: int) -> int:
        image = pending.mm_input
        if image is not None and image.attention_spans:
            end = image.prefill_end(start, start + size, self.physical_tile, alignment)
        else:
            end = align_down(start + size, alignment)
        return end - start

    def _chunk_size(self, pending: PendingReq, start: int, evicted: int,
                    floor: int, alignment: int) -> int | None:
        cache = self.cache_manager
        remain = pending.input_len - start
        size = min(self.token_budget, remain)
        if self.chunk_token_limit is not None:
            size = min(size, self.chunk_token_limit)
        # Continuations must land on the capture grid or window page boundary.
        aligned = cache.state_cache or (self.incremental_window_prefill and cache.swa_paged)
        size = self._fit(pending, start, size, alignment if aligned and size < remain else 1)
        if size <= 0:
            return None

        if self._shared or not cache.swa_paged:
            return size
        # Count the pages this continuation frees before allocation. A partial head
        # page already belongs to the continuation and costs no new window slots.
        ps = cache.page_size
        release_to = align_down(start - cache.sliding_window_size - ps, ps)
        reclaimed = max(0, release_to - max(evicted, floor))
        budget = cache.swa_available_size + reclaimed - self.reserved_swa
        first = div_ceil(start, ps)
        end = (first + max(budget, 0) // ps) * ps
        size = min(size, max(end - start, 0))
        if 0 < size < remain:
            size = self._fit(pending, start, size, ps)
            if size <= 0:
                return None
        self.reserved_swa += (div_ceil(start + size, ps) - first) * ps
        return size

    def _claim(self, pending: PendingReq, start: int, size: int, alignment: int,
               captures: list, handle: CacheHandle, new: bool):
        """Claim pages, window, table row and checkpoint slots together or shrink the chunk."""
        cache = self.cache_manager
        ps = cache.page_size
        total = pending.input_len + pending.output_len
        beside = new and self.growth is not None
        # A recompute admitted on a sliver of memory would immediately be cut off again.
        whole = beside and (pending.readmitted or pending.paused is not None)
        live = int(new and cache.private_states)

        def growth(at: int) -> int:
            return cache.next_pages(at, total - at, pending.prompt_len)

        def workspace(rows: int) -> int:
            return self.prefill_bytes(self.admitted_rows + rows, self.wave) if self.prefill_bytes else 0

        remaining = pending.input_len - start
        if self.loan and remaining > self.loan.local_rows:
            landing = cache.landing(captures, start, pending.input_len, handle.cached_len)
            prefix = handle.get_matched_indices() if new else cache.rows[pending.chunked_req.table_idx, :start]
            size = cache.fit_wave(self.loan, prefix, remaining, alignment, live + len(landing),
                                  self.table_manager if new else None, workspace(self.loan.local_rows))
            self.token_budget = size

        reclaim_prefix = None
        while True:
            end = start + size
            need = workspace(size)
            # Claim every checkpoint slot up front so the prompt cannot run out halfway.
            landing = cache.landing(captures, start, pending.input_len if new else end, handle.cached_len)
            got = cache.claim(
                div_ceil(end, ps) - div_ceil(start, ps),
                window=(lambda tokens: tokens) if cache.swa_paged else None,
                states=live + len(landing),
                table=self.table_manager if new else None,
                growth=self.growth + growth(pending.input_len if whole else end) if beside else None,
                rest=div_ceil(pending.input_len, ps) - div_ceil(end, ps) if whole else 0,
                reclaim_prefix=reclaim_prefix,
                prefill_bytes=need,
            )
            if got is not None:
                break
            # Halving an unaligned last chunk can skip the one full page that fits.
            limit = min(size - 1, max(size // 2, alignment))
            smaller = self._fit(pending, start, limit, alignment)
            # Even with the whole prompt counted, a shorter chunk can save
            # sliding-window slots or prefill workspace.
            if smaller > 0 and (not whole or cache.swa_paged or need):
                size = smaller
                continue
            # A shorter waiter may have restored this prefix for a cheaper first
            # chunk. Only its last reader may give up the backed GPU payload.
            if (reclaim_prefix is None and new and not beside and handle.cached_len
                    and cache.exclusive_host and self.table_manager.empty):
                reclaim_prefix = handle
                continue
            self.stalled = not new and not cache.copies_inflight
            return None
        tokens, slots, row = got
        self.admitted_rows += size
        for capture, slot in zip(landing, slots[live:]):
            capture.slot = slot
        if new:
            self.growth = (self.growth or 0) + growth(end)
        return size, tokens, row, slots[0] if live else None

    def _add_one_req(self, pending_req: PendingReq, cache_handle: CacheHandle, table_idx: int | None,
                     cached_len: int, linear_slot_idx: int | None, restore_src: int | None,
                     state_captures: list, swa_evicted_seqlen: int = 0,
                     round_states: list | None = None) -> Req | None:
        cache = self.cache_manager
        alignment = cache.linear_state_pool.capture_chunk if cache.state_cache else cache.page_size
        size = self._chunk_size(pending_req, cached_len, swa_evicted_seqlen,
                                cache_handle.cached_len, alignment)
        if size is None:
            return None
        if self._shared:
            claim = self._claim(pending_req, cached_len, size, alignment, state_captures,
                                cache_handle, table_idx is None)
            if claim is None:
                return None
            size, tokens, row, slot = claim
            if table_idx is None:
                table_idx, linear_slot_idx = row, slot
                self._seat(table_idx, pending_req, cache_handle)

        end = cached_len + size
        cls = ChunkedReq if end < pending_req.input_len else Req
        req = cls(
            input_ids=pending_req.input_ids[:end],
            table_idx=table_idx,
            cached_len=cached_len,
            output_len=pending_req.output_len,
            uid=pending_req.uid,
            cache_handle=cache_handle,
            sampling_params=pending_req.sampling_params,
            mm_input=pending_req.mm_input,
            cache_group=pending_req.cache_group,
            prompt_len=pending_req.prompt_len,
            arrival=pending_req.arrival,
            linear_slot_idx=linear_slot_idx,
            mamba_restore_src=restore_src,
            swa_evicted_seqlen=swa_evicted_seqlen,
            state_captures=state_captures,
        )
        # A mid-prefill restore can replace the KV handle before the first sample.
        if pending_req.chunked_req is not None:
            req.reused_prefix = pending_req.chunked_req.reused_prefix
        elif cache_handle.cached_len and cache.require_prefix_data and pending_req.paused is None:
            req.reused_prefix = cache_handle.prefix_parts()
        if round_states is not None:
            req.round_states = round_states
        elif cache_handle.state is not None:
            req.round_states = [cache_handle.node]
        if pending_req.paused is not None:  # a recomputed request keeps its thinking budget
            old = pending_req.paused
            req.thinking_left, req.forced_ids, req.forced_taken = (
                old.thinking_left, old.forced_ids, old.forced_taken)
        if self._shared:
            cache.hold_rows(req, tokens)
            self.reserved_size += cache.page_size
        else:
            self.reserved_size += pending_req.input_len - cached_len + pending_req.output_len
        self.token_budget -= size
        write_tokens(self.table_manager, table_idx, cached_len, pending_req.input_ids[cached_len:end])
        return req

    def try_admit(self, pending_req: PendingReq, *, park: bool = False) -> Req | Transfer | None:
        """A materialized request, a host restore in progress, or no room this pass."""
        if self.token_budget <= 0:
            return None

        if chunked_req := pending_req.chunked_req:
            return self._add_one_req(
                pending_req=pending_req,
                cache_handle=chunked_req.cache_handle,
                table_idx=chunked_req.table_idx,
                cached_len=chunked_req.cached_len,
                linear_slot_idx=chunked_req.linear_slot_idx,
                restore_src=None,  # continuation chunk already has live state
                swa_evicted_seqlen=chunked_req.swa_evicted_seqlen,  # extend-free watermark so far
                state_captures=chunked_req.state_captures,
                round_states=chunked_req.round_states,
            )

        if not self.table_manager.available_size:
            return None
        result = self._start(pending_req, park)
        if park:
            # A prefix still on its way back leaves the parking decision open.
            self.park_tried |= not isinstance(result, Transfer)
            if not isinstance(result, Req):
                self.cache_manager.end_lease(pending_req.uid)
        return result
