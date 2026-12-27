"""Materialize the logical batch selected by the scheduler on this rank."""

from __future__ import annotations

import torch

from bigrabbit.core import Batch, Req
from bigrabbit.engine import Engine, ForwardOutput
from bigrabbit.engine.forward import ForwardInput, Indice2D
from bigrabbit.engine.sample import make_device_tensor

from .cache import CacheManager
from .forcing import forced_rows
from .resident_decode import StableDecodeInput, prepare_stable_decode
from .speculative import SpeculativeDecoder
from .table import TableManager


class BatchBuilder:
    def __init__(self, engine: Engine, cache: CacheManager, table: TableManager) -> None:
        self.engine = engine
        self.device = engine.device
        self.cache = cache
        self.table = table
        self.pending: dict[Req, tuple[ForwardOutput, int]] = {}
        self.stable: StableDecodeInput | None = None
        self.speculative = (SpeculativeDecoder(engine, cache, table, self.build)
                            if engine.config.speculative_num_steps else None)

    def clear_views(self) -> None:
        self.stable = None
        if self.speculative is not None:
            self.speculative.ar_input = None

    def _prepare_speculative_cursor(self, batch: Batch) -> None:
        if self.speculative is None or not batch.is_decode_only or batch.is_speculative_verify:
            return
        batch.speculative_reserved_ends = [
            self.cache.speculative_ends.get(req.table_idx, req.device_len)
            for req in batch.reqs]
        pending = [self.pending.get(req) for req in batch.reqs]
        if not any(pending):
            return
        seeds = make_device_tensor([req.device_len - 1 for req in batch.reqs],
                                   torch.int32, self.device)
        live = torch.ones_like(seeds)
        starts, lengths, anchors = [], [], []
        for i, previous in enumerate(pending):
            if previous is None:
                starts.append(seeds[i])
                lengths.append(live[i])
                anchors.append(seeds[i])
            else:
                output, row = previous
                cursor = output.speculative_cursor
                starts.append(cursor.next_starts[row])
                lengths.append((~cursor.terminal[row]).to(torch.int32))
                target = output.speculative_state.target
                anchor = getattr(target, "firsts_device", cursor.next_starts)
                anchors.append(anchor[row])
        batch.query_starts_device = torch.stack(starts)
        batch.query_lengths_device = torch.stack(lengths)
        batch.query_indptr_device = torch.cat((live.new_zeros(1),
                                               batch.query_lengths_device.cumsum(0, dtype=torch.int32)))
        batch.speculative_anchor_device = torch.stack(anchors)

    def register(self, batch: Batch, output: ForwardOutput) -> None:
        """Until the entire forward succeeds, device_len still ends the allocated rows."""
        cursor = output.speculative_cursor
        if cursor is None:
            for req in batch.reqs:
                req.complete_one()
            return
        self.speculative.launched()
        for i, req in enumerate(batch.reqs):
            previous = self.pending.get(req)
            if previous is not None and previous[0] is output:
                continue
            self.pending[req] = (output, i)
            req.device_len = min(req.max_device_len, req.device_len + cursor.caps[i])
            req.cached_len = req.device_len - 1
        self.speculative.windows.drain_lag_rounds = 1

    def prepare(
        self, batch: Batch, *, graph_pad: bool = True
    ) -> ForwardInput:
        self._allocate(batch, graph_pad=graph_pad)
        if self.speculative is not None and batch.is_decode_only:
            self._prepare_speculative_cursor(batch)
            return ForwardInput(batch, None, None, None)
        return self.build(batch)

    def _allocate(
        self,
        batch: Batch,
        *,
        graph_pad: bool,
    ) -> None:
        """Apply per-iteration request accounting and allocate its cache rows once."""
        if graph_pad:
            self.engine.graph_runner.pad_batch(batch)
        else:
            batch.padded_reqs = list(batch.reqs)
        if batch.has_decode:
            # Free each decoding request's now-out-of-window SWA slots BEFORE the alloc below,
            # so they can back the new token -- this is what bounds the per-request swa
            # footprint during decode. (no-op unless the model is SWA / paged swa pool.)
            upper_bounds = [(req, req.cached_len, req.device_len) for req in batch.decode_reqs
                            if req in self.pending]
            for req, _, _ in upper_bounds:
                req.device_len = req.input_ids.numel()
                req.cached_len = req.device_len - 1
            self.cache.maybe_free_swa_out_of_window(batch.decode_reqs)
            for req, cached, end in upper_bounds:
                req.cached_len, req.device_len = cached, end
            for req in batch.decode_reqs:
                req.decode_batch_idx += 1
        if batch.has_prefill:
            # Prefill sibling of the decode driver: free out-of-window swa BEFORE allocating
            # this chunk, so a chunked prompt longer than the swa pool never accumulates its
            # whole swa footprint (which would exhaust alloc_swa). No-op unless SWA/paged.
            self.cache.free_swa_out_of_window_extend(batch.prefill_reqs)
        # Polymorphic page allocation: DSV4 allocates window pages + cmp/idx blocks into its
        # slot maps; the generic manager allocates KV pages into the page table.
        self.cache.allocate_paged(batch.reqs)
        batch.pages_allocated = True
        if batch.has_prefill and not batch.is_speculative_verify:
            self.cache.prepare_prefill_snapshots(batch.prefill_reqs)
        self.cache.begin_linear_records(batch)

    def wave_input(self, batch: Batch, *, tiled: bool = False) -> ForwardInput:
        """Tiled prefill builds execution metadata on the individual tile views."""
        self.stable = None
        self._allocate(batch, graph_pad=False)
        return self.build(batch, prepare_metadata=not tiled)

    def decode(self, batch: Batch) -> ForwardInput:
        if self.speculative is not None:
            return self.prepare(batch)
        self._allocate(batch, graph_pad=True)
        inputs, self.stable = prepare_stable_decode(
            batch, self.stable, engine=self.engine, token_pool=self.table.token_pool,
            build_forward_input=self.build)
        return inputs

    def build(
        self,
        batch: Batch,
        *,
        prepare_metadata: bool = True,
    ) -> ForwardInput:
        if self.speculative is not None:
            self.speculative.ar_input = None
        self._prepare_speculative_cursor(batch)
        if batch.query_starts_device is not None:
            from .query import build_device_query
            input_mapping = build_device_query(batch, self.engine, self.table.token_pool)
        else:
            batch.positions = _make_positions(batch, self.device)
            input_mapping = _make_input_tuple(batch, self.device)
            batch.out_loc = self.engine.page_table[input_mapping]
        from bigrabbit.engine.image_batch import (
            prepare_image_positions,
            prepare_image_rows,
        )

        prepare_image_positions(batch)
        if batch.has_prefill and not batch.is_speculative_verify:
            prepare_image_rows(batch, self.device)
        write_mapping = _make_write_tuple(batch, self.device)
        sample_args = self.engine.sampler.prepare(
            batch, repeats=[req.extend_len for req in batch.reqs] if batch.is_speculative_verify else None)
        if not batch.is_speculative_verify:
            sample_args.forced = forced_rows(batch, self.device)
        if prepare_metadata:
            self.engine.prepare_execution_metadata(
                batch,
                input_mapping,
                linear_cache_is_hybrid=self.cache.state_cache,
            )
        return ForwardInput(
            batch=batch,
            sample_args=sample_args,
            input_tuple=input_mapping,
            write_tuple=write_mapping,
        )


def _make_positions(batch: Batch, device: torch.device) -> torch.Tensor:
    needed_size = sum(r.extend_len for r in batch.padded_reqs)
    indices_host = torch.empty(needed_size, dtype=torch.int32, pin_memory=True)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        torch.arange(
            req.cached_len,
            req.device_len,
            dtype=torch.int32,
            out=indices_host[offset : offset + length],
        )
        offset += length
    return indices_host.to(device, non_blocking=True)


def _make_input_tuple(batch: Batch, device: torch.device) -> Indice2D:
    mapping_host = torch.empty(len(batch.positions), dtype=torch.int64, pin_memory=True)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        mapping_host[offset : offset + length].fill_(req.table_idx)
        offset += length
    return mapping_host.to(device, non_blocking=True), batch.positions.to(torch.int64)


def _make_write_tuple(batch: Batch, device: torch.device) -> Indice2D:
    mapping_list = [req.table_idx for req in batch.reqs]
    mapping_host = torch.tensor(mapping_list, dtype=torch.int64, pin_memory=True)
    write_list = [(req.device_len if req.can_decode else -1) for req in batch.reqs]
    write_host = torch.tensor(write_list, dtype=torch.int64, pin_memory=True)
    return mapping_host.to(device, non_blocking=True), write_host.to(device, non_blocking=True)
