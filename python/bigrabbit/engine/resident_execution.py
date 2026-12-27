"""Resident wave execution: one resident wave at a time, advanced one step per call.

A wave admits up to N prompt rows, cuts them into b-row tiles and walks g-layer resident
expert groups. On the first tile of each group the cache tries to prefetch the next group
while the current group computes. Rows already generating when the wave opens join each
group's last tile, carry their state between groups and sample after the last one.
"""

from __future__ import annotations

import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from bigrabbit.core import Batch, Req
from bigrabbit.engine.forward import ForwardData, ForwardInput, prefill_tiles
from bigrabbit.moe.offload_cache import short_prefill_rows

from .admission import ChunkedReq
from .geometry import RIDER_GAP_SECONDS, Geometry, WaveLoan, wave_geometry

if TYPE_CHECKING:
    from bigrabbit.engine import Engine
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    from .batches import BatchBuilder

# Steps the host may queue ahead of the GPU: enough to keep it busy, few enough that new
# requests, cancellations and output deadlines are judged against a current clock.
RUN_AHEAD_STEPS = 2


@dataclass
class _Wave:
    prefill_input: ForwardInput
    session: object
    state: object | None
    tile_count: int
    stage: int = 0
    tile: int = 0
    generation_input: ForwardInput | None = None  # wave: the riding rows, staged once at open_wave
    generation_state: object | None = None  # their model state after the last group they joined
    draft_lengths: list[int] | None = None  # wave: an SD round admitted at open, drafted at the first step
    speculative_round: object | None = None  # wave: the round whose verify rows ride
    decode_window: object | None = None


@dataclass(frozen=True)
class _GroupRun:
    """One (group, tile) step as run: its inputs and what it produced."""

    group_input: ForwardInput
    tile_input: ForwardInput
    decode_state: object | None
    verify_state: object | None
    end_layer: int
    wave_complete: bool


class ResidentWaveExecutor:
    def __init__(self, batches: BatchBuilder, experts: OffloadMoeCache) -> None:
        self.batches = batches
        self._experts = experts
        self._engine = batches.engine
        self._speculative = batches.speculative
        self._execution = self._engine.layered_execution_adapter
        self._wave: _Wave | None = None
        self._resources = ExitStack()
        self._retired: tuple | None = None
        self._inflight: deque[torch.cuda.Event] = deque()  # end events of the last steps
        self.prefetch_attempts = 0
        self.prefetch_successes = 0
        self.waves = 0  # waves completed
        self.rides = 0  # groups the riding rows joined
        self.last_wave: dict | None = None  # the last opened wave's shape, for /v1/stats
        self._timed = deque(maxlen=8)  # (rows, seconds) of the last completed waves
        self._opened = 0.0
        self.prefetch_skipped_capacity = 0

    @property
    def active(self) -> bool:
        return self._wave is not None

    @property
    def wave_reqs(self) -> list:
        """Requests inside the open wave, riders included: their pages are read until it closes."""
        wave = self._wave
        if wave is None:
            return []
        reqs = list(wave.prefill_input.batch.reqs)
        if wave.generation_input is not None:
            reqs.extend(wave.generation_input.batch.reqs)
        return reqs

    def release_inputs(self) -> None:
        """The last step's inputs may go: the scheduler stream now follows the engine stream."""
        self._retired = None

    def _rider_work(self, decode: Batch | None) -> tuple[int, int]:
        """Forward rows and the sampling buffers kept inside the wave."""
        if decode is None:
            return 0, 0
        lengths = self._speculative.estimate(decode, True) if self._speculative is not None else None
        if lengths is None:
            return decode.size, 0
        rows = sum(lengths) + decode.size
        sampled = any(not req.sampling_params.is_greedy for req in decode.reqs)
        # Draft and reordered target probabilities use the widest request for every row.
        positions = decode.size * (max(lengths) + 1) if sampled else rows
        return rows, self._engine.sampling_bytes(positions, rejection=sampled)

    def geometry(self, pending: int, tile: int, riders: Batch | None, min_tile: int) -> Geometry | None:
        """Fit the riders and all retained rows beside one physical tile, on every rank."""
        engine = self._engine
        decode_rows, sampling_bytes = self._rider_work(riders)
        group = self._experts.preferred_group_size()
        rate = self.rows_per_second
        rider_rows = max(tile, int(RIDER_GAP_SECONDS * rate) if rate else 0)
        if engine.config.tp_info.size > 1:  # measured per rank; every rank shapes the same wave
            rows = torch.tensor([rider_rows], dtype=torch.int64)
            torch.distributed.all_reduce(rows, op=torch.distributed.ReduceOp.MIN,
                                         group=engine.tp_cpu_group)
            rider_rows = int(rows.item())

        shape = wave_geometry(*engine.wave_memory(), tile=tile, page=engine.config.page_size,
                              pending=pending, decode_rows=decode_rows, rider_rows=rider_rows,
                              group_layers=group, min_tile=min_tile)
        if shape is None:
            return None
        loan = None
        history = getattr(engine.attn_backend, "prefill_history", None)
        if (pending > shape.wave_tokens >= shape.tile_tokens
                and riders is None and history is not None
                and self.batches.cache.experts is not None
                and self.batches.cache.residency is not None
                and self._execution.can_store_state):
            loan = WaveLoan(shape.wave_tokens, shape.tile_tokens,
                            self._execution.retained_bytes_per_token, history.bytes_per_token)
        return Geometry(shape.wave_tokens, shape.tile_tokens, group, loan, decode_rows, sampling_bytes)

    def prefers_direct(self, batch: Batch) -> bool:
        """Whether this batch's prompt rows likely leave some expert of a layer unrouted, so
        loading only their routed experts moves fewer bytes than staging whole layers."""
        rows = sum(req.extend_len for req in batch.prefill_reqs)
        mc = self._engine.config.model_config
        return rows < short_prefill_rows(mc.num_experts, mc.num_experts_per_tok)

    def snapshot(self) -> dict:
        return dict(
            policy=dict(requested=self._engine.execution_requested["batching_policy"],
                        effective=self._engine.config.batching_policy),
            waves=self.waves, rides=self.rides, last_wave=self.last_wave,
            prefetch_attempts=self.prefetch_attempts, prefetch_successes=self.prefetch_successes,
            prefetch_skipped_capacity=self.prefetch_skipped_capacity,
        )

    def open_wave(self, batch: Batch, geometry: Geometry, riders: Batch | None) -> None:
        tile = geometry.tile_tokens
        rows = sum(req.extend_len for req in batch.prefill_reqs)
        session = None
        try:
            storage = None
            loan = geometry.loan
            if self._engine.prefill_arena is not None:
                if rows > tile and self._execution.can_store_state:
                    storage = self._execution.prefill_state_storage(rows + geometry.decode_rows)
            elif loan and batch.size == 1 and (spill := loan.spill(rows)):
                raw = self._resources.enter_context(
                    self.batches.cache.prefill_storage("wave_state", spill * loan.state_bytes))
                storage = self._execution.prefill_state_storage(spill, raw)
            prepared = self.batches.wave_input(batch, tiled=self._execution.uses_prefill_tiles(batch, tile))
            batch.input_ids = self.batches.table.token_pool[prepared.input_tuple]
            state = self._execution.initialize_prefill_state(prepared, tile, storage)
            session = self._experts.open_resident_wave(geometry.group_layers)
            self._wave = _Wave(
                prefill_input=prepared,
                session=session,
                state=state,
                tile_count=sum(1 for _ in prefill_tiles(batch.prefill_reqs, tile)),
            )
            if riders is not None:
                decode_input, round_input, lengths, window = self._stage_decode(riders)
                self._wave.generation_input = decode_input if round_input is None else round_input
                self._wave.draft_lengths = lengths
                self._wave.decode_window = window
            history = getattr(self._engine.attn_backend, "prefill_history", None)
            if history is not None and self._wave.tile_count > 1 and self.batches.cache.residency is not None:
                readers = list(batch.prefill_reqs)
                if riders is not None and self._wave.draft_lengths is None:
                    readers.extend(riders.reqs)
                ends = [session.stage(i).end_layer for i in range(session.stage_count)]
                self._resources.enter_context(
                    history.stage(readers, self.batches.cache, ends, self._wave.tile_count))
        except Exception:
            self._abandon(session)
            raise
        self.last_wave = dict(rows=rows, tile=tile,
                              group_layers=geometry.group_layers, prefetch=False,
                              riders=riders.size if riders is not None else 0)
        self._opened = time.perf_counter()

    def advance_wave(self) -> list[ForwardData]:
        """wave: run the next (group, tile) step. The rows staged at open_wave join each group's
        last tile with the state they carried from the previous group and sample after the last
        one, so a wave moves no experts for them; their token comes with the wave's end."""
        wave = self._require_wave()
        try:
            self._bound_run_ahead()
            if wave.draft_lengths is not None:
                # Drafted once, before the first group's experts are protected: the drafter's own
                # weights or resident layer serve it, and the round then rides every group.
                wave.speculative_round = self._speculative.start(
                    wave.generation_input.batch, wave.draft_lengths, window=wave.decode_window)
                wave.draft_lengths = None
            riding = wave.generation_input if wave.tile + 1 == wave.tile_count else None
            round_ = wave.speculative_round if riding is not None else None
            decode_input = riding if round_ is None else None
            run = self._run_group(wave, decode_input, wave.generation_state,
                                  round_=round_, verify_state=wave.generation_state)
            outputs: list[ForwardData] = []
            if riding is not None:
                wave.generation_state = run.verify_state if round_ is not None else run.decode_state
                self.rides += 1
                if run.wave_complete:
                    outputs = self._finish_decode(decode_input, run.decode_state,
                                                  riding if round_ is not None else None, round_,
                                                  run.verify_state, run.end_layer)
                    if round_ is None and wave.decode_window is not None:
                        inputs, output = outputs[0]
                        outputs[0] = (inputs, self._speculative.windows.end(
                            wave.decode_window, output, [0] * inputs.batch.size))
                else:
                    batch = round_.verify if round_ is not None else riding.batch
                    self._execution.store_rider_state(wave.state, wave.generation_state, batch)
            self._retired = (wave, run.group_input, run.tile_input)
            if run.wave_complete:
                outputs.extend(self._close_wave(wave))
            self._inflight.append(self._record())
            while self._inflight and self._inflight[0].query():
                self._inflight.popleft()
            return outputs
        except Exception:
            self._abandon(wave.session)
            raise

    def _run_group(self, wave: _Wave, decode_input: ForwardInput | None,
                   decode_state: object | None, *, round_=None, verify_state=None) -> _GroupRun:
        """Run one tile with the decode rows ``decode_input`` beside its tile; they resume from
        ``decode_state``, their state at the group's first layer. An SD round ``round_``, drafted
        at the wave's first step, verifies instead of decoding and continues from ``verify_state``."""
        tile_input = self._execution.current_prefill_input(wave.prefill_input, wave.state)
        group_input = (
            tile_input
            if decode_input is None or self._execution.uses_separate_group_inputs
            else self._execution.compose_group_input(decode_input, tile_input)
        )
        stage = wave.session.begin(wave.stage)
        run = self._execution.begin_group(
            group_input, tile_input, wave.state, decode_input, stage.start_layer, decode_state)
        if wave.tile == 0 and wave.stage + 1 < wave.session.stage_count:
            self.prefetch_attempts += 1
            if wave.session.hint_next(wave.stage + 1):
                self.prefetch_successes += 1
                self.last_wave["prefetch"] = True
            else:
                self.prefetch_skipped_capacity += 1
        if round_ is not None:
            verify_state = self._execution.advance_verify(
                round_.verify, verify_state, stage.end_layer)
        result = self._execution.advance_group(
            group_input, tile_input, wave.state, run, decode_input, stage.end_layer)

        wave.state = result.prefill_state
        wave.tile += 1
        if result.group_complete:
            next_stage = wave.session.complete(
                wave.stage, next_start_layer=None if result.wave_complete else stage.end_layer)
            if not result.wave_complete:
                wave.stage, wave.tile = next_stage, 0
        return _GroupRun(group_input, tile_input, result.decode_state, verify_state,
                         stage.end_layer, result.wave_complete)

    def _abandon(self, session) -> None:
        """Release the expert session of a failed wave, wherever it stopped."""
        try:
            if session is not None:
                session.cancel()
        finally:
            self._wave = None
            self._resources.close()

    def _close_wave(self, wave: _Wave) -> list[ForwardData]:
        outputs = finish_wave(self._engine, wave.prefill_input, wave.state, self.batches)
        wave.state = None
        wave.session.close()
        self._wave = None
        self._resources.close()
        self.waves += 1
        self.last_wave["seconds"] = time.perf_counter() - self._opened
        self._timed.append((self.last_wave["rows"], self.last_wave["seconds"]))
        return outputs

    @property
    def rows_per_second(self) -> float | None:
        """Prompt rows the recent waves served per second of wall time, riders included."""
        rows, seconds = (sum(t) for t in zip(*self._timed)) if self._timed else (0, 0.0)
        return rows / seconds if seconds else None

    def _stage_decode(self, decode_batch: Batch | None):
        """Allocate this step's decode rows; an admitted SD round verifies them instead."""
        if decode_batch is None:
            return None, None, None, None
        decode_input = self.batches.wave_input(decode_batch)
        decode_batch.input_ids = self.batches.table.token_pool[decode_input.input_tuple]
        decode_input.batch.rider = True  # reporting tells riding output from standalone decode
        lengths = window = None
        if self._speculative is not None:
            window = self._speculative.windows.begin(decode_input.batch.size)
            window.in_wave = True
            lengths = self._speculative.admit_inwave(decode_input.batch, window)
        if lengths is not None:
            return None, decode_input, lengths, window
        return decode_input, None, None, window

    def _finish_decode(self, decode_input, decode_state, round_input, round_, verify_state,
                       end_layer: int) -> list[ForwardData]:
        outputs: list[ForwardData] = []
        if decode_input is not None:
            output = self._execution.finish_decode(decode_input, decode_state, end_layer)
            self.batches.table.token_pool[decode_input.write_tuple] = output.next_tokens_gpu
            outputs.append((decode_input, output))
        if round_ is not None:
            logits = self._execution.finish_verify(round_.verify, verify_state, end_layer)
            outputs.append((round_input, self._speculative.finish(round_, logits, "inwave")))
        return outputs

    def _record(self) -> torch.cuda.Event:
        event = torch.cuda.Event()
        event.record(self._engine.stream)
        return event

    def _bound_run_ahead(self) -> None:
        if len(self._inflight) >= RUN_AHEAD_STEPS:
            self._inflight[-RUN_AHEAD_STEPS].synchronize()

    @property
    def prefill_batch(self) -> Batch:
        return self._require_wave().prefill_input.batch

    def _require_wave(self) -> _Wave:
        if self._wave is None:
            raise RuntimeError("no wave is active")
        return self._wave


def finish_wave(
    engine: Engine,
    prefill_input: ForwardInput,
    state: object | None,
    batches: BatchBuilder,
) -> list[ForwardData]:
    """Commit a wave whose rows passed every layer: chunk KV, terminal first tokens, and the
    resources of members aborted while it ran."""
    execution = engine.layered_execution_adapter
    if state is None or execution.state_stage(state) != execution.num_stages:
        raise RuntimeError("resident wave completed without final model state")
    reqs = prefill_input.batch.prefill_reqs
    # Overlap the final wave's backup with the remaining MTP tiles. Keep the GPU pages
    # until commit, which also covers pending copies and a partial last tile.
    for tile in execution.advance_draft_tiles(prefill_input, state):
        if len(reqs) == 1 and not isinstance(reqs[0], ChunkedReq) and not reqs[0].aborted:
            batches.cache.queue_tile_backup(tile.reqs[0])

    gone = [req.aborted for req in reqs]
    selected_requests = [i for i, req in enumerate(reqs)
                         if not gone[i] and not isinstance(req, ChunkedReq)]
    # The terminal rows follow the lengths the wave ran with: take them before the chunks and
    # aborted members below mark their KV complete, which empties their extend.
    finished = (execution.finish_prefill_wave(prefill_input, state, selected_requests)
                if selected_requests else [])

    for req, aborted in zip(reqs, gone):
        if aborted:
            # The wave computed its prompt KV (and drafter context): commit it like a
            # finished forward, so the release covers the whole allocated range.
            req.cached_len = req.device_len
        elif isinstance(req, ChunkedReq):
            req.complete_one()
            cache = batches.cache
            if getattr(cache, "residency", None) is not None:
                cache.backup_completed(req, req.cached_len)

    outputs: list[ForwardData] = []
    for request_indices, output in finished:
        output_input = request_output_view(prefill_input, request_indices)
        batches.table.token_pool[output_input.write_tuple] = output.next_tokens_gpu
        outputs.append((output_input, output))

    return outputs


def keep_prefill_log(view: Batch, batch: Batch) -> None:
    """Give an output ``view`` of ``batch`` the prefill log figures snapshotted when
    ``batch`` was scheduled."""
    view.log_new_tokens = batch.log_new_tokens
    view.log_cached_tokens = batch.log_cached_tokens
    view.prompt_admissions = list(batch.prompt_admissions)


def request_output_view(
    forward_input: ForwardInput, request_indices: list[int]
) -> ForwardInput:
    """Build the request-aligned output view after logits were selected by row."""
    batch = Batch(
        reqs=[forward_input.batch.reqs[index] for index in request_indices],
        decode_size=0,
    )
    selected_args = forward_input.sample_args.select(request_indices)
    write_tuple = (
        forward_input.write_tuple[0][request_indices],
        forward_input.write_tuple[1][request_indices],
    )
    return ForwardInput(
        batch=batch,
        sample_args=selected_args,
        input_tuple=forward_input.input_tuple,
        write_tuple=write_tuple,
    )
