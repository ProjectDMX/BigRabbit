"""Commit sampled rows only after the scheduler has applied its stop rules."""

from __future__ import annotations

import time
from collections import Counter
from typing import TYPE_CHECKING

from bigrabbit.core import Req
from bigrabbit.engine.forward import ForwardData

from .admission import ChunkedReq
from .window_stats import WindowStats

if TYPE_CHECKING:
    from .batches import BatchBuilder


class Completion:
    """One completed forward. A later launch may already be reading the same rows."""

    def __init__(self, data: ForwardData):
        inputs, self.output = data
        self.batch = inputs.batch
        self.output.copy_done_event.synchronize()
        self.sampled_at = time.monotonic()
        self.speculative = self.output.speculative_ends is not None
        self.retained = [0] * self.batch.size
        self.accepted = [None] * self.batch.size
        self.rollback = [False] * self.batch.size
        self.errors: dict[int, tuple[str, str]] = {}
        self.delivery = {}

    def committed(self, replies):
        if self.errors:
            replies = [msg for msg in replies if msg.uid not in self.errors]
        if not self.delivery:
            return replies
        published = []
        for msg in replies:
            output = self.delivery.get(msg.uid)
            if output is None:
                published.append(msg)
                continue
            publish, assessment = output
            if msg.finished:
                msg.assessment = assessment
            published.extend(publish(msg, msg.finished))
        return published

    def tokens(self, i: int):
        tokens = self.output.next_tokens_cpu[i].reshape(-1)
        if self.speculative:
            self.accepted[i] = int(self.output.speculative_accepted_cpu[i])
            tokens = tokens[tokens >= 0]
        return tokens


def _record() -> dict:
    return dict(output_tokens=0, first_token_at_s=None, computed_tokens=0, draft_tokens=0,
                accepted_draft_tokens=0, graph_steps=0, eager_steps=0)


class Results:
    def __init__(self, batches: BatchBuilder, observations=None):
        self.batches = batches
        self.observations = observations
        self.cache = batches.cache
        decoder = batches.speculative
        self.windows = decoder.windows if decoder is not None else WindowStats(batches.engine)
        self.retiring: set[Req] = set()
        self.served = False
        self.output_tokens = 0  # retained after stop rules, acceptance and failed-step rollback
        self.requests: dict[int, dict] = {}  # uid -> its engine record while it runs
        self.held: dict[int, int] = {}  # uid -> output tokens the delivery gate holds now
        # Reporting only: tokens retained by wave riders, and completed waves' rows and seconds.
        self.rider_tokens = 0
        self.wave_rows = 0
        self.wave_seconds = 0.0

    def begin(self, msg) -> None:
        if self.observations is not None:
            self.observations.start(msg)

    def take(self, uid: int) -> dict:
        """A request's engine record as it ends; nothing of it is held any longer."""
        self.held.pop(uid, None)
        return self.requests.pop(uid, None) or _record()

    def totals(self) -> dict:
        """The cumulative engine counters, host values only."""
        return dict(output_tokens_total=self.output_tokens,
                    wave_prefill_rows_total=self.wave_rows,
                    wave_seconds_total=self.wave_seconds,
                    decode_tokens_total=self.windows.decode_tokens,
                    rider_tokens_total=self.rider_tokens,
                    decode_seconds_total=self.windows.decode_seconds)

    def wave(self, rows: int, seconds: float) -> None:
        self.wave_rows += rows
        self.wave_seconds += seconds

    def computed(self, uid: int, rows: int) -> None:
        """Prompt rows a prefill batch computes for the request, recomputation included."""
        self._request(uid)["computed_tokens"] += rows

    def _request(self, uid: int) -> dict:
        record = self.requests.get(uid)
        if record is None:
            record = self.requests[uid] = _record()
        return record

    @property
    def held_tokens(self) -> int:
        return sum(self.held.values())

    @property
    def safety(self) -> dict | None:
        """The Safety monitor's cumulative commit time, None without one."""
        return dict(self.observations.timing) if self.observations is not None else None

    def drain(self) -> None:
        """Retire what in-flight forwards still observe, so that request IDs can be reused."""
        if self.observations is not None:
            self.observations.drain()

    def cancel(self, uid: int, error: str | None = None) -> None:
        if self.observations is not None:
            self.observations.finish(uid, "error" if error else "cancelled", error)

    def deliver(self, result: Completion, replies: list) -> list:
        """The replies the delivery gate releases now; what it keeps back from a request still
        running counts as held until a later delivery releases it."""
        published = result.committed(replies)
        if not result.delivery:
            return published
        ended = {msg.uid for msg in replies if msg.finished} | result.errors.keys()
        gated = Counter(msg.uid for msg in replies if msg.uid in result.delivery and msg.uid not in ended)
        gated.subtract(msg.uid for msg in published if msg.uid in gated)
        for uid, count in gated.items():
            self.held[uid] = self.held.get(uid, 0) + count
        return published

    def can_emit(self, req: Req) -> bool:
        return req.table_idx != -1 and req not in self.retiring

    def release(self, req: Req, *, live_state: bool | None = None) -> None:
        """The cache still needs the page table row when it returns the request's pages.

        ``live_state``: whether the request's own state is published as a resume point. None
        derives it from the abort state (the historical behavior). A forward that died
        mid-write releases with False: its state is half-written and must never become
        resumable, while everything it owns (claimed pages, slots, table row) is still
        returned."""
        if req.table_idx == -1:
            return
        if req.table_idx in self.cache.speculative_ends:
            self.cache.release_speculative(req, 0)
        self.cache.lend_due = True
        if live_state is None:
            live_state = not (req.aborted and req in self.batches.pending)
        self.cache.cache_req(req, finished=True, live_state=live_state)
        self.batches.table.free(req.table_idx)
        req.table_idx = -1

    def commit(self, result: Completion, finished: set[Req]):
        batch, output = result.batch, result.output
        decoder, pending = self.batches.speculative, self.batches.pending
        retained, accepted, rollback = result.retained, result.accepted, result.rollback
        if self.observations is not None:
            result.errors, result.delivery = self.observations.commit(batch, retained, finished)
            if result.errors:
                for i, req in enumerate(batch.reqs):
                    if req.uid in result.errors:
                        req.aborted = True
                        retained[i], rollback[i] = 0, True
                        finished.add(req)
        self.output_tokens += sum(retained)
        if batch.rider:
            self.rider_tokens += sum(retained)
        if batch.wave_done is not None:
            self.wave(*batch.wave_done)
        if result.speculative:
            for i, req in enumerate(batch.reqs):
                if req in self.retiring or req.table_idx == -1 or not (retained[i] or req.aborted):
                    continue
                req.device_len = req.input_ids.numel()
                req.cached_len = req.device_len - 1
                if retained[i] and req in finished and req in pending and pending[req][0] is not output:
                    rollback[i] = True
            decoder.emitted_tokens += sum(retained)
            decoder.observe(batch, output, accepted, retained, rollback)
        if output.speculative_state is not None:
            output.speculative_state.commit(retained, rollback=rollback)
        self._record(result)

        with self.cache.lazy_free_region():
            for i, req in enumerate(batch.reqs):
                if isinstance(req, ChunkedReq):
                    if req.aborted:
                        self.release(req)
                    else:
                        self.cache.backup_completed(req, req.cached_len)
                    continue

                following = pending.get(req)
                if following is not None and following[0] is output:
                    following = None
                if req.table_idx == -1:
                    continue
                if req in self.retiring:
                    self.retiring.remove(req)
                    if result.speculative:
                        self.cache.release_speculative(req, output.speculative_ends[i])
                    self.release(req)
                    continue
                if not retained[i] and req not in finished:
                    continue
                if result.speculative and following is None:
                    self.cache.release_speculative(req, output.speculative_ends[i])
                if req in finished:
                    if not req.aborted:
                        self.cache.record_output(req.input_ids.numel() - req.prompt_len)
                        self.served = True
                    if following is None:
                        self.release(req)
                    else:
                        self.retiring.add(req)
                    continue
                if i >= batch.decode_size:
                    self.cache.cache_req(req, finished=False)
                if following is not None:
                    next_output, row = following
                    req.device_len = min(req.max_device_len,
                                         req.device_len + next_output.speculative_cursor.caps[row])
                    req.cached_len = req.device_len - 1
                if self.cache.residency is not None:
                    # Overlap may already have advanced the next batch's device cursor.
                    length = min(req.cached_len, req.input_ids.numel() - 1)
                    page = self.cache.page_size
                    start = 0 if i >= batch.decode_size else length - retained[i]
                    if start // page < length // page:
                        self.cache.backup_completed(req, length, start)

        if decoder is not None:
            for req in batch.reqs:
                entry = pending.get(req)
                if entry is not None and entry[0] is output:
                    del pending[req]
            decoder.windows.drain_lag_rounds = int(bool(pending))
        if output.window is None:
            return None
        values = self.windows.commit(output.window, sum(n for n in accepted if n is not None),
                                     sum(retained))
        if decoder is not None and decoder.control is not None:
            decoder.control.observe(output.window, accepted)
        return values

    def _record(self, result: Completion) -> None:
        """Each request's retained output, speculative outcome and how its standalone decode
        steps ran (the target replaying a graph or not)."""
        window = result.output.window
        standalone = window is not None and not window.in_wave
        if standalone:
            graph = (any(shape[0] == "verify" for shape in window.replay_shapes)
                     if result.speculative else result.batch.graph_replayed)
        for i, req in enumerate(result.batch.reqs):
            if not result.retained[i]:
                continue
            record = self._request(req.uid)
            record["output_tokens"] += result.retained[i]
            if record["first_token_at_s"] is None:
                record["first_token_at_s"] = result.sampled_at
            if result.speculative:  # the decoder's observe() set each request's draft length
                record["draft_tokens"] += window.lengths[i]
                record["accepted_draft_tokens"] += result.accepted[i] or 0
            if standalone:
                record["graph_steps" if graph else "eager_steps"] += 1
