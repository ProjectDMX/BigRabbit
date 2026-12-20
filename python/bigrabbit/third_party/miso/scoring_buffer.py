"""Bounded, single-consumer ready storage and measured batch scheduling.

Budgets are optional deployment settings measured from input readiness, not
properties inferred from a probe or a translation of token-lag declarations.
The buffer drains rather than drops at capacity. Transport ownership ends at
admission: retained vectors are copied once per shared input identity.
"""
from dataclasses import dataclass, field, replace
from collections import Counter
from itertools import count, groupby, islice
import math
import time
import threading
from types import MappingProxyType

from .probes import LinearProbe
from .execution import scoring_type
from .compute_control import ComputePolicy
from .scoring_scheduler import BatchScheduler, ExecutionTimes, ReadyQueue, ScoringTask


@dataclass(frozen=True)
class ScoringConfig:
    max_tasks: int = 4096
    max_bytes: int = 64 * 1024 * 1024
    max_rows: int = 128
    max_wait_ms: float = 0.
    policy: str = "latest"
    # Per-monitor ready-to-score budgets. Absent means no wall-clock deadline.
    latency_budgets_ms: dict = field(default_factory=dict)
    expedite_streaming_export: bool = False
    compute_policy: ComputePolicy | None = None
    max_profiles: int = 4096

    def __post_init__(self):
        for n in (self.max_tasks, self.max_bytes, self.max_rows, self.max_profiles):
            if type(n) is not int or n < 1:
                raise ValueError("scoring capacities must be positive integers")
        if type(self.expedite_streaming_export) is not bool:
            raise ValueError("expedite_streaming_export must be boolean")
        if self.compute_policy is not None and not isinstance(self.compute_policy, ComputePolicy):
            raise ValueError("compute_policy must be a ComputePolicy")
        if not math.isfinite(self.max_wait_ms) or self.max_wait_ms < 0:
            raise ValueError("scoring wait must be finite and nonnegative")
        for name, budget in self.latency_budgets_ms.items():
            if not isinstance(name, str) or not math.isfinite(budget) or budget <= 0:
                raise ValueError("latency budgets require monitor names and positive milliseconds")
        object.__setattr__(self, "latency_budgets_ms", MappingProxyType(dict(self.latency_budgets_ms)))
        BatchScheduler(ExecutionTimes(), self.policy)  # validate before any admission


class ScoringBuffer:
    def __init__(self, scorer, emit, config=None, *, clock=time.monotonic, times=None):
        self.config = config or ScoringConfig()
        self.scorer, self.emit, self.clock = scorer, emit, clock
        self.times = times if times is not None else ExecutionTimes(self.config.max_profiles)
        self.scheduler = BatchScheduler(self.times, self.config.policy)
        self.queue = ReadyQueue(self.config.max_rows)
        self.entries, self.inputs = {}, {}
        self.ids = count()
        self.progress = None
        self._progress_revision = -1
        self._token_estimates = {}
        self._admission_counts = Counter()
        self._admission_pending = 0
        self._admission_ready_at = None
        self.bytes = 0
        self.stats = dict(admitted=0, completed=0, discarded=0, batches=0,
                          immediate_batches=0, immediate_peak_tasks=0,
                          immediate_peak_rows=0, immediate_peak_bytes=0,
                          cold_dispatches=0, predicted_misses=0, observed_misses=0,
                          peak_completion_staging_bytes=0, peak_completion_staging_tasks=0,
                          completion_staging_flushes=0,
                          profile_limited_dispatches=0, retired_profiles=0,
                          capacity_drains=0, oversized_direct=0, copied_inputs=0,
                          failed_scores=0, token_deadline_updates=0,
                          admission_batches=0, peak_admission_tasks=0,
                          peak_bytes=0, peak_tasks=0, queue_seconds=0., compute_seconds=0.)
        self._pressure_lock = threading.Lock()
        self._pressure = {}
        self._publish_pressure()

    def _wall_budget(self, ev):
        budget = self.config.latency_budgets_ms.get(ev.probe)
        return math.inf if budget is None else ev.ready_ts_us / 1e6 + budget / 1000.

    def _refresh_deadlines(self, requests=None):
        if self.progress is None or not self.entries:
            return
        entries = (self.entries.items() if requests is None else
                   ((task.task_id, self.entries[task.task_id])
                    for task in self.queue.request_tasks(requests)))
        events = {tid: item[0] for tid, item in entries
                  if item[0].deadline_class == "streaming" and
                  item[0].deadline_tokens is not None and item[0].end_token > 0}
        if not events:
            return
        revision, samples = self.progress.snapshot(ev.req_id for ev in events.values())
        if revision == self._progress_revision and all(tid in self._token_estimates for tid in events):
            return
        if requests is None:
            self._progress_revision = revision
        now, deadlines = self.clock(), {}
        for tid, ev in events.items():
            sample = samples.get(ev.req_id)
            # No progress subscription leaves the existing wall-budget policy
            # unchanged. Once observed, an unknown rate gives no batching slack.
            estimate = math.inf if sample is None else sample.estimate(
                ev.end_token - 1 + ev.deadline_tokens, now)
            self._token_estimates[tid] = estimate
            deadlines[tid] = min(self._wall_budget(ev), estimate)
        self.queue.update_deadlines(deadlines)
        self.stats["token_deadline_updates"] += len(deadlines)

    def _publish_pressure(self, active=(), active_ids=(), started=0., estimated=None,
                          borrowed=()):
        """Consumer-owned aggregation; publish only scalar metadata to readers.

        No lock is held during scoring. Forecasts cover whole compatible groups
        in deadline order, not an optimal schedule or a hard deadline guarantee.
        A truncated candidate window or missing profile is explicitly unknown.
        """
        active_ids = set(active_ids)
        queued = [v[0] for tid, v in self.entries.items() if tid not in active_ids]
        queued.extend(borrowed)
        def deadline(ev):
            return self._wall_budget(ev)
        groups = self.queue.groups(self.clock()) if queued else ()
        backlog = len(queued) + self._admission_pending
        complete = sum(g.size for g in groups) == backlog
        cost, latest = 0., math.inf
        for group in sorted(groups, key=lambda g: g.deadline):
            duration = self.times.values.get((group.family, group.rows, group.probes))
            if duration is None:
                complete = False
            else:
                cost += duration
                latest = min(latest, group.deadline - cost)
        if active and estimated is None:
            complete = False
        token_deadline = min(self._token_estimates.values(), default=math.inf)
        admission_deadline = min((stamp / 1e6 +
            self.config.latency_budgets_ms.get(name, math.inf) / 1000.
            for (name, stamp), count in self._admission_counts.items() if count), default=math.inf)
        admission_oldest = min((stamp / 1e6 for (_, stamp), count in
                                self._admission_counts.items() if count), default=None)
        oldest = min((stamp for stamp in (
            min((ev.ready_ts_us / 1e6 for ev in queued), default=None),
            admission_oldest)
            if stamp is not None), default=None)
        snapshot = dict(
            queued=backlog, admitting=self._admission_pending,
            inflight=len(active), retained_bytes=self.bytes,
            oldest_ready_at=oldest,
            inflight_started_at=started if active else None,
            inflight_expected_end=started + estimated if active and estimated is not None else None,
            earliest_deadline=min(token_deadline, admission_deadline,
                min((deadline(ev) for ev in (*queued, *active)), default=math.inf)),
            forecast_complete=complete, queued_compute_seconds=cost if complete else None,
            latest_start_at=latest if complete else None)
        if self.config.compute_policy is not None:
            # Immutable scalar metadata. In-flight work has left the queue and
            # cannot be advertised as removable. Profiles are not interpolated.
            snapshot["compute_reduction_enabled"] = True
            snapshot["compute_groups"] = tuple(
                (tuple((self.entries[col[0].task_id][0].probe,
                        self.entries[col[0].task_id][0].monitor_version,
                        self.entries[col[0].task_id][0].deadline_class) for col in group.columns),
                 (0.,) + tuple(self.times.values.get((group.family, group.rows, k))
                               for k in range(1, group.probes+1)))
                for group in groups)
            snapshot["compute_window_complete"] = sum(g.size for g in groups) == backlog
        with self._pressure_lock:
            self._pressure = snapshot

    def pressure(self):
        """Constant-size sensor read, including age while scoring is blocked."""
        with self._pressure_lock:
            sample = dict(self._pressure)
        now = self.clock()
        oldest, started = sample["oldest_ready_at"], sample["inflight_started_at"]
        sample["ready_wait_ms"] = 0. if oldest is None else max(0., now - oldest) * 1000
        sample["inflight_ms"] = 0. if started is None else max(0., now - started) * 1000
        latest = sample["latest_start_at"]
        available = max(now, sample["inflight_expected_end"] or now)
        sample["budget_at_risk"] = (now > sample["earliest_deadline"] or
                                    (latest is not None and available > latest))
        for key in ("earliest_deadline", "latest_start_at"):
            if sample[key] is not None and not math.isfinite(sample[key]):
                sample[key] = None  # no configured budget; JSON-safe telemetry
        return sample

    def __len__(self):
        return len(self.entries)

    @staticmethod
    def family(ready, event):
        x, p = ready.tensor, ready.probe
        kind = "linear" if scoring_type(p) is LinearProbe else (
            "private", id(p), event.probe, event.monitor_version)
        return kind, tuple(x.shape), str(x.device), x.dtype, event.deadline_class

    def retained_generations(self):
        return {(ev.probe, ev.monitor_version) for ev, _, _, _ in self.entries.values()}

    def retire_profiles(self, generations):
        """Consumer-only; caller has released old capture/completion owners.

        Shared linear costs describe an execution shape, not a particular
        monitor's weights. Private costs belong to a specific program version.
        Entries include executing work until delivery, so checking them also
        prevents clearing the cost currently being measured.
        """
        generations = frozenset(generations)
        if generations & self.retained_generations():
            raise RuntimeError("cannot retire profiles for retained scoring work")
        families = {family for family, _, _ in self.times.values
                    if isinstance(family, tuple) and family
                    and isinstance(family[0], tuple) and len(family[0]) == 4
                    and family[0][0] == "private" and family[0][2:] in generations}
        self.stats["retired_profiles"] += self.times.forget_families(families)
        self._publish_pressure()

    def report(self):
        # A snapshot is diagnostic, not a producer-side admission decision.
        oldest = min((item[0].ready_ts_us for item in self.entries.values()), default=0)
        return {**self.stats, "pending": len(self), "bytes": self.bytes,
                "oldest_ready_ts_us": oldest,
                "profiles": len(self.times.values), "evicted_profiles": self.times.evicted}

    def try_immediate(self, pending, *, zero_token_budget=False):
        """Execute a bounded no-wait handoff while its input views are alive.

        No queued work, finite budgets or reduction policy may be bypassed.
        Callers that defer across handoffs must continue to use add()/drain().
        Rejection changes neither events nor accounting.
        """
        cfg = self.config
        if (self or not pending or cfg.max_wait_ms or cfg.latency_budgets_ms
                or cfg.compute_policy is not None):
            return False
        # Validate the entire handoff before emitting anything. Consecutive
        # consumers of one input form a block so capacity cuts do not needlessly
        # split the same row across otherwise compatible probe groups.
        blocks, pairs = [], set()
        for index, (ev, ready, _) in enumerate(pending):
            if ready is None or (ev.deadline_tokens is not None
                                 and not (zero_token_budget and ev.deadline_tokens == 0)):
                return False
            x = ready.tensor
            source = (ev.req_id, ready.identity, tuple(x.shape), str(x.device), x.dtype)
            nbytes = x.numel() * x.element_size()
            if nbytes > cfg.max_bytes:
                return False
            pair = (id(ready.probe), ev.monitor_version, source)
            if pair in pairs:
                return False
            pairs.add(pair)
            if blocks and blocks[-1][2] == source:
                blocks[-1] = blocks[-1][0], index+1, source, nbytes
            else:
                blocks.append((index, index+1, source, nbytes))
        tiles, sources, size, begin, end = [], set(), 0, 0, 0
        for lo, hi, source, nbytes in blocks:
            # Even one row with more than max_tasks consumers remains bounded.
            for first in range(lo, hi, cfg.max_tasks):
                last = min(first+cfg.max_tasks, hi)
                extra = source not in sources
                if end > begin and (last-begin > cfg.max_tasks or
                        len(sources)+extra > cfg.max_rows or
                        size+extra*nbytes > cfg.max_bytes):
                    tiles.append((begin, end, len(sources), size))
                    begin, sources, size = first, set(), 0
                if source not in sources:
                    sources.add(source)
                    size += nbytes
                end = last
        tiles.append((begin, end, len(sources), size))
        ready_at = self.clock()
        for ev, _, _ in pending:
            ev.ready_ts_us = ev.ready_ts_us or int(ready_at * 1e6)
        self.stats["admitted"] += len(pending)
        for lo, hi, rows, size in tiles:
            chunk = pending[lo:hi]
            start = self.clock()
            self._publish_pressure(active=tuple(ev for ev, _, _ in chunk), started=start,
                                   borrowed=(ev for ev, _, _ in pending[hi:]))
            try:
                results = self.scorer.score([ready for _, ready, _ in chunk])
                if len(results) != len(chunk):
                    raise RuntimeError("scorer returned the wrong result count")
            except Exception as exc:
                results = [exc] * len(chunk)
            end = self.clock()
            for (ev, _, required), result in zip(chunk, results):
                self._deliver(ev, result, required, start, end)
            self.stats["completed"] += len(chunk)
            self.stats["batches"] += 1
            self.stats["immediate_batches"] += 1
            self.stats["immediate_peak_tasks"] = max(self.stats["immediate_peak_tasks"], len(chunk))
            self.stats["immediate_peak_rows"] = max(self.stats["immediate_peak_rows"], rows)
            self.stats["immediate_peak_bytes"] = max(self.stats["immediate_peak_bytes"], size)
            self.stats["queue_seconds"] += sum(max(0., start-ev.ready_ts_us / 1e6)
                                                for ev, _, _ in chunk)
            self.stats["compute_seconds"] += max(0., end-start)
        self._publish_pressure()
        return True

    def add(self, pending):
        # Preserve producer-stamped readiness across staging and capacity drains.
        # Callers without a readiness timestamp use the start of this handoff.
        now = self.clock()
        # The caller owns this ready handoff until add returns. Publish scalar
        # counts for its unadmitted tail so capacity-driven scoring cannot hide
        # it from the controller. These are borrowed inputs, not extra storage
        # reservations or measured/removable queue groups.
        if self._admission_ready_at is not None:
            raise RuntimeError("scoring admission is not reentrant")
        pending = pending if isinstance(pending, (list, tuple)) else tuple(pending)
        if not pending and not self.entries:
            # Stateful observations often produce no ready input. With no
            # queued work there is nothing to admit, refresh or republish.
            # Keep the ordinary path when tasks exist: their progress-derived
            # deadlines and pressure snapshot must still be refreshed.
            return
        for ev, ready, _ in pending:
            if ready is not None:
                ev.ready_ts_us = ev.ready_ts_us or int(now * 1e6)
        self._admission_counts = Counter((ev.probe, ev.ready_ts_us)
                                        for ev, ready, _ in pending if ready is not None)
        self._admission_pending = sum(self._admission_counts.values())
        self._admission_ready_at = now
        try:
            self._publish_pressure()
            self._add(pending, now)
        finally:
            self._admission_counts.clear()
            self._admission_pending = 0
            self._admission_ready_at = None
            self._publish_pressure()

    def _add(self, pending, now):
        staged, new_inputs, staged_bytes = [], {}, 0

        def admit():
            nonlocal staged_bytes
            if not staged:
                return
            # Validate the whole bounded chunk before publishing ownership.
            # On rejection, private copies go out of scope without changing
            # existing entries or their reference counts. Earlier chunks may
            # already have executed to make capacity and are not rolled back.
            self.queue.extend((item[0] for item in staged), available_at=self.clock())
            self.inputs.update(new_inputs)
            self.bytes += staged_bytes
            for task, ev, ready, required, source in staged:
                self.inputs[source][1] += 1
                self.entries[task.task_id] = ev, ready, required, source
                self._admission_counts[(ev.probe, ev.ready_ts_us)] -= 1
            self._admission_pending -= len(staged)
            self.stats["admitted"] += len(staged)
            self.stats["copied_inputs"] += len(new_inputs)
            self.stats["admission_batches"] += 1
            self.stats["peak_admission_tasks"] = max(
                self.stats["peak_admission_tasks"], len(staged))
            self.stats["peak_bytes"] = max(self.stats["peak_bytes"], self.bytes)
            self.stats["peak_tasks"] = max(self.stats["peak_tasks"], len(self))
            staged.clear()
            new_inputs.clear()
            staged_bytes = 0

        def aligned_inputs():
            def keyed():
                for item in pending:
                    ev, ready, _ = item
                    x = None if ready is None else ready.tensor
                    source = None if x is None else (
                        ev.req_id, ready.identity, tuple(x.shape), str(x.device), x.dtype)
                    yield source, item

            # Keep consecutive consumers of a shared input on one side of a
            # capacity cut when possible. Lookahead itself is task-bounded;
            # larger runs still split and irregular inputs retain their order.
            for source, run in groupby(keyed(), key=lambda pair: pair[0]):
                while chunk := tuple(islice(run, self.config.max_tasks)):
                    if source is not None:
                        x = chunk[0][1][1].tensor
                        nbytes = x.numel() * x.element_size()
                        if nbytes <= self.config.max_bytes:
                            extra = 0 if source in self.inputs or source in new_inputs else nbytes
                            if (len(self) + len(staged) + len(chunk) > self.config.max_tasks or
                                    self.bytes + staged_bytes + extra > self.config.max_bytes):
                                admit()
                            while (len(self) + len(chunk) > self.config.max_tasks or
                                   self.bytes + (0 if source in self.inputs else nbytes) > self.config.max_bytes):
                                self.stats["capacity_drains"] += 1
                                self.dispatch_one()
                    for _, item in chunk:
                        yield source, item

        for source, (ev, ready, required) in aligned_inputs():
            if ready is None:
                self.emit(ev)
                continue
            ready_at = ev.ready_ts_us / 1e6
            family = self.family(ready, ev)
            nbytes = ready.tensor.numel() * ready.tensor.element_size()
            budget = self.config.latency_budgets_ms.get(ev.probe)
            deadline = math.inf if budget is None else ready_at + budget / 1000.
            # One over-size vector can execute directly, but must not defeat
            # the ready-storage cap or pin a whole transport batch afterwards.
            if nbytes > self.config.max_bytes:
                admit()
                self.drain(force=True)
                self.stats["oversized_direct"] += 1
                start = self.clock()
                self._admission_counts[(ev.probe, ev.ready_ts_us)] -= 1
                self._admission_pending -= 1
                self._publish_pressure(active=(ev,), started=start)
                result = self.scorer.score([ready])[0]
                end = self.clock()
                self.stats["queue_seconds"] += max(0., start - ready_at)
                self.stats["compute_seconds"] += max(0., end - start)
                self._deliver(ev, result, required, start, end)
                self._publish_pressure()
                continue
            extra = 0 if source in self.inputs or source in new_inputs else nbytes
            if (len(self) + len(staged) >= self.config.max_tasks or
                    self.bytes + staged_bytes + extra > self.config.max_bytes):
                admit()
            while (len(self) >= self.config.max_tasks or
                   self.bytes + (0 if source in self.inputs else nbytes) > self.config.max_bytes):
                self.stats["capacity_drains"] += 1
                self.dispatch_one()
            tid = next(self.ids)
            task = ScoringTask(tid, ev.req_id, (id(ready.probe), ev.monitor_version),
                               source, family, deadline=deadline, ready_at=ready_at,
                               cross_probe=scoring_type(ready.probe) is LinearProbe)
            owned = self.inputs.get(source)
            if owned is None:
                owned = new_inputs.get(source)
                if owned is None:
                    owned = new_inputs[source] = [ready.tensor.detach().clone(), 0, nbytes]
                    staged_bytes += nbytes
            ready = replace(ready, tensor=owned[0])
            staged.append((task, ev, ready, required, source))
        admit()
        self._refresh_deadlines()

    def wait_seconds(self):
        if not self:
            return math.inf
        self._refresh_deadlines()
        now = self.clock()
        oldest = min(item[0].ready_ts_us for item in self.entries.values())
        wake = oldest / 1e6 + self.config.max_wait_ms / 1000.
        if wake <= now:
            return 0.
        return max(0., min(wake, self._deadline_wake(now)) - now)

    def deadline_due(self):
        """Do not hold urgent ready work just to collect another transport batch."""
        if not self:
            return False
        self._refresh_deadlines()
        now = self.clock()
        return self._deadline_wake(now) <= now

    def _deadline_wake(self, now):
        wake = math.inf
        cost, unknown = 0., False
        # Reserve service time in deadline order, not insertion order. A
        # relaxed group admitted first must not consume an urgent group's
        # batching slack. This is a measured waiting heuristic, not WCET proof.
        for group in sorted(self.queue.groups(now), key=lambda g: g.deadline):
            try:
                cost += self.times.estimate(group)
            except KeyError:
                unknown = True
            if math.isfinite(group.deadline):
                if unknown:
                    return now  # no measured basis for delaying a budgeted group
                wake = min(wake, group.deadline - cost)
        return wake

    def drain(self, force=False):
        while self and (force or self.wait_seconds() == 0.):
            self.dispatch_one()

    def drain_requests(self, requests):
        """Completion barrier for these requests, not a global force-drain.

        Keep the same grouping/scoring machinery, including cross-probe and
        cross-request merging among co-completed requests. Other ready tasks
        remain owned by the main buffer and retain their original wait policy.
        """
        requests = tuple(requests)
        self._refresh_deadlines(requests)
        subset = self.queue.for_requests(requests, self.clock())
        while subset:
            self.dispatch_one(subset)

    def dispatch_one(self, ready_queue=None):
        if ready_queue is None:
            self._refresh_deadlines()
            ready_queue = self.queue
        now = self.clock()
        try:
            dispatch = self.scheduler.choose(ready_queue, now)
            batch = dispatch.batch
            self.stats["predicted_misses"] += int(dispatch.predicted_miss)
            self.stats["profile_limited_dispatches"] += int(dispatch.unprofiled_candidates > 0)
        except KeyError:
            # Unknown shapes have no credible cost prediction. Execute one
            # whole earliest-deadline group and record it, never invent a cost.
            batch = min(ready_queue.groups(now), key=lambda g: g.deadline)
            self.stats["cold_dispatches"] += 1
        tasks = batch.tasks
        inputs = [self.entries[j.task_id][1] for j in tasks]
        # Inputs remain owned by entries while executing, but no longer occupy
        # the ready queue. This keeps in-flight cost out of queued predictions.
        self.queue.remove(j.task_id for j in tasks)
        if ready_queue is not self.queue:
            ready_queue.remove(j.task_id for j in tasks)
        start = self.clock()
        self._publish_pressure(active=tuple(self.entries[j.task_id][0] for j in tasks),
                               active_ids=(j.task_id for j in tasks), started=start,
                               estimated=self.times.values.get((batch.family, batch.rows, batch.probes)))
        results = self.scorer.score_prebatched(inputs, batch.rows)
        end = self.clock()
        elapsed = max(1e-9, end - start)
        key = batch.family, batch.rows, batch.probes
        if key in self.times.values:
            self.times.observe(batch, elapsed)
        else:
            self.times.set(*key, elapsed)
        # Scheduling may reorder groups, but retain admission order inside a
        # completed matrix rather than exposing its probe-major storage layout.
        for j, result in sorted(zip(tasks, results), key=lambda pair: pair[0].task_id):
            ev, _, required, source = self.entries.pop(j.task_id)
            self.stats["queue_seconds"] += max(0., start - j.ready_at)
            self._deliver(ev, result, required, start, end)
            self._token_estimates.pop(j.task_id, None)
            owned = self.inputs[source]
            owned[1] -= 1
            if not owned[1]:
                self.bytes -= owned[2]
                del self.inputs[source]
        self.stats["completed"] += len(tasks)
        self.stats["batches"] += 1
        self.stats["compute_seconds"] += elapsed
        self._publish_pressure()

    def _deliver(self, ev, result, required, start, end):
        ev.execution_start_ts_us = int(start * 1e6)
        ev.execution_end_ts_us = int(end * 1e6)
        if isinstance(result, Exception):
            print(f"[miso] probe {ev.probe} scoring raised: {result}")
            result = None
        if result is None or not math.isfinite(result):
            self.stats["failed_scores"] += 1
            # These inputs are ready, unlike a callback still accumulating
            # state. A missing result is an error even for streaming probes.
            ev.score, ev.valid, ev.absence_reason = math.nan, False, "scoring_error"
        else:
            ev.score = result
        # Matrix completion is not publication: earlier scores' synchronous
        # consumers and per-event delivery can delay this score. Check at the
        # handoff boundary, retaining execution_end as compute-only timing.
        # The current consumer's own callback runs after handoff and is not
        # retroactively charged to this score.
        ev.budget_missed = self.clock() > self._wall_budget(ev)
        self.stats["observed_misses"] += int(ev.budget_missed)
        self.emit(ev)

    def discard(self):
        self.stats["discarded"] += len(self)
        self.queue.remove(tuple(self.entries))
        self.entries.clear()
        self.inputs.clear()
        self._token_estimates.clear()
        self.bytes = 0
        self._publish_pressure()
