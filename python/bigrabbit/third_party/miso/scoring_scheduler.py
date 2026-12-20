"""Ready-input scheduling, used by ProbeWorker's bounded ScoringBuffer.

All times use one monotonic clock, in seconds. Inputs are already prepared;
this module neither selects monitors nor owns transport buffers. The caller
retains input ownership and handles missed deadlines. No work is dropped here.
"""
from dataclasses import dataclass, replace
from collections import OrderedDict
from bisect import bisect_left
from functools import cached_property, lru_cache
from itertools import islice
import math
from typing import Hashable


@dataclass(frozen=True)
class ScoringTask:
    task_id: Hashable
    request_id: Hashable
    probe_id: Hashable
    input_id: Hashable
    # Includes tensor shape/device/dtype, deadline class, and implementation.
    # Linear probes may share a family; every unrelated MLP needs its own.
    family: Hashable
    deadline: float = math.inf
    ready_at: float = 0.0
    cross_probe: bool = True

    def __post_init__(self):
        if math.isnan(self.deadline) or not math.isfinite(self.ready_at):
            raise ValueError("invalid task timestamp")
        for value in (self.task_id, self.request_id, self.probe_id,
                      self.input_id, self.family):
            hash(value)


@dataclass(frozen=True)
class ScoringBatch:
    # Probe-major, with identical ordered input identities in every column.
    columns: tuple

    @cached_property
    def tasks(self):
        return tuple(j for column in self.columns for j in column)

    @property
    def rows(self):
        return len(self.columns[0])

    @property
    def probes(self):
        return len(self.columns)

    @property
    def size(self):
        return self.rows * self.probes

    @property
    def family(self):
        return self.columns[0][0].family

    @cached_property
    def deadline(self):
        return min(j.deadline for column in self.columns for j in column)

    @cached_property
    def deadline_orders(self):
        return tuple(tuple(sorted(range(self.rows), key=lambda r: col[r].deadline))
                     for col in self.columns)

    @cached_property
    def ordered_deadlines(self):
        return tuple(tuple(col[r].deadline for r in order)
                     for col, order in zip(self.columns, self.deadline_orders))

    @cached_property
    def deadline_vectors(self):
        return tuple(tuple(j.deadline for j in col) for col in self.columns)

    @cached_property
    def deadline_representatives(self):
        # Same ordered inputs, family, and row deadlines imply identical solo
        # candidates. Preserve the first column, as the strict comparison does.
        seen, representatives = set(), []
        for ci, deadlines in enumerate(self.deadline_vectors):
            if deadlines not in seen:
                seen.add(deadlines)
                representatives.append(ci)
        return tuple(representatives)

    @cached_property
    def latest_deadline(self):
        return max(max(deadlines) for deadlines in self.deadline_vectors)


class ReadyQueue:
    """Incremental metadata index; no tensor ownership or background thread.

    Validate identities on admission, remove by ID, and rebuild only changed
    probe windows. Each probe exposes at most max_rows pending inputs. Tasks
    outside the window remain queued, never dropped. Admissions must be ready
    on the caller's monotonic clock. Not thread-safe; one scoring worker owns it.
    """
    def __init__(self, max_rows):
        if not isinstance(max_rows, int) or max_rows < 1:
            raise ValueError("max_rows must be a positive integer")
        self.max_rows = max_rows
        self._tasks, self._pairs, self._columns = {}, {}, {}
        self._requests = {}
        self._dirty, self._windows = set(), {}
        self._groups_cache, self._batches_cache = {}, {}
        self._sequence, self._clock = 0, -math.inf
        self.stats = dict(admitted=0, removed=0, materialized_rows=0,
                          group_rebuilds=0, group_cache_hits=0)

    def __len__(self):
        return len(self._tasks)

    def extend(self, tasks, available_at):
        if not math.isfinite(available_at) or available_at < self._clock:
            raise ValueError("admission clock must be monotonic")
        tasks = tuple(tasks)
        ids, pairs = set(), set()
        for j in tasks:
            if j.ready_at > available_at:
                raise ValueError("cannot admit a future input")
            pair = (j.probe_id, j.input_id)
            if j.task_id in ids or j.task_id in self._tasks:
                raise ValueError("duplicate task ID")
            if pair in pairs or pair in self._pairs:
                raise ValueError("duplicate (probe, input)")
            ids.add(j.task_id)
            pairs.add(pair)
        # Commit only after validating the whole arrival group.
        for j in tasks:
            key = (j.probe_id, j.family, j.cross_probe)
            self._columns.setdefault(key, {})[j.task_id] = (self._sequence, j)
            self._tasks[j.task_id] = (key, j)
            self._requests.setdefault(j.request_id, {})[j.task_id] = self._sequence
            self._pairs[(j.probe_id, j.input_id)] = j.task_id
            self._sequence += 1
            self._dirty.add(key)
        if tasks:
            self._groups_cache.clear()
        self._clock = available_at
        self.stats["admitted"] += len(tasks)

    def remove(self, task_ids):
        ids = tuple(task_ids)
        if len(set(ids)) != len(ids) or any(i not in self._tasks for i in ids):
            raise ValueError("unknown or duplicate completion ID")
        for task_id in ids:
            key, j = self._tasks.pop(task_id)
            request = self._requests[j.request_id]
            del request[task_id]
            if not request:
                del self._requests[j.request_id]
            del self._pairs[(j.probe_id, j.input_id)]
            del self._columns[key][task_id]
            if not self._columns[key]:
                del self._columns[key]
            self._dirty.add(key)
        if ids:
            self._groups_cache.clear()
        if not self._tasks:
            self._windows.clear()
            self._batches_cache.clear()
            self._dirty.clear()
        self.stats["removed"] += len(ids)

    def request_tasks(self, requests):
        """Only these requests' pending tasks, in original admission order."""
        indexed = {}
        for rid in requests:
            indexed.update(self._requests.get(rid, {}))
        return tuple(self._tasks[tid][1] for tid in sorted(indexed, key=indexed.get))

    def for_requests(self, requests, available_at):
        subset = ReadyQueue(self.max_rows)
        subset.extend(self.request_tasks(requests), available_at)
        return subset

    def update_deadlines(self, deadlines):
        """Refresh queued estimates without readmission or changing FIFO identity."""
        if any(tid not in self._tasks or math.isnan(value)
               for tid, value in deadlines.items()):
            raise ValueError("unknown task or invalid deadline")
        changed = False
        for tid, value in deadlines.items():
            key, old = self._tasks[tid]
            if old.deadline == value:
                continue
            task = replace(old, deadline=value)
            sequence, _ = self._columns[key][tid]
            self._columns[key][tid] = sequence, task
            self._tasks[tid] = key, task
            self._dirty.add(key)
            changed = True
        if changed:
            self._groups_cache.clear()

    def groups(self, available_at, merge_probes=True):
        if available_at < self._clock:
            raise ValueError("cannot schedule before the last admission")
        if merge_probes in self._groups_cache:
            self.stats["group_cache_hits"] += 1
            return self._groups_cache[merge_probes]
        for key in self._dirty:
            if key not in self._columns:
                self._windows.pop(key, None)
                continue
            window = tuple(islice(self._columns[key].values(), self.max_rows))
            self._windows[key] = (window[0][0], tuple(j for _, j in window))
            self.stats["materialized_rows"] += len(window)
        self._dirty.clear()
        grouped = {}
        for _, column in sorted(self._windows.values(), key=lambda value: value[0]):
            first = column[0]
            kind = "shared" if merge_probes and first.cross_probe else ("private", first.probe_id)
            key = (first.family, kind, tuple(j.input_id for j in column))
            grouped.setdefault(key, []).append(column)
        batches, cache = [], {}
        old = self._batches_cache.get(merge_probes, {})
        for columns in grouped.values():
            # Old batches retain their columns, so an unchanged column's ID
            # cannot alias a newly allocated column while this cache is live.
            key = tuple(id(column) for column in columns)
            batch = old.get(key)
            if batch is None:
                batch = ScoringBatch(tuple(columns))
            cache[key] = batch
            batches.append(batch)
        self._batches_cache[merge_probes] = cache
        self._groups_cache[merge_probes] = batches
        self.stats["group_rebuilds"] += 1
        return batches


class ExecutionTimes:
    """Explicit profiled costs; no unmeasured shape interpolation.

    Update through observe() after execution if feedback is desired. These are
    estimates, not WCET bounds. Missing profiles fail instead of assuming zero.
    """
    def __init__(self, max_entries=4096):
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("profile capacity must be a positive integer")
        self.max_entries, self.evicted = max_entries, 0
        # Measurement recency, not lookup recency: considering many scheduling
        # alternatives must not keep stale estimates alive indefinitely.
        self.values = OrderedDict()

    def set(self, family, rows, probes, seconds):
        if not math.isfinite(seconds) or seconds <= 0 or min(rows, probes) < 1:
            raise ValueError("profile needs a positive duration and dimensions")
        key = family, rows, probes
        self.values[key] = float(seconds)
        self.values.move_to_end(key)
        while len(self.values) > self.max_entries:
            self.values.popitem(last=False)
            self.evicted += 1

    def forget_families(self, families):
        families = frozenset(families)
        keys = [key for key in self.values if key[0] in families]
        for key in keys:
            del self.values[key]
        return len(keys)

    def estimate(self, batch):
        return self.values[(batch.family, batch.rows, batch.probes)]

    def observe(self, batch, seconds, alpha=0.2):
        if not 0 < alpha <= 1 or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("invalid execution-time update")
        old = self.estimate(batch)
        self.set(batch.family, batch.rows, batch.probes,
                 (1-alpha)*old + alpha*seconds)


@dataclass(frozen=True)
class Dispatch:
    batch: ScoringBatch
    estimated_seconds: float
    latest_start: float
    predicted_miss: bool
    candidates: int
    # Number of distinct optional shapes considered but not measured. These
    # candidates were not priced, executed speculatively, or assumed cheaper.
    unprofiled_candidates: int = 0


def _groups(tasks, available_at, merge_probes):
    """Match the scorer's full ordered-input grouping, not arbitrary rectangles."""
    by_probe, seen, pairs = {}, set(), set()
    for j in tasks:
        if j.task_id in seen:
            raise ValueError("duplicate task ID")
        seen.add(j.task_id)
        if j.ready_at > available_at:
            continue
        pair = (j.probe_id, j.input_id)
        if pair in pairs:
            raise ValueError("duplicate (probe, input); use distinct provenance IDs")
        pairs.add(pair)
        by_probe.setdefault((j.probe_id, j.family, j.cross_probe), []).append(j)
    grouped = {}
    for column in by_probe.values():
        first = column[0]
        kind = "shared" if merge_probes and first.cross_probe else ("private", first.probe_id)
        key = (first.family, kind, tuple(j.input_id for j in column))
        grouped.setdefault(key, []).append(tuple(column))
    return [ScoringBatch(tuple(columns)) for columns in grouped.values()]


@lru_cache(maxsize=256)
def _sizes(n):
    # Bounded candidate menu, rather than every possible subset of requests.
    return tuple(sorted({n, *(1 << i for i in range(n.bit_length()))}))


def _subbatch(group, column_ids, row_ids):
    return ScoringBatch(tuple(tuple(group.columns[c][r] for r in row_ids)
                              for c in column_ids))


class BatchScheduler:
    """Single-resource, non-preemptive ready-input scheduling.

    current: existing two-level groups, first-arrival group first.
    edf: earliest-deadline probe, largest feasible row batch, no probe merging.
    edf_shared: same candidate generation and merging as latest, with the
                earliest completion deadline as seed priority instead.
    batch_edf: earliest-deadline feasible whole group, without subset search.
    latest: retain an efficient full-group FIFO plan if it is predicted feasible;
            otherwise earliest feasible latest-start row batch followed by
            efficiency-improving row/probe expansion. Full input-list
            compatibility is retained.

    choose() does not remove tasks; remove returned task IDs after execution.
    It never waits deliberately for new work. If nothing fits, it returns
    an existing full group tagged predicted_miss to drain late work efficiently,
    not a proof of global infeasibility and not permission to discard the task.
    Missing optional split/merge costs exclude those alternatives, rather than
    discarding measured plans. A required whole-group cost may still raise
    KeyError, allowing the caller to execute and measure its cold fallback.
    """
    def __init__(self, times, policy="latest", delivery_margin=0.0):
        if policy not in ("current", "edf", "edf_shared", "latest", "batch_edf"):
            raise ValueError("unknown scheduling policy")
        if not math.isfinite(delivery_margin) or delivery_margin < 0:
            raise ValueError("invalid delivery margin")
        self.times, self.policy, self.margin = times, policy, delivery_margin

    def choose(self, tasks, available_at):
        if not math.isfinite(available_at):
            raise ValueError("invalid clock")
        groups = (tasks.groups(available_at, self.policy != "edf")
                  if isinstance(tasks, ReadyQueue)
                  else _groups(tasks, available_at, self.policy != "edf"))
        if not groups:
            return None
        count = 0
        missing = set()

        def optional(group, rows, probes):
            key = group.family, rows, probes
            duration = self.times.values.get(key)
            if duration is None:
                missing.add(key)
            return duration

        def evaluate(batch):
            nonlocal count
            count += 1
            duration = self.times.estimate(batch)
            latest = batch.deadline - duration - self.margin
            return Dispatch(batch, duration, latest,
                            available_at + duration + self.margin > batch.deadline,
                            count, len(missing))

        if self.policy == "current":
            return evaluate(groups[0])

        if self.policy == "edf":
            group = min(groups, key=lambda g: g.deadline)
            order = group.deadline_orders[0]
            deadline = group.columns[0][order[0]].deadline
            best_n = None
            for n in _sizes(group.rows):
                count += 1
                duration = optional(group, n, 1)
                if duration is None:
                    continue
                if available_at + duration + self.margin <= deadline:
                    best_n = n
            if best_n is None:
                # Do not turn overdue work into hundreds of tiny dispatches.
                solo = optional(group, 1, 1)
                if solo is None:
                    return evaluate(group)
                late_rows = [r for r in order if available_at + solo + self.margin >
                             group.columns[0][r].deadline]
                late_rows = late_rows or order[:1]
                if optional(group, len(late_rows), 1) is None:
                    return evaluate(group)
                return evaluate(_subbatch(group, (0,), late_rows))
            return evaluate(_subbatch(group, (0,), order[:best_n]))

        if self.policy == "batch_edf":
            best, late = None, None
            for group in groups:
                duration = self.times.estimate(group)
                solo = optional(group, group.rows, 1)
                # Keep full row batches. Only undo cross-probe merging when the
                # measured combined call costs more than separate probe calls.
                candidates = (group,) if solo is None or duration <= group.probes*solo else (
                    ScoringBatch((column,)) for column in group.columns)
                for batch in candidates:
                    count += 1
                    duration = self.times.estimate(batch)
                    if late is None or batch.deadline < late.deadline:
                        late = batch
                    if (available_at + duration + self.margin <= batch.deadline and
                            (best is None or batch.deadline < best.deadline)):
                        best = batch
            return evaluate(best if best is not None else late)

        # Existing full groups already exploit sharing. If their FIFO plan fits
        # every deadline under the time model, keep it without candidate search.
        finish = available_at
        for group in groups:
            count += 1
            duration = self.times.estimate(group)
            solo = optional(group, group.rows, 1)
            if solo is not None and duration > group.probes*solo:
                break
            finish += duration
            if finish + self.margin > group.deadline:
                break
        else:
            return evaluate(groups[0])

        # Seed candidates come from per-probe deadline-ordered row prefixes.
        # Compare scalar metadata first; materialize only the winning batch.
        # Building a tuple of N*K tasks for every rejected candidate can cost
        # more than executing a small probe.
        best_key, seed = None, None
        for gi, group in enumerate(groups):
            # Already-expired groups cannot supply a feasible candidate at any
            # profiled batch size. Keep them queued for the usual late fallback.
            if group.latest_deadline < available_at + self.margin:
                continue
            # Preserve an already-shared rectangle as a first-class candidate.
            # Do not force K compatible probes through K separate expansions.
            duration = self.times.estimate(group)
            count += 1
            solo = optional(group, group.rows, 1)
            if (available_at + duration + self.margin <= group.deadline and
                    (solo is None or duration <= group.probes*solo)):
                latest = group.deadline-duration-self.margin
                key = (group.deadline if self.policy == "edf_shared" else latest,
                       duration/group.size)
                if best_key is None or key < best_key:
                    best_key = key
                    seed = (gi, list(range(group.probes)), list(range(group.rows)), duration, latest)
            for ci in group.deadline_representatives:
                order = group.deadline_orders[ci]
                deadlines = group.ordered_deadlines[ci]
                for n in _sizes(group.rows):
                    count += 1
                    duration = optional(group, n, 1)
                    if duration is None:
                        continue
                    # Each batch size has a different eligible request set.
                    # An overdue prefix must not hide later feasible requests.
                    offset = bisect_left(deadlines, available_at + duration + self.margin)
                    if offset + n > group.rows:
                        continue
                    deadline = deadlines[offset]
                    latest = deadline - duration - self.margin
                    key = (deadline if self.policy == "edf_shared" else latest, duration/n)
                    if best_key is None or key < best_key:
                        best_key, seed = key, (gi, [ci], list(order[offset:offset+n]), duration, latest)
        if seed is None:
            return evaluate(min(groups, key=lambda g: g.deadline))

        gi, selected_columns, selected_rows, duration, latest = seed
        group = groups[gi]
        while len(selected_rows) < group.rows or len(selected_columns) < group.probes:
            # Expand rows or a deadline-ordered prefix of compatible probes.
            # Candidate sizes are powers of two plus the full extent. This does not
            # search arbitrary overlapping rectangles or score unselected pairs.
            row_set, column_set = set(selected_rows), set(selected_columns)
            remaining = sorted((r for r in range(group.rows) if r not in row_set),
                               key=lambda r: min(group.columns[c][r].deadline
                                                 for c in selected_columns))
            trials = [(selected_columns, selected_rows + remaining[:n-len(selected_rows)])
                      for n in _sizes(group.rows) if n > len(selected_rows)]
            other_columns = sorted((c for c in range(group.probes) if c not in column_set),
                                   key=lambda c: min(group.columns[c][r].deadline
                                                     for r in selected_rows))
            trials += [(selected_columns + other_columns[:k-len(selected_columns)], selected_rows)
                       for k in _sizes(group.probes) if k > len(selected_columns)]
            improved = None
            for columns, rows in trials:
                count += 1
                predicted = optional(group, len(rows), len(columns))
                if predicted is None:
                    continue
                unit = predicted / (len(rows)*len(columns))
                if unit >= duration / (len(selected_rows)*len(selected_columns)):
                    continue
                deadline = min(group.columns[c][r].deadline for c in columns for r in rows)
                if available_at + predicted + self.margin > deadline:
                    continue
                if improved is None or unit < improved[0]:
                    improved = (unit, predicted, deadline-predicted-self.margin, columns, rows)
            if improved is None:
                break
            _, duration, latest, selected_columns, selected_rows = improved
        batch = (group if selected_columns == list(range(group.probes)) and
                 selected_rows == list(range(group.rows)) else
                 _subbatch(group, selected_columns, selected_rows))
        return Dispatch(batch, duration,
                        latest, False, count, len(missing))
