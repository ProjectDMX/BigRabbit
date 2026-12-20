"""Deployment-owned capture budgets over exact request/hook/position unions.

By default counts selected data; optional per-hook alignment and task limits
model row-addressable transport reservations with explicitly supplied row sizes.
No CUDA, per-token enumeration, score-quality policy, or inferred priority.
"""
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
import math
import time
from types import MappingProxyType

from .declarations import protected_names


@dataclass(frozen=True)
class CaptureBudget:
    max_bytes: int
    row_bytes: dict
    priorities: dict = field(default_factory=dict)  # larger = preserve longer
    protected: frozenset = frozenset()
    alignment: int = 1
    max_tasks: int | None = None
    use_ring_capacity: bool = False
    recovery_steps: int = 1
    drain_on_pressure: bool = True
    drain_lookahead_ms: float = 5.

    def __post_init__(self):
        if type(self.max_bytes) is not int or self.max_bytes < 0:
            raise ValueError("capture budget must be nonnegative bytes")
        if type(self.alignment) is not int or self.alignment < 1 or self.alignment & (self.alignment-1):
            raise ValueError("alignment must be a positive power of two")
        if self.max_tasks is not None and (type(self.max_tasks) is not int or self.max_tasks < 0):
            raise ValueError("task budget must be nonnegative or None")
        if type(self.use_ring_capacity) is not bool:
            raise ValueError("use_ring_capacity must be boolean")
        if type(self.drain_on_pressure) is not bool:
            raise ValueError("drain_on_pressure must be boolean")
        if (isinstance(self.drain_lookahead_ms, bool) or not isinstance(self.drain_lookahead_ms, (int, float))
                or not math.isfinite(self.drain_lookahead_ms) or self.drain_lookahead_ms < 0):
            raise ValueError("drain lookahead must be finite nonnegative milliseconds")
        if self.use_ring_capacity and self.alignment != 16:
            raise ValueError("live DMI capacity requires 16-byte alignment")
        if type(self.recovery_steps) is not int or self.recovery_steps < 1:
            raise ValueError("capture recovery_steps must be a positive integer")
        if self.recovery_steps != 1 and not self.use_ring_capacity:
            raise ValueError("capture recovery requires live ring capacity")
        widths = dict(self.row_bytes)
        for key, size in widths.items():
            if (not isinstance(key, tuple) or len(key) != 2 or not isinstance(key[0], str)
                    or type(key[1]) is not int or key[1] < -1 or type(size) is not int or size <= 0):
                raise ValueError("row bytes require (tensor name, layer) and positive integer size")
        priorities = dict(self.priorities)
        if any(not isinstance(n, str) or not n or type(p) is not int for n, p in priorities.items()):
            raise ValueError("priorities require monitor names and integer levels")
        protected = frozenset(self.protected)
        if any(not isinstance(n, str) or not n for n in protected):
            raise ValueError("protected monitors require nonempty names")
        object.__setattr__(self, "row_bytes", MappingProxyType(widths))
        object.__setattr__(self, "priorities", MappingProxyType(priorities))
        object.__setattr__(self, "protected", protected)

    def protecting(self, declarations):
        """This budget with every ``allow_drop=False`` declaration protected."""
        protected = protected_names(declarations, self.protected)
        return self if protected == self.protected else replace(self, protected=protected)

    def validate(self, declarations, *, check_names=True):
        if check_names:
            unknown = (self.priorities.keys() | self.protected) - declarations.keys()
            if unknown:
                raise ValueError(f"capture policy names unknown monitors: {sorted(unknown)}")
        missing = {h for d in declarations.values() for h in d.capture_hooks} - self.row_bytes.keys()
        if missing:
            raise ValueError(f"capture budget has no row size for hooks: {sorted(missing)}")

    def validate_transport(self, row_bytes):
        if not self.use_ring_capacity:
            return
        if any(row_bytes.get(hook) != size for hook, size in self.row_bytes.items()):
            raise ValueError("capture budget row sizes differ from bound transport")

    def limited_by(self, capacity):
        """Intersect deployment limits with current transport capacity."""
        if not isinstance(capacity, CaptureCapacity):
            raise TypeError("expected CaptureCapacity")
        tasks = capacity.available_tasks
        if self.max_tasks is not None:
            tasks = min(tasks, self.max_tasks)
        return replace(self, max_bytes=min(self.max_bytes, capacity.available_bytes), max_tasks=tasks)


@dataclass(frozen=True)
class CaptureCapacity:
    available_bytes: int
    available_tasks: int

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in (self.available_bytes, self.available_tasks)):
            raise ValueError("capture capacity must be nonnegative integer bytes and tasks")


class CaptureCapacityRecovery:
    """Lower limits immediately; require consecutive headroom before raising them.

    Bytes and task slots recover independently. A recovery window admits only
    its minimum observed capacity, not the last (possibly transient) peak.
    Producer-thread owned; callers serialize updates with policy publication.
    """

    def __init__(self, steps):
        if type(steps) is not int or steps < 1:
            raise ValueError("capture recovery steps must be a positive integer")
        self.steps = steps
        self.raw = self.effective = None
        self._samples = 0
        self._minima = (deque(), deque())

    def update(self, capacity):
        if not isinstance(capacity, CaptureCapacity):
            raise TypeError("expected CaptureCapacity")
        if self.steps == 1:
            self.raw = self.effective = capacity
            return capacity
        # Sliding minima expire each old constraint after exactly `steps` new
        # samples. Restarting a whole window after an increase would retain
        # stale low capacity for another window, delaying genuine recovery.
        index = self._samples
        accepted = []
        for pending, value in zip(self._minima, (capacity.available_bytes, capacity.available_tasks)):
            while pending and pending[0][0] <= index-self.steps:
                pending.popleft()
            while pending and pending[-1][1] >= value:
                pending.pop()
            pending.append((index, value))
            accepted.append(pending[0][1])
        self._samples += 1
        self.raw = capacity
        self.effective = CaptureCapacity(*accepted)
        return self.effective

    def as_dict(self):
        def values(capacity):
            return None if capacity is None else dict(bytes=capacity.available_bytes,
                                                      tasks=capacity.available_tasks)
        return dict(steps=self.steps, raw=values(self.raw), effective=values(self.effective),
                    headroom_steps={name: self._samples-1-pending[0][0] if pending else 0
                                    for name, pending in zip(("bytes", "tasks"), self._minima)})


class RingCapacityReader:
    """Host-only capacity and recent reservation/drain rates from one snapshot.

    Ring capacities are fixed. Head/tail statistics use the same counters as
    prepare_step, including its clamping for warm-up skew and over-reservation.
    A later drain can free more space; another producer must not reserve between
    this read and prepare_step. Forecasts only request earlier asynchronous drain;
    they must never substitute predicted free space for capacity admission.
    """
    def __init__(self, ring, *, clock=time.monotonic, sample_interval_ms=5.):
        self.payload, self.staging, self.tasks = int(ring.payload_cap()), int(ring.staging_cap()), int(ring.task_cap())
        if min(self.payload, self.staging, self.tasks) <= 0:
            raise ValueError("ring capacities must be positive")
        if not math.isfinite(sample_interval_ms) or sample_interval_ms <= 0:
            raise ValueError("rate sample interval must be finite and positive")
        self.ring, self.clock, self.interval = ring, clock, sample_interval_ms/1000.
        self._anchor = self._previous = self._sample = None
        self._rates = None
        self._growth = None
        self._sample_seconds = None
        self._free_payload = self._free_tasks = 0

    def __call__(self):
        stats = self.ring.get_stats()  # coherent counters, no CUDA query or wait
        now = self.clock()
        counts = (int(stats.cpu_payload_head), int(stats.cpu_payload_tail_committed),
                  int(stats.cpu_task_head), int(stats.cpu_task_tail_committed))
        head, tail, task_head, task_tail = counts
        self._free_payload = max(0, self.payload-max(0, head-tail))
        self._free_tasks = max(0, self.tasks-max(0, task_head-task_tail))
        self._sample = CaptureCapacity(min(self.staging, self._free_payload), self._free_tasks)
        valid = min(counts) >= 0 and tail <= head and task_tail <= task_head
        reset = (not valid or self._anchor is None or now < self._previous[0]
                 or any(new < old for new, old in zip(counts, self._previous[1])))
        if reset:
            self._anchor = (now, counts) if valid else None
            self._rates = self._sample_seconds = None
            self._growth = None
        elif now-self._anchor[0] >= self.interval:
            elapsed = now-self._anchor[0]
            deltas = tuple(new-old for new, old in zip(counts, self._anchor[1]))
            self._rates = tuple(delta/elapsed for delta in deltas)
            # Subtract integer counters before division. Subtracting rounded
            # floating rates can move a whole task across the ceil boundary.
            self._growth = ((deltas[0]-deltas[1])/elapsed, (deltas[2]-deltas[3])/elapsed)
            self._sample_seconds = elapsed
            self._anchor = now, counts
        self._previous = now, counts
        return self._sample

    def forecast(self, lookahead_ms):
        """Conservative trend estimate, bounded by measured current headroom.

        Subtract only positive net backlog growth. A draining queue is not
        credited with future space, and a staging cap is not mistaken for
        outstanding device-ring backlog. No additional native read occurs.
        """
        if self._sample is None or self._rates is None or lookahead_ms <= 0:
            return self._sample
        payload_growth, task_growth = self._growth
        seconds = lookahead_ms/1000.
        payload = max(0, self._free_payload-math.ceil(max(0., payload_growth)*seconds))
        tasks = max(0, self._free_tasks-math.ceil(max(0., task_growth)*seconds))
        return CaptureCapacity(min(self.staging, payload), tasks)

    def report(self):
        names = ("input_bytes_per_second", "drain_bytes_per_second",
                 "input_tasks_per_second", "drain_tasks_per_second")
        return dict(rates=None if self._rates is None else dict(zip(names, self._rates)),
                    growth=None if self._growth is None else dict(bytes_per_second=self._growth[0],
                                                                 tasks_per_second=self._growth[1]),
                    sample_seconds=self._sample_seconds)


def ring_capacity_reader(ring, **kwargs):
    return RingCapacityReader(ring, **kwargs)


@dataclass(frozen=True)
class CaptureDecision:
    excluded: frozenset
    before_bytes: int
    after_bytes: int
    budget_bytes: int
    groups: tuple
    before_tasks: int | None = None
    after_tasks: int | None = None
    budget_tasks: int | None = None
    alignment: int = 1

    def as_dict(self):
        return dict(excluded=sorted(self.excluded), before_bytes=self.before_bytes,
                    after_bytes=self.after_bytes, budget_bytes=self.budget_bytes,
                    unmet_bytes=max(0, self.after_bytes-self.budget_bytes),
                    before_tasks=self.before_tasks, after_tasks=self.after_tasks,
                    budget_tasks=self.budget_tasks, alignment=self.alignment,
                    unmet_tasks=(0 if self.budget_tasks is None else max(0, self.after_tasks-self.budget_tasks)),
                    groups=[dict(monitors=list(names), freed_bytes=size) for names, size in self.groups])


def capture_atoms(declarations, req_ids, token_ranges, prompt_lengths, selection, row_bytes,
                  excluded=frozenset(), *, by_hook=False, segments=None, row_offsets=None,
                  terminal_positions=None):
    """Byte-weighted owner sets, using interval boundaries rather than token rows."""
    if token_ranges is None or len(req_ids) != len(token_ranges) or len(set(req_ids)) != len(req_ids):
        raise ValueError("capture budget needs one current token range per distinct request")
    if row_offsets is not None and len(row_offsets) != len(req_ids):
        raise ValueError("capture row offsets must match requests")
    atoms = defaultdict(int)
    simple_layouts = {}
    offset = 0
    for index, (rid, (lo, hi)) in enumerate(zip(req_ids, token_ranges)):
        if type(lo) is not int or type(hi) is not int or lo < 0 or hi < lo:
            raise ValueError("current token ranges require 0 <= start <= end")
        base = offset if row_offsets is None else row_offsets[index]
        if type(base) is not int or base < offset:
            raise ValueError("capture row offsets must be ordered and non-overlapping")
        offset = base+hi-lo
        names = selection.subset_for(rid)
        if excluded:
            names = names - excluded
        # Every-token consumers have identical ownership throughout a decode
        # range. Build that layout once per selection, not once per request.
        if lo >= prompt_lengths[rid] and rid not in (terminal_positions or {}):
            if names not in simple_layouts:
                if all(declarations[n].steps.mode in {"per_token", "all_tokens"} for n in names):
                    hooks = defaultdict(set)
                    for name in names:
                        for hook in declarations[name].capture_hooks:
                            hooks[hook].add(name)
                    simple_layouts[names] = tuple((hook, frozenset(owners), row_bytes[hook])
                                                 for hook, owners in hooks.items())
                else:
                    simple_layouts[names] = None
            layout = simple_layouts[names]
            if layout is not None:
                for hook, owners, size in layout:
                    if hi > lo:
                        atoms[(hook, owners) if by_hook else owners] += (hi-lo)*size
                        if segments is not None:
                            segments.setdefault(hook, []).append((base, offset, owners))
                continue
        boundaries = defaultdict(lambda: defaultdict(list))
        for name in names:
            d = declarations[name]
            for start, end in d.positions(prompt_lengths[rid], terminal_position=(terminal_positions or {}).get(rid)):
                start, end = max(lo, start), hi if end is None else min(hi, end)
                if start >= end:
                    continue
                for hook in d.capture_hooks:
                    boundaries[hook][start].append((name, 1))
                    boundaries[hook][end].append((name, -1))
        for hook, points in boundaries.items():
            owners, previous = set(), lo
            for pos in sorted(points):
                if owners and pos > previous:
                    key = (hook, frozenset(owners)) if by_hook else frozenset(owners)
                    atoms[key] += (pos-previous) * row_bytes[hook]
                    if segments is not None:
                        segments.setdefault(hook, []).append((base+previous-lo, base+pos-lo, frozenset(owners)))
                for name, delta in points[pos]:
                    if delta > 0:
                        owners.add(name)
                    else:
                        owners.remove(name)
                previous = pos
    return dict(atoms)


def reduce_capture(policy, declarations, req_ids, token_ranges, prompt_lengths, selection,
                   excluded=frozenset(), *, max_segments=None, row_offsets=None, total_rows=None):
    if max_segments is not None and (type(max_segments) is not int or max_segments < 1):
        raise ValueError("gather segment capacity must be a positive integer")
    policy = policy.protecting(declarations)
    if policy.alignment != 1 or policy.max_tasks is not None or max_segments is not None:
        segments = {} if max_segments is not None else None
        atoms = capture_atoms(declarations, req_ids, token_ranges, prompt_lengths,
                              selection, policy.row_bytes, excluded, by_hook=True, segments=segments,
                              row_offsets=row_offsets)
        extent = (sum(hi-lo for lo, hi in token_ranges) if row_offsets is None else
                  max((off+hi-lo for off, (lo, hi) in zip(row_offsets, token_ranges)), default=0))
        if total_rows is None:
            total_rows = extent
        if type(total_rows) is not int or total_rows < extent:
            raise ValueError("total capture rows must cover the current batch layout")
        cost = None
        # Each surviving atom can introduce at most one segment. When even
        # this bound fits, removing consumers cannot cause a gather fallback.
        if segments is not None and any(len(spans) > max_segments for spans in segments.values()):
            cost = lambda removed: physical_reservation_size(
                segments, removed, policy.alignment, max_segments, total_rows, policy.row_bytes)
        return reduce_reservations(policy, atoms, cost)
    atoms = capture_atoms(declarations, req_ids, token_ranges, prompt_lengths,
                          selection, policy.row_bytes, excluded)
    before = remaining = sum(atoms.values())
    removed, groups = frozenset(), []
    while remaining > policy.max_bytes:
        candidates = {owners-removed for owners in atoms
                      if owners-removed and not (owners & policy.protected)}
        if not candidates:
            break
        def savings(group):
            return sum(size for owners, size in atoms.items()
                       if owners-removed and owners <= removed | group)
        group = min(candidates, key=lambda g: (max(policy.priorities.get(n, 0) for n in g),
                                               -savings(g), len(g), tuple(sorted(g))))
        freed = savings(group)
        removed |= group
        remaining -= freed
        groups.append((tuple(sorted(group)), freed))
    return CaptureDecision(removed, before, remaining, policy.max_bytes, tuple(groups))


def reservation_size(atoms, removed, alignment):
    """Align each hook's complete selected batch, not each request or row."""
    totals = defaultdict(int)
    for (hook, owners), size in atoms.items():
        if owners-removed:
            totals[hook] += size
    return sum((n+alignment-1) & ~(alignment-1) for n in totals.values()), len(totals)


def physical_reservation_size(segments, removed, alignment, max_segments, total_rows, row_bytes):
    """Price the same full-actual-batch fallback as the gather row planner."""
    total, tasks = 0, 0
    for hook, spans in segments.items():
        rows, count, previous_end = 0, 0, -1
        for start, end, owners in spans:
            if owners-removed:
                count += start != previous_end
                rows += end-start
                previous_end = end
        if not rows:
            continue
        if count > max_segments:
            rows = total_rows
        total += (rows*row_bytes[hook]+alignment-1) & ~(alignment-1)
        tasks += 1
    return total, tasks


def reduce_reservations(policy, atoms, cost=None, *, max_groups=None):
    """Greedy physical reduction, optionally stopping after a bounded prefix.

    Distributed admission needs only the next proposal before repricing all
    ranks, not a complete local plan that it would immediately throw away.
    """
    if max_groups is not None and (type(max_groups) is not int or max_groups < 1):
        raise ValueError("max_groups must be a positive integer")
    if cost is None:
        cost = lambda removed: reservation_size(atoms, removed, policy.alignment)
    before, before_tasks = cost(frozenset())
    remaining, tasks = before, before_tasks
    removed, groups = frozenset(), []
    while remaining > policy.max_bytes or (policy.max_tasks is not None and tasks > policy.max_tasks):
        candidates, hook_owners = set(), defaultdict(set)
        for (hook, owners), _ in atoms.items():
            active = owners-removed
            if active and not (active & policy.protected):
                candidates.add(active)
            hook_owners[hook].update(active-policy.protected)
        # Small spans can share the same alignment block: individually useful
        # data reductions may free no reservation. Consider priority prefixes
        # within a hook, including the group needed to release its task entry.
        for owners in hook_owners.values():
            prefix = set()
            for level in sorted({policy.priorities.get(n, 0) for n in owners}):
                prefix.update(n for n in owners if policy.priorities.get(n, 0) == level)
                candidates.add(frozenset(prefix))
        choices = []
        # Priority is the first selection key. Once a useful candidate exists
        # at one level, higher-priority removals cannot win this iteration.
        ordered = sorted(((max(policy.priorities.get(n, 0) for n in group), group)
                          for group in candidates), key=lambda item: item[0])
        for priority, group in ordered:
            if choices and priority > choices[0][0][0]:
                break
            after, after_tasks = cost(removed | group)
            freed, freed_tasks = remaining-after, tasks-after_tasks
            if ((remaining > policy.max_bytes and freed > 0) or
                    (policy.max_tasks is not None and tasks > policy.max_tasks and freed_tasks > 0)):
                # Once a candidate closes the deficit, extra unused space is
                # not a reason to discard additional monitors at that priority.
                benefit = (min(freed, remaining-policy.max_bytes) if remaining > policy.max_bytes
                           else min(freed_tasks, tasks-policy.max_tasks))
                choices.append(((priority, -benefit, len(group), -freed, tuple(sorted(group))),
                                group, after, after_tasks))
        if not choices:
            break
        _, group, after, after_tasks = min(choices, key=lambda x: x[0])
        groups.append((tuple(sorted(group)), remaining-after))
        removed |= group
        remaining, tasks = after, after_tasks
        if max_groups is not None and len(groups) >= max_groups:
            break
    return CaptureDecision(removed, before, remaining, policy.max_bytes, tuple(groups),
                           before_tasks, tasks, policy.max_tasks, policy.alignment)
