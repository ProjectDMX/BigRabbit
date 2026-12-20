"""Producer-owned, coordinated admission against rank-local ring capacities.

Only small CPU control objects cross the collective. Tensor transport, model
collectives and host scoring remain independent. All participants must describe
the same serving step; a missing or inconsistent participant is an error, never
permission to discard one tensor shard independently.
"""
from dataclasses import dataclass, field, replace
from fractions import Fraction
import math
import json
import time
from types import MappingProxyType

from .capture_budget import (CaptureBudget, CaptureCapacity, CaptureCapacityRecovery,
    capture_atoms, physical_reservation_size, reduce_reservations, ring_capacity_reader)
from .declarations import protected_names
from .selection import FrozenSelection


def gather_capacity_quotes(quote, group, world_size):
    """Exchange on a dedicated, timeout-bounded CPU process group.

    Failure propagates to the producer; a partial rank set cannot authorize
    capture. Tensor/model collectives must never use this group.
    """
    import torch.distributed as dist
    if len(json.dumps(quote).encode()) > 256*1024:
        raise ValueError("capture capacity quote exceeds control limit")
    quotes = [None] * world_size
    dist.all_gather_object(quotes, quote, group=group)
    return quotes


@dataclass(frozen=True)
class DistributedCapturePolicy:
    priorities: dict = field(default_factory=dict)
    protected: frozenset = frozenset()
    max_bytes: int | None = None
    max_tasks: int | None = None
    recovery_steps: int = 1
    timeout_s: float = 10.

    def __post_init__(self):
        # Reuse the local policy's validation, but widths come from each actual
        # installed transport rather than a full-model or TP1 estimate.
        checked = CaptureBudget(0 if self.max_bytes is None else self.max_bytes, {},
            self.priorities, self.protected, alignment=16, max_tasks=self.max_tasks,
            use_ring_capacity=True, recovery_steps=self.recovery_steps)
        if (isinstance(self.timeout_s, bool) or not isinstance(self.timeout_s, (float, int))
                or not math.isfinite(self.timeout_s) or self.timeout_s <= 0):
            raise ValueError("capture coordination timeout must be positive and finite")
        object.__setattr__(self, "priorities", checked.priorities)
        object.__setattr__(self, "protected", checked.protected)

    def wire(self):
        return dict(priorities=dict(self.priorities), protected=sorted(self.protected),
                    max_bytes=self.max_bytes, max_tasks=self.max_tasks,
                    recovery_steps=self.recovery_steps, timeout_s=self.timeout_s)


class _RankCost:
    def __init__(self, version, quote, policy):
        widths = {(a, l): w for a, l, w in quote["row_bytes"]}
        local = {}
        for name, d in version.declarations.items():
            subset = d.restricted_to(widths)
            if subset is not None:
                local[name] = subset
        ids, ranges, prompts = quote["requests"], quote["ranges"], quote["prompts"]
        selected = version.freeze(ids, quote.get("request_selections"))
        selected = FrozenSelection(MappingProxyType({r: selected.subset_for(r) & frozenset(local)
                                                     for r in ids}), version.epoch)
        self.segments = {}
        self.atoms = capture_atoms(local, ids, ranges, prompts, selected, widths,
            version.suppressed, by_hook=True, segments=self.segments, row_offsets=quote["offsets"],
            terminal_positions=quote.get("terminal_positions"))
        self.widths, self.max_segments, self.total_rows = widths, quote["max_segments"], quote["total_rows"]
        byte_limit, task_limit = quote["capacity"]
        if policy.max_bytes is not None:
            byte_limit = min(byte_limit, policy.max_bytes)
        if policy.max_tasks is not None:
            task_limit = min(task_limit, policy.max_tasks)
        self.policy = CaptureBudget(byte_limit, widths, policy.priorities,
                                    protected_names(version.declarations, policy.protected),
                                    alignment=16, max_tasks=task_limit)
        self.local_names = frozenset(local)
        self._costs = {}
        # Physical reservations are additive across HookPoints. Within one
        # immutable step, changes to other hooks cannot change this hook's
        # gather fallback, alignment or task count.
        self._hook_costs = [(hook, frozenset().union(*(owners for _, _, owners in spans)), {})
                            for hook, spans in self.segments.items()]
        self._owner_hooks = {}
        for index, (_, owners, _) in enumerate(self._hook_costs):
            for name in owners:
                self._owner_hooks.setdefault(name, set()).add(index)

    def _hook_price(self, index, excluded):
        hook, owners, cached = self._hook_costs[index]
        key = owners & excluded
        if key not in cached:
            cached[key] = physical_reservation_size({hook: self.segments[hook]}, key, 16,
                self.max_segments, self.total_rows, self.widths)
        return cached[key]

    def cost(self, excluded):
        excluded = excluded & self.local_names
        if excluded not in self._costs:
            volume, tasks = 0, 0
            for index in range(len(self._hook_costs)):
                size, count = self._hook_price(index, excluded)
                volume, tasks = volume+size, tasks+count
            self._costs[excluded] = volume, tasks
        return self._costs[excluded]

    def cost_from(self, base, target):
        """Exact repricing of only hooks touched by a candidate or restoration.

        The cache belongs to one immutable serving step. Gather fragmentation
        can increase cost after removing an owner, so subtract the old physical
        reservation and add the new one rather than estimating bytes saved.
        """
        base, target = base & self.local_names, target & self.local_names
        if target not in self._costs:
            volume, tasks = self.cost(base)
            affected = set()
            for name in base ^ target:
                affected.update(self._owner_hooks.get(name, ()))
            for index in affected:
                old_bytes, old_tasks = self._hook_price(index, base)
                new_bytes, new_tasks = self._hook_price(index, target)
                volume += new_bytes-old_bytes
                tasks += new_tasks-old_tasks
            self._costs[target] = volume, tasks
        return self._costs[target]

    def propose(self, excluded):
        atoms = {}
        for (hook, owners), size in self.atoms.items():
            owners = owners - excluded
            if owners:
                key = hook, owners
                atoms[key] = atoms.get(key, 0) + size
        decision = reduce_reservations(self.policy, atoms, lambda extra: self.cost_from(excluded, excluded | extra),
                                       max_groups=1)
        return frozenset(decision.groups[0][0]) if decision.groups else frozenset()


def reduce_rank_quotes(version, quotes, policy):
    """Deterministic greedy marginal reduction; no global-optimum claim.

Each violated rank proposes its next local reduction, including shared-owner
groups. Choose the lowest-priority proposal with the largest fractional deficit
reduction across ranks, then reprice every rank (gather fallback is nonmonotonic).
Removed names only accumulate, so this takes at most one iteration per monitor.
After reduction, reconsider removed groups in descending application priority.
A peer's constraint may have made an earlier removal unnecessary. Restoration
requires exact physical costs to fit every rank; it never evicts other work.
"""
    if not quotes:
        raise ValueError("capture admission requires rank quotes")
    first = quotes[0]
    common = ("step", "epoch", "fingerprint", "requests", "ranges", "prompts", "policy")
    if (first["epoch"] != version.epoch or first["fingerprint"] != version.fingerprint
            or first["policy"] != policy.wire()):
        raise ValueError("capture quote configuration mismatch")
    sources = [q["source"] for q in quotes]
    if sources != list(range(len(quotes))):
        raise ValueError("capture quotes require ordered distinct TP sources")
    for q in quotes:
        if (any(q[k] != first[k] for k in common)
                or q.get("terminal_positions", {}) != first.get("terminal_positions", {})
                or q.get("request_selections", {}) != first.get("request_selections", {})):
            raise ValueError("ranks disagree on capture step or request positions")
        CaptureCapacity(*q["capacity"])
        if type(q["max_segments"]) is not int or q["max_segments"] < int(bool(q["row_bytes"])):
            raise ValueError("invalid rank gather capacity")
        extent = max((off + hi-lo for off, (lo, hi) in zip(q["offsets"], q["ranges"])), default=0)
        if type(q["total_rows"]) is not int or q["total_rows"] < extent:
            raise ValueError("rank row extent exceeds physical batch")
    costs = [_RankCost(version, q, policy) for q in quotes]
    excluded, groups = frozenset(), []
    before = [c.cost(excluded) for c in costs]
    current = before
    limits = [(c.policy.max_bytes, c.policy.max_tasks) for c in costs]
    while any(b > cap or n > tasks for (b, n), (cap, tasks) in zip(current, limits)):
        candidates = {c.propose(excluded) for c in costs}
        choices = []
        for group in candidates - {frozenset()}:
            after = [c.cost_from(excluded, excluded | group) for c in costs]
            benefit = sum((Fraction(min(old-new, max(0, old-limit)), max(1, old-limit))
                           for prev, nxt, bound in zip(current, after, limits)
                           for old, new, limit in zip(prev, nxt, bound) if old > limit), Fraction())
            if benefit > 0:
                choices.append(((max(policy.priorities.get(n, 0) for n in group),
                                 -benefit, len(group), tuple(sorted(group))), group, after))
        if not choices:
            break
        _, group, current = min(choices, key=lambda item: item[0])
        groups.append(sorted(group))
        excluded |= group
    for group in sorted(groups, key=lambda g: (-max(policy.priorities.get(n, 0) for n in g), tuple(g))):
        candidate = excluded - frozenset(group)
        after = [c.cost_from(excluded, candidate) for c in costs]
        if all(b <= cap and n <= tasks for (b, n), (cap, tasks) in zip(after, limits)):
            excluded, current = candidate, after
    groups = [g for g in groups if frozenset(g) <= excluded]
    return dict(excluded=sorted(excluded), groups=groups,
                ranks=[dict(source=q["source"], before=list(b), after=list(a), limit=list(l),
                            unmet=[max(0, v-cap) for v, cap in zip(a, l)])
                       for q, b, a, l in zip(quotes, before, current, limits)])


class DistributedCaptureAdmission:
    """One instance per serialized producer, opt-in and independent of scoring."""
    def __init__(self, policy, source, exchange):
        self.policy, self.source, self.exchange = policy, source, exchange
        self.recovery = CaptureCapacityRecovery(policy.recovery_steps)
        self.reader = self.request_drain = self.widths = self.max_segments = None
        self.transport_reader = None
        self.last = None
        self.steps = self.reduced_steps = self.drain_requests = 0
        self.elapsed_seconds = 0.

    def bind(self, widths, reader, max_segments, request_drain=None):
        CaptureBudget(0, widths, alignment=16)
        # A placement-empty rank allocates no gather table, but must still
        # join admission for the same model step as its payload-producing peers.
        if type(max_segments) is not int or max_segments < int(bool(widths)) or not callable(reader):
            raise ValueError("admission requires a capacity reader and gather bound")
        self.widths, self.reader, self.max_segments = dict(widths), reader, max_segments
        self.request_drain = request_drain

    def bind_ring(self, widths, ring, max_segments, *, transport_reader=None):
        self.bind(widths, ring_capacity_reader(ring), max_segments, getattr(ring, "request_flush", None))
        self.transport_reader = transport_reader

    def plan(self, version, step, ids, ranges, prompts, offsets, total_rows, *, terminal_positions=None,
             requests=None):
        if self.reader is None:
            raise RuntimeError("distributed capture capacity is not bound")
        started = time.monotonic()
        ring = raw = self.reader()
        transport_bytes = None
        if self.transport_reader is not None:
            transport_bytes = self.transport_reader()
            if type(transport_bytes) is not int or transport_bytes < 0:
                raise ValueError("transport capacity must be nonnegative integer bytes")
            raw = CaptureCapacity(min(raw.available_bytes, transport_bytes), raw.available_tasks)
        effective = self.recovery.update(raw)
        quote = dict(source=self.source, step=step, epoch=version.epoch, fingerprint=version.fingerprint,
                     requests=list(ids), ranges=[list(r) for r in ranges],
                     prompts={r: prompts[r] for r in ids}, offsets=list(offsets), total_rows=total_rows,
                     row_bytes=[[a, l, n] for (a, l), n in sorted(self.widths.items())],
                     capacity=[effective.available_bytes, effective.available_tasks],
                     raw_capacity=[raw.available_bytes, raw.available_tasks],
                     max_segments=self.max_segments, policy=self.policy.wire())
        if transport_bytes is not None:
            quote.update(ring_capacity=[ring.available_bytes, ring.available_tasks],
                         transport_available_bytes=transport_bytes)
        if terminal_positions:
            quote["terminal_positions"] = {r: terminal_positions[r] for r in ids if r in terminal_positions}
        if requests:
            quote["request_selections"] = {r: requests[r] for r in ids if r in requests}
        quotes = self.exchange(quote)
        decision = reduce_rank_quotes(version, quotes, self.policy)
        local = decision["ranks"][self.source]
        if (self.request_drain is not None and any(a > b for a, b in
                zip(local["before"], (ring.available_bytes, ring.available_tasks)))):
            self.drain_requests += bool(self.request_drain())
        self.steps += 1
        self.reduced_steps += bool(decision["excluded"])
        elapsed = time.monotonic()-started
        self.elapsed_seconds += elapsed
        self.last = dict(quote=quote, decision=decision, seconds=elapsed)
        return frozenset(decision["excluded"])

    def stats(self):
        return dict(steps=self.steps, reduced_steps=self.reduced_steps, drain_requests=self.drain_requests,
                    elapsed_seconds=self.elapsed_seconds, last=self.last)
