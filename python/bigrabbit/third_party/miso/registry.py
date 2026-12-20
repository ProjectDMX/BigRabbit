"""Prepared registry changes and cancellable consumer-thread commits."""
from collections import OrderedDict
from types import MappingProxyType
from dataclasses import dataclass, field
import threading
import time

from .declarations import DeclaredMonitors


@dataclass(frozen=True)
class RegistryChange:
    base_version: int
    probes: tuple
    declared: DeclaredMonitors
    added: tuple
    removed: tuple
    class_entries: tuple = ()


@dataclass
class RegistryCommit:
    change: RegistryChange
    deadline: float
    done: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    cancelled: bool = False
    result: object = None
    error: object = None

    def execute(self, apply):
        # apply performs a prepared commit, never scoring or user callbacks.
        with self.lock:
            if self.cancelled or time.monotonic() >= self.deadline:
                self.cancelled = True
            else:
                try:
                    self.result = apply(self.change)
                except Exception as exc:
                    self.error = exc
            self.done.set()

    def wait(self):
        self.done.wait(max(0., self.deadline - time.monotonic()))
        with self.lock:
            if not self.done.is_set():
                self.cancelled = True
            if self.cancelled:
                raise TimeoutError("monitor registry update cancelled before commit")
            if self.error is not None:
                raise self.error
            return self.result


@dataclass(frozen=True)
class CaptureSnapshot:
    lease: object
    registry_version: int
    probes: tuple
    declared: object
    selection: object
    prompt_lengths: object
    generations: object
    suppressed: frozenset = frozenset()
    terminal_positions: object = field(default_factory=lambda: MappingProxyType({}))
    # {request: (start, end)}: each request's full token range in the planned
    # segment. A delivered slice may be a sub-range of it (per-HookPoint row
    # selection); native-MTP commit notices are matched by the segment start.
    segment_ranges: object = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class CapturedPlan:
    demands: object
    capture_lease: object


class CaptureEpochStore:
    def __init__(self, lease_factory, capacity=4096):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capture epoch capacity must be positive")
        self._factory = lease_factory
        self.capacity = capacity
        self._next = 1
        self._snapshots = OrderedDict()
        self.reclaimed = 0
        self.exhausted = 0

    def reclaim(self, limit=32):
        # Rotate past busy entries; a slow old step cannot pin every later one.
        for _ in range(min(limit, len(self._snapshots))):
            key, snap = self._snapshots.popitem(last=False)
            if snap.lease.idle:
                self.reclaimed += 1
            else:
                self._snapshots[key] = snap

    def create(self, queue_classes=None, **fields):
        self.reclaim()
        if len(self._snapshots) >= self.capacity:
            self.reclaim(self.capacity)
        if len(self._snapshots) >= self.capacity:
            self.exhausted += 1
            return None
        lease = (self._factory(self._next) if queue_classes is None
                 else self._factory(self._next, queue_classes))
        self._next += 1
        self._snapshots[lease.id] = CaptureSnapshot(lease=lease, **fields)
        # A separate wrapper must own a C++ reference: a Python alias of `lease`
        # alone would not increment the native shared_ptr count.
        return lease.fork()

    def resolve(self, lease):
        snapshot = self._snapshots.get(lease.id)
        if snapshot is None or not snapshot.lease.same_as(lease):
            raise RuntimeError("unknown or foreign capture configuration lease")
        return snapshot

    def stats(self):
        return {"retained": len(self._snapshots), "capacity": self.capacity,
                "reclaimed": self.reclaimed, "exhausted": self.exhausted}

    def retained_generations(self):
        return {(p.name, snap.generations[p.name])
                for snap in self._snapshots.values() for p in snap.probes}
