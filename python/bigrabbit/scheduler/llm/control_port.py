"""The concurrency components' only contact with the engine: what they observe and what they
decide. Components import these types and nothing else of the engine; the engine executes a
merged Decision without knowing which components made it."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from bigrabbit.core import Ledger as Ledger


@dataclass(frozen=True)
class Step:
    """One pure decode window."""
    k: int
    wall_ms: float  # from its start to its commit, waits on CPU experts included
    tokens: int  # committed, accepted drafts included
    misses: int
    distinct: int  # experts it used
    expert_slots: int


@dataclass(frozen=True)
class Queue:
    running: list[tuple[int, int]]  # (uid, arrival) of requests holding memory, by arrival
    waiting_new: int  # queued prompts, recomputes of paused requests included
    paused: list[tuple[int, int, bool]]  # (uid, arrival, on the host: can resume now)
    parked: list[tuple[int, bool]]  # (uid, on the host) of prompts prefilled ahead, not resumed
    mem_short: bool  # memory or the request table kept a request out
    # uids of paused requests queued to be recomputed (counted in waiting_new)
    recomputing: list[int] = field(default_factory=list)


@dataclass
class Decision:
    admit_new: int | None = None  # None: no limit
    pause: list[int] = field(default_factory=list)
    resume: list[int] | None = None  # None: the engine restores by arrival
    prefill_park: int = 0  # queued prompts past admit_new to prefill now and park on the host


def select_for_target(queue: Queue, target: int, shrink_now: bool) -> Decision:
    """Restore in arrival order before admitting new prompts. During a probe a lower
    target can stop admissions without interrupting requests already running."""
    room = max(0, target - len(queue.running))
    pause = [uid for uid, _ in queue.running[target:]] if shrink_now else []
    resume = [uid for uid, _, ready in sorted(queue.paused, key=lambda p: p[1])
              if ready][:room] if room else []
    return Decision(admit_new=room - len(resume), pause=pause, resume=resume)


def target_sizes(graph_sizes: list[int], rows: int) -> list[int]:
    """The targets a strategy may set: the captured CUDA graph batch sizes up to ``rows``, or
    every count up to it without graphs."""
    return sorted(k for k in graph_sizes if k <= rows) or list(range(1, rows + 1))


def at_size(sizes: list[int], k: int) -> int:
    """The largest of ``sizes`` at most ``k``, else the smallest."""
    return max((s for s in sizes if s <= k), default=sizes[0])


def failed(error: Exception) -> str:
    """A component's ``failure`` for an exception it raised."""
    return f"{type(error).__name__}: {error}"


class ControlPort:
    """``fallback(component)`` builds the replacement for a component that fails: one that
    reports a ``failure`` itself, or whose call the port caught failing (it raised, returned
    the wrong type, or decided a count below zero). The port keeps what it caught and never
    writes to a component; the failed one's last report stays visible."""

    def __init__(self, components: list, fallback: Callable) -> None:
        self.components, self.fallback = components, fallback
        self.retired: dict[str, dict] = {}
        self.switched: list[dict] = []  # (from, to, reason) of every replacement
        self.caught: dict[int, str] = {}  # id(component) -> the failure the port caught

    def _call(self, component, method: str, *args, returns: type = object):
        """``component.<method>(*args)``, or None with the failure kept when it fails."""
        try:
            out = getattr(component, method)(*args)
            if not isinstance(out, returns):
                raise TypeError(f"{method} returned {type(out).__name__}")
            if isinstance(out, Decision):
                negative = [f"{k}={v}" for k, v in vars(out).items()
                            if isinstance(v, int) and v < 0]
                if negative:
                    raise ValueError(f"{method} returned {', '.join(negative)}")
            return out
        except Exception as error:
            self.caught.setdefault(id(component), failed(error))
            return None

    def _failure(self, component) -> str | None:
        """What the port caught, else the ``failure`` the component reports; reading that
        attribute failing is a failure too."""
        if id(component) not in self.caught:
            try:
                return getattr(component, "failure", None)
            except Exception as error:
                self.caught[id(component)] = failed(error)
        return self.caught[id(component)]

    def _swap(self, old):
        """Replace ``old`` by its fallback, keeping its last report; returns the fallback."""
        new, reason = self.fallback(old), self._failure(old)
        self.retired[old.name] = self._call(old, "report", returns=dict) or {}
        self.caught.pop(id(old), None)
        self.switched.append({"from": old.name, "to": new.name, "reason": reason})
        self.components[self.components.index(old)] = new
        return new

    def on_step(self, step: Step) -> None:
        for component in self.components:
            self._call(component, "on_step", step)

    def decide(self, queue: Queue, ledger: Callable[[], Ledger]) -> Decision:
        """``ledger`` reads the pool when called; components that need it call it. A component
        that reports a failure, also while deciding, is replaced and its replacement decides."""
        decisions = []
        for component in list(self.components):
            if self._failure(component):
                component = self._swap(component)
            decision = self._call(component, "decide", queue, ledger, returns=Decision)
            if self._failure(component):  # failed while deciding
                component = self._swap(component)
                decision = component.decide(queue, ledger)
            decisions.append(decision)
        limits = [d.admit_new for d in decisions if d.admit_new is not None]
        resumes = [d.resume for d in decisions if d.resume is not None]
        return Decision(
            admit_new=min(limits, default=None),
            pause=sorted({uid for d in decisions for uid in d.pause}),
            resume=sorted({uid for r in resumes for uid in r}) if resumes else None,
            prefill_park=max(d.prefill_park for d in decisions))

    def target(self) -> tuple[str | None, int | None]:
        """The live strategy's name and target; (None, None) when no component sets one."""
        for component in self.components:
            report = self._call(component, "report", returns=dict) or {}
            if "target" in report:
                return component.name, report["target"]
        return None, None

    def report(self) -> dict:
        out = {**self.retired,
               **{c.name: self._call(c, "report", returns=dict) or {}
                  for c in self.components}}
        return {**out, "switched": self.switched} if self.switched else out
