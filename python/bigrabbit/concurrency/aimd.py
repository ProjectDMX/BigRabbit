"""AIMD: the target number of requests decoding together, from measured decode throughput
alone (tokens per second of the decode steps' own wall time, gaps between them left out), so
any model can use it. A round is ROUND decode steps at exactly the target, after the first
SETTLE at a new target; it is long because one round's throughput varies by about a fifth.

Every move is judged against the target it left (the origin): a round at the new target sits
between two rounds at the origin and wins when it is faster than their mean, so a slow drift
of the load does not decide. The origin starts where the engine's default admission plan
admits, so short bursts run as without it. The search halves it while the halves win and
keeps the last winner; after that the target tries the next captured CUDA graph batch size
(runtime ``graph_sizes``; a count between two pads up to the larger graph) in one direction,
moves there when it wins and turns round when it does not, or when the size above is more
than the requests there are (running, queued and paused), which it could never reach. Two
rounds in a row each more than a quarter slower than the round before them halve the target,
and memory short below the target for a whole round lowers it to what runs; either becomes
the origin. Requests pause only at such a halving or after a whole round above target."""
from __future__ import annotations

from collections import deque

from bigrabbit.scheduler.llm.control_port import Decision, Queue, Step, at_size, select_for_target, target_sizes

ROUND, SETTLE, DROP = 256, 8, 0.75


class Aimd:
    name = "aimd"
    wide_admission = True

    @classmethod
    def from_config(cls, config, runtime: dict) -> Aimd:
        return cls(runtime["default_rows"], config.max_running_req, runtime["graph_sizes"])

    def __init__(self, start: int, cap: int, sizes: list[int]) -> None:
        """``start``: the engine's default admission count, so short bursts run as without
        concurrency control; ``cap``: the request rows it may climb to; ``sizes``: the
        captured CUDA graph batch sizes. Every target is one of them, up to ``cap``."""
        self.sizes = target_sizes(sizes, cap)
        self.target = self.origin = at_size(self.sizes, start)
        self.probing, self.direction = True, -1
        self.candidate: int | None = None  # the target tried against the origin
        self.before = self.tried = 0.0  # tokens/s of the origin round before the try, the try's
        self.last: float | None = None  # tokens/s of the round before (the halving rule)
        self.steps = self.settle = self.over = 0
        self.tokens = self.ms = 0.0
        self.demand = start  # requests running, queued and paused at the last decision
        self.starved = False  # memory or the request table keeps k below the target
        self.short = 0  # steps in a row it did
        self.cut = False  # pause down to the target at the next decision
        self.rounds = self.halvings = self.paused = 0
        self.slow = 0  # rounds in a row more than a quarter slower than the one before them
        self.history: deque[dict] = deque(maxlen=32)

    def on_step(self, step: Step) -> None:
        self.short = self.short + 1 if self.starved else 0
        if self.short >= ROUND:  # a whole round short: the target comes down to what runs
            self._restart(at_size(self.sizes, step.k), "short")
            self.short = 0
        if step.k != self.target:
            self.over = self.over + 1 if step.k > self.target else 0
            if self.over >= ROUND:
                self.cut, self.over = True, 0
            return
        self.over = 0
        if self.settle < SETTLE:
            self.settle += 1
            return
        self.steps += 1
        self.tokens += step.tokens
        self.ms += step.wall_ms
        if self.steps == ROUND:
            self._end_round(1000 * self.tokens / self.ms)

    def _end_round(self, speed: float) -> None:
        self.rounds += 1
        slow = not self.probing and self.last is not None and speed < DROP * self.last
        self.slow, self.last = self.slow + 1 if slow else 0, speed
        if self.slow == 2:  # a further drop: the load itself got heavier
            self.halvings, self.cut, self.direction = self.halvings + 1, True, 1
            return self._restart(at_size(self.sizes, self.target // 2), "halve")
        if self.target == self.candidate:
            self.tried = speed
            return self._set(self.origin)
        if self.candidate is not None:  # back at the origin after a try
            won = self.tried > (self.before + speed) / 2
            self.history.append(dict(
                phase="probe" if self.probing else "climb", origin=self.origin,
                before=round(self.before, 1), after=round(speed, 1), tried=self.candidate,
                tokens_per_s=round(self.tried, 1), won=won))
            lost, self.candidate = self.candidate, None
            if won:  # the winner is the origin, with a round of its own before the next try
                self.origin = lost
                return self._set(self.origin)
            if self.probing:  # the search ends; its first try is the untried side
                self.probing = False
                self.direction = -1 if self._neighbor(self.origin, -1) > lost else 1
            else:
                self.direction = -self.direction
        if self.probing and self.origin == self.sizes[0]:
            self.probing, self.direction = False, 1
        self.before = speed
        tried = (at_size(self.sizes, self.origin // 2) if self.probing
                 else self._neighbor(self.origin, self.direction))
        if tried == self.origin or tried > max(self.demand, self.origin):  # a bound: turn
            self.direction = -self.direction
            tried = self._neighbor(self.origin, self.direction)
        self.candidate = tried if tried != self.origin else None
        self._set(tried)

    def _neighbor(self, k: int, direction: int) -> int:
        """The next target size from k in ``direction``; k itself past the last one."""
        beyond = [s for s in self.sizes if (s - k) * direction > 0]
        return (min(beyond) if direction > 0 else max(beyond)) if beyond else k

    def _restart(self, origin: int, event: str) -> None:
        self.history.append(dict(event=event, target=self.target, next=origin))
        self.origin, self.candidate, self.last = origin, None, None
        self._set(origin)

    def _set(self, target: int) -> None:
        self.target = target
        self.steps = self.settle = 0
        self.tokens = self.ms = 0.0

    def decide(self, queue: Queue, ledger) -> Decision:
        active = len(queue.running)
        self.demand = active + queue.waiting_new + len(queue.paused)
        self.starved = queue.mem_short and active < self.target
        decision = select_for_target(queue, self.target, self.cut)
        self.cut = False
        self.paused += len(decision.pause)
        return decision

    def report(self) -> dict:
        return dict(target=self.target, origin=self.origin,
                    phase="probe" if self.probing else "climb", rounds=self.rounds,
                    halvings=self.halvings, paused=self.paused, history=list(self.history))
