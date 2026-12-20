"""Prefill ahead: while prompts queue, prefill some of them now and park their state on the
host, so that when room opens to decode they come back by a copy instead of a prefill. It
keeps about as many parked as decode places free up while one is prefilled and parked: the
completions per second over the last minute times the last park's duration, at least 2."""
from __future__ import annotations

import math
import time
from collections import deque

from bigrabbit.scheduler.llm.control_port import Decision, Queue, Step

WINDOW_S = 60.0


class Ahead:
    name = "prefill_ahead"

    def __init__(self) -> None:
        self.start = time.monotonic()
        self.live: set[int] = set()
        self.finished: deque[float] = deque()  # when requests finished, over the last minute
        self.since: dict[int, float] = {}  # parked uid -> first seen parked
        self.landed: set[int] = set()  # parked uids seen on the host
        self.duration: float | None = None  # seconds the last park took to reach the host
        self.asked = None  # the queue state of the last ask; the engine answered it already
        self.counts = dict(asks=0, prefetched=0, prefetch_restored=0, prefetch_lost=0)

    def on_step(self, step: Step) -> None:
        pass

    def decide(self, queue: Queue, ledger) -> Decision:
        now = time.monotonic()
        running = {uid for uid, _ in queue.running}
        # A paused request queued to be recomputed has not finished.
        live = running | {uid for uid, _, _ in queue.paused} | set(queue.recomputing)
        self.finished.extend([now] * len(self.live - live))
        self.live = live
        while self.finished and self.finished[0] < now - WINDOW_S:
            self.finished.popleft()
        parked = dict(queue.parked)
        for uid in set(self.since) - set(parked):
            key = "prefetch_restored" if uid in running else "prefetch_lost"
            self.counts[key] += uid in self.landed
            self.since.pop(uid)
            self.landed.discard(uid)
        for uid, on_host in parked.items():
            first = self.since.setdefault(uid, now)
            if on_host and uid not in self.landed:
                self.landed.add(uid)
                self.counts["prefetched"] += 1
                self.duration = now - first
        rate = len(self.finished) / min(WINDOW_S, max(now - self.start, 1.0))
        need = max(2, math.ceil(rate * self.duration)) if self.duration is not None else 2
        state = (queue.waiting_new, len(parked), len(self.finished))
        if not queue.waiting_new or len(parked) >= need or state == self.asked:
            return Decision()
        self.asked = state
        self.counts["asks"] += 1
        return Decision(prefill_park=min(queue.waiting_new, need - len(parked)))

    def report(self) -> dict:
        return dict(**self.counts, parked=len(self.since),
                    last_park_s=None if self.duration is None else round(self.duration, 3))
