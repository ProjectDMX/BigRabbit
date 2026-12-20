from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import torch

_FIELDS = ("windows", "gpu_ms", "wall_ms", "completion_ms", "rows", "draft_rows", "proposals", "accepted",
           "committed_tokens", "expert_active", "expert_misses", "expert_fetched", "expert_admitted",
           "expert_supplied", "expert_replaced_recent", "expert_missed_again",
           "mixed_length_windows")


@dataclass
class Window:
    size: int
    started: float
    begin: torch.cuda.Event
    end: torch.cuda.Event
    experts: torch.Tensor | None
    expert_slots: int = 0  # cache slots the step could hold decode experts in, at its launch
    drafts: int = 0
    attempted: bool = False
    in_wave: bool = False
    lengths: list[int] = field(default_factory=list)
    rows: int | None = None
    block_plan: tuple | None = None
    block_marks: list[torch.cuda.Event] = field(default_factory=list)
    replay_shapes: dict[tuple[str, int, int, int], int] = field(default_factory=dict)


class WindowStats:
    """Disjoint AR and speculative windows, measured from drafting through device commit."""

    def __init__(self, engine) -> None:
        self.engine = engine
        self.totals: dict[int, dict] = {}
        self.gated_positions = 0
        self.cancelled_rounds = 0
        self.drain_lag_rounds = 0
        self.completed = 0.0
        # Reporting only: decode tokens retained by standalone windows and their
        # non-overlapping time.
        self.decode_tokens = 0
        self.decode_seconds = 0.0

    def begin(self, size: int) -> Window:
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record(self.engine.stream)
        cache = self.engine.moe_offload_cache
        # Read at launch: a prefill started before this window commits may claim slots.
        slots = (cache.usable_slots - cache.prefill_status()["prefill_claimed_slots"]
                 if cache is not None else 0)
        return Window(size, perf_counter(), begin, end,
                      cache.decode_counters() if cache is not None else None, slots)

    def end(self, window: Window, output, lengths: list[int]):
        window.lengths = lengths
        window.drafts = sum(lengths)
        window.end.record(self.engine.stream)
        if window.experts is not None:
            counts = self.engine.moe_offload_cache.decode_counters()
            window.experts = (counts - window.experts).to("cpu", non_blocking=True)
        output.copy_done_event.record(self.engine.stream)
        return output._replace(window=window)

    def commit(self, window: Window, accepted: int, committed: int) -> dict | None:
        if window.in_wave:
            return None
        active, misses, fetched, admitted, replaced, missed_again = (
            window.experts.tolist() if window.experts is not None else (0,) * 6)
        finished = perf_counter()
        values = dict(windows=1, gpu_ms=window.begin.elapsed_time(window.end),
                      wall_ms=1000 * (finished - window.started),
                      completion_ms=1000 * (finished - max(window.started, self.completed)),
                      rows=window.size + window.drafts if window.rows is None else window.rows,
                      draft_rows=window.drafts,
                      proposals=window.drafts, accepted=accepted, committed_tokens=committed,
                      expert_active=active, expert_misses=misses,
                      expert_fetched=fetched, expert_admitted=admitted,
                      expert_supplied=misses, expert_replaced_recent=replaced,
                      expert_missed_again=missed_again,
                      mixed_length_windows=int(len(set(window.lengths)) > 1))
        totals = self.totals.setdefault(window.size, {})
        kind = "draft" if window.attempted else "ar"
        group = totals.setdefault(kind, {})
        for key, value in values.items():
            totals[key] = totals.get(key, 0) + value
            group[key] = group.get(key, 0) + value
        self.completed = finished
        self.decode_tokens += committed
        self.decode_seconds += values["completion_ms"] / 1000
        return values

    def snapshot(self) -> dict:
        empty = dict.fromkeys(_FIELDS, 0)
        return dict(windows={str(n): {**v, "ar": {**empty, **v.get("ar", {})},
                                     "draft": {**empty, **v.get("draft", {})}}
                             for n, v in self.totals.items()},
                    gating=dict(gated_positions=self.gated_positions),
                    host=dict(drain_lag_rounds=self.drain_lag_rounds,
                              cancelled_rounds=self.cancelled_rounds))
