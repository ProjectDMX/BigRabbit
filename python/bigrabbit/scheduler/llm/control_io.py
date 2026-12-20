"""What the scheduler hands the concurrency components: the decode step and queue views
(control_port types). The scheduler only executes the decisions."""
from __future__ import annotations

from .control_port import Queue, Step


def step_view(window, values: dict) -> Step:
    """One committed decode window (a WindowStats window and its values) as the components
    see it."""
    return Step(k=window.size, wall_ms=values["wall_ms"], tokens=values["committed_tokens"],
                misses=values["expert_misses"], distinct=values["expert_active"],
                expert_slots=window.expert_slots)


def queue_view(decode, prefill, pauses, wave_reqs) -> Queue:
    """Snapshot the queues before the next scheduling decision."""
    holding = {req.uid: req for req in decode.running_reqs | decode.deferred}
    holding.update((p.uid, p.chunked_req) for p in prefill.pending_list
                   if p.chunked_req is not None)
    holding.update((req.uid, req) for req in wave_reqs)
    paused = pauses.partition(holding) if pauses is not None else []
    on_host = {uid for uid, _, ready in paused if ready}
    return Queue(
        running=sorted(((uid, r.arrival) for uid, r in holding.items()), key=lambda r: r[1]),
        waiting_new=sum(p.chunked_req is None for p in prefill.pending_list),
        paused=paused,
        parked=[(uid, uid in on_host) for uid in sorted(prefill.parked)],
        mem_short=prefill.short or (pauses is not None and pauses.short),
        recomputing=[p.uid for p in prefill.pending_list if p.chunked_req is None
                     and (p.paused is not None or p.readmitted)])
