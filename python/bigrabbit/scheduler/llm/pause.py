"""Shared runtime: which requests give way under memory pressure, and their pause lifecycle.

The scheduler calls ``relieve`` before choosing each batch and ``advance`` at the end of each
round. Under pressure the newest active request gives way once its last batch drained. Only
one request is giving way at a time: the next is chosen once the last one's memory is free and
the runtime is still short. Without shortage, paused and new requests enter in arrival order as
the runtime holds them with their expected room beside every resident's, so a request just
paused comes back only once that room exists; an older paused request that does not fit makes
the newest younger one give way. A paused request keeps its model state on the host when
there is room and is copied back later, else it is recomputed through ordinary prefill.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from bigrabbit.engine.admission import PendingReq
from bigrabbit.engine.cache import Transfer

if TYPE_CHECKING:
    from bigrabbit.core import Req
    from bigrabbit.engine.requests import RequestResources

    from .control_port import Decision, Queue
    from .decode import DecodeManager
    from .prefill import PrefillManager

    Fail = Callable[[int, str, Req | None], None]


@dataclass(eq=False)
class _Paused:
    req: Req
    pending: PendingReq | None = None
    since: float = field(default_factory=time.monotonic)


def _counts() -> dict:
    return dict(paused=0, restored=0, recompute=0)


class PauseManager:
    def __init__(self, resources: RequestResources, decode: DecodeManager,
                 prefill: PrefillManager):
        self.resources, self.decode, self.prefill = resources, decode, prefill
        self.cache = resources.cache
        self.unsaved: list[_Paused] = []    # host copy waits for copy budget
        self.saving: list[_Paused] = []     # host copy in flight; GPU data still held
        self.waiting: list[_Paused] = []    # on the host, by arrival
        self.restoring: list[_Paused] = []  # copy back in flight
        self.stats = dict(paused=0, recompute=0, restored=0, compactions=0, make_way=0,
                          short_decode=0, short_prefill=0, restore_cancelled=0)
        self.restore_wait_ms = 0.0
        # uid -> its pauses, restores and recomputes, until the scheduler reports its end
        self.requests: dict[int, dict] = {}
        self._reported_status = ([], [], 0)
        # A concurrency component's choices: uids to pause once they decode, and the paused
        # uids to restore (None: every paused request comes back by arrival).
        self.to_pause: set[int] = set()
        self.wanted: list[int] | None = None
        self.short = False  # the last relief found memory short
        # The last relief left one prompt alone: a stall in that pass's prefill was its own, not
        # another request's memory (fragmentation, which compaction answers).
        self.stall_alone = False
        # Requests running as the component counts them (Queue.running), now and at the
        # last relief.
        self.running = self.holding = 0
        self.left = False  # some left since without being replaced, the admission target shut

    def update_status(self) -> bool:
        """Refresh the public copy phases; report changes even when no token reply is due."""
        saving = [p.req.uid for p in self.saving]  # until its tail and its path are on the host
        restoring = [p.req.uid for p in self.restoring if not self.cache.restored(p.req)]
        status = (saving, restoring, self.stats["restore_cancelled"])
        changed = status != self._reported_status
        self._reported_status = status
        return changed

    def status(self) -> dict:
        saving, restoring, _ = self._reported_status
        return dict(self.stats, saving_request_ids=saving, restoring_request_ids=restoring,
                    recomputed_tokens=self.prefill.recomputed_tokens,
                    paused_ms=self.restore_wait_ms + self.prefill.recompute_wait_ms)

    def partition(self, running: dict[int, Req]) -> list[tuple[int, int, bool]]:
        """Leave the running requests in place and return those giving way or on the host."""
        running.update((p.req.uid, p.req) for p in self.restoring)
        leaving = [p.req for p in self.unsaved + self.saving]
        leaving.extend(sorted(self.decode.pausing, key=lambda r: r.arrival))
        for req in leaving:
            running.pop(req.uid, None)
        # A chosen request counts as paused while its last batch drains.
        chosen = [uid for uid in running if uid in self.to_pause or uid in self.prefill.parked]
        leaving.extend(running.pop(uid) for uid in chosen)
        paused = [(req.uid, req.arrival, False) for req in leaving]
        paused.extend((p.req.uid, p.req.arrival, True) for p in self.waiting)
        return paused

    @property
    def runnable(self) -> bool:
        return bool(self.decode.held or self.unsaved or self.saving or self.waiting
                    or self.restoring)

    def steer(self, decision: Decision, queue: Queue) -> None:
        """A prompt selected to give way joins the pause queue once it can decode."""
        self.wanted, self.running = decision.resume, len(queue.running)
        live = {uid for uid, _ in queue.running} | {uid for uid, _, _ in queue.paused}
        self.to_pause = (self.to_pause | set(decision.pause)) & live
        self.prefill.parked &= live
        for req in sorted(self.decode.running_reqs, key=lambda r: r.arrival):
            if req.uid in self.to_pause or req.uid in self.prefill.parked:
                self.to_pause.discard(req.uid)
                self.decode.pause(req)

    # ---- before choosing a batch ----
    def relieve(self, inflight: set[Req], fail: Fail) -> None:
        """Take the running requests' next-step pages. While that fails, or a prompt's next
        chunk got no page in the last pass, the newest active request gives way, unless one
        still holds memory it is giving up; requests that still get no step sit out this round.
        Without such shortage, restore paused requests and tell prefill which arrivals it may
        admit."""
        resuming = self.decode.resume_deferred()
        running = sorted(self.decode.running_reqs, key=lambda r: r.arrival)
        busy = {r.uid for r in inflight}
        # A prompt with a chunk inside an open wave or a launched batch is read until it drains.
        chunked = sorted((p for p in self.prefill.pending_list if p.chunked_req is not None
                          and p.uid not in busy), key=lambda p: p.arrival)
        resuming += [p.chunked_req for p in chunked if p.uid in self.prefill.deferred_uids]
        active = running + [p.chunked_req for p in chunked]
        # A component's decision gives room as soon as a request ends, to a prompt or to a
        # paused request it restores, unless it lowered its target below the running count:
        # fewer requests and still no room means they left unreplaced, and their memory may go
        # to the experts.
        self.left = (self.prefill.admit_limit == 0 and not self.wanted
                     and (self.left or self.running < self.holding))
        self.holding = self.running
        gpu = self.resources.prepare_decode(running, chunked, resuming)
        # A request reading history from the host runs alone: nobody younger comes back beside it.
        host_first = min((r.arrival for r in active if r.uid not in gpu), default=None)
        running.sort(key=lambda r: (r.uid not in gpu, r.arrival))
        releasing = self._reserve_decode(running, chunked, busy, fail)
        self.prefill.admit_before = 0
        if not (self.short or releasing):
            self._admit(host_first, running, chunked, fail)
        self._defer_readers(chunked)

    def _reserve_decode(self, running: list[Req], chunked: list[PendingReq],
                        busy: set[int], fail: Fail) -> bool:
        """Return whether an earlier release must finish before admitting more work."""
        stalled, self.prefill.stalled = self.prefill.stalled, False
        # A paused request gives its memory back only once drained and saved: choosing more
        # before then would give way far beyond the shortage.
        releasing = bool(self.decode.pausing or self.unsaved or self.saving)
        short = stalled
        while len(running) + len(chunked) > 1 and not releasing:
            result = self.resources.reserve_decode(running, stalled)
            if result is Transfer.READY:
                break
            if result is Transfer.WAIT:
                releasing = True
                break
            short = True
            self.stats["short_prefill" if stalled else "short_decode"] += 1
            stalled = False
            if chunked and (not running or chunked[-1].arrival > running[-1].arrival):
                self._pause_chunk(chunked.pop())
                releasing = bool(self.unsaved or self.saving)
            else:
                self.decode.pause(running.pop())
                releasing = True
        # Alone: nothing else holds runtime memory, not even a batch still draining (a chunk
        # mid-wave, a request that just finished): that gives way or goes next pass instead.
        # Copies due (cached data leaving once they land) are waited for, as a request that
        # still holds memory is.
        alone = (not self.decode.held and not (self.unsaved or self.saving or self.restoring)
                 and not (busy - {r.uid for r in running}))
        if running and self.resources.reserve_decode(running) is not Transfer.READY:
            short = True
            if len(running) == 1 and not chunked and alone and not self.cache.copies_due:
                self._compact(running[0], None, fail)
            else:
                for req in running:  # oldest first: whoever still gets its step runs
                    if self.resources.reserve_decode([req]) is not Transfer.READY:
                        self.decode.defer(req)  # sits out this round only
        elif (stalled and self.stall_alone and not running and len(chunked) == 1 and alone
              and not self.cache.copies_due):
            pending = chunked.pop()
            self._compact(pending.chunked_req, pending, fail)
        elif (alone and not running and not chunked and not self.cache.copies_due
              and self.prefill.blocked_head is not None):
            # The queue's head could not even start in an otherwise empty runtime (its cached
            # prefix plus one page is already too much): it cannot be served.
            self._drop_prompt(self.prefill.blocked_head, fail)
        # A request that alone outgrows the runtime ends now, queued (a recompute too) or
        # paused: it would only hold up those behind it.
        for pending in [p for p in self.prefill.pending_list
                        if p.chunked_req is None and self.cache.outgrows(p.input_len)]:
            self._drop_prompt(pending, fail)
        for paused in [p for p in self.waiting if self.cache.outgrows(p.req.cached_len + 1)]:
            self._end_paused(paused, fail)
        self.prefill.empty = (alone and not running and not chunked
                              and not self.cache.copies_inflight)
        self.stall_alone = alone and not running and len(chunked) <= 1
        self.short = short
        return releasing

    def _admit(self, host_first: int | None, running: list[Req], chunked: list[PendingReq],
               fail: Fail) -> None:
        blocked, reason = self._restore_waiting(host_first)
        if reason is Transfer.NO_ROOM:
            self._make_way(blocked, running, chunked, fail)
        # A controller can leave requests paused while letting new prompts run.
        by_arrival = self.wanted is None
        first = self.waiting[0] if self.waiting and by_arrival else blocked
        self.prefill.admit_before = first.req.arrival if first is not None else None
        # Lend the memory shed by a lower target even if there is a backlog.
        prompts = (any(p.chunked_req for p in self.prefill.pending_list) if self.left
                   else self.prefill.pending_list)
        if not ((self.waiting and (by_arrival or not self.left)) or prompts or self.decode.pausing):
            self.cache.lend(self.prefill.growth or 0)

    def _defer_readers(self, chunked: list[PendingReq]) -> None:
        gpu = self.cache.gpu_history(list(self.decode.running_reqs) +
                                     [p.chunked_req for p in chunked])
        host = [r for r in self.decode.running_reqs if r.uid not in gpu]
        host_chunks = [p for p in chunked if p.uid not in gpu]
        ready = (len(host) < len(self.decode.running_reqs) or len(host_chunks) < len(chunked))
        self.prefill.deferred_uids = {p.uid for p in host_chunks} if ready else set()
        if host or host_chunks:
            # Drain already admitted GPU history before admitting more work ahead of these
            # older host-backed requests. A lone oversized context still runs through the tier.
            if ready:
                for req in host:
                    self.decode.defer(req)
            first = min([r.arrival for r in host] + [p.arrival for p in host_chunks])
            limit = self.prefill.admit_before
            self.prefill.admit_before = first if limit is None else min(limit, first)

    def _restore_waiting(self, before: int | None) -> tuple[_Paused | None, Transfer]:
        """Copy paused requests back by arrival while they come before the queue's head (and
        ``before``) and fit with room for every resident; give prefill that room. The first one
        into an empty runtime needs only its own memory. Returns the first that did not fit."""
        residents = [(r, None) for r in self.decode.running_reqs] + [
            (p.req, p.pending) for p in self.restoring] + [
            (p.chunked_req, p) for p in self.prefill.pending_list if p.chunked_req]
        growth = None if self.prefill.empty else sum(
            self.resources.growth(r, pending) for r, pending in residents)
        head = next((p.arrival for p in self.prefill.pending_list if p.chunked_req is None),
                    None)
        limit = min((a for a in (head, before) if a is not None), default=None)
        candidates = self.waiting
        if self.wanted is not None:  # a component chose them, whatever arrived since
            candidates, limit = [p for p in self.waiting if p.req.uid in self.wanted], before
        blocked, result = None, Transfer.READY
        for paused in list(candidates):
            if limit is not None and paused.req.arrival >= limit:
                break
            own = self.resources.growth(paused.req, paused.pending)
            result = self.resources.try_restore(
                paused.req, paused.pending, None if growth is None else growth + own)
            if result is not Transfer.COPYING:
                blocked = paused
                break
            self.waiting.remove(paused)
            self.restoring.append(paused)
            self.prefill.parked.discard(paused.req.uid)
            growth, self.prefill.empty = (growth or 0) + own, False
        self.prefill.growth = growth
        return blocked, result

    def _make_way(self, older: _Paused, running: list[Req], chunked: list[PendingReq],
                  fail: Fail) -> None:
        """Let the oldest move on when only a younger request stands in its way."""
        younger = [(r.arrival, r, None) for r in running if r.arrival > older.req.arrival]
        younger += [(p.arrival, None, p) for p in chunked if p.arrival > older.req.arrival]
        if younger:
            _, req, pending = max(younger, key=lambda y: y[0])
            self.stats["make_way"] += 1
            if pending is None:
                self.decode.pause(req)
            else:
                chunked.remove(pending)
                self._pause_chunk(pending)
        elif self.prefill.empty and not self.restoring and not self.cache.copies_due:
            # Nothing else holds the runtime, not even a batch still draining (relief's
            # ``empty``) or a copy its restore queued, and its restore into it (reading its
            # history from the host too, with tiered KV) did not fit: it never will.
            self._end_paused(older, fail)

    def _end_paused(self, paused: _Paused, fail: Fail) -> None:
        self.waiting.remove(paused)
        self.cache.discard_paused(paused.req)
        self.finish(paused.req.uid)
        fail(paused.req.uid, "request no longer fits the shared runtime even alone", paused.req)

    def _drop_prompt(self, pending: PendingReq, fail: Fail) -> None:
        self.prefill.abort_req(pending.uid)
        fail(pending.uid, "request does not fit the shared runtime", pending.paused)

    def _compact(self, req: Req, pending: PendingReq | None, fail: Fail) -> None:
        if not self.resources.compact(req):
            if pending is not None:
                self.prefill.pending_list.remove(pending)
            fail(req.uid, "request no longer fits the shared runtime even alone", req)
            return
        self.stats["compactions"] += 1
        if pending is None:
            self.decode.pause(req)
        else:
            self._pause_chunk(pending)

    def _pause_chunk(self, pending: PendingReq) -> None:
        self.prefill.pending_list.remove(pending)
        self._suspend(_Paused(pending.chunked_req, pending))

    def advance(self, inflight: set[Req]) -> None:
        """Move drained requests to the host, and completed restores back to their queues."""
        # Every TP rank walks the same requests in arrival order.
        for req in self.decode.drained(inflight):
            self._suspend(_Paused(req))
        waiting, self.unsaved = self.unsaved, []
        for paused in waiting:
            self._suspend(paused, retry=True)
        for paused in list(self.saving):
            saved = self.cache.paused_saved(paused.req)
            if saved is Transfer.COPYING:
                continue
            self.saving.remove(paused)
            self._release(paused, saved is Transfer.READY)
        for paused in list(self.restoring):
            if not self.cache.restored(paused.req):
                continue
            self.restoring.remove(paused)
            if paused.req.aborted:
                self.resources.release_paused(paused.req)
                self.finish(paused.req.uid)
                continue
            if paused.pending is None:
                self.decode.running_reqs.add(paused.req)
            else:
                paused.pending.chunked_req = paused.req
                paused.pending.readmitted = False
                paused.pending.paused_since = None
                self.prefill.requeue(paused.pending)
            self._count(paused.req.uid, "restored")
            self.restore_wait_ms += (time.monotonic() - paused.since) * 1e3

    def _suspend(self, paused: _Paused, *, retry: bool = False) -> None:
        """When the host is full, recompute younger requests before giving up this one."""
        if not retry:
            self._count(paused.req.uid, "paused")
        result = self.cache.try_suspend(paused.req, retry=retry)
        while (result is Transfer.NO_ROOM and self.waiting
               and self.waiting[-1].req.arrival > paused.req.arrival):
            self._release(self.waiting.pop(), False)
            result = self.cache.try_suspend(paused.req, retry=True)
        if result is Transfer.WAIT:
            self.unsaved.append(paused)
        elif result is Transfer.NO_ROOM:
            self._release(paused, False)
        else:
            self.saving.append(paused)

    def _release(self, paused: _Paused, saved: bool) -> None:
        req = paused.req
        self.resources.release_paused(req, keep_future=paused.pending is not None,
                                      recompute=not saved and not req.aborted)
        if req.aborted:
            self.finish(req.uid)
        elif saved:
            self.waiting.append(paused)
            self.waiting.sort(key=lambda p: p.req.arrival)
        else:
            self._requeue(paused)

    def _count(self, uid: int, event: str) -> None:
        self.stats[event] += 1
        counts = self.requests.get(uid)
        if counts is None:
            counts = self.requests[uid] = _counts()
        counts[event] += 1

    def take(self, uid: int) -> dict:
        """A request's pause counts as it ends."""
        return self.requests.pop(uid, None) or _counts()

    def _requeue(self, paused: _Paused) -> None:
        req = paused.req
        self._count(req.uid, "recompute")
        self.prefill.parked.discard(req.uid)
        pending = paused.pending
        if pending is None:
            pending = PendingReq(req.uid, req.input_ids.clone(), req.sampling_params,
                                 cache_group=req.cache_group, arrival=req.arrival,
                                 mm_input=req.mm_input, paused=req)
        else:
            pending.chunked_req = None
            pending.readmitted = True
        pending.paused_since = paused.since
        pending.recompute_until = max(pending.recompute_until, req.cached_len)
        self.prefill.requeue(pending)

    def finish(self, uid: int) -> None:
        self.to_pause.discard(uid)
        self.prefill.parked.discard(uid)
        self.resources.finish(uid)

    def abort(self, uid: int) -> None:
        """In-flight copies keep their rows until advance observes completion."""
        for paused in self.saving + self.restoring:
            if paused.req.uid == uid:
                if (paused in self.restoring and not self.cache.restored(paused.req)
                        and not paused.req.aborted):
                    self.stats["restore_cancelled"] += 1
                paused.req.aborted = True
                return
        for paused in self.unsaved + self.waiting:
            if paused.req.uid == uid:
                paused.req.aborted = True
                queue = self.unsaved if paused in self.unsaved else self.waiting
                queue.remove(paused)
                self._release(paused, False)
                return
