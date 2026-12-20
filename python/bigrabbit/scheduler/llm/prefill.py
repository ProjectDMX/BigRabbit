"""Choose prompt admissions in arrival order, continuing active prompts first."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from bigrabbit.core import Batch, Req
from bigrabbit.engine.admission import ChunkedReq, PendingReq, PrefillAdder
from bigrabbit.engine.cache import Transfer

if TYPE_CHECKING:
    from bigrabbit.engine.geometry import Geometry
    from bigrabbit.engine.requests import RequestResources
    from bigrabbit.message import UserMsg

    from .decode import DecodeManager


@dataclass
class PrefillManager:
    resources: RequestResources
    decode_manager: DecodeManager
    pending_list: list[PendingReq] = field(default_factory=list)
    arrivals: int = 0
    # Shared runtime: a prompt's next chunk got no page this pass; the queue's head (a prompt
    # not started yet) could not be admitted at all; and only arrivals before ``admit_before``
    # may start (continuations always may), set by the pause policy.
    stalled: bool = False
    blocked_head: PendingReq | None = None
    empty: bool = False  # shared runtime: nothing else holds or copies memory this pass
    admit_before: int | None = None
    growth: int | None = None  # set by the pause policy; see PrefillAdder.growth
    deferred_uids: set[int] = field(default_factory=set)
    admit_limit: int | None = None  # prompts a concurrency component lets start; None: any
    # Prompts past that limit that may start anyway, to park on the host once prefilled, and
    # the uids of those parked until they are restored; ``parking``: whether any may park now
    # (there may be no host tier). A request to park stays until tried.
    park: int = 0
    parking: bool = False
    parked: set[int] = field(default_factory=set)
    short: bool = False  # memory or the request table kept the last prompt tried out

    recomputed_tokens: int = 0
    recompute_wait_ms: float = 0.0

    def _may_park(self, parks: int) -> bool:
        return parks < self.park and self.parking

    def add_one_req(self, req: UserMsg) -> None:
        self.arrivals += 1
        self.pending_list.append(
            PendingReq(req.uid, req.input_ids, req.sampling_params,
                       mm_input=getattr(req, "mm_input", None), cache_group=req.cache_group,
                       arrival=self.arrivals)
        )

    def requeue(self, pending: PendingReq) -> None:
        """Queue a paused request again at its arrival order among its kind: a prompt restored
        mid-prefill among the prompts mid-prefill, which hold memory and go first; one to be
        recomputed among the prompts not started (admission stops at the first that cannot
        start)."""
        mid = pending.chunked_req is not None
        first = 0 if mid else max(
            (i + 1 for i, p in enumerate(self.pending_list) if p.chunked_req is not None), default=0)
        later = [i for i, p in enumerate(self.pending_list) if i >= first and (
            p.arrival > pending.arrival or mid and p.chunked_req is None)]
        self.pending_list.insert(later[0] if later else len(self.pending_list), pending)

    def next_image_block(self) -> tuple[int | None, int]:
        """Minimum rows needed by the next admission when it begins on a whole-image attention block."""
        for pending in self.pending_list:
            if pending.uid in self.deferred_uids:
                continue
            image = getattr(pending, "mm_input", None)
            if image is None or not image.attention_spans:
                break
            cursor = (pending.chunked_req.cached_len if pending.chunked_req is not None else
                      self.resources.cache.match_req(pending).cached_len)
            rows = image.block_at(cursor)
            return (pending.uid, rows) if rows else (None, 0)
        return None, 0

    def schedule_next_batch(
        self,
        prefill_budget: int,
        *,
        chunk_token_limit: int | None = None,
        allowed_uids: set[int] | None = None,
        max_reqs: int | None = None,
        incremental_window_prefill: bool = False,
        wave: Geometry | None = None,
    ) -> Batch | None:
        self.resources.cache.poll()
        self.stalled, self.blocked_head, self.short = False, None, False
        if len(self.pending_list) == 0:
            return None
        # A prompt parked ahead and still prefilling takes free room before newer prompts: it
        # runs on instead of going to the host and coming back.
        for pending in self.pending_list:
            if self.admit_limit and pending.chunked_req is not None and pending.uid in self.parked:
                self.parked.discard(pending.uid)
                self.resources.cache.end_lease(pending.uid)
                self.admit_limit -= 1

        adder: PrefillAdder = self.resources.prefill(
            self.decode_manager.running_reqs,
            self.decode_manager.inflight_tokens,
            prefill_budget,
            growth=self.growth,
            physical_tile=wave.tile_tokens if wave else prefill_budget,
            chunk_token_limit=chunk_token_limit,
            incremental_window_prefill=incremental_window_prefill,
            wave=wave,
        )
        if wave and len(self.pending_list) == 1 and self.pending_list[0].mm_input is None:
            adder.loan = wave.loan
        reqs: list[Req] = []
        admitted: set[int] = set()
        chunked_list: list[PendingReq] = []
        prompt_admissions: list[tuple[int, int, int]] = []
        # Snapshot here, before the forward's complete_one() advances cached_len: the tokens
        # forwarded this batch (extend_len) and the prefix-cache hit. SGLang counts the hit
        # once at admission, so continuation chunks (already-chunked reqs) contribute 0.
        log_new_tokens = 0
        log_cached_tokens = 0
        starts = parks = 0
        for pending_req in self.pending_list:
            if pending_req.uid in self.deferred_uids:
                continue
            if allowed_uids is not None and pending_req.uid not in allowed_uids:
                break
            if max_reqs is not None and len(reqs) >= max_reqs:
                break
            if (pending_req.chunked_req is None and self.admit_before is not None
                    and pending_req.arrival >= self.admit_before):
                break
            ahead = (pending_req.chunked_req is None and self.admit_limit is not None
                     and starts >= self.admit_limit)
            if ahead and not self._may_park(parks):
                break
            is_continuation = pending_req.chunked_req is not None
            req = adder.try_admit(pending_req, park=ahead)
            if (req is None and self.admit_limit is None and not is_continuation
                    and self._may_park(parks)):
                # A parked prompt leaves before the resident requests need their growth.
                growth, adder.growth = adder.growth, None
                req = adder.try_admit(pending_req, park=True)
                adder.growth, ahead = growth, req is not None
            self.short = req is None and adder.token_budget > 0 and not ahead
            if isinstance(req, Transfer):
                if req is Transfer.NO_ROOM:
                    break
                continue
            if req:
                admitted.add(id(pending_req))
                pending_req.chunked_req = None
                if isinstance(req, ChunkedReq):
                    pending_req.chunked_req = req
                    chunked_list.append(pending_req)
                reqs.append(req)
                starts += not is_continuation and not ahead
                if ahead:
                    parks += 1
                    self.parked.add(req.uid)
                redo = pending_req.paused is not None or pending_req.readmitted
                first = not is_continuation and not redo
                if first:
                    # Record the COMPLETE prompt length and the prefix-cache hit on the
                    # first chunk. The scheduler publishes them only after preparation
                    # succeeds; continuation chunks and resumed requests never publish them.
                    prompt_admissions.append(
                        (req.uid, pending_req.input_len, req.cache_handle.cached_len)
                    )
                log_new_tokens += req.extend_len
                if first:
                    log_cached_tokens += req.cache_handle.cached_len
                elif redo:
                    self.recomputed_tokens += max(
                        0, min(req.device_len, pending_req.recompute_until) - req.cached_len)
                if pending_req.paused_since is not None and not is_continuation:
                    self.recompute_wait_ms += (
                        time.monotonic() - pending_req.paused_since) * 1e3
                    pending_req.paused_since = None
            else:
                if (not ahead and self.empty and adder.growth is None
                        and pending_req.chunked_req is None
                        and not self.resources.cache.copies_due):
                    # It failed at its minimum while nothing else held memory, not even a copy
                    # this pass started: it cannot start at all (a prompt refused a park can).
                    self.blocked_head = pending_req
                break  # We cannot add more requests
        self.stalled, self.growth = adder.stalled, adder.growth
        if self.admit_limit is not None:
            self.admit_limit -= starts
        if adder.park_tried:
            self.park = 0
        if len(reqs) == 0:
            return None
        self.pending_list = chunked_list + [
            p for p in self.pending_list if id(p) not in admitted]
        batch = Batch(reqs=reqs, decode_size=0)
        batch.log_new_tokens = log_new_tokens
        batch.log_cached_tokens = log_cached_tokens
        batch.prompt_admissions = prompt_admissions
        return batch

    def abort_req(self, uid: int) -> Req | None:
        for i, req in enumerate(self.pending_list):
            if req.uid == uid:
                self.pending_list.pop(i)
                if req.chunked_req is None:
                    self.resources.finish(uid)
                if self.blocked_head is req:
                    self.blocked_head = None
                return req.chunked_req
        return None

    @property
    def runnable(self) -> bool:
        return len(self.pending_list) > 0
