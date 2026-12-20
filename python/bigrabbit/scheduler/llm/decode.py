from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from bigrabbit.core import Batch, Req


@dataclass
class DecodeManager:
    page_size: int
    running_reqs: set[Req] = field(default_factory=set)
    # Both groups sit out new batches. Only a pause must wait for earlier reads to drain.
    pausing: set[Req] = field(default_factory=set)
    deferred: set[Req] = field(default_factory=set)
    reserve_outputs: bool = True

    @property
    def held(self) -> bool:
        return bool(self.pausing or self.deferred)

    def filter_reqs(self, reqs: Iterable[Req]) -> None:
        self.running_reqs = {req for req in self.running_reqs.union(reqs)
                             if req.can_decode and req not in self.pausing and req not in self.deferred}

    def remove_req(self, req: Req) -> None:
        self.running_reqs.discard(req)
        self.pausing.discard(req)
        self.deferred.discard(req)

    def pause(self, req: Req) -> None:
        self.running_reqs.remove(req)
        self.pausing.add(req)

    def defer(self, req: Req) -> None:
        self.running_reqs.remove(req)
        self.deferred.add(req)

    def resume_deferred(self) -> list[Req]:
        resuming = list(self.deferred)
        self.running_reqs.update(resuming)
        self.deferred.clear()
        return resuming

    def drained(self, inflight: set[Req]) -> list[Req]:
        ready = self.pausing - inflight
        self.pausing.difference_update(ready)
        return sorted(ready, key=lambda r: r.arrival)

    def abort_req(self, uid: int) -> Req | None:
        for reqs in (self.running_reqs, self.pausing, self.deferred):
            for req in reqs:
                if req.uid == uid:
                    reqs.remove(req)
                    return req
        return None

    @property
    def inflight_tokens(self) -> int:
        tokens_reserved = (self.page_size - 1) * len(self.running_reqs)  # 1 page reserved
        if not self.reserve_outputs:
            return self.page_size * len(self.running_reqs)
        return sum(req.remain_len for req in self.running_reqs) + tokens_reserved

    def schedule_next_batch(self, allowed_uids: frozenset[int] | None = None) -> Batch | None:
        reqs = sorted((req for req in self.running_reqs
                       if allowed_uids is None or req.uid in allowed_uids), key=lambda req: req.uid)
        return Batch(reqs=reqs, decode_size=len(reqs)) if reqs else None

    @property
    def runnable(self) -> bool:
        return len(self.running_reqs) > 0
