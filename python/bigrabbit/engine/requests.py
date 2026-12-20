"""Resource operations that bind cache entries to live request rows."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from bigrabbit.utils import div_ceil

from .admission import PrefillAdder, write_tokens
from .cache import Transfer

if TYPE_CHECKING:
    from bigrabbit.core import Req

    from .admission import PendingReq
    from .cache import CacheManager
    from .geometry import Geometry
    from .table import TableManager


@dataclass
class _Compaction:
    position: int = -1
    pending: bool = False
    from_host: bool = False


@dataclass
class RequestResources:
    cache: CacheManager
    table: TableManager
    prefill_bytes: Callable[[int, Geometry | None], int] | None = None
    _compactions: dict[int, _Compaction] = field(default_factory=dict, init=False)

    @property
    def can_park(self) -> bool:
        return self.cache.host is not None

    def prefill(self, running: set[Req], inflight_tokens: int, budget: int, *,
                growth: int | None, physical_tile: int, chunk_token_limit: int | None,
                incremental_window_prefill: bool, wave: Geometry | None) -> PrefillAdder:
        cache = self.cache
        reserved = inflight_tokens - cache.decode_reserved_tokens_for(running)
        windows = cache.decode_swa_reservation(running)
        if wave:
            windows += cache.wave_window_growth(running)
        return PrefillAdder(
            token_budget=budget, physical_tile=physical_tile, chunk_token_limit=chunk_token_limit,
            reserved_size=max(reserved, 0), reserved_swa=windows, growth=growth,
            cache_manager=cache, table_manager=self.table,
            incremental_window_prefill=incremental_window_prefill,
            wave=wave, prefill_bytes=self.prefill_bytes,
        )

    def growth(self, req: Req, pending: PendingReq | None) -> int:
        remaining = (req.remain_len if pending is None else
                     pending.input_len + pending.output_len - req.device_len)
        return self.cache.next_pages(req.device_len, remaining, req.prompt_len)

    def prepare_decode(self, running: list[Req], chunked: list[PendingReq],
                       resuming: list[Req]) -> set[int]:
        """Report GPU-ready histories, promoting deferred readers if the GPU is free."""
        active = running + [p.chunked_req for p in chunked]
        gpu = self.cache.gpu_history(active)
        self.cache.host_reader = len(active) == 1 and not gpu
        if resuming and not gpu:
            growth = sum(self.growth(r, None) for r in running)
            growth += sum(self.growth(p.chunked_req, p) for p in chunked)
            for req in sorted(resuming, key=lambda r: r.arrival):
                self.cache.promote_history(req, growth)
        self.cache.backing_up = False
        return gpu

    def reserve_decode(self, reqs: list[Req], stalled: bool = False) -> Transfer:
        if self.cache.reserve(reqs) and not stalled:
            return Transfer.READY
        return Transfer.WAIT if self.cache.backing_up else Transfer.NO_ROOM

    def compact(self, req: Req) -> bool:
        """Try packing a lone request. If it stalls again at the same position, keep
        history on the host. Failure means even this one request cannot progress."""
        plan = self._compactions.setdefault(req.uid, _Compaction())
        if req.cached_len <= plan.position or self.cache.outgrows(req.cached_len + 1):
            if not self.cache.exclusive_host or plan.from_host:
                return False
            plan.from_host = True
        plan.position, plan.pending = req.cached_len, True
        return True

    def release_paused(self, req: Req, *, keep_future: bool = False, recompute: bool = False) -> None:
        """Transfer a prefix hold before dropping the row or its last host copy."""
        if recompute:
            self.cache.hold_recompute(req)
        elif req.aborted and req in self.cache.suspended:
            self.cache.discard_paused(req)
        if req.table_idx == -1:  # an already suspended request gave up its host copy
            return
        self.cache.release_paused(req, keep_future=keep_future)
        self.table.free(req.table_idx)
        req.table_idx = -1
        self.cache.lend_due = True
        plan = self._compactions.get(req.uid)
        if plan is not None and plan.pending:
            plan.pending = False
            self.cache.drop_cached()

    def try_restore(self, req: Req, pending: PendingReq | None, growth: int | None) -> Transfer:
        ps = self.cache.page_size
        rest = 0 if pending is None else div_ceil(pending.input_len, ps) - div_ceil(req.device_len, ps)
        plan = self._compactions.get(req.uid)
        result = self.cache.restore_paused(
            req, self.table, growth, host=plan is not None and plan.from_host, rest=rest)
        if result is Transfer.COPYING:
            write_tokens(self.table, req.table_idx, 0, req.input_ids)
        return result

    def finish(self, uid: int) -> None:
        self._compactions.pop(uid, None)
        self.cache.cancel_pending(uid)
