"""Public contract for window-model prefill chunks."""

import pytest
import torch

from bigrabbit.core import SamplingParams
from bigrabbit.kvcache.radix_cache import CacheHandle
from bigrabbit.scheduler.llm.decode import DecodeManager
from bigrabbit.scheduler.llm.prefill import PrefillManager
from bigrabbit.engine.admission import ChunkedReq, PendingReq
from bigrabbit.engine.cache import Transfer
from bigrabbit.engine.requests import RequestResources
from bigrabbit.engine.table import TableManager


class WindowCache:
    available_size = 4096
    state_cache = False
    swa_paged = True
    page_size = 8
    sliding_window_size = 16
    swa_available_size = 4096

    def __init__(self):
        self.active_locks = 0

    def match_req(self, pending):
        return CacheHandle(0, None, torch.empty(0, dtype=torch.int32))

    def poll(self):
        pass

    def start_restore(self, req: PendingReq, handle, growth, table):
        return Transfer.READY

    def plan_captures(self, pending, handle):
        return []

    def admitted(self, pending, handle):
        pass

    def lock(self, handle):
        self.active_locks += 1

    def unlock(self, handle):
        self.active_locks -= 1

    def decode_reserved_tokens_for(self, reqs):
        return 0

    def decode_swa_reservation(self, reqs):
        return 0


def _window_manager(length):
    cache = WindowCache()
    table = TableManager(2, torch.zeros((3, 128), dtype=torch.int32))
    prompt = torch.arange(length, dtype=torch.int32)
    pending = PendingReq(42, prompt, SamplingParams(max_tokens=4))
    resources = RequestResources(cache, table)
    return PrefillManager(resources, DecodeManager(cache.page_size), [pending]), cache, table, prompt


@pytest.mark.parametrize("length,budget,chunk_limit,ends", [
    (35, 12, None, [8, 16, 24, 35]),
    (35, 24, 12, [8, 16, 24, 35]),
    (17, 8, None, [8, 16, 17]),
    (8, 8, None, [8]),
])
def test_window_prefill_segments_end_on_pages_without_shortening_prompt(length, budget, chunk_limit, ends):
    manager, cache, table, prompt = _window_manager(length)
    available = table.available_size
    start = 0
    table_idx = None
    for end in ends:
        batch = manager.schedule_next_batch(
            budget, chunk_token_limit=chunk_limit, incremental_window_prefill=True,
        )
        assert batch is not None and len(batch.reqs) == 1
        req = batch.reqs[0]
        assert req.cached_len == start
        assert req.device_len == end
        assert req.extend_len == end - start
        assert req.extend_len <= (budget if chunk_limit is None else min(budget, chunk_limit))
        torch.testing.assert_close(req.input_ids[:end], prompt[:end])
        table_idx = req.table_idx if table_idx is None else table_idx
        assert req.table_idx == table_idx
        assert table.available_size == available - 1
        if end < length:
            assert isinstance(req, ChunkedReq)
            assert end % cache.page_size == 0
            assert not req.can_decode
            assert len(manager.pending_list) == 1
            torch.testing.assert_close(manager.pending_list[0].input_ids, prompt)
            req.complete_one()
        else:
            assert not isinstance(req, ChunkedReq)
            assert req.can_decode
            assert manager.pending_list == []
        start = end


def test_subpage_budget_defers_without_leaks_and_preserves_existing_request_state():
    manager, cache, table, prompt = _window_manager(17)
    available = table.available_size
    assert manager.schedule_next_batch(7, incremental_window_prefill=True) is None
    assert table.available_size == available
    assert cache.active_locks == 0
    assert len(manager.pending_list) == 1
    assert manager.pending_list[0].chunked_req is None
    torch.testing.assert_close(manager.pending_list[0].input_ids, prompt)

    req = manager.schedule_next_batch(8, incremental_window_prefill=True).reqs[0]
    assert isinstance(req, ChunkedReq)
    req.linear_slot_idx = 5
    req.complete_one()
    table_idx = req.table_idx
    cache_handle = req.cache_handle
    occupied = table.available_size
    locks = cache.active_locks
    assert manager.schedule_next_batch(7, incremental_window_prefill=True) is None
    assert table.available_size == occupied
    assert cache.active_locks == locks
    assert req.cached_len == 8
    assert req.linear_slot_idx == 5
    assert all(c.slot is None for c in req.state_captures)

    for budget, end in ((8, 16), (1, 17)):
        req = manager.schedule_next_batch(budget, incremental_window_prefill=True).reqs[0]
        assert req.device_len == end
        assert req.table_idx == table_idx
        assert req.cache_handle is cache_handle
        assert req.linear_slot_idx == 5
        assert all(c.slot is None for c in req.state_captures)
        torch.testing.assert_close(req.input_ids[:end], prompt[:end])
        if isinstance(req, ChunkedReq):
            req.complete_one()
    assert req.can_decode
    assert manager.pending_list == []
