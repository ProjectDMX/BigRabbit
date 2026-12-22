from types import SimpleNamespace

import pytest
import torch

from bigrabbit.engine.cache import CacheManager, PausedState
from bigrabbit.kvcache.prefix_store import HostSpan


@pytest.mark.parametrize("concurrent", [False, True])
def test_cache_accounting_across_prefix_locks(concurrent):
    page_size, unit_bytes, swa_bytes = 4, 128, 64
    blocks = SimpleNamespace(
        granularity=128, total_bytes=12 * 128, free=[10, 11], status=dict, held_bytes=lambda views: 0
    )
    units = SimpleNamespace(banks=[(None, 0, unit_bytes, unit_bytes)], blocks=blocks)
    storage = SimpleNamespace(units=2, rows=[swa_bytes])
    storage.spans = lambda start, count: [HostSpan(storage, i, 1) for i in range(start, start + count)]
    # Pages 2 and 7 share one host span. Page 4 uses another span in the same copy.
    backups = {
        2: HostSpan(storage, 0, 1),
        7: HostSpan(storage, 0, 1),
        4: HostSpan(storage, 1, 1),
        1: HostSpan(SimpleNamespace(units=1, rows=[swa_bytes]), 0, 1),
    }
    residency = SimpleNamespace(
        concurrent=concurrent, gpu={6, 4, 5}, page_bytes=swa_bytes, backups=backups, status=dict
    )
    manager = CacheManager(
        num_pages=8,
        page_size=page_size,
        page_table=torch.zeros((2, 32), dtype=torch.int32),
        type="radix",
        page_units=units,
        swa_pool=SimpleNamespace(residency=residency),
    )
    manager.host = SimpleNamespace(store=SimpleNamespace(used=3 * swa_bytes), status=dict)
    pages = torch.tensor([6, 2, 7, 4, 1, 5], dtype=torch.int32)
    kv = pages[:, None] * page_size + torch.arange(page_size, dtype=torch.int32)
    ids = torch.arange(kv.numel(), dtype=torch.int32)
    manager.tree.insert(ids, kv.flatten())

    def check(unlocked, gpu, active_spans, paused_spans):
        runtime = manager.status()["runtime"]
        evictable = unlocked * unit_bytes + gpu * swa_bytes
        assert runtime["evictable_bytes"] == evictable
        assert runtime["host_active_kv_bytes"] == active_spans * swa_bytes
        assert runtime["host_paused_bytes"] == paused_spans * swa_bytes
        assert runtime["host_cold_bytes"] == (3 - active_spans - paused_spans) * swa_bytes
        assert manager.ledger().request_bytes == 10 * 128 - evictable

    check(6, 3, 0, 0)
    manager.suspended[object()] = PausedState(
        node=None, window=torch.empty(0, dtype=torch.int32), start=0, copies=[storage], saved=True
    )
    check(6, 3, 0, 2)
    prefix = manager.tree.match(ids[: 2 * page_size])
    manager.lock(prefix)
    check(4, 2, 1, 1)
    full = manager.tree.match(ids)
    manager.lock(full)
    check(0, 0, 3, 0)
    manager.unlock(full)
    check(4, 2, 1, 1)
    manager.unlock(prefix)
    check(6, 3, 0, 2)
