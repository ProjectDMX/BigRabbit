"""Run from the repository root with bigrabbit installed and one CUDA GPU.

    CUDA_VISIBLE_DEVICES=0 python benchmarks/host/host_pause_reserve_gpu.py
"""

from types import SimpleNamespace

import torch

from bigrabbit.core import Req, SamplingParams
from bigrabbit.kvcache.radix_cache import CacheHandle
from bigrabbit.engine.cache import CacheManager, StateCapture


P = 1352448
ALIGNED_PAGE = (P + 511) // 512 * 512
S = 64547328


def views(count, widths):
    return [torch.empty((count, width), device="cuda", dtype=torch.uint8) for width in widths]


def check(tokens, holes):
    slots = 2 if tokens == 65 else 3
    pages = views(8, [131072] * 10 + [4096] * 10 + [768])
    states = views(slots, [49152] * 30 + [2097152] * 30 + [147456, 8] + [1024] * 10)
    state = SimpleNamespace(
        num_slots=slots, padding_slot=0, num_free_slots=0,
        check_page_size=lambda size: size == 64, state_views=lambda: states,
        materialize=lambda req: None,
        capture_position=lambda start, target: start + (target - start) // 64 * 64,
    )
    cm = CacheManager(
        8, 64, torch.zeros((2, 512), device="cuda", dtype=torch.int32), type="radix",
        linear_state_pool=state, swa_pool=SimpleNamespace(paged_views=lambda: pages),
        host_bytes=ALIGNED_PAGE + sum(holes) + 512 * len(holes),
    )
    req = Req(
        input_ids=torch.arange(tokens, dtype=torch.int32), table_idx=0, cached_len=0,
        output_len=4, uid=7, sampling_params=SamplingParams(), linear_slot_idx=1,
        cache_handle=CacheHandle(0, None, torch.empty(0, dtype=torch.int32)),
    )
    if tokens == 128:
        req.state_captures = [StateCapture(target=127, purpose="input", slot=2, pos=None)]
    cm.allocate_paged([req])
    cm.hold_rows(req, cm.rows[0, :128].clone())
    cm.allocate_paged([req])
    if tokens == 65:
        req.complete_one()
    reserve = cm.pause_reserve()
    assert reserve == (slots - 1) * S + 2 * ALIGNED_PAGE, reserve

    store = cm.host.store
    # Isolate the lease so consuming it leaves exactly the requested holes.
    offset = 0
    blocks = []
    for size in [ALIGNED_PAGE, *holes[:-1]]:
        blocks.append(store.alloc([size], 1))
        offset += size
        gap = store.alloc([512], 1)
        assert gap == [(offset, 512)], gap
        offset += 512
    for block in blocks:
        store.free(block)
    before = store.budget - store.used
    assert before == ALIGNED_PAGE + sum(holes), before
    leased = bool(cm.lease_park(99, ALIGNED_PAGE))
    during = store.budget - store.used
    if leased:
        cm.end_lease(99)
    after = store.budget - store.used
    print(f"tokens={tokens} holes={holes} reserve={reserve} leased={leased} free={before}/{during}/{after}")
    assert during == before - leased * ALIGNED_PAGE and after == before
    return leased


if __name__ == "__main__":
    results = [
        check(65, [S + 2 * P, 512]),
        check(65, [S + 2 * P + 512, 512]),
        check(128, [50 * P, 24 * P, 24 * P]),
        check(128, [50 * P, 48 * P, 24 * P]),
    ]
    assert results == [False, True, False, True], results
