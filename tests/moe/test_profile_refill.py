import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture
def device():
    return torch.device("cuda", torch.cuda.current_device())


@pytest.fixture
def sources():
    ids = torch.arange(1, 17, dtype=torch.bfloat16).reshape(4, 4, 1, 1)
    return {
        "gate_up": list(ids.repeat(1, 1, 32, 16).pin_memory()),
        "down": list((-ids).repeat(1, 1, 16, 16).pin_memory()),
    }


def _cache(device, size, pools):
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    return OffloadMoeCache(
        num_layers=4,
        num_experts=4,
        cache_size=size,
        device=device,
        moe_layer_ids=(0, 1, 2, 3),
        model_layers=4,
        pool_of_layer=pools,
    )


def _assert_pools(cache, sources, *residents):
    inverse = torch.full((4, 4), -1)
    for layer, expected in enumerate(residents):
        ids, _, size = cache.pool_state(layer)
        assert size == 6
        assert ids.tolist() == expected + [-1] * (size - len(expected))
        if not expected:
            continue
        gate_up, down = cache.bank_views(layer, len(expected))
        for slot, flat_id in enumerate(expected):
            source_layer, expert = divmod(flat_id, 4)
            inverse[source_layer, expert] = slot
            assert torch.equal(gate_up[slot].cpu(), sources["gate_up"][source_layer][expert])
            assert torch.equal(down[slot].cpu(), sources["down"][source_layer][expert])
    assert cache.slot_for_id.tolist() == inverse.tolist()


@pytest.mark.parametrize("length", [0, 2, 6, 8])
def test_fill_in_profile_order(device, sources, length):
    cache = _cache(device, 6, (0, 0, 0, 0))
    cache.set_bank_sources(sources)
    cache.profile = [9, 3, 15, 7, 0, 6, 8, 13][:length]
    expected = cache.profile[:6]
    assert cache.fill() == len(expected)
    _assert_pools(cache, sources, expected)


def test_refill_borrowed_slots_per_pool(device, sources):
    from bigrabbit.kvcache.runtime_pool import PhysicalBlocks

    cache = _cache(device, 12, (0, 1, 0, 1))
    blocks = PhysicalBlocks(64 << 20, device, torch.cuda.current_stream(device))
    try:
        cache.set_bank_sources(sources, blocks=blocks, owned=8)
        first = [8, 2, 9, 10, 1, 3]
        second = [15, 7, 14, 6, 4, 13]
        cache.profile = second + first
        assert cache.fill() == 8
        _assert_pools(cache, sources, first[:4], second[:4])
        assert cache.lend(2) == 2
        _assert_pools(cache, sources, first[:5], second[:5])
        assert cache.recall(2) == 2
        _assert_pools(cache, sources, first[:4], second[:4])
        cache.profile = [15, 8, 13, 2, 3, 7, 1, 14, 4, 10, 9, 6]
        assert cache.lend(2) == 2
        _assert_pools(cache, sources, first[:4] + [3], second[:4] + [13])
    finally:
        del cache
        blocks.close()
