from unittest.mock import Mock

import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def make_blocks(count):
    from bigrabbit.kvcache.runtime_pool import PhysicalBlocks, granularity

    device = torch.device("cuda", torch.cuda.current_device())
    g = granularity(device)
    return device, g, PhysicalBlocks(count * g, device, torch.cuda.current_stream(device))


def test_atomic_reclaim_skips_touched_blocks_and_preserves_newest():
    from bigrabbit.kvcache.runtime_pool import Units

    _, g, blocks = make_blocks(5)

    def release_and_count(units, indices):
        spare = blocks.spare
        units.release(indices)
        return blocks.spare - spare

    try:
        stride = 3 * g // 4
        kv = Units([(blocks.region("kv", 6 * g), 0, stride, stride)])
        experts = Units([(blocks.region("experts", 2 * g), 0, g, g)])
        scratch = Units([(blocks.region("scratch", 3 * g), 0, g, g)])
        assert blocks.acquire([(kv, [0, 1, 2, 4]), (experts, [0])])
        # Both blocks crossed by row 1 are still in use by its neighbors.
        assert release_and_count(kv, [1]) == 0
        assert release_and_count(kv, [2]) == 2
        before = blocks.status()
        assert blocks.spare == 2
        assert (before["held_bytes"], before["idle_bytes"]) == (3 * g, 2 * g)
        # Row 3 reuses one idle block. Only the other can serve the three new blocks.
        plan = [(kv, [3, 6]), (experts, [1])]
        assert blocks.acquire_or_shortfall(plan) == 2
        assert blocks.status()["components"] == before["components"]
        assert release_and_count(experts, [0]) == 1
        assert blocks.acquire_or_shortfall(plan) == 1
        assert release_and_count(kv, [4, 0]) == 2
        assert blocks.acquire_or_shortfall(plan) == 0
        status = blocks.status()
        assert (status["held_bytes"], status["idle_bytes"]) == (4 * g, g)
        assert (status["map_count"], status["unmap_count"]) == (8, 0)

        # Of the two newest blocks, the one containing row 4 must remain mapped.
        assert kv.acquire([4])
        assert blocks.status()["map_count"] == 8
        assert release_and_count(kv, [3, 4, 6]) == 4
        assert release_and_count(experts, [1]) == 1
        assert blocks.status()["held_bytes"] == 0

        # Keeping rows 3 and 4 forces the same three blocks onto a third address each.
        assert blocks.acquire([(kv, [3, 4]), (scratch, [0, 1, 2])])
        status = blocks.status()
        assert (status["map_count"], status["unmap_count"]) == (11, 3)
        assert status["components"]["kv"]["unmaps"] == 2
        assert status["components"]["experts"]["unmaps"] == 1
        assert release_and_count(kv, [3, 4]) == 2
        assert release_and_count(scratch, [0, 1, 2]) == 3
    finally:
        blocks.close()


def test_claim_stops_after_four_recalls_across_two_expert_pools():
    from bigrabbit.engine.cache import CacheManager
    from bigrabbit.kvcache.runtime_pool import Units
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    # All 32 experts occupy 36 blocks. The first four pages fit in the other three.
    device, g, blocks = make_blocks(39)
    manager = experts = None
    try:
        stride = g // 2
        manager = CacheManager(
            num_pages=96, page_size=64, type="naive",
            page_table=torch.zeros((8, 4096), dtype=torch.int32, device=device),
            page_units=Units([(blocks.region("kv", 97 * stride), 0, stride, stride)]),
        )
        experts = OffloadMoeCache(
            num_layers=4, num_experts=8, cache_size=32, device=device,
            moe_layer_ids=tuple(range(4)), model_layers=4, pool_of_layer=(0, 1, 0, 1),
        )
        widths = [g // 1024, g // 512] * 2
        opts = dict(dtype=torch.bfloat16, pin_memory=True)
        experts.set_bank_sources({
            "gate_up": [torch.zeros((8, 2 * w, 128), **opts) for w in widths],
            "down": [torch.zeros((8, 128, w), **opts) for w in widths],
        }, blocks=blocks, owned=16)
        experts.profile = list(range(32))
        experts.fill()
        experts.lend(16)
        manager.experts = experts
        assert manager.claim(pages=1) is not None
        assert manager.claim(pages=3) is not None
        assert experts.lent_slots == 16

        # One narrow slot shares both blocks with its neighbor and frees neither.
        table = Mock(row_units=[])
        table.peek.return_value = 0
        assert manager.claim(pages=9, table=table) is not None
        assert 1 <= table.peek.call_count <= 2
        table.take.assert_called_once_with(0)
        status = manager.status()["runtime"]
        assert (status["expert_recalls"], status["expert_lent_slots"]) == (4, 12)
        assert status["held_bytes"] == 39 * g
    finally:
        del manager, experts
        blocks.close()
