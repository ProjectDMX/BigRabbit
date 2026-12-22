from math import ceil

import pytest
import torch

from bigrabbit.kvcache.runtime_pool import PhysicalBlocks, Units, granularity
from bigrabbit.moe.offload_cache import OffloadMoeCache

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_recall_blocks_agrees_with_stepwise_recall():
    device = torch.device("cuda", 0)
    g = granularity(device)
    widths = [g // 64] * 2 + [3 * g // 128] * 4
    banks = {
        name: [
            torch.zeros(8, scale * w, dtype=torch.bfloat16, pin_memory=True)
            for w in widths
        ]
        for name, scale in (("gate_up", 2), ("down", 1))
    }
    step = ceil(g / (4 * max(widths)))

    def run(deficit, bulk):
        pool = PhysicalBlocks(64 * g, device, torch.cuda.current_stream(device))
        cache = OffloadMoeCache(
            num_layers=6,
            num_experts=8,
            cache_size=48,
            device=device,
            moe_layer_ids=tuple(range(6)),
            model_layers=6,
            pool_of_layer=(0, 0, 1, 1, 1, 1),
        )
        cache.set_bank_sources(banks, blocks=pool, owned=16)
        cache.lend(27, fill=False)
        assert cache.lent_slots == 27
        before = pool.spare
        if bulk:
            rounds = cache.recall_blocks(deficit)
        else:
            rounds = 0
            while pool.spare - before < deficit and cache.lent_slots:
                cache.recall(min(step, cache.lent_slots))
                rounds += 1
        state = rounds, cache.usable_slots, cache.lent_slots, pool.spare
        del cache
        pool.close()
        return state

    for deficit in (1, 3, 64):
        assert run(deficit, True) == run(deficit, False)


def test_recalled_blocks_are_reused_in_stepwise_release_order():
    device = torch.device("cuda", 0)
    g = granularity(device)
    banks = {
        name: [
            torch.zeros(4, *shape, dtype=torch.bfloat16, pin_memory=True)
            for _ in range(2)
        ]
        for name, shape in (("gate_up", (1024, 2048)), ("down", (2048, 512)))
    }

    def run(bulk):
        pool = PhysicalBlocks(24 * g, device, torch.cuda.current_stream(device))
        cache = OffloadMoeCache(
            num_layers=2,
            num_experts=4,
            cache_size=8,
            device=device,
            moe_layer_ids=(0, 1),
            model_layers=2,
            pool_of_layer=(0, 0),
        )
        cache.set_bank_sources(banks, blocks=pool, owned=4)
        cache.lend(4, fill=False)
        assert pool.spare == 0
        if bulk:
            assert cache.recall_blocks(4) == 2
        else:
            cache.recall(1)
            cache.recall(1)
        history = Units([(pool.region("history", 4 * g), 0, g, g)])
        assert pool.acquire([(history, [0, 1, 2, 3])])
        usage = {
            name: (s["idle_bytes"], s["held_bytes"])
            for name, s in pool.status()["components"].items()
        }
        del cache
        pool.close()
        return usage

    assert run(True) == run(False)
