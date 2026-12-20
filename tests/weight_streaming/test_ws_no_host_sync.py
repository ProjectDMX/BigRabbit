"""Returning and prefetching expert groups never waits on the host: no aten::item and no
cudaStreamSynchronize while a small real cache runs waves and overlapped prefill."""

import importlib.util

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from bigrabbit.distributed import set_tp_info, try_get_tp_info
from bigrabbit.moe.offload_cache import OffloadMoeCache

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and importlib.util.find_spec("bigrabbit.kernel._pinned_tensor")),
    reason="needs CUDA and the pinned tensor extension")

LAYERS, EXPERTS = 4, 64


@pytest.fixture(autouse=True)
def _tp():
    if try_get_tp_info() is None:
        set_tp_info(0, 1)


def make(*, capacity, group):
    cache = OffloadMoeCache(num_layers=LAYERS, num_experts=EXPERTS, cache_size=capacity,
                           device=torch.device("cuda"),
                           moe_layer_ids=tuple(range(LAYERS)), model_layers=LAYERS,
                           cache_policy="lrfu", decode_target="hybrid", quant_format="bf16",
                           prefill_overlap=True, prefill_group_size=group)
    cache.set_bank_sources({
        name: [torch.randn(EXPERTS, *shape).to(torch.bfloat16).pin_memory() for _ in range(LAYERS)]
        for name, shape in (("gate_up", (16, 16)), ("down", (16, 8)))
    })
    return cache


def settle(cache):
    torch.cuda.synchronize()
    cache.join_admissions()


def host_waits(cache, run):
    """Run once to warm up, then count host synchronisations in a profiled second run.
    Settling between runs stays outside the profile."""
    run()
    settle(cache)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        run()
    settle(cache)
    names = [event.name for event in prof.events()]
    return names.count("aten::item"), names.count("cudaStreamSynchronize")


def wave(cache, *, prefetch, cancel_after_prefetch=False):
    def run():
        cache.begin_prefill()
        session = cache.open_resident_wave()
        assert session.stage_count == 2
        session.begin(0)
        accepted = session.hint_next(1) if prefetch else False
        if cancel_after_prefetch:
            assert accepted
            session.cancel()
        else:
            session.complete(0, next_start_layer=session.stage(1).start_layer)
            session.begin(1)
            session.complete(1, next_start_layer=None)
            session.close()
        return accepted
    return run


def test_prefetch_promote_and_return_do_not_wait_on_the_host():
    cache = make(capacity=4 * EXPERTS, group=2)
    assert wave(cache, prefetch=True)() is True
    settle(cache)
    assert host_waits(cache, wave(cache, prefetch=True)) == (0, 0)


def test_prefetch_without_room_does_not_wait_on_the_host():
    cache = make(capacity=2 * EXPERTS, group=2)  # one two-layer stage fills the cache
    assert wave(cache, prefetch=True)() is False
    settle(cache)
    assert host_waits(cache, wave(cache, prefetch=True)) == (0, 0)


def test_cancel_after_prefetch_does_not_wait_on_the_host():
    cache = make(capacity=4 * EXPERTS, group=2)
    assert host_waits(cache, wave(cache, prefetch=True, cancel_after_prefetch=True)) == (0, 0)


def test_overlapped_prefill_layers_do_not_wait_on_the_host():
    cache = make(capacity=4 * EXPERTS, group=0)  # group size 0 is the per-layer overlap mode

    def run():
        cache.begin_prefill()
        cache.prefetch_prefill_layer(0)
        for layer in range(LAYERS):
            cache.wait_prefill_layer(layer)
            if layer + 1 < LAYERS:
                cache.prefetch_prefill_layer(layer + 1)
            cache.release_prefill_layer(layer)

    assert host_waits(cache, run) == (0, 0)
