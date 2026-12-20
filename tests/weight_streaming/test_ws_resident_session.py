"""Resident expert sessions and overlapped prefill on a small real OffloadMoeCache."""

import importlib.util

import pytest
import torch

from bigrabbit.distributed import set_tp_info, try_get_tp_info
from bigrabbit.moe.offload_cache import OffloadMoeCache

EXPERTS = 4
CUDA_READY = torch.cuda.is_available() and importlib.util.find_spec("bigrabbit.kernel._pinned_tensor")
cuda_only = pytest.mark.skipif(not CUDA_READY, reason="needs CUDA and the pinned tensor extension")
DEVICES = ["cpu", pytest.param("cuda", marks=cuda_only)]


@pytest.fixture(autouse=True)
def _tp():
    if try_get_tp_info() is None:
        set_tp_info(0, 1)


def make(device, *, layers=4, capacity=16, group=1, overlap=True):
    cache = OffloadMoeCache(num_layers=layers, num_experts=EXPERTS, cache_size=capacity,
                           device=torch.device(device), cache_policy="lrfu", decode_target="hybrid",
                           quant_format="bf16", prefill_overlap=overlap, prefill_group_size=group,
                           moe_layer_ids=tuple(range(layers)), model_layers=layers)
    sources = {"gate_up": [], "down": []}
    for layer in range(layers):
        for name, shape in (("gate_up", (4, 4)), ("down", (4, 2))):
            bank = torch.empty((EXPERTS, *shape), dtype=torch.bfloat16, pin_memory=device == "cuda")
            bank.copy_((torch.arange(EXPERTS) + layer * EXPERTS + 1)[:, None, None])
            sources[name].append(bank)
    cache.set_bank_sources(sources)
    return cache, sources


def h2d(cache):
    return cache.cumulative_stats_snapshot()["prefill_h2d_bytes_total"]


def check_layer(cache, sources, layer):
    """Every expert of the layer maps to a slot holding its own weights."""
    views = cache.wait_prefill_layer(layer)
    raw = torch.tensor([3, 1, 0, 2], dtype=torch.int32, device=cache.slot_for_id.device)
    mapped = raw.clone()
    cache.map_prefill_experts(layer, mapped)
    assert torch.equal(mapped.long(), cache.slot_for_id[layer, raw.long()].long())
    assert bool(torch.all(mapped >= 0))
    for name, bank in zip(cache.bank_schema, views):
        assert torch.equal(bank[mapped.long()].cpu(), sources[name][layer][raw.long().cpu()])


def check_empty(cache):
    assert bool(torch.all(cache.id_of_slot == -1))
    assert bool(torch.all(cache.slot_for_id == -1))


def next_start(session, index):
    return session.stage(index + 1).start_layer if index + 1 < session.stage_count else None


def run_wave(cache, sources, *, prefetch):
    """Run every stage of a fresh session, checking each stage's layers."""
    cache.begin_prefill()
    session = cache.open_resident_wave()
    covered = []
    for index in range(session.stage_count):
        stage = session.begin(index)
        if prefetch and index + 1 < session.stage_count:
            session.hint_next(index + 1)
        for layer in range(*stage.experts):
            assert cache.has_resident_prefill_layer(layer)
            check_layer(cache, sources, layer)
            covered.append(layer)
        session.complete(index, next_start_layer=next_start(session, index))
    session.close()
    cache.join_admissions()
    check_empty(cache)
    return covered


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("group,capacity", [(1, 16), (2, 16), (2, 8), (4, 16)])
def test_multi_layer_groups_cover_every_layer_once(device, group, capacity):
    cache, sources = make(device, group=group, capacity=capacity)
    session = cache.open_resident_wave()
    stages = [session.stage(i) for i in range(session.stage_count)]
    session.close()
    assert stages[0].start_layer == 0 and stages[-1].end_layer == 4
    assert all(left.end_layer == right.start_layer for left, right in zip(stages, stages[1:]))
    assert run_wave(cache, sources, prefetch=False) == [0, 1, 2, 3]
    assert run_wave(cache, sources, prefetch=True) == [0, 1, 2, 3]


@cuda_only
def test_prefetched_stage_is_promoted_without_a_second_copy():
    cache, sources = make("cuda", group=1, capacity=16)
    cache.begin_prefill()
    session = cache.open_resident_wave()
    session.begin(0)
    check_layer(cache, sources, 0)
    assert session.hint_next(1) is True
    cache.wait_resident_copies()
    torch.cuda.synchronize()
    copied = h2d(cache)
    session.complete(0, next_start_layer=1)
    stage = session.begin(1)
    assert tuple(stage.experts) == (1, 2)
    check_layer(cache, sources, 1)
    torch.cuda.synchronize()
    assert h2d(cache) == copied, "the promoted stage was copied again"
    session.complete(1, next_start_layer=None)
    session.close()
    cache.join_admissions()
    check_empty(cache)


@pytest.mark.parametrize("device", DEVICES)
def test_prefetch_without_room_returns_false_and_leaves_mappings(device):
    # Each stage needs all 8 slots, so the next stage never fits beside the current one.
    cache, sources = make(device, group=2, capacity=8)
    cache.begin_prefill()
    session = cache.open_resident_wave()
    session.begin(0)
    owners, mapping = cache.id_of_slot.clone(), cache.slot_for_id.clone()
    assert session.hint_next(1) is False
    assert torch.equal(cache.id_of_slot, owners) and torch.equal(cache.slot_for_id, mapping)
    for layer in (0, 1):
        check_layer(cache, sources, layer)
    session.complete(0, next_start_layer=2)
    session.begin(1)
    for layer in (2, 3):
        check_layer(cache, sources, layer)
    session.complete(1, next_start_layer=None)
    session.close()
    cache.join_admissions()
    check_empty(cache)


@pytest.mark.parametrize("device", DEVICES)
def test_begin_while_another_stage_is_active_then_cancel_and_reopen(device):
    cache, sources = make(device)
    cache.begin_prefill()
    session = cache.open_resident_wave()
    session.begin(0)
    with pytest.raises(RuntimeError, match="another weight group is still active"):
        session.begin(1)
    session.cancel()
    check_empty(cache)
    assert run_wave(cache, sources, prefetch=True) == [0, 1, 2, 3]


@cuda_only
def test_complete_with_mismatched_prefetch_raises_before_returning_current():
    cache, sources = make("cuda", group=1, capacity=16)
    cache.begin_prefill()
    session = cache.open_resident_wave()
    session.begin(0)
    assert session.hint_next(1) is True
    with pytest.raises(RuntimeError):
        session.complete(0, next_start_layer=2)
    assert bool(torch.all(cache.slot_for_id[0] >= 0)), "current stage was returned before the error"
    check_layer(cache, sources, 0)
    session.cancel()
    cache.join_admissions()
    check_empty(cache)
    assert run_wave(cache, sources, prefetch=True) == [0, 1, 2, 3]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("prefetch", [False, True])
def test_cancel_mid_wave_then_reopen(device, prefetch):
    cache, sources = make(device, group=1, capacity=16)
    cache.begin_prefill()
    session = cache.open_resident_wave()
    session.begin(0)
    session.complete(0, next_start_layer=1)
    session.begin(1)
    if prefetch:
        session.hint_next(2)
    session.cancel()
    cache.join_admissions()
    check_empty(cache)
    assert not cache.has_resident_prefill_layer(1)
    assert run_wave(cache, sources, prefetch=True) == [0, 1, 2, 3]


@pytest.mark.parametrize("device", DEVICES)
def test_overlapped_prefill_layer_by_layer(device):
    # Group size 0 is the ordinary per-layer overlap mode.
    cache, sources = make(device, group=0, capacity=16)
    cache.begin_prefill()
    cache.prefetch_prefill_layer(0)
    for layer in range(4):
        check_layer(cache, sources, layer)
        current = cache.slot_for_id[layer].clone()
        if layer + 1 < 4:
            cache.prefetch_prefill_layer(layer + 1)
            assert torch.equal(cache.slot_for_id[layer], current)
        cache.release_prefill_layer(layer)
    cache.join_admissions()
    check_empty(cache)
    assert run_wave(cache, sources, prefetch=True) == [0, 1, 2, 3]


@cuda_only
def test_reset_and_rebuild_then_continue():
    cache, sources = make("cuda", group=1, capacity=16)
    run_wave(cache, sources, prefetch=True)
    cache.reset()
    assert run_wave(cache, sources, prefetch=True) == [0, 1, 2, 3]
    assert cache.rebuild(16) is None
    assert run_wave(cache, sources, prefetch=True) == [0, 1, 2, 3]


@cuda_only
def test_reset_mid_wave_then_reopen():
    cache, sources = make("cuda", group=1, capacity=16)
    cache.begin_prefill()
    session = cache.open_resident_wave()
    session.begin(0)
    session.hint_next(1)
    cache.reset()
    assert run_wave(cache, sources, prefetch=True) == [0, 1, 2, 3]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("group", [1, 0])
def test_waves_require_prefill_overlap(device, group):
    cache, _ = make(device, group=group, capacity=16, overlap=False)
    with pytest.raises(RuntimeError, match="resident expert waves require MoE prefill overlap"):
        cache.open_resident_wave()
    check_empty(cache)


@pytest.mark.parametrize("device", DEVICES)
def test_hint_next_without_an_active_stage_raises_value_error(device):
    cache, sources = make(device, group=1, capacity=16)
    cache.begin_prefill()
    session = cache.open_resident_wave()
    with pytest.raises(ValueError):
        session.hint_next(1)
    session.begin(0)
    session.complete(0, next_start_layer=1)
    with pytest.raises(ValueError):
        session.hint_next(2)
    session.cancel()
    cache.join_admissions()
    check_empty(cache)
    assert run_wave(cache, sources, prefetch=True) == [0, 1, 2, 3]
