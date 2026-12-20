"""Admission behavior through public cache state, without expert weights."""
import pytest
import torch

from bigrabbit.moe.offload_cache import OffloadMoeCache


@pytest.fixture
def cuda_device():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return torch.device("cuda", torch.cuda.current_device())


def cpu_list(value):
    return torch.as_tensor(value).detach().cpu().tolist()


def seed_cache(device, multiple_pools, capacity=19):
    pools = (0, 0, 0, 1) if multiple_pools else (0, 0, 0)
    cache = OffloadMoeCache(len(pools), 16, capacity + (16 if multiple_pools else 0),
                           device, pool_of_layer=pools, decode_target="gpu", quant_format="bf16",
                           moe_layer_ids=tuple(range(len(pools))), model_layers=len(pools))
    assert cpu_list(cache.pool_sizes) == ([capacity, 16] if multiple_pools else [capacity])
    if multiple_pools:
        cache.ensure_decode_experts(3, torch.arange(16, dtype=torch.int32, device=device))
    cache.ensure_decode_experts(1, torch.arange(16, dtype=torch.int32, device=device))
    cache.ensure_decode_experts(0, torch.arange(capacity - 16, dtype=torch.int32, device=device))
    mapping = cpu_list(cache.slot_for_id)
    assert all(slot >= 0 for slot in mapping[1])
    assert all(slot >= 0 for slot in mapping[0][:capacity - 16])
    assert all(slot == -1 for slot in mapping[0][capacity - 16:])
    return cache


def state(cache):
    count = int(torch.as_tensor(cache.num_indices).item())
    sources = cpu_list(cache.src_indices.reshape(-1)[:count])
    slots = cpu_list(cache.evict_slots.reshape(-1)[:count])
    return {
        "mapping": cpu_list(cache.slot_for_id),
        "occupants": cpu_list(cache.id_of_slot),
        "plan": sorted(zip(sources, slots)),
        "count": count,
    }


def assert_routes_and_mapping(cache, original, rewritten, layer=0):
    before = original.cpu()
    after = rewritten.cpu()
    mapping = cache.slot_for_id.detach().cpu()
    inactive = before == -1
    assert torch.equal(after[inactive], before[inactive])
    assert torch.equal(after[~inactive], mapping[layer, before[~inactive]])
    offsets = cpu_list(cache.pool_offsets)
    pools = cpu_list(cache.pool_of_layer)
    sizes = cpu_list(cache.pool_sizes)
    occupants = cpu_list(cache.id_of_slot)
    expected = [-1] * len(occupants)
    for layer_id, row in enumerate(mapping.tolist()):
        pool = pools[layer_id]
        for expert, slot in enumerate(row):
            if slot == -1:
                continue
            assert 0 <= slot < sizes[pool]
            global_slot = offsets[pool] + slot
            assert expected[global_slot] == -1
            expected[global_slot] = layer_id * 16 + expert
    assert occupants == expected


def expected_victims(initial, strategy, count):
    candidates = []
    for layer in (0, 1):
        for expert, slot in enumerate(initial["mapping"][layer]):
            if slot >= 0:
                priority = int(layer != (1 if strategy == "lru" else 0))
                candidates.append((priority, slot, layer, expert))
    candidates.sort()
    return {(layer, expert) for _, _, layer, expert in candidates[:count]}


def removed(initial, final):
    return {(layer, expert)
            for layer, row in enumerate(initial["mapping"])
            for expert, slot in enumerate(row)
            if slot >= 0 and final["mapping"][layer][expert] == -1}


@pytest.mark.parametrize("multiple_pools", [False, True])
@pytest.mark.parametrize("capacity", [18, 19])
@pytest.mark.parametrize("active,strategy", [
    ([3, 4, 5, 6, 7, 8], "lru"),
    ([3, 4, 5, 6, 7, 8, 9, 10], "distance"),
    ([3, 4, 5, 6, 3, 4, 5, 6], "distance"),
])
def test_real_route_count_controls_policy_and_padding_does_not(active, strategy, capacity, multiple_pools, cuda_device):
    plain = seed_cache(cuda_device, multiple_pools, capacity)
    padded = seed_cache(cuda_device, multiple_pools, capacity)
    initial = state(plain)
    assert state(padded) == initial
    routes = torch.tensor(active, dtype=torch.int32, device=cuda_device).reshape(-1, 2)
    padded_routes = torch.cat((routes, torch.full((2, 2), -1, dtype=torch.int32, device=cuda_device)))
    original_plain = routes.clone()
    original_padded = padded_routes.clone()
    plain.ensure_decode_experts(0, routes)
    padded.ensure_decode_experts(0, padded_routes)
    assert_routes_and_mapping(plain, original_plain, routes)
    assert_routes_and_mapping(padded, original_padded, padded_routes)
    actual = state(plain)
    assert state(padded) == actual
    count = len(set(active))
    assert actual["count"] == count
    assert removed(initial, actual) == expected_victims(initial, strategy, count)
    assert {expert for expert, _ in actual["plan"]} == set(active)
    if multiple_pools:
        assert actual["mapping"][3] == initial["mapping"][3]


@pytest.mark.parametrize("multiple_pools", [False, True])
def test_cuda_graph_replay_uses_changing_active_route_count(multiple_pools, cuda_device):
    # Warm up only public operations on a separate cache before capture.
    warm = seed_cache(cuda_device, multiple_pools)
    warm_routes = torch.tensor([[3, 4], [5, 6], [7, 8], [-1, -1], [-1, -1]], dtype=torch.int32, device=cuda_device)
    warm.ensure_decode_experts(0, warm_routes)
    torch.cuda.synchronize(cuda_device)

    eager_plain = seed_cache(cuda_device, multiple_pools)
    eager_padded = seed_cache(cuda_device, multiple_pools)
    replayed = seed_cache(cuda_device, multiple_pools)
    initial = state(replayed)
    buffer = torch.full((5, 2), -1, dtype=torch.int32, device=cuda_device)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize(cuda_device)
    with torch.cuda.graph(graph):
        replayed.ensure_decode_experts(0, buffer)

    steps = ([3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 9, 10, 11, 12], [13, 14])
    for step, active in enumerate(steps):
        plain = torch.tensor(active, dtype=torch.int32, device=cuda_device).reshape(-1, 2)
        padded = torch.full_like(buffer, -1)
        padded[:plain.shape[0]].copy_(plain)
        original_plain, original_padded = plain.clone(), padded.clone()
        buffer.copy_(padded)
        eager_plain.ensure_decode_experts(0, plain)
        eager_padded.ensure_decode_experts(0, padded)
        graph.replay()
        torch.cuda.synchronize(cuda_device)
        assert_routes_and_mapping(eager_plain, original_plain, plain)
        assert_routes_and_mapping(eager_padded, original_padded, padded)
        assert_routes_and_mapping(replayed, original_padded, buffer)
        result = state(replayed)
        assert result == state(eager_plain) == state(eager_padded)
        if step == 0:
            assert removed(initial, result) == expected_victims(initial, "lru", 6)
        if step == 1:
            assert all(slot == -1 for slot in result["mapping"][0][:3])


@pytest.mark.parametrize("multiple_pools", [False, True])
def test_reset_clears_mapping_and_allows_fresh_admission(multiple_pools, cuda_device):
    cache = seed_cache(cuda_device, multiple_pools)
    cache.reset()
    assert torch.all(cache.slot_for_id == -1).item()
    assert torch.all(cache.id_of_slot == -1).item()
    routes = torch.tensor([[4, 7], [-1, -1]], dtype=torch.int32, device=cuda_device)
    original = routes.clone()
    cache.ensure_decode_experts(0, routes)
    assert_routes_and_mapping(cache, original, routes)
    assert state(cache)["count"] == 2
