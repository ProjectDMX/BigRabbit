"""Public cache invariants independent of baseline or implementation counters."""

import argparse
import json
import random

import torch

def observe(cache):
    owners = cache.id_of_slot.cpu().tolist()
    mapping = cache.slot_for_id.cpu().tolist()
    for slot, owner in enumerate(owners):
        if owner >= 0:
            assert mapping[owner // 8][owner % 8] == slot
    for layer, row in enumerate(mapping):
        for expert, slot in enumerate(row):
            if slot >= 0:
                assert owners[slot] == layer * 8 + expert
    for name in ("gate_up", "down"):
        values = cache.pool_caches[0][name].reshape(len(owners), -1).cpu()
        for slot, owner in enumerate(owners):
            if owner >= 0:
                assert values[slot, 0] == owner + 1 and values[slot, -1] == owner + 1, (name, slot, owner)
    return {"owners": owners, "mapping": mapping}



def make_cache(policy, cap):
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    cache = OffloadMoeCache(num_layers=3, num_experts=8, cache_size=8,
                           device=torch.device("cuda:0"), cache_policy=policy,
                           decode_target="hybrid", quant_format="bf16", hybrid_max_fetch=cap,
                           moe_layer_ids=tuple(range(3)), model_layers=3)
    banks = {"gate_up": [], "down": []}
    for layer in range(3):
        for name, shape in (("gate_up", (64, 64)), ("down", (64, 32))):
            value = torch.empty((8, *shape), dtype=torch.bfloat16, pin_memory=True)
            value.copy_((torch.arange(8) + layer * 8 + 1)[:, None, None])
            banks[name].append(value)
    cache.set_bank_sources(banks)
    return cache, banks


def step(cache, selected):
    records = []
    for layer, chosen in enumerate(selected):
        ids = torch.tensor([chosen], device="cuda:0", dtype=torch.int32)
        weights = torch.full(ids.shape, 1 / len(chosen), device=ids.device)
        routes = cache.ensure_experts_hybrid(layer, ids, weights)
        count = int(cache.num_indices[0])
        fetched = (cache.src_indices[:count].cpu().tolist(), cache.evict_slots[:count].cpu().tolist())
        cache.copy_missing()
        cache.copy_admitted(layer)
        torch.cuda.synchronize()
        admitted = int(cache.admit_num[layer])
        records.append({"routes": [x.cpu().tolist() for x in
                                   (routes.gpu_slots, routes.gpu_w, routes.cpu_ids)],
                        "fetched": fetched,
                        "admitted": (cache.admit_src[layer, :admitted].cpu().tolist(),
                                     cache.admit_slots[layer, :admitted].cpu().tolist()),
                        "owners": cache.id_of_slot.cpu().tolist(),
                        "mapping": cache.slot_for_id.cpu().tolist()})
    cache.join_admissions()
    torch.cuda.synchronize()
    return records


def recurrence():
    selected = [[-1, -1, -1], [0, 1, 2], [-1, -1, -1]]
    for occupied in (False, True):
        cache, sources = make_cache("lrfu", 1)
        if occupied:
            cache.materialize_layer(0)
            cache.copy_missing()
            cache.join_admissions()
            torch.cuda.synchronize()
            assert observe(cache)["owners"] == list(range(8))
        first = step(cache, selected)[1]
        assert len(first["fetched"][0]) == 1 and first["admitted"] == ([], []), \
            ("first use was admitted", occupied, first)
        cache.reset_stats()
        repeated = step(cache, selected)[1]
        assert len(repeated["fetched"][0]) == 1 and len(repeated["admitted"][0]) == 1, \
            ("recurring CPU use was not admitted", occupied, repeated)
        observe(cache)
        cache.reset()
        assert step(cache, selected)[1]["admitted"] == ([], []), "reset retained recurrence"
    cache, sources = make_cache("lrfu", 0)
    first = step(cache, selected)[1]
    assert first["fetched"] == ([], []) and first["admitted"] == ([], [])
    repeated = step(cache, selected)[1]
    assert repeated["fetched"] == ([], []) and repeated["admitted"][0] == [0, 1, 2]
    observe(cache)
    cache, sources = make_cache("lrfu", 0)
    step(cache, selected)
    for _ in range(17):
        cache.join_admissions()
    assert step(cache, selected)[1]["admitted"][0] == [0, 1, 2], "join-only calls aged recurrence"
    cache, sources = make_cache("lrfu", 0)
    cache.materialize_layer(0)
    cache.copy_missing()
    cache.join_admissions()
    one = [[-1], [0], [-1]]
    assert step(cache, one)[1]["admitted"] == ([], [])
    resident = torch.arange(8, dtype=torch.int32, device="cuda:0").reshape(1, 8)
    cache.count_decode_routes(0, resident, record_use=True)
    cache.join_admissions()
    current = step(cache, one)[1]
    assert current["admitted"] == ([0], [0]), "occupied comparison omitted the current use"
    observe(cache)
    for age in (16, 17):
        cache, sources = make_cache("lrfu", 0)
        assert step(cache, selected)[1]["admitted"] == ([], [])
        for _ in range(age - 1):
            step(cache, [[7, -1, -1], [-1, -1, -1], [-1, -1, -1]])
        boundary = step(cache, selected)[1]
        assert boundary["fetched"] == ([], [])
        expected = [0, 1, 2] if age == 16 else []
        assert boundary["admitted"][0] == expected, ("recurrence boundary", age, boundary)
        if age == 16:
            assert boundary["admitted"][1] == [1, 2, 3], "empty slots did not precede the resident"
        observe(cache)
    for record_use in (False, True):
        cache, sources = make_cache("lrfu", 0)
        for layer, chosen in enumerate(selected):
            ids = torch.tensor([chosen], dtype=torch.int32, device="cuda:0").repeat(32, 1)
            cache.count_decode_routes(layer, ids, record_use=record_use)
        cache.join_admissions()
        assert step(cache, selected)[1]["admitted"] == ([], []), \
            "resident/draft route counting incorrectly granted hybrid recurrence"
        repeated = step(cache, selected)[1]
        assert repeated["admitted"][0] == [0, 1, 2]
        observe(cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=["lru", "lrfu"], default="lrfu")
    parser.add_argument("--fetch-cap", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=48)
    args = parser.parse_args()
    first, first_sources = make_cache(args.policy, args.fetch_cap)
    second, second_sources = make_cache(args.policy, args.fetch_cap)
    generator = random.Random(111)
    sequence = [[generator.sample(range(8), 2) for _ in range(3)] for _ in range(args.rounds)]
    reference = []
    for round_id, selected in enumerate(sequence):
        first_records = step(first, selected)
        second_records = step(second, selected)
        assert first_records == second_records, ("reset_stats changed decisions", round_id)
        reference.append(first_records)
        if round_id % 3 == 1:
            first.reset_stats()
    first.reset()
    assert torch.all(first.slot_for_id == -1) and torch.all(first.id_of_slot == -1)
    for round_id, selected in enumerate(sequence):
        actual = step(first, selected)
        assert actual == reference[round_id], ("reset retained decision history", round_id)
    if args.policy == "lrfu":
        recurrence()
    print(json.dumps({"passed": True, "policy": args.policy, "rounds": args.rounds,
                      "fetch_cap": args.fetch_cap,
                      "properties": ["reset_stats preserves decisions", "reset clears history"] +
                      (["first use never admits", "repeat CPU use", "16/17 recurrence boundary",
                        "resident/draft counting grants no hybrid recurrence", "empty slots first"]
                       if args.policy == "lrfu" else [])}))


if __name__ == "__main__":
    main()
