"""Check completed routed/group prefill bytes without end-wave copyback."""

import argparse
import json

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=["lru", "lrfu"], default="lrfu")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    device = torch.device("cuda:0")
    cache = OffloadMoeCache(num_layers=4, num_experts=8, cache_size=16, device=device,
                           cache_policy=args.policy, decode_target="hybrid", quant_format="bf16",
                           prefill_overlap=True, prefill_group_size=1,
                           moe_layer_ids=tuple(range(4)), model_layers=4)
    sources = {"gate_up": [], "down": []}
    for layer in range(4):
        for name, shape in (("gate_up", (64, 64)), ("down", (64, 32))):
            bank = torch.empty((8, *shape), dtype=torch.bfloat16, pin_memory=True)
            bank.copy_((torch.arange(8) + layer * 8 + 1)[:, None, None])
            sources[name].append(bank)
    cache.set_bank_sources(sources)
    row_bytes = sum(banks[0][0].numel() * banks[0].element_size() for banks in sources.values())
    total = lambda: cache.cumulative_stats_snapshot()["prefill_h2d_bytes_total"]

    def payload(layer, selected, views=None):
        slots = cache.slot_for_id[layer, selected.long()]
        assert bool(torch.all(slots >= 0)), "copied expert is missing"
        views = views or tuple(cache.pool_caches[0][name] for name in cache.bank_schema)
        for name, bank in zip(cache.bank_schema, views):
            torch.testing.assert_close(bank[slots.long()], sources[name][layer][selected.cpu().long()],
                                       rtol=0, atol=0, check_device=False)

    copies = []
    cache.begin_prefill()
    for selected, missing in (([0, 1, 2, 3], 4), ([0, 1, 2, 3], 0), ([2, 3, 4, 5], 2)):
        before = total()
        ids = torch.tensor([selected], dtype=torch.int32, device=device)
        cache.ensure_experts(0, ids)
        assert int(cache.num_indices[0]) == missing
        cache.copy_missing()
        torch.cuda.synchronize()
        assert total() - before == missing * row_bytes, "completed routed copy bytes disagree"
        payload(0, torch.tensor(selected, dtype=torch.int32, device=device))
        copies.append({"path": "routed", "ids": selected, "rows": missing, "bytes": total() - before})
    before = total()
    cache.join_admissions()
    torch.cuda.synchronize()
    assert total() == before, "routed wave close copied payload"
    assert bool(torch.all(cache.id_of_slot == -1) and torch.all(cache.slot_for_id == -1)), "routed wave retained borrowed owners/maps"
    cache.begin_prefill()
    session = cache.open_resident_wave()
    session.begin(1)
    views = cache.wait_prefill_layer(1)
    torch.cuda.synchronize()
    assert total() - before == 8 * row_bytes, "whole-group copy bytes disagree"
    copies.append({"path": "group", "rows": 8, "bytes": total() - before})
    payload(1, torch.arange(8, dtype=torch.int32, device=device), views)
    before = total()
    cache.wait_prefill_layer(1)
    session.complete(1, next_start_layer=None)
    session.close()
    cache.join_admissions()
    torch.cuda.synchronize()
    assert total() == before, "group wait/end/close copied or double-counted payload"
    assert bool(torch.all(cache.id_of_slot == -1) and torch.all(cache.slot_for_id == -1)), "group wave retained borrowed owners/maps"
    owners = cache.id_of_slot.clone()
    cache.reset_stats()
    assert total() == 0 and torch.equal(owners, cache.id_of_slot), "reset_stats changed residency or retained bytes"
    result = {"passed": True, "policy": args.policy, "row_bytes": row_bytes, "copies": copies,
              "end_wave_copy_bytes": 0, "owners": owners.cpu().tolist()}
    with open(args.output, "w") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
