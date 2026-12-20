"""Mapped cache capacity changes while a public hybrid round graph is reused."""

import argparse
import gc
import json
import random
from fractions import Fraction

import torch

from cache_policy_oracle import Policy, decision_record, materialize, snapshot
from cache_routes import public_stats


def split_reference(total, layers, floor):
    sizes = [floor] * len(layers)
    for _ in range(total - sum(sizes)):
        pool = min(range(len(layers)), key=lambda i: (Fraction(sizes[i], layers[i]), i))
        sizes[pool] += 1
    return sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pools", nargs="+", type=int, default=[0, 1, 0, 1, 0, 1])
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--capacity", type=int, default=48)
    parser.add_argument("--owned", type=int)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--fetch-cap", type=int, default=1)
    parser.add_argument("--prefill-overlap", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--compare")
    args = parser.parse_args()
    from bigrabbit.kvcache.runtime_pool import PhysicalBlocks, granularity
    from bigrabbit.moe.offload_cache import OffloadMoeCache
    from bigrabbit.moe.pool_policy import split_slots

    device = torch.device("cuda:0")
    layers = len(args.pools)
    pool_layers = [args.pools.count(pool) for pool in range(max(args.pools) + 1)]
    floor = args.experts * (2 if args.prefill_overlap else 1)
    owned = args.owned if args.owned is not None else floor * len(pool_layers)
    cache = OffloadMoeCache(num_layers=layers, num_experts=args.experts,
                           cache_size=args.capacity, device=device, cache_policy="lrfu",
                           decode_target="hybrid", quant_format="bf16", hybrid_max_fetch=args.fetch_cap,
                           hybrid_costs=(0, 1, 0, 1), pool_of_layer=tuple(args.pools),
                           prefill_overlap=args.prefill_overlap,
                           moe_layer_ids=tuple(range(layers)), model_layers=layers)
    banks = {"gate_up": [], "down": []}
    for layer in range(layers):
        for name, shape in (("gate_up", (64, 64)), ("down", (64, 32))):
            tensor = torch.empty((args.experts, *shape), dtype=torch.bfloat16, pin_memory=True)
            tensor.copy_((torch.arange(args.experts) + layer * args.experts + 1)[:, None, None])
            banks[name].append(tensor)
    stream = torch.cuda.Stream(device=device)
    blocks = PhysicalBlocks(granularity(device) * 16, device, stream)
    cache.set_bank_sources(banks, blocks=blocks, owned=owned)
    assert cache.owned_slots == max(owned, cache.required_slots)
    assert cache.usable_slots == cache.owned_slots
    assert cache.owned_slots <= args.capacity
    capacity_sizes = [pool["gate_up"].shape[0] for pool in cache.pool_caches]
    assert capacity_sizes == split_reference(args.capacity, pool_layers, floor)
    for count in range(floor * len(pool_layers), args.capacity + 1):
        assert list(split_slots(count, tuple(pool_layers), floor)) == split_reference(count, pool_layers, floor)
    model = Policy(layers, args.experts, capacity_sizes, args.pools, (0, 1, 0, 1))
    model.resize(split_reference(cache.usable_slots, pool_layers, floor))
    ids = [torch.zeros((args.batch, args.topk), dtype=torch.int32, device=device)
           for _ in range(layers)]
    weights = [torch.full((args.batch, args.topk), 1 / args.topk, device=device)
               for _ in range(layers)]

    def execute():
        records = []
        for layer in range(layers):
            routes = cache.ensure_experts_hybrid(layer, ids[layer], weights[layer])
            cache.copy_missing()
            record = snapshot(cache, layer, routes)
            for name in ("gate_up", "down"):
                values = cache.pool_caches[args.pools[layer]][name]
                values = values.reshape(values.shape[0], -1)
                values = torch.stack((values[:, 0], values[:, -1]), dim=-1)
                record[name] = values[routes.gpu_slots.long().clamp(min=0)].clone()
            cache.copy_admitted(layer)
            records.append(record)
        cache.join_admissions()
        return records

    generator = random.Random(111)
    sequence = [[[generator.sample(range(args.experts), args.topk) for _ in range(args.batch)]
                 for _ in range(layers)] for _ in range(args.rounds)]
    torch.cuda.current_stream(device).wait_stream(stream)
    for layer in range(layers):
        ids[layer].copy_(torch.tensor(sequence[0][layer], dtype=torch.int32))
    execute()
    torch.cuda.synchronize(device)
    cache.reset()
    for layer in range(layers):
        ids[layer].copy_(torch.tensor(sequence[0][layer], dtype=torch.int32))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = execute()
    changes = {4: ("lend", 8), 9: ("recall", 3), 14: ("lend", 13),
               20: ("recall", args.capacity), 25: ("lend", args.capacity)}
    transcript = []
    for round_id, selected in enumerate(sequence):
        if round_id in changes:
            operation, count = changes[round_id]
            before = cache.usable_slots
            actual = getattr(cache, operation)(count)
            if operation == "lend":
                assert 0 <= actual <= min(count, args.capacity - before)
                assert cache.usable_slots == before + actual
            else:
                assert 0 <= actual <= min(count, before - cache.owned_slots)
                assert cache.usable_slots == before - actual
            assert cache.owned_slots == max(owned, cache.required_slots)
            model.resize(split_reference(cache.usable_slots, pool_layers, floor))
            torch.cuda.current_stream(device).wait_stream(stream)
            torch.cuda.synchronize(device)
            assert cache.id_of_slot.cpu().tolist() == model.owners
            assert cache.slot_for_id.cpu().tolist() == model.mapping()
            print(json.dumps({"kind": "capacity", "round": round_id, "operation": operation,
                              "requested": count, "actual": actual, "usable": cache.usable_slots,
                              "owned": cache.owned_slots}), flush=True)
        for layer in range(layers):
            ids[layer].copy_(torch.tensor(selected[layer], dtype=torch.int32))
        graph.replay()
        torch.cuda.synchronize(device)
        decisions = []
        for layer, record in enumerate(captured):
            observed = materialize(record)
            model.call(layer, selected[layer], weights[layer].cpu().tolist(), observed)
            for row, chosen in enumerate(selected[layer]):
                for route, expert in enumerate(chosen):
                    if observed["routes"][1][row][route] > 0:
                        expected = layer * args.experts + expert + 1
                        for name in ("gate_up", "down"):
                            assert observed[name][row][route] == [expected, expected]
            decisions.append(decision_record(observed))
        model.finish_round()
        transcript.append({"decisions": decisions, "stats": public_stats(cache),
                           "owned": cache.owned_slots, "usable": cache.usable_slots})
    if args.output:
        torch.save(transcript, args.output)
    if args.compare:
        assert transcript == torch.load(args.compare, map_location="cpu", weights_only=True), "loan replay transcript changed"
    print(json.dumps({"passed": True, "rounds": args.rounds, "pools": args.pools,
                      "prefill_overlap": args.prefill_overlap, "graph_reused": True}), flush=True)
    del captured, graph, record
    cache = None
    gc.collect()
    torch.cuda.synchronize(device)
    blocks.close()


if __name__ == "__main__":
    main()
