"""Host reference for hybrid LRFU eviction/admission, including graph replay.

Fetch expert order/count is the unchanged public planner's input to this policy
oracle. Every victim, admission, route and mapping is independently predicted.
Admissions need prior hybrid use within16 forwards; counts include current use.
"""

import argparse
import json
import math
import random

import torch

from cache_routes import public_stats


def decision_record(actual):
    result = {key: actual[key] for key in ("fetch_count", "fetch_src", "fetch_slots", "admit_count",
                                          "admit_src", "admit_slots", "owners", "mapping", "routes")}
    for prefix, count in (("fetch", actual["fetch_count"]), ("admit", actual["admit_count"])):
        for suffix in ("src", "slots"):
            result[prefix + "_" + suffix] = result[prefix + "_" + suffix][:count]
    return result


class Policy:
    def __init__(self, layers, experts, sizes, pools, costs):
        self.layers, self.experts, self.sizes, self.pools = layers, experts, sizes, pools
        self.offsets = [sum(sizes[:i]) for i in range(len(sizes))]
        self.owners = [-1] * sum(sizes)
        self.usable = list(sizes)
        self.counts = torch.zeros(layers * experts, dtype=torch.float32)
        self.last_hybrid = [-1] * (layers * experts)
        self.round = 0
        self.pending = set()
        self.costs = costs

    def resize(self, usable):
        assert not self.pending
        for pool, count in enumerate(usable):
            offset = self.offsets[pool]
            for slot in range(count, self.sizes[pool]):
                self.owners[offset + slot] = -1
        self.usable = list(usable)

    def mapping(self):
        result = [[-1] * self.experts for _ in range(self.layers)]
        for pool, (offset, size) in enumerate(zip(self.offsets, self.sizes)):
            for slot, owner in enumerate(self.owners[offset : offset + size]):
                if owner >= 0:
                    result[owner // self.experts][owner % self.experts] = slot
        return result

    def call(self, layer, raw_ids, raw_weights, actual):
        pool = self.pools[layer]
        offset, size = self.offsets[pool], self.sizes[pool]
        selected = sorted({expert for row in raw_ids for expert in row if expert >= 0})
        for expert in selected:
            self.counts[layer * self.experts + expert] += 1
        owners = self.owners
        active = {layer * self.experts + expert for expert in selected}
        protected = {slot for slot in range(self.usable[pool]) if owners[offset + slot] in active}
        eligible = set(range(self.usable[pool])) - protected - {slot - offset for slot in self.pending
                                                 if offset <= slot < offset + size}
        missing = [expert for expert in selected if layer * self.experts + expert not in owners]
        recurring = {expert for expert in missing
                     if 0 <= self.last_hybrid[layer * self.experts + expert]
                     and self.round - self.last_hybrid[layer * self.experts + expert] <= 16}
        fetched = actual["fetch_src"][: actual["fetch_count"]]
        fetch_slots = actual["fetch_slots"][: actual["fetch_count"]]
        assert len(set(fetched)) == len(fetched) and set(fetched) <= set(missing)

        def victim():
            empty = [slot for slot in eligible if owners[offset + slot] < 0]
            return min(empty) if empty else min(
                eligible, key=lambda slot: (self.counts[owners[offset + slot]], slot))

        for expert, slot in zip(fetched, fetch_slots):
            assert eligible, ("fetch has no eligible slot", layer, expert)
            expected = victim()
            assert slot == expected, ("fetch victim", layer, expert, slot, expected)
            owners[offset + slot] = layer * self.experts + expert
            eligible.remove(slot)
        route_mapping = self.mapping()[layer]
        expected_slots, expected_weights, expected_cpu = [], [], []
        for ids, weights in zip(raw_ids, raw_weights):
            slots_row, weights_row, cpu_row = [], [], []
            for expert, weight in zip(ids, weights):
                gpu = expert >= 0 and route_mapping[expert] >= 0
                slots_row.append(route_mapping[expert] if gpu else -1)
                weights_row.append(weight if gpu else 0.0)
                cpu_row.append(expert if expert >= 0 and not gpu else -1)
            expected_slots.append(slots_row)
            expected_weights.append(weights_row)
            expected_cpu.append(cpu_row)
        assert actual["routes"] == [expected_slots, expected_weights, expected_cpu], ("routes", layer)
        cpu = set(missing) - set(fetched)
        remaining = sorted(recurring - set(fetched),
                           key=lambda expert: (-self.counts[layer * self.experts + expert], expert))
        c_pcie, t_pcie, c_cpu, t_cpu = self.costs
        cpu_us = c_cpu + len(cpu) * t_cpu if cpu else 0
        fetch_us = c_pcie + len(fetched) * t_pcie if fetched else 0
        limit = min(len(remaining), max(len(recurring) - len(fetched), 0), len(eligible),
                    math.floor(max(0, cpu_us - fetch_us) / t_pcie))
        expected_src, expected_slots = [], []
        for expert in remaining[:limit]:
            slot = victim()
            owner = owners[offset + slot]
            if owner >= 0 and self.counts[layer * self.experts + expert] <= self.counts[owner]:
                break
            expected_src.append(expert)
            expected_slots.append(slot)
            owners[offset + slot] = layer * self.experts + expert
            eligible.remove(slot)
            self.pending.add(offset + slot)
        count = actual["admit_count"]
        assert actual["admit_src"][:count] == expected_src, ("admission sources", layer,
                                                            actual["admit_src"][:count], expected_src)
        assert actual["admit_slots"][:count] == expected_slots, ("admission slots", layer)
        assert actual["owners"] == owners, ("owners", layer)
        assert actual["mapping"] == self.mapping(), ("mapping", layer)
        for expert in selected:
            self.last_hybrid[layer * self.experts + expert] = self.round

    def finish_round(self):
        self.pending.clear()
        self.counts *= 2 ** (-1 / 16)
        self.round += 1


def snapshot(cache, layer, routes):
    return {"fetch_count": cache.num_indices[:1].clone(),
            "fetch_src": cache.src_indices.clone(), "fetch_slots": cache.evict_slots.clone(),
            "admit_count": cache.admit_num[layer : layer + 1].clone(),
            "admit_src": cache.admit_src[layer].clone(), "admit_slots": cache.admit_slots[layer].clone(),
            "owners": cache.id_of_slot.clone(), "mapping": cache.slot_for_id.clone(),
            "routes": [value.clone() for value in (routes.gpu_slots, routes.gpu_w, routes.cpu_ids)]}


def materialize(record):
    result = {name: value.cpu().tolist() for name, value in record.items() if name != "routes"}
    result["fetch_count"] = result["fetch_count"][0]
    result["admit_count"] = result["admit_count"][0]
    result["routes"] = [value.cpu().tolist() for value in record["routes"]]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=48)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--capacity", type=int, default=16)
    parser.add_argument("--fetch-cap", type=int, default=1)
    parser.add_argument("--pools", nargs="+", type=int)
    parser.add_argument("--costs", nargs=4, type=float, default=[0, 1, 0, 1])
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--prefill-overlap", action="store_true")
    parser.add_argument("--prefill-group-size", type=int, default=0)
    parser.add_argument("--output")
    parser.add_argument("--compare")
    args = parser.parse_args()
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    device = torch.device("cuda:0")
    pools = args.pools or [0] * args.layers
    assert len(pools) == args.layers
    cache = OffloadMoeCache(num_layers=args.layers, num_experts=args.experts,
                           cache_size=args.capacity, device=device, cache_policy="lrfu",
                           decode_target="hybrid", quant_format="bf16", hybrid_max_fetch=args.fetch_cap,
                           hybrid_costs=tuple(args.costs), pool_of_layer=tuple(pools),
                           prefill_overlap=args.prefill_overlap, prefill_group_size=args.prefill_group_size,
                           moe_layer_ids=tuple(range(args.layers)), model_layers=args.layers)
    sources = {"gate_up": [], "down": []}
    for layer in range(args.layers):
        for name, shape in (("gate_up", (64, 64)), ("down", (64, 32))):
            bank = torch.empty((args.experts, *shape), dtype=torch.bfloat16, pin_memory=True)
            bank.copy_((torch.arange(args.experts) + layer * args.experts + 1)[:, None, None])
            sources[name].append(bank)
    cache.set_bank_sources(sources)
    sizes = [banks["gate_up"].shape[0] for banks in cache.pool_caches]
    model = Policy(args.layers, args.experts, sizes, pools, args.costs)
    ids = [torch.empty((args.batch, args.topk), dtype=torch.int32, device=device)
           for _ in range(args.layers)]
    weights = [torch.full((args.batch, args.topk), 1 / args.topk, device=device)
               for _ in range(args.layers)]

    def execute():
        records = []
        for layer in range(args.layers):
            routes = cache.ensure_experts_hybrid(layer, ids[layer], weights[layer])
            cache.copy_missing()
            cache.copy_admitted(layer)
            records.append(snapshot(cache, layer, routes))
        cache.join_admissions()
        return records

    generator = random.Random(111)
    sequence = [[[generator.sample(range(args.experts), args.topk) for _ in range(args.batch)]
                 for _ in range(args.layers)] for _ in range(args.rounds)]
    for round_id, selected in enumerate(sequence):
        if round_id % 7 == 0:
            selected[-1][-1][-1] = -1
    for layer in range(args.layers):
        ids[layer].copy_(torch.tensor(sequence[0][layer], dtype=torch.int32))
    execute()
    torch.cuda.synchronize(device)
    cache.reset()
    graph = None
    if args.graph:
        for layer in range(args.layers):
            ids[layer].copy_(torch.tensor(sequence[0][layer], dtype=torch.int32))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = execute()
    transcript = []
    for round_id, selected in enumerate(sequence):
        if round_id == args.rounds // 2:
            try:
                cache.rebuild(len(sizes) * args.experts - 1)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid rebuild geometry was accepted")
        for layer in range(args.layers):
            ids[layer].copy_(torch.tensor(selected[layer], dtype=torch.int32))
        if graph is None:
            records = execute()
        else:
            graph.replay()
            records = captured
        torch.cuda.synchronize(device)
        decisions = []
        for layer, record in enumerate(records):
            actual = materialize(record)
            model.call(layer, selected[layer], weights[layer].cpu().tolist(), actual)
            decisions.append(decision_record(actual))
        model.finish_round()
        transcript.append({"decisions": decisions, "stats": public_stats(cache)})
    if args.output:
        torch.save(transcript, args.output)
    if args.compare:
        assert transcript == torch.load(args.compare, map_location="cpu", weights_only=True), "public transcript changed"
    print(json.dumps({"passed": True, "rounds": args.rounds, "batch": args.batch,
                      "pools": pools, "fetch_cap": args.fetch_cap, "graph": args.graph}))


if __name__ == "__main__":
    main()
