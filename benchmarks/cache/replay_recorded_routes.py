"""Replay recorded logical routes through public cache APIs; not a speed test."""

import argparse
import json

import numpy as np
import torch

from recorded_routes import load_trace
from route_opt import opt_counts


def check_residents(cache, pools, experts):
    owners = cache.id_of_slot.cpu().numpy()
    mapping = cache.slot_for_id.cpu().numpy()
    offset = 0
    for pool, banks in enumerate(cache.pool_caches):
        size = banks["gate_up"].shape[0]
        local = owners[offset : offset + size]
        valid = local >= 0
        selected = local[valid]
        slots = np.flatnonzero(valid)
        if not np.array_equal(mapping[selected // experts, selected % experts], slots):
            raise AssertionError("resident owner/map disagreement")
        for layer in np.flatnonzero(np.asarray(pools) == pool):
            active = mapping[layer] >= 0
            if not np.array_equal(local[mapping[layer, active]], layer * experts + np.flatnonzero(active)):
                raise AssertionError("expert map points at a different owner")
        for name in ("gate_up", "down"):
            values = banks[name].reshape(size, -1)
            marker = torch.stack((values[:, 0], values[:, -1]), dim=-1).float().cpu().numpy()[valid]
            expected = np.stack((selected % 128 + 1, selected // 128 + 1), axis=-1)
            if not np.array_equal(marker, expected):
                raise AssertionError("resident payload was not fully copied before round completion")
        offset += size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("--output", required=True)
    parser.add_argument("--policy", choices=["lru", "lrfu"], required=True)
    parser.add_argument("--layers", type=int, default=48)
    parser.add_argument("--experts", type=int, default=512)
    parser.add_argument("--capacity", type=int, default=9000)
    parser.add_argument("--max-fetch", type=int)
    parser.add_argument("--pools", type=int, nargs="+")
    parser.add_argument("--costs", type=float, nargs=4, default=[216.3, 49.0, 6.5, 76.5])
    parser.add_argument("--first", type=int)
    parser.add_argument("--last", type=int)
    parser.add_argument("--cohorts")
    parser.add_argument("--cohort-key")
    parser.add_argument("--warmup-rounds", type=int, default=128)
    parser.add_argument("--exclude-tail", type=int, default=2)
    args = parser.parse_args()
    cohort = None
    if args.cohorts:
        with open(args.cohorts) as stream:
            cohorts = [json.loads(line) for line in stream]
        cohort = next(item for item in cohorts if item["name"] == args.cohort_key)
    data = load_trace(args.trace, args.layers, args.experts, args.first, args.last, cohort,
                      args.warmup_rounds, args.exclude_tail)
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    pools = tuple(args.pools or [0] * args.layers)
    assert len(pools) == args.layers
    device = torch.device("cuda:0")
    max_fetch = args.experts if args.max_fetch is None else args.max_fetch
    cache = OffloadMoeCache(num_layers=args.layers, num_experts=args.experts,
                           cache_size=args.capacity, device=device, cache_policy=args.policy,
                           decode_target="hybrid", quant_format="bf16", hybrid_max_fetch=max_fetch,
                           hybrid_costs=tuple(args.costs), pool_of_layer=pools,
                           moe_layer_ids=tuple(range(args.layers)), model_layers=args.layers)
    sources = {"gate_up": [], "down": []}
    for layer in range(args.layers):
        owner = torch.arange(args.experts) + layer * args.experts
        for name, shape in (("gate_up", (16, 16)), ("down", (16, 8))):
            bank = torch.full((args.experts, *shape), -5, dtype=torch.bfloat16, pin_memory=True)
            flat = bank.reshape(args.experts, -1)
            flat[:, 0] = owner % 128 + 1
            flat[:, -1] = owner // 128 + 1
            sources[name].append(bank)
    cache.set_bank_sources(sources)
    sizes = tuple(bank["gate_up"].shape[0] for bank in cache.pool_caches)
    calls = [(int(header[1]), raw) for header, raw in zip(data["headers"], data["ids"])]
    opt = opt_counts(calls, args.experts, pools, sizes)
    last_hybrid = np.full((args.layers, args.experts), -1, dtype=np.int64)
    totals = {name: 0 for name in ("selected", "gpu_supplied", "cpu_supplied", "misses", "fetched", "admitted",
                                   "recorded_misses", "recorded_fetched", "recorded_admitted", "opt_misses", "opt_loads")}
    with open(args.output, "w") as output:
        output.write(json.dumps({"kind": "contract", "policy": args.policy, "capacity": args.capacity,
                                 "admission_rule": "prior16_current_count" if args.policy == "lrfu" else None,
                                 "trace": args.trace, "cohort_key": args.cohort_key,
                                 "first_record_index": data["first_index"],
                                 "last_record_index_exclusive": data["first_index"] + len(data["headers"]),
                                 "pools": pools, "pool_sizes": sizes, "max_fetch": max_fetch, "costs": args.costs,
                                 "boundary": data["boundary"], "measured_rounds": data["rounds"] - data["measure_round"],
                                 "opt_semantics": "future-known bypass after readers finish; no unrequested prefetch; relaxed in-flight pins/admission budget",
                                 "opt_load_semantics": "loads of the miss-optimal relaxed schedule; signed H2D gaps are diagnostics, not a transfer lower bound",
                                 "recorded_semantics": "original-run observations, not expected replay plans under revised LRFU",
                                 "comparison": "all start empty; signed measured-window gaps follow the common warmup, not identical warmed cache states",
                                 "selected_semantics": "distinct logical experts supplied by GPU or CPU per layer-call",
                                 "scope": "decode-route-only counterfactual; synthetic bf16 movement payload; no speed claim"}) + "\n")
        for round_id in range(data["rounds"]):
            counts = {name: 0 for name in totals}
            start = round_id * args.layers
            for index in range(start, start + args.layers):
                header, raw = data["headers"][index], data["ids"][index]
                layer, topk = int(header[1]), int(header[7])
                original = raw.reshape(-1, topk)
                selected = np.unique(raw[raw >= 0])
                if args.policy == "lrfu":
                    mapping = cache.slot_for_id[layer].cpu().numpy()
                    missing_ids = selected[mapping[selected] < 0]
                    prior = last_hybrid[layer, missing_ids]
                    recurring = missing_ids[(prior >= 0) & (round_id - prior <= 16)]
                ids = torch.from_numpy(original.copy()).to(device)
                weights = (ids >= 0).float() / topk
                result = cache.ensure_experts_hybrid(layer, ids, weights)
                missing, fetched, admitted = (int(x) for x in
                                               (cache.num_missing_full[0], cache.num_indices[0], cache.admit_num[layer]))
                gpu_slots, gpu_w, cpu_ids = (x.cpu().numpy() for x in
                                             (result.gpu_slots, result.gpu_w, result.cpu_ids))
                gpu = gpu_w > 0
                cpu = cpu_ids >= 0
                if not np.array_equal(cpu_ids[cpu], original[cpu]) or np.any(gpu & cpu):
                    raise AssertionError("public CPU/GPU route conservation failed")
                if not np.array_equal(gpu | cpu, original >= 0):
                    raise AssertionError("an active recorded expert was lost")
                if np.intersect1d(original[gpu], cpu_ids[cpu]).size:
                    raise AssertionError("one selected expert was inconsistently split between GPU and CPU")
                if (np.any(gpu_slots[~gpu] != -1) or np.any(cpu_ids[~cpu] != -1)
                        or np.any(gpu_w[~gpu] != 0) or np.any(gpu_w[gpu] != np.float32(1 / topk))):
                    raise AssertionError("inactive routes or GPU weights violate the public contract")
                fetched_ids = cache.src_indices[:fetched].cpu().numpy()
                admitted_ids = cache.admit_src[layer, :admitted].cpu().numpy()
                if len(np.unique(fetched_ids)) != fetched or len(np.unique(admitted_ids)) != admitted:
                    raise AssertionError("movement plans contain duplicate experts")
                if args.policy == "lrfu":
                    candidates = np.setdiff1d(recurring, fetched_ids)
                    if admitted > max(len(recurring) - fetched, 0) or not np.isin(admitted_ids, candidates).all():
                        raise AssertionError("admission violated prior16 recurrence or recurring-minus-fetch cap")
                    last_hybrid[layer, selected] = round_id
                cache.copy_missing()
                positions = result.gpu_slots.long().clamp(min=0)
                markers = []
                for name in ("gate_up", "down"):
                    bank = cache.pool_caches[pools[layer]][name].reshape(sizes[pools[layer]], -1)
                    markers.append(torch.stack((bank[:, 0][positions], bank[:, -1][positions]), dim=-1))
                markers = torch.stack(markers).float().cpu().numpy()
                flat_owner = layer * args.experts + original[gpu]
                expected = np.stack((flat_owner % 128 + 1, flat_owner // 128 + 1), axis=-1)
                if any(not np.array_equal(bank_markers[gpu], expected) for bank_markers in markers):
                    raise AssertionError("GPU route read an uncopied or different expert")
                cache.copy_admitted(layer)
                counts["selected"] += len(selected)
                counts["gpu_supplied"] += len(np.unique(original[gpu]))
                counts["cpu_supplied"] += len(np.unique(cpu_ids[cpu]))
                for name, value in (("misses", missing), ("fetched", fetched), ("admitted", admitted),
                                    ("recorded_misses", header[3]), ("recorded_fetched", header[4]),
                                    ("recorded_admitted", header[5])):
                    counts[name] += int(value)
            cache.join_admissions()
            check_residents(cache, pools, args.experts)
            counts["opt_misses"] = opt["rounds"][round_id]["misses"]
            counts["opt_loads"] = opt["rounds"][round_id]["loads"]
            measured = round_id >= data["measure_round"]
            if measured:
                for name, value in counts.items():
                    totals[name] += value
            record = {"kind": "round", "round": round_id, "measured": measured, **counts,
                      "miss_gap_to_opt": counts["misses"] - counts["opt_misses"],
                      "h2d_load_gap_to_opt": counts["fetched"] + counts["admitted"] - counts["opt_loads"]}
            output.write(json.dumps(record) + "\n")
        summary = {"kind": "total", "measured_rounds": data["rounds"] - data["measure_round"], **totals,
                   "miss_gap_to_opt": totals["misses"] - totals["opt_misses"],
                   "h2d_load_gap_to_opt": totals["fetched"] + totals["admitted"] - totals["opt_loads"]}
        output.write(json.dumps(summary) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
