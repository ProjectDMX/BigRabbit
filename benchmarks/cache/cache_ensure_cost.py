"""Measure GPU time for ensure_experts_hybrid across control, candidate and control runs.

Events surround ensure_experts_hybrid only. Copies and round joins remain in
the captured round, outside those intervals. Timing comparisons report the
observed control spread and never turn one noisy sample into a performance gate.
"""

import argparse
import gc
import json
import math
import os
import statistics
import time

import torch

from cache_routes import public_stats


def routes(batch, topk, padded, device):
    ids = (torch.arange(batch)[:, None] + torch.arange(topk)[None, :]) % topk
    ids = ids.to(torch.int32)
    weights = torch.arange(topk, 0, -1).float().expand(batch, -1).clone()
    weights /= weights.sum(dim=-1, keepdim=True)
    if padded and batch > 1:
        ids[-1] = -1
        weights[-1] = 0
    return ids.to(device), weights.to(device)


def run_round(cache, ids, weights, events=None, trace=False, trace_layers=4):
    records = []
    for layer in range(len(ids)):
        timed = events is not None and layer < len(events)
        if timed:
            events[layer][0].record()
        result = cache.ensure_experts_hybrid(layer, ids[layer], weights[layer])
        if timed:
            events[layer][1].record()
        if trace and layer < trace_layers:
            fetched = int(cache.num_indices[0])
            admitted = int(cache.admit_num[layer])
            records.append({"missing": int(cache.num_missing_full[0]),
                            "fetch_src": cache.src_indices[:fetched].cpu(),
                            "fetch_slots": cache.evict_slots[:fetched].cpu(),
                            "admit_src": cache.admit_src[layer, :admitted].cpu(),
                            "admit_slots": cache.admit_slots[layer, :admitted].cpu(),
                            "gpu_slots": result.gpu_slots.cpu(), "gpu_w": result.gpu_w.cpu(),
                            "cpu_ids": result.cpu_ids.cpu()})
        cache.copy_missing()
        cache.copy_admitted(layer)
    cache.join_admissions()
    if trace:
        torch.cuda.synchronize()
        return {"layers": records, "owners": cache.id_of_slot.cpu(),
                "mapping": cache.slot_for_id.cpu(), "stats": public_stats(cache),
                "allocated_bytes": torch.cuda.memory_allocated()}


def summarize(values):
    return {"min_us": min(values), "median_us": statistics.median(values), "max_us": max(values)}


def capture(args):
    from bigrabbit.kvcache.runtime_pool import PhysicalBlocks, granularity
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    device = torch.device("cuda:0")
    sources = {"gate_up": [], "down": []}
    for layer in range(args.layers):
        for name, shape in (("gate_up", (16, 16)), ("down", (16, 8))):
            bank = torch.full((args.experts, *shape), layer + 1, dtype=torch.bfloat16,
                              pin_memory=True)
            sources[name].append(bank)
    full_ids = torch.full((math.ceil(args.experts / args.topk) * args.topk,), -1, dtype=torch.int32)
    full_ids[:args.experts] = torch.arange(args.experts, dtype=torch.int32)
    full_ids = full_ids.reshape(-1, args.topk).to(device)
    cases = {}
    for usable, addressable in args.layouts:
        stream = torch.cuda.Stream(device=device)
        blocks = PhysicalBlocks(granularity(device) * 32, device, stream)
        cache = OffloadMoeCache(num_layers=args.layers, num_experts=args.experts,
                               cache_size=addressable, device=device, cache_policy=args.policy,
                               decode_target="hybrid", quant_format="bf16", hybrid_max_fetch=args.fetch_cap,
                               moe_layer_ids=tuple(range(args.layers)), model_layers=args.layers)
        cache.set_bank_sources(sources, blocks=blocks, owned=usable)
        torch.cuda.current_stream(device).wait_stream(stream)
        assert cache.usable_slots == usable and cache.owned_slots == usable

        for batch in args.batches:
            for pattern in args.patterns:
                if pattern == "padded" and batch == 1:
                    continue
                raw_ids, raw_weights = routes(batch, args.topk, pattern == "padded", device)
                ids = [raw_ids.clone() for _ in range(args.layers)]
                weights = [raw_weights.clone() for _ in range(args.layers)]

                def refill_inputs():
                    for selected, scores in zip(ids, weights):
                        selected.copy_(raw_ids)
                        scores.copy_(raw_weights)

                def prepare(state):
                    cache.reset()
                    if state == "resident":
                        for _ in range(args.topk + 1):
                            refill_inputs()
                            run_round(cache, ids, weights)
                    else:
                        first = args.layers - math.ceil(usable / args.experts)
                        assert first >= args.measured_layers, "cold preparation would populate a timed layer"
                        for layer in range(first, args.layers):
                            selected = full_ids.clone()
                            cache.ensure_experts(layer, selected)
                            cache.copy_missing()
                        cache.join_admissions()
                    torch.cuda.synchronize(device)
                    count = args.layers if state == "resident" else args.measured_layers
                    mapping = cache.slot_for_id[:count, :args.topk]
                    assert bool(torch.all(mapping >= 0 if state == "resident" else mapping == -1))
                    refill_inputs()

                for state in args.states:
                    prepare(state)
                    decision = run_round(cache, ids, weights, trace=True, trace_layers=args.layers)
                    for record in decision["layers"][:args.measured_layers]:
                        assert record["missing"] == (0 if state == "resident" else args.topk)
                        if state == "miss" and args.policy == "lrfu":
                            assert record["admit_src"].numel() == 0, "cold first-use expert was admitted"
                    prepare(state)
                    events = [(torch.cuda.Event(enable_timing=True, external=True),
                               torch.cuda.Event(enable_timing=True, external=True))
                              for _ in range(args.measured_layers)]
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        run_round(cache, ids, weights, events=events)
                    timings = [[] for _ in events]
                    loads = []
                    for sample in range(args.warmup + args.samples):
                        if state == "miss":
                            prepare(state)
                        else:
                            refill_inputs()
                        graph.replay()
                        torch.cuda.synchronize(device)
                        if sample >= args.warmup:
                            for values, (start, end) in zip(timings, events):
                                values.append(start.elapsed_time(end) * 1000)
                            loads.append({"wall_time": time.time(), "load": os.getloadavg()})
                    key = f"u{usable}_a{addressable}_b{batch}_{pattern}_{state}"
                    cases[key] = {"trace": decision, "timings_us": timings, "host_load": loads}
                    print(json.dumps({"kind": "case", "key": key, "policy": args.policy,
                                      "per_layer": [summarize(values) for values in timings],
                                      "last_host_load": loads[-1]}), flush=True)
                    del graph, events
                del prepare
                refill_inputs = None
        cache = None
        gc.collect()
        torch.cuda.synchronize(device)
        blocks.close()
    settings = {name: value for name, value in vars(args).items()
                if name not in ("output", "policy", "command")}
    torch.save({"policy": args.policy, "admission_rule": "prior16_current_count" if args.policy == "lrfu" else None,
                "settings": settings, "cases": cases,
                "device": torch.cuda.get_device_name(device), "torch": str(torch.__version__)}, args.output)


def equal(first, second):
    if isinstance(first, torch.Tensor):
        return torch.equal(first, second)
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(equal(first[k], second[k]) for k in first)
    if isinstance(first, list):
        return len(first) == len(second) and all(equal(a, b) for a, b in zip(first, second))
    return first == second


def compare(args):
    before, change, after = [torch.load(path, map_location="cpu", weights_only=True)
                             for path in (args.before, args.change, args.after)]
    assert before["policy"] == after["policy"]
    if before["policy"] == change["policy"] == "lrfu":
        assert len({item.get("admission_rule") for item in (before, change, after)}) == 1, \
            "LRFU rules differ; old captures are not same-policy identity controls"
    assert before["settings"] == change["settings"] == after["settings"]
    assert before["cases"].keys() == change["cases"].keys() == after["cases"].keys()
    identity = True
    for key, first in before["cases"].items():
        candidate, last = change["cases"][key], after["cases"][key]
        control_equal = equal(first["trace"], last["trace"])
        candidate_equal = equal(first["trace"], candidate["trace"])
        identity &= control_equal and (candidate_equal or change["policy"] != before["policy"])
        for layer, (a, b, c) in enumerate(zip(first["timings_us"], candidate["timings_us"], last["timings_us"])):
            medians = [statistics.median(values) for values in (a, b, c)]
            low, high = min(medians[0], medians[2]), max(medians[0], medians[2])
            print(json.dumps({"key": key, "layer": layer, "control_before": summarize(a),
                              "change": summarize(b), "control_after": summarize(c),
                              "change_outside_control_medians": not low <= medians[1] <= high,
                              "control_identity": control_equal, "candidate_identity": candidate_equal}), flush=True)
    if not identity:
        raise AssertionError("same-policy public plans, routes, maps, stats or allocations changed")


def layout(value):
    usable, addressable = map(int, value.split(":"))
    return usable, addressable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("capture")
    run.add_argument("--output", required=True)
    run.add_argument("--policy", choices=["lru", "lrfu"], default="lru")
    run.add_argument("--layers", type=int, default=48)
    run.add_argument("--measured-layers", type=int, default=4)
    run.add_argument("--experts", type=int, default=512)
    run.add_argument("--topk", type=int, default=10)
    run.add_argument("--fetch-cap", type=int, default=1)
    run.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64, 65, 128])
    run.add_argument("--layouts", nargs="+", type=layout,
                     default=[(512, 512), (512, 16384), (4096, 4096), (4096, 16384),
                              (9000, 9000), (9000, 16384)])
    run.add_argument("--patterns", nargs="+", choices=["distinct", "padded"], default=["distinct", "padded"])
    run.add_argument("--states", nargs="+", choices=["resident", "miss"], default=["resident", "miss"])
    run.add_argument("--samples", type=int, default=21)
    run.add_argument("--warmup", type=int, default=3)
    diff = commands.add_parser("compare")
    diff.add_argument("--before", required=True)
    diff.add_argument("--change", required=True)
    diff.add_argument("--after", required=True)
    args = parser.parse_args()
    (capture if args.command == "capture" else compare)(args)


if __name__ == "__main__":
    main()
