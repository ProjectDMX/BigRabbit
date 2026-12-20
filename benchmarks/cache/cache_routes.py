"""Source-blind cache routing/state captures and a frequency eviction oracle."""

import argparse
import json
import math

import torch


def public_values(value):
    if isinstance(value, torch.Tensor):
        return value.cpu().tolist()
    if isinstance(value, dict):
        return {key: public_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [public_values(item) for item in value]
    return value


def public_stats(cache):
    return {name: public_values(getattr(cache, name)()) for name in
            ("cumulative_stats_snapshot", "decode_miss_stats_per_layer")}


def compare_artifacts(before_path, after_path, output):
    before, after = [torch.load(path, map_location="cpu", weights_only=True)
                     for path in (before_path, after_path)]
    decision_differences, stats_differences, memory_differences = [], [], []
    for index, (old, new) in enumerate(zip(before, after)):
        old_decisions = {key: value for key, value in old.items() if key not in ("stats", "allocated_bytes")}
        new_decisions = {key: value for key, value in new.items() if key not in ("stats", "allocated_bytes")}
        if old_decisions != new_decisions:
            fields = [key for key in sorted(old_decisions.keys() | new_decisions.keys())
                      if key not in old_decisions or key not in new_decisions or old_decisions[key] != new_decisions[key]]
            decision_differences.append({"record": index, "fields": fields,
                                         "before": old_decisions, "after": new_decisions})
        for field, differences in (("stats", stats_differences), ("allocated_bytes", memory_differences)):
            if old.get(field) != new.get(field):
                differences.append({"record": index, "before": old.get(field), "after": new.get(field)})
    report = {"before": str(before_path), "after": str(after_path),
              "decision_identity": len(before) == len(after) and not decision_differences,
              "record_counts": [len(before), len(after)], "decision_differences": decision_differences,
              "stats_differences": stats_differences, "allocated_bytes_differences": memory_differences,
              "gate": "Every record field except stats and allocated_bytes compares exactly; diagnostics are reported separately."}
    with open(output, "w") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({"decision_identity": report["decision_identity"], "record_counts": report["record_counts"],
                      "decision_differences": len(decision_differences), "stats_differences": len(stats_differences),
                      "memory_differences": len(memory_differences), "report": str(output)}))
    assert report["decision_identity"], "public routing, plan, error or cache state changed; see comparison report"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--compare")
    parser.add_argument("--compare-artifacts", nargs=2, metavar=("OLD", "NEW"),
                        help="CPU-only comparison of existing captures; --output writes JSON")
    parser.add_argument("--policy", choices=["lru", "lrfu"], default="lru")
    parser.add_argument("--target", choices=["gpu", "hybrid"], default="hybrid")
    parser.add_argument("--capacity", type=int, default=8)
    parser.add_argument("--fetch-cap", type=int, default=8)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--clamp", action="store_true")
    parser.add_argument("--frequency-oracle", action="store_true")
    parser.add_argument("--prefill-overlap", action="store_true")
    parser.add_argument("--prefill-group-size", type=int, default=0)
    parser.add_argument("--pools", nargs=2, type=int, default=[0, 0])
    parser.add_argument("--fill", action="store_true")
    parser.add_argument("--rebuild-capacity", type=int)
    args = parser.parse_args()
    if args.compare_artifacts:
        compare_artifacts(*args.compare_artifacts, args.output)
        return
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    device = torch.device("cuda:0")
    cache = OffloadMoeCache(num_layers=2, num_experts=8, cache_size=args.capacity,
                           device=device, cache_policy=args.policy, decode_target=args.target,
                           quant_format="bf16", hybrid_max_fetch=args.fetch_cap,
                           prefill_overlap=args.prefill_overlap, prefill_group_size=args.prefill_group_size,
                           pool_of_layer=tuple(args.pools),
                           moe_layer_ids=tuple(range(2)), model_layers=2)
    sources = {"gate_up": [], "down": []}
    for layer in range(2):
        for name, shape in (("gate_up", (64, 64)), ("down", (64, 32))):
            bank = torch.empty((8, *shape), dtype=torch.bfloat16, pin_memory=True)
            bank.copy_((torch.arange(8) + layer * 8 + 1)[:, None, None])
            sources[name].append(bank)
    cache.set_bank_sources(sources)
    history = torch.zeros(16, dtype=torch.float32)
    records = []
    if not args.prefill_overlap:
        try:
            cache.open_resident_wave()
        except RuntimeError as error:
            records.append({"kind": "group_error", "error": type(error).__name__, "message": str(error),
                            "owners": cache.id_of_slot.cpu().tolist(),
                            "mapping": cache.slot_for_id.cpu().tolist(), "stats": public_stats(cache)})
        else:
            raise AssertionError("unsupported resident group was accepted")
        cache.reset()
    if args.fill:
        filled = cache.fill()
        torch.cuda.synchronize(device)
        records.append({"kind": "fill", "rows": filled, "owners": cache.id_of_slot.cpu().tolist(),
                        "mapping": cache.slot_for_id.cpu().tolist(), "stats": public_stats(cache)})
        cache.reset()
    sequence = ([0, 1], [2, 3], [0, 1], [4, 5], [0, 1], [6, 7],
                [2, 3], [0, 1], [4, 5], [6, 7])
    if args.frequency_oracle:
        assert args.target == "hybrid" and args.policy == "lrfu" and args.fetch_cap == 8
        assert args.pools == [0, 0], "use cache_policy_oracle.py for the multipool oracle"
    for round_id, selected in enumerate(sequence):
        for layer in range(2):
            ids = torch.tensor(selected, dtype=torch.int32, device=device).expand(args.batch, -1).clone()
            if args.batch > 1 and not args.frequency_oracle:
                ids[-1, -1] = -1
            weights = torch.full(ids.shape, 0.5, dtype=torch.float32, device=device)
            original = ids.clone()
            owners_before = cache.id_of_slot.cpu().tolist()
            distinct = original.cpu().unique().tolist()
            for expert in distinct:
                if expert >= 0:
                    history[layer * 8 + expert] += 1
            routes = None
            if args.target == "hybrid":
                routes = cache.ensure_experts_hybrid(layer, ids, weights, clamp=args.clamp)
            else:
                cache.ensure_experts(layer, ids)
            count = int(cache.num_indices[0].item())
            fetched = cache.src_indices[:count].cpu().tolist()
            slots = cache.evict_slots[:count].cpu().tolist()
            if args.frequency_oracle:
                owners = owners_before[:]
                protected = {layer * 8 + expert for expert in distinct if expert >= 0}
                for source, slot in zip(fetched, slots):
                    eligible = [i for i, owner in enumerate(owners)
                                if owner < 0 or owner not in protected]
                    empty = [i for i in eligible if owners[i] < 0]
                    expected = min(empty) if empty else min(eligible, key=lambda i: (history[owners[i]], i))
                    assert slot == expected, (round_id, layer, source, slot, expected, owners)
                    owners[slot] = layer * 8 + source
                    protected.add(owners[slot])
            cache.copy_missing()
            if routes is not None:
                original_cpu = original.cpu()
                gpu_slots, gpu_w, cpu_ids = (value.cpu() for value in
                                             (routes.gpu_slots, routes.gpu_w, routes.cpu_ids))
                active = original_cpu >= 0
                cpu = cpu_ids >= 0
                gpu = active & ~cpu
                assert torch.equal(cpu_ids[cpu], original_cpu[cpu])
                assert torch.all(gpu_slots[cpu] == (0 if args.clamp else -1))
                assert torch.all(gpu_w[cpu | ~active] == 0)
                assert torch.all(cpu_ids[~active] == -1)
                assert torch.all(cpu_ids[gpu] == -1)
                assert torch.all(gpu_w[gpu] == 0.5)
                mapping = cache.slot_for_id[layer].cpu()
                assert torch.equal(gpu_slots[gpu].long(), mapping[original_cpu[gpu].long()].long())
                bank = cache.pool_caches[args.pools[layer]]["gate_up"]
                resident = bank.reshape(bank.shape[0], -1)[:, 0].cpu()
                assert torch.equal(resident[gpu_slots[gpu].long()].float(),
                                   (original_cpu[gpu] + layer * 8 + 1).float())
                route_record = [gpu_slots.tolist(), gpu_w.tolist(), cpu_ids.tolist()]
                admitted = int(cache.admit_num[layer])
                admission = [cache.admit_src[layer, :admitted].cpu().tolist(),
                             cache.admit_slots[layer, :admitted].cpu().tolist()]
                cache.copy_admitted(layer)
            else:
                route_record = ids.cpu().tolist()
                admission = None
            records.append({"round": round_id, "layer": layer, "routes": route_record,
                            "fetched": fetched, "slots": slots, "admission": admission,
                            "missing": int(cache.num_missing_full[0]) if routes is not None else None,
                            "owners": cache.id_of_slot.cpu().tolist(),
                            "mapping": cache.slot_for_id.cpu().tolist()})
        if args.target == "hybrid":
            cache.join_admissions()
        torch.cuda.synchronize(device)
        records.append({"kind": "round", "round": round_id, "stats": public_stats(cache),
                        "allocated_bytes": torch.cuda.memory_allocated(device)})
        history *= math.exp(-math.log(2) / 16)
        if round_id == 4:
            before_stats_reset = cache.slot_for_id.clone()
            cache.reset_stats()
            torch.testing.assert_close(cache.slot_for_id, before_stats_reset, rtol=0, atol=0)
            if args.rebuild_capacity is not None:
                state = [cache.id_of_slot.cpu().tolist(), cache.slot_for_id.cpu().tolist()]
                try:
                    cache.rebuild(len(set(args.pools)) * 8 - 1)
                except ValueError as error:
                    records.append({"kind": "rebuild_error", "message": str(error)})
                else:
                    raise AssertionError("invalid rebuild geometry was accepted")
                assert state == [cache.id_of_slot.cpu().tolist(), cache.slot_for_id.cpu().tolist()], \
                    "invalid rebuild tore down public state"
                assert cache.rebuild(args.rebuild_capacity) is None
                assert torch.all(cache.slot_for_id == -1) and torch.all(cache.id_of_slot == -1)
                history.zero_()
                records.append({"kind": "rebuild", "owners": cache.id_of_slot.cpu().tolist(),
                                "mapping": cache.slot_for_id.cpu().tolist(), "stats": public_stats(cache)})
    cache.reset()
    assert torch.all(cache.slot_for_id == -1)
    assert torch.all(cache.id_of_slot == -1)
    records.append({"kind": "reset", "stats": public_stats(cache)})
    torch.save(records, args.output)
    if args.compare:
        compare_artifacts(args.compare, args.output, args.output + ".comparison.json")
    print(json.dumps({"passed": True, "calls": sum("layer" in record for record in records), "policy": args.policy,
                      "target": args.target, "frequency_oracle": args.frequency_oracle}))


if __name__ == "__main__":
    main()
