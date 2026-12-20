"""Record public per-group wave ownership; synthetic movement, not model timing."""

import argparse
import gc
import json

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["resident", "routed", "stream"], default="resident")
    parser.add_argument("--overlap", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--no-next", action="store_true", help="Stream each layer without prefetching the next")
    parser.add_argument("--immediate-cancel", action="store_true", help="Cancel before any read, then validate a new full wave")
    parser.add_argument("--hidden-size", type=int, default=4)
    parser.add_argument("--intermediate-size", type=int, default=2)
    parser.add_argument("--policy", choices=["lru", "lrfu"], default="lru")
    parser.add_argument("--layers", type=int, default=48)
    parser.add_argument("--experts", type=int, default=512)
    parser.add_argument("--capacity", type=int, default=4400)
    parser.add_argument("--seed-rows", type=int)
    parser.add_argument("--seed-layout", choices=["spread", "packed"], default="spread")
    parser.add_argument("--group-size", type=int, default=2)
    parser.add_argument("--waves", type=int, default=1)
    parser.add_argument("--cancel-after", type=int)
    parser.add_argument("--seed-rounds", type=int, default=4)
    parser.add_argument("--pools", nargs="+", type=int)
    parser.add_argument("--owned", type=int)
    parser.add_argument("--loan", type=int, default=0)
    args = parser.parse_args()
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    device = torch.device("cuda:0")
    pools = args.pools or [0] * args.layers
    assert len(pools) == args.layers
    overlap = args.mode != "routed" if args.overlap is None else args.overlap
    cache = OffloadMoeCache(num_layers=args.layers, num_experts=args.experts, cache_size=args.capacity,
                           device=device, cache_policy=args.policy, decode_target="hybrid", quant_format="bf16",
                           hybrid_max_fetch=args.experts, prefill_overlap=overlap, prefill_group_size=args.group_size,
                           pool_of_layer=tuple(pools),
                           moe_layer_ids=tuple(range(args.layers)), model_layers=args.layers)
    sources = {"gate_up": [], "down": []}
    for layer in range(args.layers):
        owners = torch.arange(args.experts) + layer * args.experts
        for name, shape in (("gate_up", (2 * args.intermediate_size, args.hidden_size)),
                            ("down", (args.hidden_size, args.intermediate_size))):
            bank = torch.empty((args.experts, *shape), dtype=torch.bfloat16, pin_memory=True)
            bank.reshape(args.experts, -1)[:, ::2] = (owners % 128 + 1)[:, None]
            bank.reshape(args.experts, -1)[:, 1::2] = (owners // 128 + 1)[:, None]
            sources[name].append(bank)
    blocks = None
    if args.owned is not None:
        from bigrabbit.kvcache.runtime_pool import PhysicalBlocks, granularity
        from bigrabbit.moe.pool_policy import split_slots
        blocks = PhysicalBlocks(granularity(device) * 16, device, torch.cuda.Stream(device=device))
    cache.set_bank_sources(sources, layer_residency=["pinned"] * args.layers, blocks=blocks, owned=args.owned)
    if blocks is not None:
        torch.cuda.current_stream().wait_stream(blocks.stream)
    seed_rows = (args.capacity if args.owned is None else cache.usable_slots) if args.seed_rows is None else args.seed_rows
    assert 0 <= seed_rows <= (args.capacity if blocks is None else cache.usable_slots)
    assert seed_rows <= args.layers * args.experts
    counts = ([seed_rows // args.layers + (layer < seed_rows % args.layers) for layer in range(args.layers)]
              if args.seed_layout == "spread" else
              [min(args.experts, max(seed_rows - layer * args.experts, 0)) for layer in range(args.layers)])
    wanted = {layer * args.experts + expert for layer, count in enumerate(counts) for expert in range(count)}
    wanted_indices = torch.tensor(sorted(wanted), dtype=torch.int64, device=device)
    topk = min(10, args.experts)
    for round_id in range(args.seed_rounds):
        for layer in range(args.layers):
            count = counts[layer]
            ids = torch.full((max(1, (count + topk - 1) // topk), topk), -1, dtype=torch.int32, device=device)
            ids.reshape(-1)[:count] = torch.arange(count, dtype=torch.int32, device=device)
            weights = (ids >= 0).float() / topk
            cache.ensure_experts_hybrid(layer, ids, weights)
            cache.copy_missing()
            cache.copy_admitted(layer)
        cache.join_admissions()
        torch.cuda.synchronize()
        if bool(torch.all(cache.slot_for_id.reshape(-1)[wanted_indices] >= 0)):
            break
    assert set(cache.id_of_slot.cpu().tolist()) - {-1} == wanted, "decode seed did not fill requested rows"

    def snapshot():
        torch.cuda.synchronize()
        sizes = [banks["gate_up"].shape[0] for banks in cache.pool_caches]
        usable = sizes if blocks is None else list(split_slots(cache.usable_slots,
                    tuple(pools.count(pool) for pool in range(len(sizes))), args.experts * 2))
        valid_payload, offset = True, 0
        for pool, banks in enumerate(cache.pool_caches):
            owners = cache.id_of_slot[offset:offset + sizes[pool]]
            valid = owners >= 0
            valid_payload &= not bool(torch.any(valid[usable[pool]:]))
            valid[usable[pool]:] = False
            for bank in banks.values():
                rows = bank.reshape(sizes[pool], -1)[valid]
                lo, hi = (owners[valid] % 128 + 1).to(bank.dtype), (owners[valid] // 128 + 1).to(bank.dtype)
                valid_payload &= torch.equal(rows[:, ::2], lo[:, None].expand_as(rows[:, ::2]))
                valid_payload &= torch.equal(rows[:, 1::2], hi[:, None].expand_as(rows[:, 1::2]))
            offset += sizes[pool]
        return {"owners": cache.id_of_slot.cpu().tolist(), "mapping": cache.slot_for_id.cpu().tolist(),
                "usage": [value for pool in range(len(sizes))
                          for value in cache.pool_state(pools.index(pool))[1].cpu().tolist()],
                "usable_per_pool": usable, "payload_correct": valid_payload,
                "prefill_h2d_bytes": cache.cumulative_stats_snapshot()["prefill_h2d_bytes_total"]}

    def read(lo, hi):
        valid = True
        for layer in range(lo, hi):
            views = (tuple(cache.pool_caches[pools[layer]][name] for name in cache.bank_schema)
                     if args.mode == "routed" else cache.wait_prefill_layer(layer))
            if args.mode == "routed":
                ids = cache.slot_for_id[layer].to(torch.int32)
            else:
                ids = torch.arange(args.experts, dtype=torch.int32, device=device)
                cache.map_prefill_experts(layer, ids)
            valid &= bool(torch.all(ids >= 0))
            valid &= torch.equal(ids, cache.slot_for_id[layer].to(ids.dtype))
            for name, bank in zip(cache.bank_schema, views):
                valid &= torch.equal(bank[ids.long()].cpu(), sources[name][layer])
        return valid

    with open(args.output, "w") as output:
        def emit(record):
            output.write(json.dumps(record) + "\n")
            output.flush()

        emit({"kind": "contract", "settings": vars(args), "seed_rows": seed_rows,
              "seed_rounds_completed": round_id + 1,
              "scope": "synthetic deterministic decode seed; tiny bf16 movement banks; no real routing/service claim",
              "evictions": "derived owner-map differences, not an unpublished group planner",
              "row_bytes": sum(banks[0][0].numel() * banks[0].element_size() for banks in sources.values()), "payload_rows_per_layer": args.experts,
              "pool_of_layer": pools,
              "pool_sizes": [banks["gate_up"].shape[0] for banks in cache.pool_caches],
              "gpu": torch.cuda.get_device_name(device)})
        for wave in range(args.waves):
            if blocks is not None and args.loan and wave in (1, 2):
                before = snapshot()
                operation = "lend" if wave == 1 else "recall"
                actual = getattr(cache, operation)(args.loan)
                torch.cuda.current_stream().wait_stream(blocks.stream)
                emit({"kind": "capacity", "before_wave": wave, "operation": operation,
                      "requested": args.loan, "actual": actual, "before": before, "after": snapshot()})
            initial = snapshot()
            original = set(initial["owners"]) - {-1}
            ever_lost, borrowed = set(), set()
            cache.begin_prefill()
            session = cache.open_resident_wave(max_layers=args.group_size) if args.mode == "resident" else None
            stages = ([{"start": session.stage(i).start_layer, "end": session.stage(i).end_layer,
                        "experts": session.stage(i).experts} for i in range(session.stage_count)] if session else
                      [{"start": layer, "end": layer + 1, "experts": (layer, layer + 1)} for layer in range(args.layers)])
            windows = [set(range(*stage["experts"])) for stage in stages]
            if args.mode != "routed" and not args.no_next:
                windows += [set(range(*left["experts"])) | set(range(*right["experts"]))
                            for left, right in zip(stages, stages[1:])]
            footprint = sum(min(usable, max(sum(pools[layer] == pool for layer in window) for window in windows) * args.experts)
                            for pool, usable in enumerate(initial["usable_per_pool"]))
            emit({"kind": "wave", "wave": wave, "initial": initial, "footprint": footprint, "stages": stages})

            def event(action, index, call):
                before = snapshot()
                details = call()
                after = snapshot()
                changed = [slot for slot, pair in enumerate(zip(before["owners"], after["owners"])) if pair[0] != pair[1]]
                lost = original - set(after["owners"])
                new_lost = lost - ever_lost
                ever_lost.update(lost)
                borrowed.update(slot for slot in changed if initial["owners"][slot] >= 0)
                emit({"kind": "event", "wave": wave, "group": index, "action": action,
                      "before": before, "after": after, "details": details,
                      "derived_evictions": [{"slot": slot, "old": before["owners"][slot], "new": after["owners"][slot]} for slot in changed],
                      "newly_lost_original": sorted(new_lost), "currently_lost_original": len(lost),
                      "cumulative_lost_original": len(ever_lost), "borrowed_original_slots": sorted(borrowed),
                      "h2d_delta": after["prefill_h2d_bytes"] - before["prefill_h2d_bytes"]})

            for index, stage in enumerate(stages):
                def begin():
                    mapped = True
                    if session:
                        session.begin(index)
                    elif args.mode == "stream":
                        if index == 0 or args.no_next:
                            cache.prefetch_prefill_layer(index)
                    else:
                        ids = torch.full((max(1, (args.experts + topk - 1) // topk), topk), -1, dtype=torch.int32, device=device)
                        ids.reshape(-1)[:args.experts] = torch.arange(args.experts, dtype=torch.int32, device=device)
                        cache.ensure_experts(index, ids)
                        cache.copy_missing()
                        expected = cache.slot_for_id[index].to(ids.dtype)
                        mapped = torch.equal(ids.reshape(-1)[:args.experts], expected)
                        mapped &= bool(torch.all(ids.reshape(-1)[args.experts:] == -1))
                    return {**stage, "payload_correct": read(*stage["experts"]), "route_mapping_correct": mapped}
                event("begin", index, begin)
                if index + 1 < len(stages) and args.mode != "routed" and not args.no_next:
                    def hint():
                        if session:
                            accepted = session.hint_next(index + 1)
                        else:
                            cache.prefetch_prefill_layer(index + 1)
                            accepted = bool(torch.all(cache.slot_for_id[index + 1] >= 0))
                        return {"accepted": accepted, "current_payload_correct": read(*stage["experts"])}
                    event("hint", index + 1, hint)
                def ride():
                    routes = []
                    for layer in range(*stage["experts"]):
                        ids = torch.arange(topk, dtype=torch.int32, device=device).reshape(1, -1)
                        raw_ids = ids.cpu().tolist()
                        weights = torch.full(ids.shape, 1 / ids.numel(), device=device)
                        route = cache.ensure_experts_hybrid(layer, ids, weights)
                        fetched, admitted = int(cache.num_indices[0]), int(cache.admit_num[layer])
                        cache.copy_missing()
                        cache.copy_admitted(layer)
                        routes.append({"layer": layer, "fetched": fetched, "admitted": admitted,
                                       "raw_ids": raw_ids,
                                       "gpu_slots": route.gpu_slots.cpu().tolist(), "gpu_w": route.gpu_w.cpu().tolist(),
                                       "cpu_ids": route.cpu_ids.cpu().tolist()})
                    return {"routes": routes, "payload_correct": read(*stage["experts"])}
                event("rider", index, ride)
                if args.cancel_after is not None and index == args.cancel_after:
                    assert session is not None, "cancel case uses the public explicit session lifecycle"
                    event("cancel", index, lambda: (cache.join_admissions(), session.cancel()))
                    break
                next_start = stages[index + 1]["start"] if index + 1 < len(stages) else None
                event("complete", index, lambda: session.complete(index, next_start_layer=next_start) if session else
                      cache.release_prefill_layer(index) if args.mode == "stream" else None)
            else:
                event("close", len(stages), lambda: (cache.join_admissions(), session.close() if session else None))
            final = snapshot()
            emit({"kind": "end", "wave": wave, "final": final, "original_missing": len(original - set(final["owners"])),
                  "cumulative_lost_original": len(ever_lost), "borrowed_slots": len(borrowed), "footprint": footprint})
        if args.immediate_cancel:
            assert args.mode == "resident", "early cancellation uses the public explicit session"
            for with_next in (False, True):
                original_owners = cache.id_of_slot.clone()
                cache.begin_prefill()
                cancelled = cache.open_resident_wave(max_layers=args.group_size)
                cancelled.begin(0)
                if with_next and cancelled.stage_count > 1:
                    cancelled.hint_next(1)
                active_owners = cache.id_of_slot.clone()
                compute_pending = not torch.cuda.current_stream().query()
                cancelled.cancel()
                cancelled_owners = cache.id_of_slot.clone()
                cancelled_mapping = cache.slot_for_id.clone()
                cancelled_usage = torch.cat([cache.pool_state(pools.index(pool))[1].clone()
                                             for pool in range(len(cache.pool_caches))])
                cache.begin_prefill()
                session = cache.open_resident_wave(max_layers=args.group_size)
                new_originals = cache.id_of_slot.clone()
                new_borrowed = torch.zeros_like(cache.id_of_slot, dtype=torch.bool)
                valid = True
                for index in range(session.stage_count):
                    before = cache.id_of_slot.clone()
                    stage = session.begin(index)
                    if index + 1 < session.stage_count:
                        session.hint_next(index + 1)
                    new_borrowed |= before != cache.id_of_slot
                    valid &= read(*stage.experts)
                    next_start = session.stage(index + 1).start_layer if index + 1 < session.stage_count else None
                    session.complete(index, next_start_layer=next_start)
                before_close = cache.cumulative_stats_snapshot()["prefill_h2d_bytes_total"]
                session.close()
                after = snapshot()
                expected_cancel = torch.where(original_owners != active_owners, -1, active_owners)
                expected_close = torch.where(new_borrowed, -1, new_originals)
                cancel_usage_zero = bool(torch.all(cancelled_usage[original_owners != active_owners] == 0))
                close_usage_zero = bool(torch.all(torch.tensor(after["usage"])[new_borrowed.cpu()] == 0))
                cancel_maps = cancelled_mapping.cpu().tolist()
                cancel_owners = cancelled_owners.cpu().tolist()
                sizes = [banks["gate_up"].shape[0] for banks in cache.pool_caches]
                offsets = [sum(sizes[:pool]) for pool in range(len(sizes))]
                maps_match = all(slot < 0 or cancel_owners[offsets[pools[layer]] + slot] == layer * args.experts + expert
                                 for layer, mapping in enumerate(cancel_maps) for expert, slot in enumerate(mapping))
                maps_match &= all(cancel_maps[owner // args.experts][owner % args.experts] == slot - offsets[pools[owner // args.experts]]
                                  for slot, owner in enumerate(cancel_owners) if owner >= 0)
                emit({"kind": "cancel_probe", "next_prefetched": with_next,
                      "compute_pending_before_cancel": compute_pending,
                      "payload_correct": valid and after["payload_correct"],
                      "cancel_cleared_borrowed": torch.equal(cancelled_owners, expected_cancel) and maps_match and cancel_usage_zero,
                      "close_cleared_borrowed": after["owners"] == expected_close.cpu().tolist() and close_usage_zero,
                      "close_h2d_bytes": after["prefill_h2d_bytes"] - before_close,
                      "scope": "GPU owner-map clones only; no payload read/map API/host synchronization between first begin/cancel and new-wave begin"})
    print(json.dumps({"recorded": True, "output": args.output, "waves": args.waves}))
    if blocks is not None:
        del session, cache
        gc.collect()
        torch.cuda.synchronize()
        blocks.close()


if __name__ == "__main__":
    main()
