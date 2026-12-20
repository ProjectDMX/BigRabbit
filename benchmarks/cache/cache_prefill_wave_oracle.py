"""Check wave borrowing, protected residency and empty owner maps at wave end."""

import argparse
import json
import struct


def analyze(path):
    with open(path) as stream:
        records = [json.loads(line) for line in stream]
    contract = records[0]
    settings = contract["settings"]
    experts, layers = settings["experts"], settings["layers"]
    pools = contract.get("pool_of_layer") or settings.get("pools") or [0] * layers
    sizes = contract.get("pool_sizes", [settings["capacity"]])
    offsets = [sum(sizes[:pool]) for pool in range(len(sizes))]
    slot_pool = [pool for pool, size in enumerate(sizes) for _ in range(size)]
    failures, summaries, observations = [], [], []
    def f32(value):
        return struct.unpack("f", struct.pack("f", value))[0]

    alpha = f32(2 ** (-1 / 16))
    counts = [0.0] * (layers * experts)
    if "seed_rounds_completed" in contract:
        seeded = {owner for row in records if row["kind"] == "wave" and row["wave"] == 0
                  for owner in row["initial"]["owners"] if owner >= 0}
        for _ in range(contract["seed_rounds_completed"]):
            counts = [f32(f32(value + (owner in seeded)) * alpha) for owner, value in enumerate(counts)]
    for header in (row for row in records if row["kind"] == "wave"):
        wave = header["wave"]
        events = [row for row in records if row.get("wave") == wave and row["kind"] == "event"]
        stages = {row["group"]: row["details"] for row in events if row["action"] == "begin"}
        stages.update({index: stage for index, stage in enumerate(header.get("stages", []))})
        initial = header["initial"]["owners"]
        original = {owner: slot for slot, owner in enumerate(initial) if owner >= 0}
        owned, borrowed, lost_ever = set(), set(), set()
        budgets, active, next_group = [0] * len(sizes), None, None

        def ids(index):
            if index is None:
                return set()
            stage = stages[index]
            return {layer * experts + expert for layer in range(*stage["experts"]) for expert in range(experts)}

        def fail(row, kind, **details):
            failures.append({"wave": wave, "group": row["group"], "action": row["action"], "failure": kind, **details})

        for row in events:
            action, index = row["action"], row["group"]
            before, after = row["before"]["owners"], row["after"]["owners"]
            changed = {slot for slot, pair in enumerate(zip(before, after)) if pair[0] != pair[1]}
            target = index if action in ("begin", "hint") else None
            loading = action == "begin" or (action == "hint" and row["details"]["accepted"])
            if loading:
                working = ids(target) | (ids(active) if action == "hint" else set())
                for pool in range(len(sizes)):
                    footprint = sum(pools[owner // experts] == pool for owner in working)
                    usable = row["before"].get("usable_per_pool", sizes)[pool]
                    budgets[pool] = max(budgets[pool], min(footprint, usable))
            protected_ids = ids(next_group) if action == "complete" else ids(active) | ids(next_group)
            if target is not None:
                protected_ids |= ids(target)
            if action in ("close", "cancel"):
                protected_ids = set()
                expected = [(-1 if slot in owned else owner) for slot, owner in enumerate(before)]
                if after != expected:
                    fail(row, "wave-end-did-not-empty-exactly-borrowed-slots",
                         slots=[slot for slot, pair in enumerate(zip(expected, after)) if pair[0] != pair[1]][:16])
                if any(row["after"]["usage"][slot] != 0 for slot in owned):
                    fail(row, "wave-end-borrowed-slot-usage-not-zero")
            protected = {slot for slot, owner in enumerate(before) if owner in protected_ids}
            damaged = changed & protected
            if damaged:
                fail(row, "protected-slot-changed", count=len(damaged), slots=sorted(damaged)[:16])
            new_slots = changed - owned
            if new_slots and not loading:
                fail(row, "new-borrow-outside-group-load", count=len(new_slots))
            reused_all, empty_all = set(), set()
            for pool, (offset, size) in enumerate(zip(offsets, sizes)):
                in_pool = set(range(offset, offset + size))
                new_old = {slot for slot in new_slots & in_pool if before[slot] >= 0}
                reusable = (owned & in_pool) - protected
                unused_reusable = {slot for slot in reusable if slot not in changed or after[slot] not in ids(target)}
                reused_all.update(reusable - unused_reusable)
                if new_old and unused_reusable:
                    fail(row, "old-evicted-before-completed-wave-reuse", pool=pool,
                         old_victims=len(new_old), unused_wave_slots=len(unused_reusable))
                usable = row["before"].get("usable_per_pool", sizes)[pool]
                unused_empty = {slot for slot in range(offset, offset + usable)
                                if before[slot] < 0 and slot not in owned and slot not in changed and slot not in protected}
                new_empty = {slot for slot in new_slots & in_pool if before[slot] < 0}
                empty_all.update(new_empty)
                room = budgets[pool] - len(owned & in_pool)
                if (new_old or reusable - unused_reusable) and unused_empty and room > len(new_empty):
                    fail(row, "eligible-empty-skipped", pool=pool, unused_empty=len(unused_empty))
                used_reusable = reusable - unused_reusable
                if used_reusable != set(sorted(reusable)[:len(used_reusable)]):
                    fail(row, "completed-wave-slot-tie-order", pool=pool)
                eligible_empty = unused_empty | new_empty
                if new_empty != set(sorted(eligible_empty)[:len(new_empty)]):
                    fail(row, "empty-slot-tie-order", pool=pool)
                eligible_old = {slot for slot in in_pool - owned - protected
                                if before[slot] >= 0 and slot < offset + usable}
                rank = None
                if settings["policy"] == "lru" and "usage" in row["before"]:
                    rank = lambda slot: (row["before"]["usage"][slot], slot)
                elif settings["policy"] == "lrfu" and "seed_rounds_completed" in contract:
                    rank = lambda slot: (counts[before[slot]], slot)
                if rank is not None and new_old != set(sorted(eligible_old, key=rank)[:len(new_old)]):
                    fail(row, "cold-original-victim-order", pool=pool,
                         actual=sorted(new_old)[:16], expected=sorted(eligible_old, key=rank)[:len(new_old)][:16])
            owned.update(new_slots)
            borrowed.update(slot for slot in new_slots if initial[slot] >= 0)
            for pool in range(len(sizes)):
                owned_count = sum(slot_pool[slot] == pool for slot in owned)
                if owned_count > budgets[pool]:
                    fail(row, "wave-owned-area-exceeds-footprint", pool=pool, owned=owned_count, budget=budgets[pool])
            positions = {owner: slot for slot, owner in enumerate(after) if owner >= 0}
            if len(positions) != sum(owner >= 0 for owner in after):
                fail(row, "duplicate-owner")
            moved = [owner for owner, slot in original.items()
                     if owner not in lost_ever and owner in positions and positions[owner] != slot]
            if moved:
                fail(row, "surviving-original-moved", count=len(moved), experts=moved[:16])
            newly_lost = set(original) - set(positions) - lost_ever
            lost_ever.update(set(original) - set(positions))
            for pool in range(len(sizes)):
                lost = sum(slot_pool[original[owner]] == pool for owner in lost_ever)
                if lost > budgets[pool]:
                    fail(row, "original-loss-exceeds-footprint", pool=pool, lost=lost, budget=budgets[pool])
            mapping_ok = all(slot < 0 or after[offsets[pools[layer]] + slot] == layer * experts + expert
                             for layer, mapping in enumerate(row["after"]["mapping"]) for expert, slot in enumerate(mapping))
            mapping_ok &= all(row["after"]["mapping"][owner // experts][owner % experts] == slot - offsets[slot_pool[slot]]
                              for slot, owner in enumerate(after) if owner >= 0)
            if not mapping_ok:
                fail(row, "owner-map-disagreement")
            usable = row["after"].get("usable_per_pool", sizes)
            if any(slot >= usable[pools[layer]] for layer, mapping in enumerate(row["after"]["mapping"]) for slot in mapping if slot >= 0):
                fail(row, "owner-map-outside-usable-prefix")
            details = row["details"] if isinstance(row["details"], dict) else {}
            if any(value is False for key, value in details.items() if "payload_correct" in key):
                fail(row, "group-payload")
            if details.get("route_mapping_correct") is False:
                fail(row, "prefill-route-map-or-padding")
            if row["after"].get("payload_correct") is False:
                fail(row, "resident-payload")
            if action == "rider":
                for route in row["details"]["routes"]:
                    if route["fetched"] or route["admitted"] or any(expert >= 0 for ids_row in route["cpu_ids"] for expert in ids_row):
                        fail(row, "resident-rider-not-gpu-hit", layer=route["layer"])
                    raw = route.get("raw_ids") or [[stages[index]["experts"][0] + i for i in range(len(route["gpu_slots"][0]))]]
                    expected_slots = [[row["before"]["mapping"][route["layer"]][expert] for expert in ids_row] for ids_row in raw]
                    weight = struct.unpack("f", struct.pack("f", 1 / len(raw[0])))[0]
                    if route["gpu_slots"] != expected_slots or any(value != weight for values in route["gpu_w"] for value in values):
                        fail(row, "rider-slot-or-weight", layer=route["layer"])
                    for expert in {expert for ids_row in raw for expert in ids_row if expert >= 0}:
                        owner = route["layer"] * experts + expert
                        counts[owner] = f32(counts[owner] + 1)
                if changed or row["h2d_delta"]:
                    fail(row, "rider-changed-residency-or-copied")
            if action in ("close", "cancel") and row["h2d_delta"] != 0:
                fail(row, "end-wave-copyback", bytes=row["h2d_delta"])
            if action in ("close", "cancel"):
                counts = [f32(value * alpha) for value in counts]
            observations.append({"wave": wave, "group": index, "action": action,
                                 "query_hits": len(set(before) & ids(target)), "protected_slots": len(protected),
                                 "new_empty_slots": len(empty_all), "wave_owned_reused": len(reused_all),
                                 "newly_lost_original": len(newly_lost), "cumulative_lost_original": len(lost_ever),
                                 "borrowed_original_slots": len(borrowed), "budgets": budgets[:], "h2d_bytes": row["h2d_delta"]})
            if action == "begin":
                active = index
            elif action == "hint" and row["details"]["accepted"]:
                next_group = index
            elif action == "complete":
                active, next_group = next_group, None
            elif action in ("close", "cancel"):
                active, next_group = None, None
        summaries.append({"wave": wave, "budgets": budgets, "borrowed_slots": len(borrowed),
                          "cumulative_original_lost": len(lost_ever), "wave_owned_slots": len(owned)})
    probes = [row for row in records if row["kind"] == "cancel_probe"]
    for probe in probes:
        if (not probe["payload_correct"] or probe["close_h2d_bytes"]
                or not probe.get("cancel_cleared_borrowed") or not probe.get("close_cleared_borrowed")):
            failures.append({"failure": "immediate-cancel-new-wave-payload-or-close-copy", "probe": probe})
    return {"trace": path, "passed": not failures, "waves": summaries, "groups": observations, "failures": failures,
            "immediate_cancel_probes": probes,
            "cold_order_evidence": "public usage snapshots for LRU; float32 public decode-use history for LRFU",
            "count_history_available": "seed_rounds_completed" in contract}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("--output", required=True)
    parser.add_argument("--enforce", action="store_true")
    args = parser.parse_args()
    result = analyze(args.trace)
    with open(args.output, "w") as output:
        json.dump(result, output, indent=2)
    print(json.dumps({"passed": result["passed"], "waves": result["waves"], "failure_count": len(result["failures"])}))
    if args.enforce and not result["passed"]:
        raise AssertionError("public wave-borrow invariants failed; see saved evidence")


if __name__ == "__main__":
    main()
