"""Summarize raw HTTP churn captures without splitting cumulative-stat intervals."""

import argparse
import json
from pathlib import Path
import statistics


FIELDS = ("windows", "rows", "gpu_ms", "wall_ms", "completion_ms", "expert_active",
          "expert_misses", "expert_fetched", "expert_admitted", "expert_supplied",
          "expert_replaced_recent", "expert_missed_again")
EDGES = (0, 1, 2, 5, float("inf"))


def distribution(values):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * 0.95
    low = int(position)
    return {"count": len(values), "min": values[0], "median": statistics.median(values),
            "p95": values[low] + (values[min(low + 1, len(values) - 1)] - values[low])
            * (position - low), "max": values[-1]}


def difference(before, after):
    assert before["payload"]["instance_id"] == after["payload"]["instance_id"], "service restarted"
    result = {}
    old = before["payload"]["speculative"]["windows"]
    for batch, counters in after["payload"]["speculative"]["windows"].items():
        delta = {name: counters[name] - old.get(batch, {}).get(name, 0)
                 for name in FIELDS if name in counters}
        assert all(value >= 0 for value in delta.values()), "cumulative counters decreased"
        result[batch] = delta
    return result


def metrics(intervals, chunks):
    totals, batches = {}, {}
    for before, after in intervals:
        for batch, counters in difference(before, after).items():
            target = batches.setdefault(batch, {})
            for name, value in counters.items():
                target[name] = target.get(name, 0) + value
                totals[name] = totals.get(name, 0) + value

    def rates(counters):
        count = counters.get("windows", 0)
        if "expert_misses" in counters:
            counters["cpu_supplied"] = counters["expert_misses"] - counters["expert_fetched"]
        if "expert_fetched" in counters:
            counters["decode_h2d_rows"] = counters["expert_fetched"] + counters["expert_admitted"]
        return {"totals": counters, "per_window":
                {name: value / count for name, value in counters.items()
                 if name != "windows"} if count else None}

    covered = []
    for before, after in intervals:
        start, end = before["wall_time"], after["wall_time"]
        if covered and covered[-1][1] == start:
            covered[-1][1] = end
        else:
            covered.append([start, end])
    gaps = [row["gap_ms"] for row in chunks if row["chunk"] > 0 and any(
        start <= row["wall_time"] - row["gap_ms"] / 1000 and row["wall_time"] <= end
        for start, end in covered)]
    return {**rates(totals), "by_batch": {key: rates(value) for key, value in batches.items()},
            "sample_intervals": len(intervals), "covered_seconds": sum(b - a for a, b in covered),
            "covered_wall_time_ranges": covered,
            "anchor_gap_ms": distribution(gaps)}


def idle_wave(row):
    wave = row["payload"]["scheduling"]["last_wave"]
    return wave is not None and "seconds" in wave


def summarize(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    environment = next(row for row in records if row["kind"] == "environment")
    result = {"input": str(path), "environment": environment, "families": {}}
    for family in environment["args"]["families"]:
        rows = [row for row in records if row.get("family") == family]
        starts = {row["request"]: row for row in rows if row["kind"] == "request_start"}
        ends = {row["request"]: row for row in rows if row["kind"] == "request_end"}
        chunks = [row for row in rows if row["kind"] == "chunk" and row["request"] == "anchor"]
        stats = [row for row in rows if row["kind"] == "stats"]
        errors = [row for row in rows if row["kind"] == "request_error"]
        expected = 1 + environment["args"]["arrivals"]
        complete = len(starts) == len(ends) == expected and not errors and bool(chunks)
        if not stats or "anchor" not in starts:
            result["families"][family] = {"complete": False}
            continue
        intervals = list(zip(stats, stats[1:]))
        anchor_start = starts["anchor"]["wall_time"]
        anchor_end = ends.get("anchor", {}).get("wall_time")
        first = {}
        for row in rows:
            if row["kind"] == "chunk":
                first.setdefault(row["request"], row["wall_time"])
        arrivals = [{"request": name, "start": row["wall_time"], "first_chunk": first.get(name),
                     "ttft_seconds": first[name] - row["wall_time"] if name in first else None,
                     "overlaps_anchor_decode": name in first and bool(chunks) and
                     chunks[0]["wall_time"] < first[name] < (anchor_end or float("inf"))}
                    for name, row in starts.items() if name != "anchor"]
        waves = []
        for before, after in intervals:
            old, new = (row["payload"]["scheduling"]["waves"] for row in (before, after))
            if new == old:
                continue
            assert new > old, "wave counter decreased"
            waves.append({"completed_wave_ids": list(range(old + 1, new + 1)),
                          "completion_wall_time_bracket": [before["wall_time"], after["wall_time"]],
                          "completion_sample_time_bracket": [before["payload"]["sample_time_s"],
                                                             after["payload"]["sample_time_s"]],
                          "observed_at": after["wall_time"], "counter": new,
                          "bins": [[] for _ in EDGES[:-1]]})
        assigned = set()
        for wave in waves:
            for index, (before, after) in enumerate(intervals):
                same_wave = all(row["payload"]["scheduling"]["waves"] == wave["counter"]
                                and idle_wave(row) for row in (before, after))
                if not same_wave:
                    continue
                elapsed = [row["wall_time"] - wave["observed_at"] for row in (before, after)]
                for bin_index, (low, high) in enumerate(zip(EDGES, EDGES[1:])):
                    if low <= elapsed[0] and elapsed[1] <= high:
                        assert index not in assigned, "recovery intervals overlap"
                        assigned.add(index)
                        wave["bins"][bin_index].append((before, after))
                        break
            wave["bins"] = [{"elapsed_seconds": [low, None if high == float("inf") else high],
                             **metrics(group, chunks)}
                            for low, high, group in zip(EDGES, EDGES[1:], wave["bins"])]
        scheduling = {name: stats[-1]["payload"]["scheduling"][name]
                      - stats[0]["payload"]["scheduling"][name] for name in ("waves", "rides")}
        loads = [row["load"] for row in [environment, *rows] if "load" in row]
        result["families"][family] = {
            "complete": complete, "request_errors": errors, "arrivals": arrivals,
            "overlapping_arrivals": sum(row["overlaps_anchor_decode"] for row in arrivals),
            "scheduling_delta": scheduling, "stats_wall_time_span":
            [stats[0]["wall_time"], stats[-1]["wall_time"]],
            "anchor": {"seconds": anchor_end - anchor_start if anchor_end is not None else None,
                       "ttft_seconds": chunks[0]["wall_time"] - anchor_start if chunks else None,
                       "chunks": len(chunks), "gap_ms": distribution(
                           [row["gap_ms"] for row in chunks[1:]]),
                       "largest_gaps": sorted(chunks[1:], key=lambda row: row["gap_ms"],
                                              reverse=True)[:5]},
            "host_load": {str(minutes): distribution([load[index] for load in loads])
                          for index, minutes in enumerate((1, 5, 15))},
            "whole_capture": metrics(intervals, chunks), "recovery": waves,
            "recovery_unassigned_sample_intervals": len(intervals) - len(assigned)}
    result["complete"] = all(row["complete"] for row in result["families"].values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"semantics": {
        "counters": "Differences of top-level speculative.windows[batch]; nested ar/draft not added again.",
        "cpu_supplied": "expert_misses minus expert_fetched; admissions still serve this call on CPU.",
        "decode_h2d_rows": "expert_fetched plus expert_admitted, including side-stream admissions.",
        "all_h2d_bytes": None,
        "h2d_limit": "These captures omit prefill/restoration copies and all H2D byte counters.",
        "windows": "Public speculative windows, not individual MoE layers or exact per-round samples.",
        "recovery": "Disjoint complete sample pairs with unchanged completed-wave counter and seconds "
                    "present at both endpoints (no active resident wave). Bin offsets start at the first "
                    "completion observation, not exact completion. Boundary-crossing pairs are excluded.",
        "gap_limit": "Client chunk arrival gaps include buffering/scheduling; chunks are not token counts.",
        "host_load": "Only environment/request start/end records contain host load."},
        "captures": [summarize(path) for path in args.inputs]}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "complete": all(
        row["complete"] for row in result["captures"])}))
    if not all(row["complete"] for row in result["captures"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
