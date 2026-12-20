"""Check a single-GPU hybrid server through its public HTTP statistics."""

import argparse
import json
import math
import time
from collections import Counter
from urllib.request import Request, urlopen


def fetch(url, **payload):
    data = json.dumps(payload).encode() if payload else None
    request = Request(url, data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=90) as response:
        return json.load(response)


def check_costs(costs):
    def vector(values, length):
        assert isinstance(values, list) and len(values) == length, values
        assert all(math.isfinite(v) and v >= 0 for v in values), values

    pools = costs["by_pool"]
    assert isinstance(pools, list) and pools, pools
    vector(costs["t_cpu_by_rows"], 8)
    for key, length in (("by_pool", 4), ("standalone_by_pool", 2), ("t_cpu_by_rows_by_pool", 8)):
        assert len(costs[key]) == len(pools), costs
        for row in costs[key]:
            vector(row, length)
    for key in ("pcie_contention", "cpu_contention"):
        assert math.isfinite(costs[key]) and costs[key] > 0, costs


def replays(stats):
    counts = Counter()
    for row in stats["cuda_graph"]["replay_shapes"]:
        if row["phase"] in ("verify", "target_decode"):
            rows = row["physical_query_tokens"] if row["phase"] == "verify" else row["batch_size"]
            counts[row["phase"], rows] += row["replays"]
    return counts


def check_graphs(reports, counts, explicit):
    assert isinstance(reports, list), reports
    busy = {key for key, steps in counts.items() if steps > 80}
    assert busy, f"No target graph replayed over 80 times: {counts}"
    if explicit:
        assert reports == [], reports
        return
    selected = {}
    for row in reports:
        assert row["phase"] in ("target_decode", "verify"), row
        assert type(row["rows"]) is int and row["rows"] > 0, row
        assert row["selected"] in ("measuring", "mixed", "fetch_all"), row
        assert type(row["comparisons"]) is int and row["comparisons"] >= 0, row
        selected[row["phase"], row["rows"]] = row
    for key in busy:
        assert key in selected, (key, reports)
        assert selected[key]["selected"] != "measuring", selected[key]
        assert selected[key]["comparisons"] >= 1, selected[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18168)
    parser.add_argument("--explicit", action="store_true", help="server uses an explicit fetch cap")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}/v1"
    stats = fetch(base + "/stats")
    effective = stats["execution"]["effective"]
    assert effective["moe_backend"] == "hybrid", effective
    if not args.explicit:
        costs = effective["moe_hybrid_fetch_costs_us"]
        print(json.dumps(costs))
        check_costs(costs)

    prompt = "Continue counting up to 9999, separated by spaces, with no explanation.\n"
    prompt += " ".join(map(str, range(1, 51)))
    reply = fetch(base + "/completions", model=stats["model"]["id"], prompt=prompt,
                  temperature=0, max_tokens=1024)
    target = (stats["engine"] or {}).get("output_tokens_total", 0) + reply["usage"]["completion_tokens"]
    deadline = time.monotonic() + 6
    while True:
        after = fetch(base + "/stats")
        assert stats["instance_id"] == after["instance_id"], "Server restarted"
        if (after["engine"] or {}).get("output_tokens_total", 0) >= target:
            break
        assert time.monotonic() < deadline, "Timed out waiting for engine statistics"
        time.sleep(0.1)
    reports = after["cuda_graph"]["hybrid_replay"]
    counts = replays(after) - replays(stats)
    print(json.dumps({"hybrid_replay": reports,
                      "replays": [dict(phase=p, rows=r, steps=n) for (p, r), n in counts.items()]}))
    check_graphs(reports, counts, args.explicit)


if __name__ == "__main__":
    main()
