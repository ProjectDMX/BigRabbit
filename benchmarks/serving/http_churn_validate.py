"""Accept observed prefill/decode overlap from a public HTTP JSONL capture."""

import argparse
import json


def validate(records):
    results = []
    for family in sorted({r["family"] for r in records if "family" in r}):
        events = [r for r in records if r.get("family") == family]
        starts = {r["request"]: r["wall_time"] for r in events if r["kind"] == "request_start"}
        ends = {r["request"]: r["wall_time"] for r in events if r["kind"] == "request_end"}
        chunks = [r for r in events if r["kind"] == "chunk"]
        anchor = [r["wall_time"] for r in chunks if r["request"] == "anchor"]
        arrival_first = {r["request"]: r["wall_time"] for r in chunks
                         if r["request"].startswith("arrival-") and r["chunk"] == 0}
        overlapping = [request for request, first in arrival_first.items()
                       if anchor and min(anchor) < first < ends.get("anchor", 0)]
        stats = [r["payload"] for r in events if r["kind"] == "stats"]
        stats = [json.loads(r) if isinstance(r, str) else r for r in stats]
        rides = [r["scheduling"]["rides"] for r in stats if "rides" in r.get("scheduling", {})]
        wave = any(r.get("scheduling", {}).get("policy", {}).get("effective") == "wave"
                   for r in stats)
        rides_delta = max(rides) - min(rides) if rides else None
        complete = bool(starts) and set(starts) == set(ends)
        accepted = complete and bool(overlapping) and (not wave or bool(rides_delta and rides_delta > 0))
        results.append({"family": family, "offered_arrivals": len(starts) - 1,
                        "completed_requests": len(ends), "anchor_chunks": len(anchor),
                        "overlapping_arrival_first_tokens": overlapping,
                        "wave_policy": wave, "rides_delta": rides_delta,
                        "accepted_for_churn": accepted})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture")
    args = parser.parse_args()
    with open(args.capture) as stream:
        results = validate([json.loads(line) for line in stream if line.strip()])
    accepted = bool(results) and all(r["accepted_for_churn"] for r in results)
    print(json.dumps({"accepted_for_churn": accepted, "families": results}, indent=2))
    if not accepted:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
