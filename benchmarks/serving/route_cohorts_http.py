"""Idle-bounded parallel long-request cohorts for route diagnostics, not timing."""

import argparse
import concurrent.futures
import json
import threading
import time
import urllib.request

from http_prefill_churn import prompt, stream


def get_json(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.load(response)


def snapshot(args):
    with open(args.trace_meta) as source:
        meta = json.load(source)
    if int(meta["lost"]):
        raise RuntimeError("recorder reports lost records")
    return {"wall_time": time.time(), "stats": get_json(args.stats_url),
            "cache": get_json(args.cache_url), "trace_meta": meta}


def idle_boundary(args):
    deadline = time.monotonic() + args.timeout
    stable_since, saved = None, None
    while time.monotonic() < deadline:
        current = snapshot(args)
        requests = current["stats"]["requests"]
        idle = all(requests[name] == 0 for name in ("active", "running", "queued"))
        count = int(current["trace_meta"]["saved"])
        if not idle or count != saved:
            stable_since = time.monotonic() if idle else None
        elif stable_since is not None and time.monotonic() - stable_since >= args.saved_stability:
            current["boundary_evidence"] = {"requests_idle": True,
                "saved_stable_seconds": time.monotonic() - stable_since,
                "remaining_limit": "no produced counter/flush endpoint; zero pending persistence tail is not proven"}
            return current
        saved = count
        time.sleep(args.poll_interval)
    raise TimeoutError("service or recorder did not reach the declared idle/stable boundary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--trace-meta", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stats-url")
    parser.add_argument("--cache-url")
    parser.add_argument("--families", nargs="+", choices=["prose", "code"], default=["prose", "code"])
    parser.add_argument("--concurrencies", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--paragraphs", type=int, default=80)
    parser.add_argument("--saved-stability", type=float, default=0.5)
    parser.add_argument("--poll-interval", type=float, default=0.25)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()
    args.stats_url = args.stats_url or args.base_url.rstrip("/") + "/v1/stats"
    args.cache_url = args.cache_url or args.base_url.rstrip("/") + "/v1/cache/status"
    with open(args.output, "w") as output:
        for family in args.families:
            for concurrency in args.concurrencies:
                name = f"{family}-c{concurrency}"
                before = idle_boundary(args)
                barrier = threading.Barrier(concurrency)

                def request(index):
                    barrier.wait()
                    stream(args, family, f"{name}-r{index}", args.paragraphs,
                           args.max_tokens, threading.Event())

                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                    futures = [pool.submit(request, index) for index in range(concurrency)]
                    for future in futures:
                        future.result()
                after = idle_boundary(args)
                if int(after["trace_meta"]["saved"]) <= int(before["trace_meta"]["saved"]):
                    raise RuntimeError("cohort produced no persisted route records")
                record = {"kind": "cohort", "name": name, "family": family,
                          "offered_concurrency": concurrency, "max_tokens": args.max_tokens,
                          "prompt_characters": len(prompt(family, args.paragraphs, f"{name}-r0")),
                          "before": before, "after": after,
                          "selection": "whole-forward interior; discard common warmup128 and trailing2 forwards"}
                output.write(json.dumps(record) + "\n")
                output.flush()
                print(json.dumps({"kind": "cohort_saved", "name": name,
                                  "first": before["trace_meta"]["saved"],
                                  "last": after["trace_meta"]["saved"]}), flush=True)


if __name__ == "__main__":
    main()
