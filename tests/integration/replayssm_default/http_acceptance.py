#!/usr/bin/env python3
"""Six public HTTP requests: C1, C4, then exact-prefix reuse; no service launch."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import signal
import urllib.request

import http_helper as http


def initialize(barrier, arguments):
    global gate, args
    gate, args = barrier, arguments
    signal.signal(signal.SIGALRM, http.request_deadline)


def concurrent_request(case):
    gate.wait(timeout=30)
    return http.generate(args, case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.timeout = 90
    signal.signal(signal.SIGALRM, http.request_deadline)
    base = args.base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    report = {"base_url": args.base_url, "model": args.model, "http_client": http.__file__,
              "snapshots": {}, "results": [], "notes": [
                  "Counter absence is unobserved, not evidence that a component is disabled.",
                  "MTP draft/verify and GDN target replay are checked separately; GDN draft_tokens need not increase.",
                  "Output text is retained but bitwise equality or semantic quality is not an acceptance condition.",
                  "C4 means concurrent requests, not independently verified server batch size."]}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    def snapshot(name):
        value = {}
        for route in ("/health", "/v1/stats"):
            try:
                with urllib.request.urlopen(base + route, timeout=10) as response:
                    value[route] = {"status": response.status, "body": json.load(response)}
            except Exception as error:
                value[route] = {"error": f"{type(error).__name__}: {error}"}
        report["snapshots"][name] = value
        save()

    prompt = "Aster: list thirty practical ways to organize a community library, one sentence each."
    first = dict(id="c1", phase="acceptance", prompt=prompt, max_tokens=64)
    snapshot("before")
    report["results"].append(http.generate(args, first))
    snapshot("after_c1")
    if report["results"][-1]["protocol_valid"]:
        cases = [dict(id=f"c4_{index}", phase="acceptance", max_tokens=64,
                      prompt=f"{name}: list thirty practical ways to organize a community library, one sentence each.")
                 for index, name in enumerate(("Birch", "Cedar", "Dogwood", "Elm"), 1)]
        context = mp.get_context("fork")
        with context.Pool(4, initializer=initialize, initargs=(context.Barrier(4), args)) as pool:
            report["results"].extend(pool.map(concurrent_request, cases))
        snapshot("after_c4")
        if all(row["protocol_valid"] for row in report["results"]):
            report["results"].append(http.generate(args, {**first, "id": "prefix_reuse"}))
    snapshot("after")
    before = report["snapshots"]["before"]["/v1/stats"].get("body", {})
    after = report["snapshots"]["after"]["/v1/stats"].get("body", {})

    def delta(section, key):
        a, b = (before.get(section) or {}).get(key), (after.get(section) or {}).get(key)
        return b - a if type(a) in (int, float) and type(b) in (int, float) else None

    draft, verify = delta("speculative", "draft_tokens"), delta("speculative", "verify_steps")
    target = [value for key in ("ar_tokens", "verify_tokens")
              if (value := delta("gdn_replayssm", key)) is not None]
    checks = {"six_valid_requests": len(report["results"]) == 6 and all(row["protocol_valid"] for row in report["results"]),
              "speculative_active": (after.get("speculative") or {}).get("enabled"),
              "draft_tokens_increased": draft > 0 if draft is not None else None,
              "verify_steps_increased": verify > 0 if verify is not None else None,
              "replay_active": (after.get("gdn_replayssm") or {}).get("active"),
              "gdn_target_tokens_increased": sum(target) > 0 if target else None}
    report.update(checks=checks, counter_deltas={"draft_tokens": draft, "verify_steps": verify,
                  "gdn_ar_tokens": delta("gdn_replayssm", "ar_tokens"),
                  "gdn_verify_tokens": delta("gdn_replayssm", "verify_tokens"),
                  "gdn_draft_tokens": delta("gdn_replayssm", "draft_tokens")})
    report["status"] = "failed" if any(value is False for value in checks.values()) else (
        "incomplete" if any(value is None for value in checks.values()) else "passed")
    save()
    print(json.dumps({"status": report["status"], "checks": checks, "counter_deltas": report["counter_deltas"]}))
    return {"passed": 0, "failed": 1, "incomplete": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
