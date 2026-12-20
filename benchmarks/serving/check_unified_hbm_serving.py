#!/usr/bin/env python3
"""Black-box shared-pool accounting, admission and generation checks over HTTP."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

from bench_unified_hbm_serving import chat_payload, get_json, stream_request, write_json


def check_pool(runtime):
    fields = ("held_bytes", "used_bytes", "waste_bytes", "idle_bytes", "protected_bytes")
    components = runtime["components"]
    assert any(name.startswith("experts.") for name in components), "No experts in shared pool"
    for name, region in [("total", runtime), *components.items()]:
        for field in fields:
            assert type(region[field]) is int and region[field] >= 0, (name, field, region[field])
        assert region["held_bytes"] == region["used_bytes"] + region["waste_bytes"], name
        assert region["protected_bytes"] <= region["idle_bytes"], name
    for field in fields:
        assert runtime[field] == sum(region[field] for region in components.values()), field
    assert runtime["budget_bytes"] > 0 and runtime["free_bytes"] >= 0
    assert runtime["free_bytes"] + runtime["held_bytes"] + runtime["idle_bytes"] == runtime["budget_bytes"], \
        "Shared-pool budget does not equal free + held + idle"
    for field in ("expert_owned_slots", "expert_lent_slots", "expert_loans", "expert_recalls"):
        assert type(runtime[field]) is int and runtime[field] >= 0, field


def sample(base_url):
    stats = get_json(base_url, "/v1/stats")
    cache = get_json(base_url, "/v1/cache/status")
    return {"client_time_s": time.monotonic(), "instance_id": stats["instance_id"],
            "sample_time_s": stats["sample_time_s"], "requests": stats["requests"],
            "runtime": cache["prefix_cache"]["runtime"]}


def check_generation(response, limit):
    usage = response["usage"]
    assert type(usage["completion_tokens"]) is int and 0 < usage["completion_tokens"] <= limit
    choice = response["choices"][0]
    assert choice["finish_reason"] in ("stop", "length"), choice
    message = choice["message"]
    assert message.get("content") or message.get("reasoning_content"), "Empty generated output"


def expert_bytes(snapshot):
    return sum(region["held_bytes"] + region["idle_bytes"]
               for name, region in snapshot["runtime"]["components"].items()
               if name.startswith("experts."))


def run(args):
    report = {"arguments": vars(args), "passed": False, "errors": [], "samples": [], "requests": []}
    try:
        prompts = json.loads(Path(args.prompts_json).read_text())
        assert prompts and all(isinstance(prompt, str) and prompt for prompt in prompts)
        assert get_json(args.base_url, "/health")["status"] == "ok"
        model = get_json(args.base_url, "/v1/models")["data"][0]["id"]
        initial = sample(args.base_url)
        assert initial["requests"]["running"] == initial["requests"]["queued"] == 0, \
            "Check requires an idle server with no other clients"
        check_pool(initial["runtime"])
        cap = initial["runtime"]["max_running_requests"]
        assert cap > 0
        if args.expected_context is not None:
            context = initial["runtime"]["context_tokens"]
            assert context > 0 and context == args.expected_context, ("Context differs from requested target", context)
        if args.expected_running_limit is not None:
            assert cap == args.expected_running_limit, ("Unexpected effective admission limit", cap)
        count = args.requests if args.requests is not None else cap + 1
        assert count > cap, "Offer more requests than the admission limit to exercise queuing"
        report.update(model=model, running_limit=cap, offered_requests=count)
        payload = chat_payload(model, prompts[0], 16)
        report["smoke_before"] = get_json(args.base_url, "/v1/chat/completions", payload)
        check_generation(report["smoke_before"], 16)
        before = sample(args.base_url)
        report["before"] = before
        assert before["requests"]["running"] == before["requests"]["queued"] == 0

        def observe(stage):
            current = sample(args.base_url)
            current["stage"] = stage
            report["samples"].append(current)
            assert current["instance_id"] == before["instance_id"], "Server restarted"
            assert current["runtime"]["budget_bytes"] == before["runtime"]["budget_bytes"]
            assert 0 <= current["requests"]["running"] <= cap, "Admission limit exceeded"
            assert current["requests"]["queued"] >= 0
            check_pool(current["runtime"])
            return current

        barrier = threading.Barrier(count + 1)

        def request(index):
            barrier.wait()
            result = stream_request(args.base_url, chat_payload(
                model, prompts[index % len(prompts)], args.max_tokens), args.timeout_seconds)
            result["prompt_index"] = index % len(prompts)
            return result

        with ThreadPoolExecutor(max_workers=count) as executor:
            futures = [executor.submit(request, index) for index in range(count)]
            barrier.wait()
            try:
                while not all(future.done() for future in futures):
                    observe("load")
                    time.sleep(0.1)
            finally:
                report["requests"] = [future.result() for future in futures]
        after = observe("drained")
        assert after["requests"]["running"] == after["requests"]["queued"] == 0
        settle_until = time.monotonic() + args.settle_seconds
        while time.monotonic() < settle_until:
            time.sleep(min(0.2, max(0, settle_until - time.monotonic())))
            after = observe("idle")
        report["after"] = after
        assert any(s["requests"]["queued"] > 0 for s in report["samples"]), "Queuing was not observed"
        for result in report["requests"]:
            assert result["error"] is None, result
            assert result["finish_reason"] in ("stop", "length"), result
            assert 0 < result["usage"]["completion_tokens"] <= args.max_tokens, result
            assert result["content_chars"] + result["reasoning_chars"] > 0, result
        for counter in ("failed", "cancelled", "rejected"):
            assert after["requests"][counter] == before["requests"][counter], counter
        assert after["requests"]["successful"] - before["requests"]["successful"] == count
        total_tokens = sum(result["usage"]["completion_tokens"] for result in report["requests"])
        assert after["requests"]["completion_tokens_total"] - before["requests"]["completion_tokens_total"] == total_tokens, \
            "Cumulative actual output count differs from drained request usage"
        states = [before, *report["samples"]]
        minimum = min(states, key=expert_bytes)
        recalled = after["runtime"]["expert_recalls"] - before["runtime"]["expert_recalls"]
        report["lifecycle"] = {
            "expert_bytes_before": expert_bytes(before), "expert_bytes_minimum": expert_bytes(minimum),
            "expert_bytes_after": expert_bytes(after), "recall_events": recalled,
            "loan_events": after["runtime"]["expert_loans"] - before["runtime"]["expert_loans"],
            "lent_slots_before": before["runtime"]["expert_lent_slots"],
            "lent_slots_minimum": min(state["runtime"]["expert_lent_slots"] for state in states),
            "lent_slots_after": after["runtime"]["expert_lent_slots"],
            "pressure_exercised": recalled > 0 and expert_bytes(minimum) < expert_bytes(before),
            "re_lent_after_pressure": recalled > 0 and after["runtime"]["expert_loans"] > minimum["runtime"]["expert_loans"]
                                      and expert_bytes(after) > expert_bytes(minimum),
            "note": "Retained prefixes/state may remain; lack of pressure evidence requires a stronger supported workload, not an accounting failure."}
        report["smoke_after"] = get_json(args.base_url, "/v1/chat/completions", payload)
        check_generation(report["smoke_after"], 16)
        report["passed"] = True
    except Exception as error:
        report["errors"].append(f"{type(error).__name__}: {error}")
    write_json(args.output, report)
    print(json.dumps({key: report[key] for key in ("passed", "errors", "lifecycle") if key in report}))
    return 0 if report["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--expected-running-limit", type=int)
    parser.add_argument("--expected-context", type=int,
                        help="Require a positive effective context exactly equal to this target")
    parser.add_argument("--requests", type=int)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout-seconds", type=float, default=600)
    parser.add_argument("--settle-seconds", type=float, default=2)
    parser.add_argument("--prompts-json", default=str(Path(__file__).parent / "workloads/coding32.json"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.max_tokens < 1 or args.settle_seconds < 0 or args.timeout_seconds <= 0:
        parser.error("Require max-tokens >= 1, settle-seconds >= 0 and timeout-seconds > 0")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
