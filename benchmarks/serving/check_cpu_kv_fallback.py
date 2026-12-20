#!/usr/bin/env python3
"""Exercise ordinary GPU histories and a lone oversized CPU-assisted history."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

from bench_unified_hbm_serving import chat_payload, get_json, stream_request, write_json


def snapshot(base_url):
    return {"stats": get_json(base_url, "/v1/stats"),
            "cache": get_json(base_url, "/v1/cache/status"), "client_time_s": time.monotonic()}


def runtime(state):
    return state["cache"]["prefix_cache"]["runtime"]


def prompt_text(path, repetitions):
    return Path(path).read_text() if path else "blue " * repetitions + "\nSummarize this sequence briefly."


def require_gpu_only(phase):
    assert phase["host_read_delta"] == 0, f"{phase['name']}: ordinary requests read CPU history"
    states = [runtime(phase[key]) for key in ("before", "drained", "after")]
    states.extend(sample["runtime"] for sample in phase["samples"])
    assert all(state["kv_host_reader"] is False for state in states), f"{phase['name']}: ordinary request entered CPU-history mode"


def run(args):
    report = {"arguments": vars(args), "passed": False, "errors": [], "phases": []}
    try:
        model = get_json(args.base_url, "/v1/models")["data"][0]["id"]
        short = "Reply with a brief greeting."
        ordinary = prompt_text(args.ordinary_prompt_file, args.ordinary_repetitions)
        oversized = prompt_text(args.oversized_prompt_file, args.oversized_repetitions)
        ordinary_prompts = [f"Case {index + 1}.\n{ordinary}" for index in range(args.concurrency)]
        report["prompts"] = {"short": short, "ordinary": ordinary_prompts, "oversized": oversized}

        def phase(name, prompts, inject_probe=False):
            before = snapshot(args.base_url)
            entry = {"name": name, "before": before, "samples": [], "requests": [], "probe_injected": False}
            report["phases"].append(entry)
            assert before["stats"]["requests"]["running"] == before["stats"]["requests"]["queued"] == 0
            assert runtime(before)["context_tokens"] == args.expected_context
            assert before["cache"]["prefix_cache"]["host_budget_bytes"] > 0
            start_reads = runtime(before)["kv_host_read_bytes"]
            gate = threading.Event()

            def request(prompt):
                gate.wait()
                return stream_request(args.base_url, chat_payload(model, prompt, args.max_tokens), args.timeout_seconds)

            with ThreadPoolExecutor(max_workers=len(prompts) + int(inject_probe)) as executor:
                futures = [executor.submit(request, prompt) for prompt in prompts]
                gate.set()
                try:
                    while not all(future.done() for future in futures):
                        state = snapshot(args.base_url)
                        pending = not futures[0].done()
                        entry["samples"].append({"client_time_s": state["client_time_s"],
                                                 "instance_id": state["stats"]["instance_id"],
                                                 "requests": state["stats"]["requests"],
                                                 "runtime": runtime(state), "large_pending": pending,
                                                 "probe_injected": entry["probe_injected"]})
                        if inject_probe and not entry["probe_injected"] and pending and runtime(state)["kv_host_reader"] and runtime(state)["kv_host_read_bytes"] > start_reads:
                            futures.append(executor.submit(request, short))
                            entry["probe_injected"] = True
                        time.sleep(0.1)
                finally:
                    entry["requests"] = [future.result() for future in futures]
            entry["drained"] = snapshot(args.base_url)
            time.sleep(args.settle_seconds)
            after = entry["after"] = snapshot(args.base_url)
            entry["host_read_delta"] = runtime(after)["kv_host_read_bytes"] - start_reads
            entry["event_deltas"] = {key: runtime(after)[key] - runtime(before)[key]
                                      for key in ("paused", "short_decode", "short_prefill")}
            assert after["stats"]["requests"]["running"] == after["stats"]["requests"]["queued"] == 0
            assert before["stats"]["instance_id"] == after["stats"]["instance_id"], "Server restarted"
            assert runtime(after)["context_tokens"] == args.expected_context
            for sample in entry["samples"]:
                assert sample["instance_id"] == before["stats"]["instance_id"], "Server restarted"
                assert sample["runtime"]["context_tokens"] == args.expected_context
                assert sample["requests"]["running"] <= runtime(before)["max_running_requests"]
            for result in entry["requests"]:
                assert result["error"] is None, result
                assert result["finish_reason"] in ("stop", "length"), result
                assert result["first_output_s"] is not None, result
                assert 0 < result["usage"]["completion_tokens"] <= args.max_tokens, result
                assert result["usage"]["prompt_tokens"] + result["usage"]["completion_tokens"] <= args.expected_context, result
            return entry

        for name, prompts in (("short_alone", [short]), ("short_concurrent", [f"Case {i + 1}.\n{short}" for i in range(args.concurrency)])):
            result = phase(name, prompts)
            require_gpu_only(result)
        for index, prompt in enumerate(ordinary_prompts):
            result = phase(f"ordinary_alone_{index + 1}", [prompt])
            require_gpu_only(result)
        pressure = phase("ordinary_concurrent", ordinary_prompts)
        require_gpu_only(pressure)
        cap = runtime(pressure["before"])["max_running_requests"]
        assert 1 < args.concurrency <= cap, "Configured admission cap must not itself explain queuing"
        length = min(result["usage"]["prompt_tokens"] + result["usage"]["completion_tokens"] for result in pressure["requests"])
        capacity = runtime(pressure["before"])["running_requests_at_context"]
        evidence = {size: count for size, count in capacity.items()
                    if int(size) <= length and 1 <= count < args.concurrency}
        pressure["capacity_evidence"] = evidence
        waited = any(sample["requests"]["queued"] > 0 for sample in pressure["samples"]) or pressure["event_deltas"]["paused"] > 0
        assert waited, "Aggregate-pressure queuing or pausing was not exercised"
        assert evidence or any(delta > 0 for delta in pressure["event_deltas"].values()), "GPU capacity pressure was not exercised"
        large = phase("oversized_with_waiting_probe", [oversized], inject_probe=True)
        assert large["host_read_delta"] > 0, "Oversized request did not exercise CPU history reads"
        assert large["probe_injected"], "Oversized request ended before probe injection; increase output length"
        big, small = large["requests"]
        assert small["first_output_s"] >= big["last_output_s"], "Small probe produced output before oversized output finished"
        stable = []
        for index in range(1, len(large["samples"]) - 1):
            neighbors = large["samples"][index - 1:index + 2]
            if all(sample["large_pending"] and sample["probe_injected"] and sample["runtime"]["kv_host_reader"] for sample in neighbors):
                stable.append(large["samples"][index])
        assert stable, "No stable active CPU-history interval observed after probe injection"
        large["stable_host_samples"] = len(stable)
        large["stable_host_max_running"] = max(sample["requests"]["running"] for sample in stable)
        assert large["stable_host_max_running"] <= 1, "Multiple requests running during stable CPU-history execution"
        assert any(sample["requests"]["queued"] > 0 for sample in stable), "Small probe queuing during CPU-history execution was not observed"
        assert runtime(large["after"])["kv_host_reader"] is False, "Short probe did not restore GPU-history mode"
        report["passed"] = True
    except Exception as error:
        report["errors"].append(f"{type(error).__name__}: {error}")
    write_json(args.output, report)
    print(json.dumps({"passed": report["passed"], "errors": report["errors"],
                      "phases": [{"name": phase["name"], "host_read_delta": phase.get("host_read_delta")} for phase in report["phases"]]}))
    return 0 if report["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-context", type=int, required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    for kind in ("ordinary", "oversized"):
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument(f"--{kind}-prompt-file")
        group.add_argument(f"--{kind}-repetitions", type=int)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout-seconds", type=float, default=1800)
    parser.add_argument("--settle-seconds", type=float, default=2)
    args = parser.parse_args()
    if args.expected_context <= 0 or args.concurrency < 2 or args.max_tokens <= 0 or args.settle_seconds <= 0:
        parser.error("Require positive context/max-tokens/settle-seconds and concurrency >= 2")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
