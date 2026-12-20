#!/usr/bin/env python3
"""Verify idle backed histories release GPU memory and restore for exact reuse."""

import argparse
import asyncio
import json
from pathlib import Path
import time

import httpx

from bench_context_tradeoff import compact, get_snapshot, run as run_cohort
from bench_unified_hbm_serving import stream_request, write_json
from check_unified_hbm_serving import check_pool, expert_bytes


async def run(args):
    cohort_path = str(Path(args.output).with_suffix(".cohort.json"))
    report = {"passed": False, "errors": [], "cohort_report": cohort_path, "release_samples": []}
    try:
        code = await run_cohort(argparse.Namespace(
            base_url=args.base_url, tokenizer_path=args.tokenizer_path, initial_context_tokens=8192,
            concurrency=8, output=cohort_path, measure_seconds=45, prepare_timeout=600, drain_timeout=30))
        cohort = json.loads(Path(cohort_path).read_text())
        assert code == 0, ("Fixed-cohort prerequisite failed", cohort["errors"])
        minimum = min(cohort["samples"], key=expert_bytes)
        deadline = cohort["drained"]["client_time_s"] + 30
        async with httpx.AsyncClient(base_url=args.base_url, timeout=10) as client:
            while True:
                state = await get_snapshot(client)
                report["release_samples"].append(state)
                prefix = state["cache"]["prefix_cache"]
                runtime = prefix["runtime"]
                assert state["stats"]["instance_id"] == cohort["before"]["stats"]["instance_id"], "Server restarted"
                check_pool(runtime)
                assert prefix["host_used_bytes"] < prefix["host_budget_bytes"], "Host budget has no room for this release scenario"
                idle = state["stats"]["requests"]["active"] == 0 and prefix["host_inflight_bytes"] == 0
                released = runtime["evictable_bytes"] == 0 and prefix["gpu_checkpoint_count"] == 0
                lent = expert_bytes(compact(state)) > expert_bytes(minimum) and runtime["expert_loans"] > minimum["runtime"]["expert_loans"]
                if idle and released and lent:
                    report["released"] = state
                    break
                assert time.monotonic() < deadline, "Idle backed GPU history did not release and re-lend to experts within 30 seconds"
                await asyncio.sleep(0.5)
            report["expert_recovery"] = {
                "minimum_bytes": expert_bytes(minimum), "released_bytes": expert_bytes(compact(state)),
                "loan_events": runtime["expert_loans"] - minimum["runtime"]["expert_loans"]}
            payload = {"model": cohort["before"]["stats"]["model"]["id"],
                       "messages": cohort["prompts"][0]["messages"], "temperature": 0, "max_tokens": 32}
            result = report["reuse"] = await asyncio.to_thread(stream_request, args.base_url, payload)
            assert result["error"] is None and result["done"], result
            assert result["finish_reason"] in ("stop", "length"), result
            assert 0 < result["usage"]["completion_tokens"] <= 32, result
            assert result["content_chars"] + result["reasoning_chars"] > 0, "Empty reused-prefix generation"
            await asyncio.sleep(1)
            after = report["after_reuse"] = await get_snapshot(client)
            after_prefix = after["cache"]["prefix_cache"]
            check_pool(after_prefix["runtime"])
            assert after["stats"]["instance_id"] == state["stats"]["instance_id"], "Server restarted"
            assert after["stats"]["requests"]["active"] == 0
            reads = after_prefix["runtime"].get("kv_host_read_bytes", 0) - runtime.get("kv_host_read_bytes", 0)
            cached = after["stats"]["requests"]["cached_prompt_tokens_total"] - state["stats"]["requests"]["cached_prompt_tokens_total"]
            host_reused = (after_prefix["host_reused_tokens"] - prefix["host_reused_tokens"]
                           if "host_reused_tokens" in after_prefix and "host_reused_tokens" in prefix else None)
            report["reuse_counters"] = {"cached_prompt_tokens": cached, "host_reused_tokens": host_reused, "kv_host_read_bytes": reads}
            assert reads == 0 and not after_prefix["runtime"].get("kv_host_reader", False), "Restored prefix used CPU KV attention"
            assert cached > 0 or (host_reused is not None and host_reused > 0), "Exact prompt did not reuse a backed prefix"
            report["passed"] = True
    except Exception as error:
        report["errors"].append(f"{type(error).__name__}: {error}")
    write_json(args.output, report)
    print(json.dumps({key: report[key] for key in ("passed", "errors", "expert_recovery", "reuse_counters") if key in report}))
    return 0 if report["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--output", required=True)
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
