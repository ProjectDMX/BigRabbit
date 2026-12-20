"""Use the same fixed workload for an existing MTP or DFlash2 server.

Run: python benchmarks/serving/bench_dflash2_serving.py --base-url http://127.0.0.1:1919 \
    --label mtp --output /tmp/mtp-performance.json --startup-seconds 123

By default, one C8 warmup precedes two measured rounds each at C1/C4/C8.
For a single trace on a warmed server, use --concurrency 8 --rounds 1 --skip-warmup.
Use --warmup-per-concurrency to replace global warmup with one complete workload
at each selected concurrency before its measured rounds; warmups are saved separately.
Every round completes the same prompts, with at most C requests in flight.
Defaults remain eight short prompts and max_tokens=256. --prompts-json accepts
a list of prompts, or an object with prompts_file and context paragraphs;
--max-tokens sets the common output budget. Requests are streaming, default to
temperature=0, and request actual usage. --temperature applies to warmup and
measured requests alike. Group throughput
is the public completion-token counter delta divided by client group wall time.
Request generation speed is (completion_tokens-1)/(elapsed-TTFT), measured after
the first generated chunk; it is a client-observed rate, not GPU kernel timing.
Startup is supplied separately by the coordinator and never enters throughput.
"""

from concurrent.futures import ThreadPoolExecutor
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import time

from check_dflash2_serving import chat, get_json, validate_graphs, validate_reply, wait_idle


PROMPTS = [
    "What is 17 + 25? Reply with only the integer.",
    "Write only a Python function add(a, b) that returns their sum.",
    "What is 19 * 3? Reply with only the integer.",
    "Write only a Python function square(x) that returns x multiplied by itself.",
    "What is 123 - 45? Reply with only the integer.",
    "Write only a Python function clamp_zero(x) returning zero for negative x and x otherwise.",
    "List the first five positive square numbers, separated by commas.",
    "Write only a Python function sum_list(values) that sums the integers using a for loop.",
]


def load_prompts(path):
    if path is None:
        return PROMPTS
    data = json.loads(path.read_text())
    if isinstance(data, list):
        return data
    prompts = json.loads((path.parent / data["prompts_file"]).read_text())
    context = "\n\n".join(data["context"])
    return [f"{context}\n\nTASK TO IMPLEMENT\n{prompt}" for prompt in prompts]


def measure(base, model, prompts, name, concurrency, request_timeout, record, max_tokens, temperature):
    before, _ = wait_idle(base, 60)
    requests = [{"model": model, "messages": [{"role": "user", "content": prompt}],
                 "temperature": temperature, "max_tokens": max_tokens, "stream": True,
                 "stream_options": {"include_usage": True}} for prompt in prompts]
    record.update(name=name, concurrency=concurrency, before_stats=before)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(chat, base, body, request_timeout) for body in requests]
        results = [future.result() for future in futures]
    record["group_seconds"] = time.monotonic() - started
    record["results"] = results
    after, record["idle_wait_seconds"] = wait_idle(base, 60)
    record["after_stats"] = after
    assert before["instance_id"] == after["instance_id"], "Server restarted during a group"
    metrics = []
    for result in results:
        reply = validate_reply(result)
        usage = reply["usage"]
        assert usage is not None, "include_usage did not produce final usage"
        tokens = usage["completion_tokens"]
        ttft = result["ttft_seconds"]
        assert tokens > 0 and ttft is not None, "Request generated no observable tokens"
        metrics.append({
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": tokens, "ttft_seconds": ttft,
            "request_seconds": result["elapsed_seconds"],
            "generation_tokens_per_second": (tokens - 1) / (result["elapsed_seconds"] - ttft),
            "finish_reason": reply["choices"][0]["finish_reason"],
        })
    record["request_metrics"] = metrics
    delta = after["requests"]["completion_tokens_total"] - before["requests"]["completion_tokens_total"]
    assert delta == sum(item["completion_tokens"] for item in metrics), "Group counters differ from actual response usage"
    record["completion_tokens_delta"] = delta
    record["completion_tokens_per_second"] = delta / record["group_seconds"]
    record["observed_decode_windows"] = {}
    previous_windows = before["speculative"].get("windows", {})
    for batch, windows in after["speculative"].get("windows", {}).items():
        count = windows["windows"] - previous_windows.get(batch, {}).get("windows", 0)
        if count:
            record["observed_decode_windows"][batch] = count
    return record


def benchmark(arguments):
    base = arguments.base_url.rstrip("/")
    prompts = load_prompts(arguments.prompts_json)
    if not prompts or not all(isinstance(prompt, str) and prompt.strip() for prompt in prompts):
        raise ValueError("A workload must contain nonempty prompt strings")
    if max(arguments.concurrency) > len(prompts):
        raise ValueError("The workload needs at least as many distinct requests as the requested concurrency")
    result = {"label": arguments.label, "startup_seconds": arguments.startup_seconds,
              "prompts": prompts, "prompts_json": str(arguments.prompts_json) if arguments.prompts_json else None,
              "max_tokens": arguments.max_tokens, "temperature": arguments.temperature,
              "concurrency": arguments.concurrency,
              "rounds": arguments.rounds, "warmup_skipped": arguments.skip_warmup,
              "warmup_per_concurrency": arguments.warmup_per_concurrency,
              "min_graph_batch": arguments.min_graph_batch, "graphs_disabled": arguments.graphs_disabled,
              "groups": []}
    if arguments.output.exists():
        raise FileExistsError(arguments.output)
    try:
        assert get_json(base, "/health")["status"] == "ok", "Attach after startup is complete"
        model = get_json(base, "/v1/models")["data"][0]["id"]
        result["initial_stats"], _ = wait_idle(base, 60)
        validate_graphs(result["initial_stats"], arguments.min_graph_batch, arguments.graphs_disabled)
        if not arguments.skip_warmup and not arguments.warmup_per_concurrency:
            result["warmup"] = {}
            warmup_concurrency = min(len(prompts), max(8, max(arguments.concurrency)))
            measure(base, model, prompts, "warmup", warmup_concurrency, arguments.request_timeout,
                    result["warmup"], arguments.max_tokens, arguments.temperature)
        if arguments.warmup_per_concurrency:
            result["concurrency_warmups"] = []
        for concurrency in arguments.concurrency:
            if arguments.warmup_per_concurrency:
                warmup = {}
                result["concurrency_warmups"].append(warmup)
                measure(base, model, prompts, f"warmup_C{concurrency}", concurrency,
                        arguments.request_timeout, warmup, arguments.max_tokens, arguments.temperature)
            for round_index in range(arguments.rounds):
                record = {}
                result["groups"].append(record)
                measure(
                    base, model, prompts, f"C{concurrency}_round{round_index + 1}",
                    concurrency, arguments.request_timeout, record, arguments.max_tokens, arguments.temperature,
                )
        result["summary"] = []
        for concurrency in arguments.concurrency:
            groups = [group for group in result["groups"] if group["concurrency"] == concurrency]
            tokens = sum(group["completion_tokens_delta"] for group in groups)
            seconds = sum(group["group_seconds"] for group in groups)
            requests = [item for group in groups for item in group["request_metrics"]]
            result["summary"].append({
                "concurrency": concurrency, "rounds": len(groups),
                "actual_completion_tokens": tokens, "group_seconds": seconds,
                "prompt_tokens_min": min(item["prompt_tokens"] for item in requests),
                "prompt_tokens_max": max(item["prompt_tokens"] for item in requests),
                "completion_tokens_per_second": tokens / seconds,
                "ttft_mean_seconds": statistics.mean(item["ttft_seconds"] for item in requests),
                "ttft_median_seconds": statistics.median(item["ttft_seconds"] for item in requests),
                "request_generation_tps_median": statistics.median(item["generation_tokens_per_second"] for item in requests),
                "finish_reasons": dict(Counter(item["finish_reason"] for item in requests)),
            })
        result["final_stats"] = get_json(base, "/v1/stats")
        validate_graphs(result["final_stats"], arguments.min_graph_batch, arguments.graphs_disabled)
    except Exception as error:
        result["failure"] = {"type": type(error).__name__, "message": str(error)}
    finally:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--startup-seconds", type=float)
    parser.add_argument("--request-timeout", type=float, default=300)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--rounds", type=int, default=2)
    warmup = parser.add_mutually_exclusive_group()
    warmup.add_argument("--skip-warmup", action="store_true")
    warmup.add_argument("--warmup-per-concurrency", action="store_true")
    parser.add_argument("--prompts-json", type=Path)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    graphs = parser.add_mutually_exclusive_group()
    graphs.add_argument("--min-graph-batch", type=int)
    graphs.add_argument("--graphs-disabled", action="store_true")
    arguments = parser.parse_args()
    if arguments.rounds < 1 or arguments.max_tokens < 1 or any(value < 1 for value in arguments.concurrency):
        parser.error("concurrency, rounds, and max-tokens must be positive")
    result = benchmark(arguments)
    print(json.dumps({key: result[key] for key in ("label", "startup_seconds", "summary", "failure") if key in result}, indent=2))
    raise SystemExit(1 if "failure" in result else 0)
