#!/usr/bin/env python3
"""Closed-loop HTTP benchmark; actual server token deltas define the window."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def get_json(base_url, path, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(base_url.rstrip("/") + path, data=data,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def chat_payload(model, prompt, max_tokens, temperature=0):
    return {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature}


def stream_request(base_url, payload, timeout=600):
    result = {"started_s": time.monotonic(), "first_output_s": None,
              "last_output_s": None, "content_chars": 0, "reasoning_chars": 0,
              "output_events": 0, "usage": None, "finish_reason": None,
              "done": False, "error": None}
    request = Request(base_url.rstrip("/") + "/v1/chat/completions",
                      data=json.dumps({**payload, "stream": True,
                                       "stream_options": {"include_usage": True}}).encode(),
                      headers={"Content-Type": "application/json"})
    tokens = 0
    try:
        with urlopen(request, timeout=timeout) as response:
            result["http_status"] = response.status
            for raw in response:
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    result["done"] = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(json.dumps(event["error"]))
                if event.get("usage") is not None:
                    result["usage"] = event["usage"]
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    content = delta.get("content") or ""
                    reasoning = delta.get("reasoning_content") or ""
                    if content or reasoning:
                        now = time.monotonic()
                        if result["first_output_s"] is None:
                            result["first_output_s"] = now
                        result["last_output_s"] = now
                        result["content_chars"] += len(content)
                        result["reasoning_chars"] += len(reasoning)
                        result["output_events"] += 1
                    if choice.get("finish_reason") is not None:
                        result["finish_reason"] = choice["finish_reason"]
        if not result["done"] or result["finish_reason"] is None:
            raise RuntimeError("Stream ended without finish_reason and [DONE]")
        if result["usage"] is None or "completion_tokens" not in result["usage"]:
            raise RuntimeError("Stream ended without completion_tokens usage")
        tokens = result["usage"]["completion_tokens"]
        if type(tokens) is not int or not 0 <= tokens <= payload["max_tokens"]:
            raise RuntimeError("Invalid completion_tokens usage")
    except HTTPError as error:
        result["http_status"] = error.code
        result["error"] = error.read().decode(errors="replace")
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    result["ended_s"] = time.monotonic()
    first, last = result["first_output_s"], result["last_output_s"]
    result["ttft_s"] = None if first is None else first - result["started_s"]
    result["latency_s"] = result["ended_s"] - result["started_s"]
    result["generation_tps"] = (
        (tokens - 1) / (last - first)
        if result["error"] is None and tokens > 1 and first is not None and last > first else None)
    return result


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def summarize(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return {"count": 0}
    return {"count": len(values), "mean": statistics.mean(values),
            "median": statistics.median(values),
            "p95": values[max(0, (95 * len(values) + 99) // 100 - 1)]}


def run(args):
    prompts = json.loads(Path(args.prompts_json).read_text())
    if not prompts or not all(isinstance(prompt, str) and prompt for prompt in prompts):
        raise ValueError("prompts-json must contain a nonempty list of prompt strings")
    assert get_json(args.base_url, "/health")["status"] == "ok"
    model = get_json(args.base_url, "/v1/models")["data"][0]["id"]
    before = get_json(args.base_url, "/v1/stats")
    assert before["requests"]["running"] == before["requests"]["queued"] == 0, \
        "Benchmark requires an idle server with no other clients"
    stop = threading.Event()
    results, samples = [], []
    report = {"arguments": vars(args), "model": model, "errors": [],
              "definitions": {
                  "service_tps": "Delta requests.completion_tokens_total / delta sample_time_s; includes in-flight generation and excludes warmup/drain.",
                  "ttft_s": "HTTP send to first nonempty content or reasoning_content; includes queue, prefill and transport.",
                  "generation_tps": "(usage.completion_tokens - 1)/(last - first nonempty output arrival); transport-timed estimate, null for <=1 token or no output span.",
                  "request_summary": "Requests whose first output arrives inside the measured client window, including their full drained completion.",
                  "output_events": "SSE output events, never treated as token counts."}}

    def worker(worker_id):
        attempt = 0
        while not stop.is_set():
            prompt_index = (worker_id + attempt * args.concurrency) % len(prompts)
            result = stream_request(args.base_url, chat_payload(
                model, prompts[prompt_index], args.max_tokens, args.temperature), args.timeout_seconds)
            result.update(worker=worker_id, attempt=attempt, prompt_index=prompt_index)
            results.append(result)
            if result["error"]:
                stop.set()
            attempt += 1

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [executor.submit(worker, worker_id) for worker_id in range(args.concurrency)]
        for future in futures:
            future.add_done_callback(lambda done: stop.set() if done.exception() else None)
        try:
            if stop.wait(args.warmup_seconds):
                raise RuntimeError("A request failed during warmup")
            report["start_stats"] = get_json(args.base_url, "/v1/stats")
            report["client_window_start_s"] = time.monotonic()
            deadline = report["client_window_start_s"] + args.duration_seconds
            while time.monotonic() < deadline and not stop.is_set():
                stats = get_json(args.base_url, "/v1/stats")
                cache = get_json(args.base_url, "/v1/cache/status")
                samples.append({"client_time_s": time.monotonic(),
                                "instance_id": stats["instance_id"],
                                "sample_time_s": stats["sample_time_s"],
                                "requests": stats["requests"],
                                "runtime": cache["prefix_cache"]["runtime"]})
                stop.wait(max(0, min(1, deadline - time.monotonic())))
            report["end_stats"] = get_json(args.base_url, "/v1/stats")
            report["client_window_end_s"] = time.monotonic()
            if stop.is_set():
                raise RuntimeError("A request failed during measurement")
        except Exception as error:
            report["errors"].append(f"{type(error).__name__}: {error}")
        finally:
            stop.set()
        for future in futures:
            try:
                future.result()
            except Exception as error:
                report["errors"].append(f"Worker failed: {type(error).__name__}: {error}")
    report["drain_finished_s"] = time.monotonic()
    report["requests"] = sorted(results, key=lambda result: result["started_s"])
    report["samples"] = samples
    report["request_errors"] = sum(result["error"] is not None for result in results)
    if "start_stats" in report and "end_stats" in report:
        start, end = report["start_stats"], report["end_stats"]
        elapsed = end["sample_time_s"] - start["sample_time_s"]
        tokens = end["requests"]["completion_tokens_total"] - start["requests"]["completion_tokens_total"]
        if start["instance_id"] != end["instance_id"] or elapsed <= 0 or tokens < 0:
            report["errors"].append("Server instance changed or token/time counters went backwards")
        else:
            report.update(measured_seconds=elapsed, measured_completion_tokens=tokens,
                          service_tps=tokens / elapsed)
            if tokens == 0:
                report["errors"].append("No output tokens generated during measurement")
        measured = [result for result in results if result["first_output_s"] is not None
                    and report["client_window_start_s"] <= result["first_output_s"]
                    < report["client_window_end_s"]]
        report["request_summary"] = {
            key: summarize(result[key] for result in measured)
            for key in ("ttft_s", "generation_tps", "latency_s")}
    report["passed"] = not report["errors"] and not report["request_errors"]
    write_json(args.output, report)
    print(json.dumps({key: report[key] for key in (
        "passed", "errors", "request_errors", "service_tps", "request_summary") if key in report}))
    return 0 if report["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--warmup-seconds", type=float, default=30)
    parser.add_argument("--duration-seconds", type=float, default=120)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--timeout-seconds", type=float, default=600)
    parser.add_argument("--prompts-json", default=str(Path(__file__).parent / "workloads/coding32.json"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.concurrency < 1 or args.warmup_seconds < 0 or args.duration_seconds <= 0 or args.max_tokens < 1:
        parser.error("Require concurrency/max-tokens >= 1, warmup >= 0 and duration > 0")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
