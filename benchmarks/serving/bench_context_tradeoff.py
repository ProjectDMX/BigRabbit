#!/usr/bin/env python3
"""Fixed-cohort initial-context versus expert-residency HTTP benchmark."""

import argparse
import asyncio
import json
from pathlib import Path
import time

import httpx
from transformers import AutoTokenizer

from bench_unified_hbm_serving import write_json


async def get_snapshot(client):
    stats, cache = await asyncio.gather(client.get("/v1/stats", timeout=10), client.get("/v1/cache/status", timeout=10))
    stats.raise_for_status()
    cache.raise_for_status()
    return {"stats": stats.json(), "cache": cache.json(), "client_time_s": time.monotonic()}


def compact(state):
    stats = state["stats"]
    return {"instance_id": stats["instance_id"], "sample_time_s": stats["sample_time_s"],
            "requests": stats["requests"], "speculative": stats.get("speculative", {}),
            "ranks": [{k: v for k, v in rank.items() if k == "rank" or "bytes" in k} for rank in stats.get("ranks", [])],
            "runtime": state["cache"]["prefix_cache"]["runtime"]}


async def calibrate(client, args, model):
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True, trust_remote_code=False)
    folder = Path(__file__).parent / "workloads"
    tasks = json.loads((folder / "coding32.json").read_text())
    corpus = tokenizer.encode((folder / "context_corpus.txt").read_text(), add_special_tokens=False)
    corpus *= args.initial_context_tokens // len(corpus) + 2
    prompts = []
    for index in range(args.concurrency):
        label = f"Independent cell {Path(args.output).stem}; initial context {args.initial_context_tokens}; request {index + 1}."
        budget = args.initial_context_tokens - 512
        for _ in range(4):
            prompt = "Reference documentation and code:\n" + tokenizer.decode(corpus[:budget]) + "\n\nTask:\n" + tasks[index % len(tasks)]
            response = await client.post("/v1/messages/count_tokens", json={
                "model": model, "system": label, "messages": [{"role": "user", "content": prompt}]})
            response.raise_for_status()
            count = response.json()["input_tokens"]
            if abs(count - args.initial_context_tokens) <= 64:
                break
            budget += args.initial_context_tokens - count
        assert abs(count - args.initial_context_tokens) <= 64, ("Initial-context calibration exceeds one 64-token page", index, count)
        messages = [{"role": "system", "content": label}, {"role": "user", "content": prompt}]
        local_count = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
        prompts.append({"messages": messages, "local_input_tokens": local_count, "observed_input_tokens": count})
    return prompts


async def stream(client, payload, record):
    record.update(started_s=time.monotonic(), first_output_s=None, last_output_s=None,
                  output_events=0, content_chars=0, reasoning_chars=0, usage=None,
                  finish_reason=None, done=False, intentional_cancel=False, error=None)
    try:
        async with client.stream("POST", "/v1/chat/completions", json=payload) as response:
            record["http_status"] = response.status_code
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    record["done"] = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(json.dumps(event["error"]))
                if event.get("usage") is not None:
                    record["usage"] = event["usage"]
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    content, reasoning = delta.get("content") or "", delta.get("reasoning_content") or ""
                    if content or reasoning:
                        now = time.monotonic()
                        record["first_output_s"] = record["first_output_s"] or now
                        record["last_output_s"] = now
                        record["output_events"] += 1
                        record["content_chars"] += len(content)
                        record["reasoning_chars"] += len(reasoning)
                    if choice.get("finish_reason") is not None:
                        record["finish_reason"] = choice["finish_reason"]
    except asyncio.CancelledError:
        record["intentional_cancel"] = True
        raise
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
    finally:
        record["ended_s"] = time.monotonic()
        record["ttft_s"] = None if record["first_output_s"] is None else record["first_output_s"] - record["started_s"]


async def run(args):
    report = {"arguments": vars(args), "passed": False, "errors": [], "requests": [], "samples": [],
              "definitions": {"context": "INITIAL input tokens, counted publicly before prefill; generation increases resident history.",
                              "output_events": "Transport events, never token counts.",
                              "generation": "ignore_eos=true, temperature=0, default thinking, max_tokens=8192; fixed cohort without refills.",
                              "mixed_prefill": "Any positive prefill-token delta in the measured window; clean adjacent intervals are retained explicitly."}}
    workers = []
    timeout = httpx.Timeout(None, connect=30)
    async with httpx.AsyncClient(base_url=args.base_url, timeout=timeout,
                                limits=httpx.Limits(max_connections=args.concurrency + 8)) as client:
        try:
            response = await client.get("/v1/models")
            response.raise_for_status()
            model = response.json()["data"][0]["id"]
            prompts = report["prompts"] = await calibrate(client, args, model)
            before = report["before"] = await get_snapshot(client)
            initial = compact(before)
            assert initial["requests"]["active"] == initial["requests"]["running"] == initial["requests"]["queued"] == 0, "Other clients are active"
            assert initial["runtime"]["evictable_bytes"] == 0 and before["cache"]["prefix_cache"]["gpu_checkpoint_count"] == 0, "GPU prefix baseline is not empty"
            log = await client.get("/v1/requests", params={"limit": 512})
            log.raise_for_status()
            cursor = log.json()["next_cursor"]
            for prompt in prompts:
                record = {"input_tokens": prompt["observed_input_tokens"]}
                report["requests"].append(record)
                payload = {"model": model, "messages": prompt["messages"], "temperature": 0,
                           "ignore_eos": True, "max_tokens": 8192, "stream": True, "stream_options": {"include_usage": True}}
                workers.append(asyncio.create_task(stream(client, payload, record)))
            prepare_end, stable_since, previous = time.monotonic() + args.prepare_timeout, None, None
            while True:
                state = await get_snapshot(client)
                sample = compact(state)
                sample["phase"] = "measure" if "start" in report else "prepare"
                report["samples"].append(sample)
                assert sample["instance_id"] == initial["instance_id"], "Server restarted"
                assert not sample["runtime"].get("kv_host_reader", False), "CPU KV attention entered main matrix"
                assert sample["runtime"].get("kv_host_read_bytes", 0) == initial["runtime"].get("kv_host_read_bytes", 0), "CPU KV reads occurred"
                assert not any(worker.done() for worker in workers), "A fixed-cohort stream terminated before intentional cancellation"
                requests = sample["requests"]
                if "start" not in report:
                    unchanged = previous and requests["prefill_tokens_total"] == previous["requests"]["prefill_tokens_total"] and requests["running"] == previous["requests"]["running"] > 0
                    if not unchanged:
                        stable_since, stable_tokens = sample["sample_time_s"], requests["completion_tokens_total"]
                    first_outputs = sum(record.get("first_output_s") is not None for record in report["requests"])
                    if unchanged and sample["sample_time_s"] - stable_since >= 3 and requests["completion_tokens_total"] > stable_tokens and first_outputs >= requests["running"]:
                        report["start"] = state
                        measure_end = time.monotonic() + args.measure_seconds
                        print(json.dumps({"phase": "measure", "running": requests["running"], "queued": requests["queued"]}), flush=True)
                    elif time.monotonic() > prepare_end:
                        raise RuntimeError("No usable stable decode window within prepare timeout")
                elif time.monotonic() >= measure_end:
                    report["end"] = state
                    break
                previous = sample
                await asyncio.sleep(0.5)
            start, end = compact(report["start"]), compact(report["end"])
            elapsed = end["sample_time_s"] - start["sample_time_s"]
            tokens = end["requests"]["completion_tokens_total"] - start["requests"]["completion_tokens_total"]
            assert elapsed > 0 and tokens > 0, "No actual output during measured interval"
            report.update(measured_seconds=elapsed, measured_output_tokens=tokens, service_tps=tokens / elapsed,
                          mixed_prefill=end["requests"]["prefill_tokens_total"] != start["requests"]["prefill_tokens_total"])
            window = [start, *[sample for sample in report["samples"] if sample["phase"] == "measure"]]
            report["clean_intervals"] = [{"start_s": a["sample_time_s"], "end_s": b["sample_time_s"],
                                          "output_tokens": b["requests"]["completion_tokens_total"] - a["requests"]["completion_tokens_total"]}
                                         for a, b in zip(window, window[1:]) if a["requests"]["prefill_tokens_total"] == b["requests"]["prefill_tokens_total"]]
            assert any(interval["output_tokens"] > 0 for interval in report["clean_intervals"]), "No clean measured decode interval"
            report["passed"] = True
        except Exception as error:
            report["errors"].append(f"{type(error).__name__}: {error}")
        finally:
            for worker in workers:
                if not worker.done():
                    worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            try:
                deadline = time.monotonic() + args.drain_timeout
                while True:
                    drained = await get_snapshot(client)
                    counts = drained["stats"]["requests"]
                    prefix = drained["cache"]["prefix_cache"]
                    if (counts["active"] == counts["running"] == counts["queued"] == 0
                            and prefix["host_inflight_bytes"] == prefix["gpu_checkpoint_count"] == 0
                            and prefix["runtime"]["evictable_bytes"] == 0):
                        break
                    if time.monotonic() > deadline:
                        raise RuntimeError("Owned requests, host transfers or idle GPU prefixes did not drain after intentional disconnect")
                    await asyncio.sleep(0.5)
                await asyncio.sleep(1)
                report["drained"] = await get_snapshot(client)
                if "before" in report:
                    report["host_read_delta"] = compact(report["drained"])["runtime"].get("kv_host_read_bytes", 0) - compact(report["before"])["runtime"].get("kv_host_read_bytes", 0)
                    assert report["host_read_delta"] == 0, "CPU KV reads occurred"
                    report["cohort_generated_tokens"] = report["drained"]["stats"]["requests"]["completion_tokens_total"] - report["before"]["stats"]["requests"]["completion_tokens_total"]
                if workers:
                    log = await client.get("/v1/requests", params={"since": cursor, "limit": 512})
                    log.raise_for_status()
                    report["request_metadata"] = log.json()
                    report["observed_request_lengths"] = [
                        {"prompt_tokens": entry["prompt_tokens"], "completion_tokens": entry["completion_tokens"],
                         "context_tokens": entry["prompt_tokens"] + entry["completion_tokens"], "outcome": entry["outcome"]}
                        for entry in log.json()["entries"] if entry["path"] == "/v1/chat/completions"
                        and isinstance(entry.get("prompt_tokens"), int) and isinstance(entry.get("completion_tokens"), int)]
            except Exception as error:
                report["errors"].append(f"{type(error).__name__}: {error}")
            report["passed"] = report["passed"] and not report["errors"]
            write_json(args.output, report)
    print(json.dumps({key: report[key] for key in ("passed", "errors", "service_tps", "mixed_prefill", "host_read_delta") if key in report}))
    return 0 if report["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--initial-context-tokens", type=int, choices=(8192, 32768, 65536), required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--measure-seconds", type=float, default=45)
    parser.add_argument("--prepare-timeout", type=float, default=600)
    parser.add_argument("--drain-timeout", type=float, default=30)
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
