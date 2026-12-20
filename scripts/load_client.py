#!/usr/bin/env python3
"""Closed-loop HTTP load for an OpenAI-compatible server (BigRabbit, Strata, ...).

N workers each keep one streaming /v1/chat/completions request in flight for --duration
seconds, cycling through a prompt set. One JSON report covers the whole run:

- output_tok_per_s: completion tokens of requests that finished inside the window / duration
- per-request decode tok/s (tokens after the first, over first-to-last chunk): median
- TTFT and inter-token gaps (between streamed chunks; one chunk is one token for BigRabbit):
  p50 / p99

Prompts: a JSONL file of {"messages": [...]} or {"prompt": "..."} lines (cycled), or
--synthetic N for N-word filler prompts, each unique so prefix caching cannot serve them.

Example:
  python scripts/load_client.py --url http://127.0.0.1:1919 --concurrency 4 \\
      --duration 3600 --prompts prompts.jsonl --max-tokens 512 --out run.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import threading
import time
import urllib.request


def _prompts(args):
    if args.synthetic:
        words = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel")
        return ([{"role": "user", "content": f"[request {i}] " + " ".join(
            words[(i + j) % len(words)] for j in range(args.synthetic))
            + "\nSummarize the list above in one sentence."}] for i in itertools.count())
    with open(args.prompts) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return itertools.cycle([r.get("messages") or [{"role": "user", "content": r["prompt"]}] for r in rows])


def _one(args, model: str, messages: list[dict]) -> dict:
    body = {"model": model, "messages": messages, "max_tokens": args.max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "temperature": args.temperature}
    req = urllib.request.Request(args.url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    sent = time.monotonic()
    stamps, tokens = [], None
    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            if event.get("usage"):
                tokens = event["usage"]["completion_tokens"]
            delta = (event.get("choices") or [{}])[0].get("delta", {})
            if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                stamps.append(time.monotonic())
    return {"sent": sent, "stamps": stamps, "tokens": tokens if tokens is not None else len(stamps),
            "done": time.monotonic()}


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--duration", type=float, default=600, help="seconds of load")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompts", help="JSONL prompt set")
    src.add_argument("--synthetic", type=int, help="filler prompt length in words")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("--out", required=True, help="JSON report path")
    args = p.parse_args()

    model = json.load(urllib.request.urlopen(args.url + "/v1/models"))["data"][0]["id"]
    prompts = _prompts(args)
    lock = threading.Lock()
    start = time.monotonic()
    end = start + args.duration
    results, errors = [], []

    def worker() -> None:
        while time.monotonic() < end:
            with lock:
                messages = next(prompts)
            try:
                r = _one(args, model, messages)
            except Exception as e:  # report, keep the load going
                errors.append(repr(e))
                continue
            with lock:
                results.append(r)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=max(0.0, end - time.monotonic()) + args.timeout)

    inside = [r for r in results if r["done"] <= end and r["stamps"]]
    ttft = [r["stamps"][0] - r["sent"] for r in inside]
    gaps = [b - a for r in inside for a, b in zip(r["stamps"], r["stamps"][1:])]
    decode = [(r["tokens"] - 1) / (r["stamps"][-1] - r["stamps"][0])
              for r in inside if r["tokens"] > 1 and r["stamps"][-1] > r["stamps"][0]]
    report = {
        "url": args.url, "model": model, "concurrency": args.concurrency,
        "duration_s": args.duration, "max_tokens": args.max_tokens, "temperature": args.temperature,
        "requests_completed": len(inside), "errors": len(errors), "first_errors": errors[:5],
        "output_tokens": sum(r["tokens"] for r in inside),
        "output_tok_per_s": sum(r["tokens"] for r in inside) / args.duration,
        "per_request_decode_tok_per_s_median": statistics.median(decode) if decode else None,
        "ttft_s": {"p50": _pct(ttft, 0.5), "p99": _pct(ttft, 0.99)},
        "inter_token_s": {"p50": _pct(gaps, 0.5), "p99": _pct(gaps, 0.99)},
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
