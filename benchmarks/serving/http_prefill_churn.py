"""Continuous arrivals during streamed decode through the OpenAI HTTP API.

Each family runs a long anchor request, then periodic longer-input requests.
JSONL contains token arrival gaps, prefill request start/first-token times and
optional unmodified public stats snapshots. Server logs can share wall_time.
--trace-output separately retains exact requests, SSE events and completion text.
"""

import argparse
import concurrent.futures
import json
import os
import queue
import threading
import time
import urllib.request


RECORDS = queue.SimpleQueue()


def write_records():
    while True:
        item = RECORDS.get()
        if item is None:
            return
        output, record = item
        line = json.dumps(record)
        if output is None:
            print(line, flush=True)
        else:
            with open(output, "a") as stream:
                stream.write(line + "\n")


def emit(**record):
    RECORDS.put((None, record))


def trace(output, cohort, family, request, **record):
    if output:
        context = {"cohort": cohort, "family": family, "request": request,
                   "request_role": "anchor" if request == "anchor" else "arrival",
                   "case_id": "/".join(part for part in (cohort, family, request) if part)}
        RECORDS.put((output, {**context, **record}))


def prompt(family, paragraphs, request):
    if family == "prose":
        text = ("A city library lends books, teaches research and preserves local history. "
                "A patient librarian helps each visitor compare explanations and evidence. ")
        task = "Describe a detailed plan for the library, with many concrete examples."
    else:
        text = ("def weighted_sum(values, weights):\n"
                "    return sum(value * weight for value, weight in zip(values, weights))\n")
        task = "Explain and extend these programs, including many examples and edge cases."
    return f"Request {request}.\n" + text * paragraphs + "\n" + task


def window_delta(previous, current):
    if previous is None or previous.get("instance_id") != current.get("instance_id"):
        return None
    fields = ("windows", "gpu_ms", "wall_ms", "completion_ms", "expert_active",
              "expert_misses", "expert_fetched", "expert_admitted")
    before = previous.get("speculative", {}).get("windows", {})
    after = current.get("speculative", {}).get("windows", {})
    batches = {}
    for batch, counters in after.items():
        delta = {name: counters[name] - before.get(batch, {}).get(name, 0)
                 for name in fields if name in counters}
        if any(value < 0 for value in delta.values()):
            return None
        count = delta.get("windows", 0)
        delta["misses_per_window"] = delta.get("expert_misses", 0) / count if count else None
        delta["gpu_ms_per_window"] = delta.get("gpu_ms", 0) / count if count else None
        delta["wall_ms_per_window"] = delta.get("wall_ms", 0) / count if count else None
        batches[batch] = delta
    return batches


def sample_stats(args, family, stop):
    previous = None
    final = False
    while True:
        with urllib.request.urlopen(args.stats_url, timeout=10) as response:
            current = json.load(response)
        emit(kind="stats", family=family, wall_time=time.time(),
             resolution="interval_aggregate", delta=window_delta(previous, current), payload=current)
        previous = current
        if final:
            return
        final = stop.wait(args.stats_interval)


def stream(args, family, request, paragraphs, max_tokens, started, *, trace_output=None, cohort=None):
    body = {"model": args.model, "messages": [{"role": "user", "content":
            prompt(family, paragraphs, request)}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True}
    req = urllib.request.Request(args.base_url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    trace(trace_output, cohort, family, request, kind="request_payload", wall_time=time.time(),
          url=req.full_url, payload=body, request_json=req.data.decode())
    contents, reasonings, response_ids = [], [], []
    previous = begin = time.time()
    emit(kind="request_start", family=family, request=request, wall_time=begin,
         paragraphs=paragraphs, max_tokens=max_tokens, load=os.getloadavg())
    started.set()
    chunks = 0
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as response:
            for line in response:
                received = time.time()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                event = json.loads(payload)
                if trace_output:
                    response_id = event.get("id")
                    if response_id is not None and response_id not in response_ids:
                        response_ids.append(response_id)
                    trace(trace_output, cohort, family, request, kind="sse", wall_time=received, payload=event)
                choices = event.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                content, reasoning = delta.get("content") or "", delta.get("reasoning_content") or ""
                if trace_output:
                    contents.append(content)
                    reasonings.append(reasoning)
                if not content and not reasoning:
                    continue
                now = received
                emit(kind="chunk", family=family, request=request, chunk=chunks,
                     wall_time=now, gap_ms=(now - previous) * 1000,
                     content_characters=len(content), reasoning_characters=len(reasoning),
                     elapsed_ms=(now - begin) * 1000)
                previous = now
                chunks += 1
        emit(kind="request_end", family=family, request=request, chunks=chunks,
             wall_time=time.time(), load=os.getloadavg())
        trace(trace_output, cohort, family, request, kind="response_text", wall_time=time.time(),
              response_ids=response_ids, content="".join(contents), reasoning_content="".join(reasonings))
    except Exception as error:
        emit(kind="request_error", family=family, request=request,
             error=str(error), wall_time=time.time())
        trace(trace_output, cohort, family, request, kind="response_error", wall_time=time.time(), error=str(error),
              response_ids=response_ids, content="".join(contents), reasoning_content="".join(reasonings))
        raise


def run(args):
    emit(kind="environment", args=vars(args), wall_time=time.time(), load=os.getloadavg())
    for family in args.families:
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=args.concurrency + int(bool(args.stats_url))) as pool:
            stop = threading.Event()
            sampler = pool.submit(sample_stats, args, family, stop) if args.stats_url else None
            try:
                started = threading.Event()
                futures = [pool.submit(stream, args, family, "anchor", 2,
                                       args.anchor_tokens, started, trace_output=args.trace_output,
                                       cohort=args.cohort)]
                started.wait()
                for arrival in range(args.arrivals):
                    time.sleep(args.interval)
                    futures.append(pool.submit(stream, args, family, f"arrival-{arrival}",
                                               args.prefill_paragraphs, args.arrival_tokens, threading.Event(),
                                               trace_output=args.trace_output, cohort=args.cohort))
                for future in futures:
                    future.result()
            finally:
                stop.set()
            if sampler is not None:
                sampler.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--families", nargs="+", default=["prose", "code"],
                        choices=["prose", "code"])
    parser.add_argument("--arrivals", type=int, default=6)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--anchor-tokens", type=int, default=768)
    parser.add_argument("--arrival-tokens", type=int, default=16)
    parser.add_argument("--prefill-paragraphs", type=int, default=80)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--stats-url")
    parser.add_argument("--stats-interval", type=float, default=1.0)
    parser.add_argument("--trace-output", help="Optional diagnostic JSONL: request, SSE and assembled text")
    parser.add_argument("--cohort", help="Optional cohort label used only in diagnostic trace case IDs")
    args = parser.parse_args()
    if args.trace_output:
        with open(args.trace_output, "w"):
            pass
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as log_pool:
        writer = log_pool.submit(write_records)
        try:
            run(args)
        finally:
            RECORDS.put(None)
            writer.result()


if __name__ == "__main__":
    main()
