"""Closed-loop OpenAI streaming probe. All timestamps are seconds from warmup start."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import math
from pathlib import Path
from statistics import mean, median
import sys
import threading
from time import perf_counter, time
from urllib.parse import urlsplit


class ProbeError(ValueError):
    """A diagnostic safe to publish without local paths or service details."""


def diagnostic(exc):
    return str(exc) if isinstance(exc, ProbeError) else type(exc).__name__


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:1919")
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--clients", type=int, required=True)
    p.add_argument("--warmup", type=float, default=0)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--duration", type=float)
    mode.add_argument("--count", type=int)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--timeout", type=float, default=600, help="socket timeout in seconds")
    a = p.parse_args()
    if a.count is not None and a.warmup:
        p.error("--count requires zero warmup")
    if a.warmup < 0 or any(v <= 0 for v in
                           (a.clients, a.timeout, a.max_tokens,
                            a.count if a.count is not None else a.duration)):
        p.error("expected positive clients, timeout, max-tokens and duration or count")
    return a


def read_prompts(path):
    ids, questions = set(), set()
    with open(path, encoding="utf-8") as f:
        for line, raw in enumerate(f, 1):
            item = json.loads(raw)
            key, messages = item["id"], item["messages"]
            question = json.dumps(messages, sort_keys=True, ensure_ascii=False)
            if not messages or key in ids or question in questions:
                raise ProbeError(f"empty messages, repeated id or repeated question at line {line}")
            ids.add(key)
            questions.add(question)
            yield key, messages
    raise ProbeError("unique prompts exhausted")


def checked(response):
    if response.status != 200:
        raise ProbeError(f"HTTP {response.status}")
    return response


def events(response):
    data = []
    for line in response:
        line = line.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
        elif line.startswith("event:") and line[6:].strip() == "error":
            raise ProbeError("SSE error event")
    if data:
        yield "\n".join(data)


def stream(response, row, now):
    chunks = row["chunks_s"]
    usage = None
    for data in events(checked(response)):
        t = now()
        if data.strip() == "[DONE]":
            row["done"] = True
            response.read()  # Drain the HTTP chunk terminator before reusing this connection.
            break
        event = json.loads(data)
        if event.get("error") is not None or event.get("type") == "error":
            raise ProbeError("server returned a stream error")
        if event.get("usage") is not None:
            usage = event["usage"]
            row["input_tokens"] = usage.get("prompt_tokens")
            row["output_tokens"] = usage.get("completion_tokens")
            details = usage.get("prompt_tokens_details") or {}
            row["cached_tokens"] = details.get("cached_tokens", usage.get("cached_tokens"))
        for choice in event.get("choices", []):
            if choice.get("error") is not None:
                raise ProbeError("server returned a choice error")
            finish = choice.get("finish_reason")
            if finish:
                if finish not in ("stop", "length"):
                    raise ProbeError("unexpected finish_reason")
                row["finish_reason"] = finish
            delta = choice.get("delta") or {}
            text = delta.get("content") or ""
            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if text or reasoning:
                chunks.append(t)
                row["visible"] |= bool(text.strip())
                row["reasoning"] |= bool(reasoning.strip())
    missing = []
    if not row["done"]:
        missing.append("[DONE]")
    if not row["finish_reason"]:
        missing.append("finish_reason")
    if (not usage or not isinstance(row["input_tokens"], int) or row["input_tokens"] < 0
            or not isinstance(row["output_tokens"], int) or row["output_tokens"] <= 0):
        missing.append("valid usage")
    if not row["visible"] and not row["reasoning"]:
        missing.append("nonempty output")
    if missing:
        raise ProbeError("stream missing " + ", ".join(missing))


def measure(a, report):
    endpoint = urlsplit(a.url)
    base = endpoint.path.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"

    def connect():
        cls = http.client.HTTPSConnection if endpoint.scheme == "https" else http.client.HTTPConnection
        return cls(endpoint.hostname, endpoint.port, timeout=a.timeout)

    conn = connect()
    try:
        conn.request("GET", base + "/models")
        with conn.getresponse() as response:
            model = json.load(checked(response))["data"][0]["id"]
        report["model"] = Path(model).name if Path(model).is_absolute() else model
    finally:
        conn.close()

    prompts = read_prompts(a.prompts)
    rows, errors = report["requests"], report["errors"]
    lock = threading.Lock()
    workers = min(a.clients, a.count) if a.count else a.clients
    deadline = a.warmup + a.duration if a.duration else math.inf

    def start():
        nonlocal epoch
        epoch = perf_counter()
        report["epoch_unix_s"] = time()

    epoch = None
    ready = threading.Barrier(workers, action=start)

    def now():
        return perf_counter() - epoch

    def worker():
        conn = connect()
        ready.wait()
        try:
            while True:
                with lock:
                    if errors or (a.count and len(rows) >= a.count) or now() >= deadline:
                        return
                    try:
                        key, messages = next(prompts)
                        body = json.dumps(dict(model=model, messages=messages, stream=True,
                                               stream_options={"include_usage": True},
                                               temperature=0, max_tokens=a.max_tokens),
                                          ensure_ascii=False).encode()
                    except Exception as exc:
                        errors.append({"error": diagnostic(exc)})
                        return
                    t = now()
                    if t >= deadline:
                        return
                    row = dict(id=key, arrival_s=t, chunks_s=[], done=False,
                               finish_reason=None, input_tokens=None, output_tokens=None,
                               cached_tokens=None, visible=False, reasoning=False)
                    rows.append(row)
                try:
                    conn.request("POST", base + "/chat/completions", body,
                                 {"Content-Type": "application/json", "Accept": "text/event-stream"})
                    with conn.getresponse() as response:
                        stream(response, row, now)
                except Exception as exc:
                    row["error"] = diagnostic(exc)
                    with lock:
                        errors.append({"id": key, "error": row["error"]})
                    return
                finally:
                    row["end_s"] = now()
                    chunks = row["chunks_s"]
                    row["first_s"] = chunks[0] if chunks else None
                    row["last_s"] = chunks[-1] if chunks else None
                    row["ttft_s"] = chunks[0] - t if chunks else None
                    row["reasoning_only"] = row["reasoning"] and not row["visible"]
                    row["generation_tps"] = None
                    if "error" not in row and chunks[-1] > chunks[0]:
                        row["generation_tps"] = (row["output_tokens"] - 1) / (chunks[-1] - chunks[0])
        finally:
            conn.close()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(worker) for _ in range(workers)]
        for job in jobs:
            job.result()
    if not errors and not rows:
        errors.append({"error": "no requests admitted"})


def distribution(values):
    values = sorted(x for x in values if x is not None)
    if not values:
        return {"n": 0}
    return dict(n=len(values), mean=mean(values), p50=median(values),
                p95=values[math.ceil(.95 * len(values)) - 1],
                p99=values[math.ceil(.99 * len(values)) - 1], max=values[-1])


def summarize(a, rows):
    start = a.warmup
    last = max(r["end_s"] for r in rows)
    stop = start + a.duration if a.duration else last
    last = max(last, stop)
    measured = [r for r in rows if r["arrival_s"] >= start]
    cached = [r["cached_tokens"] for r in measured if r["cached_tokens"] is not None]
    window_tokens = full_tokens = busy = 0
    for r in rows:
        chunks = r["chunks_s"]
        n = r["output_tokens"]
        window_tokens += n * sum(start <= t < stop for t in chunks) / len(chunks)
        full_tokens += n * sum(start <= t for t in chunks) / len(chunks)
        busy += max(0, min(stop, r["end_s"]) - max(start, r["arrival_s"]))
    return dict(window_s=stop-start, wall_s=last-start, drain_s=last-stop,
                window_output_tokens=window_tokens, full_output_tokens=full_tokens,
                window_output_tps=window_tokens/(stop-start),
                full_output_tps=full_tokens/(last-start),
                avg_inflight=busy/(stop-start), warmup_requests=len(rows)-len(measured),
                requests=len(measured), completed_in_window=sum(start <= r["end_s"] <= stop for r in rows),
                input_tokens=sum(r["input_tokens"] for r in measured),
                output_tokens=sum(r["output_tokens"] for r in measured),
                cache_known_requests=len(cached), cache_hits=sum(x > 0 for x in cached) if cached else None,
                cached_tokens=sum(cached) if cached else None,
                visible_requests=sum(r["visible"] for r in measured),
                reasoning_only_requests=sum(r["reasoning_only"] for r in measured),
                length_requests=sum(r["finish_reason"] == "length" for r in measured),
                ttft_s=distribution(r["ttft_s"] for r in measured),
                request_tps=distribution(r["generation_tps"] for r in measured))


def main():
    a = arguments()
    config = vars(a).copy()
    del config["url"]
    config.update(prompts=Path(a.prompts).name, out=Path(a.out).name)
    report = dict(config=config, model=None, requests=[], errors=[], summary=None)
    try:
        measure(a, report)
        if not report["errors"]:
            report["summary"] = summarize(a, report["requests"])
    except Exception as exc:
        report["errors"].append({"error": diagnostic(exc)})
    try:
        Path(a.out).write_text(json.dumps(report, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError as exc:
        raise SystemExit(f"{diagnostic(exc)} writing {config['out']}") from None
    print(json.dumps(report["errors"] or report["summary"], ensure_ascii=False), flush=True)
    return int(bool(report["errors"]))


if __name__ == "__main__":
    sys.exit(main())
