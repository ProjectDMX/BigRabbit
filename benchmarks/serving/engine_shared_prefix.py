"""Warm a shared prefix, then overlap two chat requests with different suffix lengths.

Regression case from Qwen3.8 Flash-Next UD-IQ3_XXS with --tp-size 2
--enable-cache-report --runtime-cache-gib 3 --max-running-requests 4
--max-seq-len-override 65536. Both requests must reach their output limits,
with a cache hit across the pair and no requests left on the dedicated server.
"""

import argparse
import json
import time
from http.client import HTTPConnection
from urllib.parse import urlsplit


def send(url, path, body=None):
    conn = HTTPConnection(url.netloc, timeout=300)
    if body is None:
        conn.request("GET", path)
    else:
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    return conn


def receive(conn, label):
    try:
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            print(f"{label} HTTP {response.status} {data.decode(errors='replace')}", flush=True)
            return None
        return json.loads(data)
    finally:
        conn.close()


def idle(url):
    deadline = time.monotonic() + 30
    while True:
        stats = receive(send(url, "/v1/stats"), "stats")["requests"]
        state = {k: stats[k] for k in ("active", "running", "queued", "cached_prompt_tokens_total")}
        if not (state["active"] or state["running"] or state["queued"]) or time.monotonic() >= deadline:
            return state
        time.sleep(0.1)


def submit(args, start, repeats, limit):
    sentence = "The museum opens every morning and offers visitors a quiet place to read by the windows.\n"
    prompt = "mixed session " + sentence * repeats
    prompt += f"Count from {start} to 1000, separated by commas. Output only the numbers."
    conn = send(args.url, "/v1/chat/completions", {
        "model": args.model, "temperature": 0, "stream": False, "max_tokens": limit,
        "messages": [{"role": "user", "content": prompt}],
    })
    return conn, repeats, limit


def report(label, request):
    conn, repeats, limit = request
    reply = receive(conn, label)
    if reply is None:
        return False
    usage = reply["usage"]
    finish = reply["choices"][0]["finish_reason"]
    print(json.dumps({
        "request": label, "repeats": repeats, "max_tokens": limit, "usage": usage, "finish_reason": finish,
    }), flush=True)
    return finish == "length" and usage["completion_tokens"] == limit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", type=urlsplit, default="http://127.0.0.1:1919", help="HTTP server root URL")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    warmed = report("warmup", submit(args, 1, 2330, 32))
    before = idle(args.url)
    print(json.dumps({"after_warmup": before}), flush=True)
    assert warmed, "Warmup failed"

    # Send both bodies before waiting for either response.
    short = submit(args, 2, 2330, 96)
    long = submit(args, 3, 3400, 32)
    short_ok = report("short", short)
    long_ok = report("long", long)
    after = idle(args.url)
    cached = after["cached_prompt_tokens_total"] - before["cached_prompt_tokens_total"]
    print(json.dumps({"final": after, "cached_prompt_tokens": cached}), flush=True)
    assert short_ok and long_ok, "Mixed requests failed or returned unexpected lengths"
    assert cached > 0, "No observed cache hit"
    assert after["active"] == after["running"] == after["queued"] == 0, after

    # Cache reports can lag the request counters.
    deadline = time.monotonic() + 5
    while True:
        status = receive(send(args.url, "/v1/cache/status"), "cache status")
        reader = status["prefix_cache"]["runtime"]["kv_host_reader"]
        if reader is False or time.monotonic() >= deadline:
            break
        time.sleep(0.2)
    print(json.dumps({"kv_host_reader": reader}), flush=True)
    assert reader is False, "Idle server still reports an active CPU history reader"


if __name__ == "__main__":
    main()
