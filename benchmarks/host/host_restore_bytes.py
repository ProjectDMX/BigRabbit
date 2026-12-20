"""Check that rank 0 restores a long host prefix exactly once on an idle server.

Serve Qwen3.8-Flash-Next IQ3 with TP2, INT8, MTP2 and 1 GiB of host cache per GPU.
Use these server flags
    --enable-cache-report --runtime-cache-gib 3 --prefix-cache-host-gib 1
    --max-running-requests 4 --max-seq-len-override 65536

Run python3 benchmarks/host/host_restore_bytes.py --rounds 1
"""

import argparse
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def api(base_url, path, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(f"{base_url}/{path}", body, {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=600) as response:
            return json.load(response)
    except HTTPError as exc:
        raise SystemExit(f"{exc}: {exc.read().decode()}") from exc


def idle(base_url):
    deadline = time.monotonic() + 30
    while api(base_url, "stats")["requests"]["active"]:
        if time.monotonic() >= deadline:
            raise SystemExit("Server still busy after 30 seconds")
        time.sleep(0.2)
    time.sleep(1)  # Allow the asynchronous cache snapshot to settle.


def restore_counters(base_url, before=None):
    idle(base_url)
    deadline = time.monotonic() + 30
    while True:
        cache = api(base_url, "cache/status")["prefix_cache"]
        counters = {k: cache[k] for k in ("h2d_bytes", "h2d_batches", "host_reused_tokens")}
        if before is None or all(counters[k] > before[k] for k in counters):
            return counters
        if time.monotonic() >= deadline:
            return counters  # Report the observed deltas even when a counter never advanced.
        time.sleep(0.2)


def chat(base_url, model, prompt):
    result = api(base_url, "chat/completions", {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 8,
    })
    if not result.get("choices"):
        raise SystemExit(f"Chat request failed: {result}")
    return result["usage"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:1919/v1", help="API URL including /v1")
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    base_url = args.base_url.rstrip("/")
    model = api(base_url, "models")["data"][0]["id"]
    idle(base_url)
    seed = time.time_ns()
    for i in range(args.rounds):
        first = chr(0x4E00 + (seed + i) % (0x9FFF - 0x4E00 + 1))
        prefix = f"{first}{seed}\n" + " apple" * 42000
        warm = chat(base_url, model, prefix)["prompt_tokens"]
        before = restore_counters(base_url)
        print(f"round={i + 1} model={model} warm_tokens={warm} before={before}", flush=True)
        usage = chat(base_url, model, prefix + " apple" * 19000)
        after = restore_counters(base_url, before)
        delta = {k: after[k] - before[k] for k in before}
        total = usage["prompt_tokens"]
        hits = usage["prompt_tokens_details"]["cached_tokens"]
        expected = {
            "h2d_bytes": hits * 832 + 57_947_144,
            "h2d_batches": 1,
            "host_reused_tokens": hits,
        }
        print(f"prompt_tokens={total} cached_tokens={hits} deltas={delta} expected={expected}", flush=True)
        if abs(warm - 42000) > 256 or abs(total - warm - 19000) > 256:
            raise SystemExit("Unexpected prompt lengths for this model")
        if not 40000 <= hits <= warm:
            raise SystemExit(f"Expected 40000 to {warm} cached tokens, got {hits}")
        if not 0 <= delta["h2d_bytes"] <= 2**30:
            raise SystemExit("Host-to-device byte counter decreased or grew by more than 1 GiB")
        if delta != expected:
            raise SystemExit(f"Expected one rank 0 host restore with deltas {expected}, got {delta}")


if __name__ == "__main__":
    main()
