"""Check cancellation and measure streaming generation on an idle, dedicated server."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen


def counts(url):
    with urlopen(url + "/v1/stats", timeout=30) as response:
        stats = json.load(response)["requests"]
    fields = (
        "active", "running", "queued", "prompt_tokens_total", "cached_prompt_tokens_total",
        "prefill_tokens_total", "completion_tokens_total",
    )
    assert all(stats[key] >= 0 for key in fields), stats
    return stats


def idle_tokens(url):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        stats = counts(url)
        if not any(stats[key] for key in ("active", "running", "queued")):
            return stats["completion_tokens_total"]
        time.sleep(0.1)
    raise AssertionError(f"Server did not drain: {stats}")


def stream(args, index, cancel=False):
    prompt = f"Example {index + 1}. The quick brown fox jumps over the lazy dog.\n" * args.prompt_repeats
    prompt += f"Count from {index + 1} to 1000, separated by commas."
    data = json.dumps({
        "model": args.model, "stream": True, "temperature": 0,
        "max_tokens": max(128, args.tokens) if cancel else args.tokens,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    request = Request(args.url + "/v1/chat/completions", data, {"Content-Type": "application/json"})
    pieces = []
    start = time.perf_counter()
    with urlopen(request, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            if event.get("error") or "choices" not in event:
                raise RuntimeError(f"Unexpected SSE payload {payload.decode()}")
            for choice in event["choices"]:
                delta = choice["delta"]
                piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if piece:
                    if cancel:
                        assert counts(args.url)["active"] > 0, "Stream already finished before disconnect"
                        return
                    if not pieces:
                        ttft = time.perf_counter() - start
                    pieces.append(piece)
        else:
            raise AssertionError("Stream closed without [DONE]")
    assert pieces, "No streamed text"
    return {"ttft_s": ttft, "elapsed_s": time.perf_counter() - start, "text": "".join(pieces)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Server root URL without /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--cancel", action="store_true", help="Disconnect during a stream before the first round")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--prompt-repeats", type=int, default=0, help="Example sentences before each request")
    args = parser.parse_args()
    before = idle_tokens(args.url)
    if args.cancel:
        stream(args, 0, cancel=True)
        after = idle_tokens(args.url)
        assert 0 <= after - before < max(128, args.tokens), "Disconnected stream ran to its limit"
        print(json.dumps({"cancelled_after_tokens": after - before}), flush=True)
        before = after

    with ThreadPoolExecutor(args.concurrency) as workers:
        for number in range(1, args.rounds + 1):
            start = time.perf_counter()
            replies = list(workers.map(lambda i: stream(args, i), range(args.concurrency)))
            elapsed = time.perf_counter() - start
            after = idle_tokens(args.url)
            generated = after - before
            assert 0 < generated <= args.concurrency * args.tokens, generated
            print(json.dumps({
                "round": number, "tokens": generated, "elapsed_s": elapsed,
                "tokens_per_s": generated / elapsed, "replies": replies,
            }, ensure_ascii=False), flush=True)
            before = after


if __name__ == "__main__":
    main()
