"""Arm the test allocator only after a stream has delivered several output chunks."""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from test_oom_recovery import check_stream, check_success, get, idle, instance, payload, stream_events


def chunk(event):
    kind = event.get("type")
    if kind == "content_block_delta":
        delta = event["delta"]
        return bool(delta.get("text") or delta.get("thinking"))
    if kind in ("response.output_text.delta", "response.reasoning_text.delta",
                "response.reasoning_summary_text.delta"):
        return bool(event["delta"])
    return any(c["delta"].get("content") or c["delta"].get("reasoning_content")
               for c in event.get("choices", []))


def check_interruption(events, path):
    check_stream(events, path)
    last = max(i for i, event in enumerate(events) if chunk(event))
    tail = events[last + 1:]
    if path == "responses":
        assert not any(e["type"].endswith(".done") for e in tail), tail
    elif path == "messages":
        for event in tail:
            if event["type"] == "content_block_stop":
                assert event["index"] != events[last]["index"], tail
            if event["type"] == "message_delta":
                assert not event["delta"].get("stop_reason"), tail


def queue_peer(client, pool, model):
    peer = pool.submit(client.post, "/v1/chat/completions", json=payload(model, "chat/completions", False))
    deadline = time.monotonic() + 10
    while not get(client, "/v1/stats")["requests"]["queued"]:
        assert not peer.done(), "peer finished before queuing was observed"
        assert time.monotonic() < deadline, "expected a queued peer with --max-running-requests 1"
        time.sleep(0.01)
    return peer


def run(client, pool, flag, args):
    server = instance(client)
    model = get(client, "/v1/models")["data"][0]["id"]
    path = "chat/completions" if args.api == "chat" else args.api
    prompt = "Count from 1 to 500, separated by commas. Do not skip any numbers."
    body = payload(model, path, False)
    if path == "responses":
        body.update(input=prompt, max_output_tokens=192)
    else:
        body["messages"][0]["content"] = prompt
        body["max_tokens"] = 192
    idle(client)
    events = []
    chunks = 0
    armed = False
    peer = None
    try:
        with client.stream("POST", "/v1/" + path, json=dict(body, stream=True)) as response:
            for event in stream_events(response):
                events.append(event)
                chunks += chunk(event)
                if chunks >= 5 and not armed:
                    if args.queued_peer:
                        peer = queue_peer(client, pool, model)
                    with flag.open("x") as marker:
                        marker.write(f"{args.mib} {args.nth}")
                    armed = True
        assert armed, ("too few nonempty chunks", events[-2:])
        assert not flag.exists(), "stream ended without consuming the injection"
        check_interruption(events, path)
    finally:
        if armed:
            flag.unlink(missing_ok=True)
    if peer is not None:
        result = peer.result()
        check_success(result, "chat/completions", False)
        message = result.json()["choices"][0]["message"]
        assert message.get("content") or message.get("reasoning_content"), message
    idle(client)
    assert instance(client) == server
    retry = client.post("/v1/" + path, json=body)
    check_success(retry, path, False)
    tokens = "completion_tokens" if args.api == "chat" else "output_tokens"
    assert retry.json()["usage"][tokens] >= 5
    idle(client)
    assert instance(client) == server
    print(f"{path}  chunks before error={chunks}  queued peer={peer is not None}  retry=200  instance={server}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", choices=("chat", "responses", "messages"), default="chat")
    parser.add_argument("--mib", type=float, default=0)
    parser.add_argument("--nth", type=int, default=1)
    parser.add_argument("--queued-peer", action="store_true")
    args = parser.parse_args()
    if args.mib < 0 or args.nth < 1:
        parser.error("require --mib >= 0 and --nth >= 1")
    url, trigger = os.getenv("BIGRABBIT_URL"), os.getenv("BIGRABBIT_OOM_FLAG")
    if not url or not trigger:
        raise SystemExit("Skipped. Set BIGRABBIT_URL and BIGRABBIT_OOM_FLAG.")
    with httpx.Client(base_url=url, timeout=600) as client, ThreadPoolExecutor(1) as pool:
        run(client, pool, Path(trigger), args)
