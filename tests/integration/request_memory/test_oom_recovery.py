"""Set BIGRABBIT_URL and BIGRABBIT_OOM_FLAG for an idle server using fixture/sitecustomize.py."""

import json
import os
import time
from pathlib import Path
from uuid import uuid4

import httpx
import pytest


def get(client, path):
    return client.get(path).raise_for_status().json()


def instance(client):
    health = get(client, "/health")
    assert health["status"] == "ok" and health["instance_id"]
    return health["instance_id"]


def idle(client, previous=None):
    deadline = time.monotonic() + 30
    while True:
        active = get(client, "/v1/stats")["requests"]["active"]
        cache = get(client, "/v1/cache/status")["prefix_cache"]["runtime"]
        claims = cache["prefill_claims"]
        released = cache["prefill_claimed_bytes"] == cache["prefill_borrowed_bytes"] == 0
        if not active and released and claims == cache["prefill_returns"]:
            if previous is None or claims > previous:
                return claims
        assert time.monotonic() < deadline, (active, cache, previous)
        time.sleep(0.2)


def payload(model, path, long):
    text = "What is two plus two? Answer with one digit."
    if long:
        # Vary the prefix so cached prompts cannot bypass the allocation.
        text = f"{uuid4().hex}\n" + " hello" * 32768 + "\n" + text
    if path == "responses":
        return dict(model=model, input=text, max_output_tokens=16, temperature=0)
    args = dict(model=model, max_tokens=16, temperature=0)
    if path == "completions":
        return dict(args, prompt=text)
    return dict(args, messages=[dict(role="user", content=text)])


def check_failure(response, path):
    assert response.status_code == 503, response.text
    error = response.json()["error"]
    if path == "messages":
        assert error["type"] == "overloaded_error", error
    else:
        assert error["code"] == "inference_memory_exhausted", error


def stream_events(response):
    assert response.status_code == 200, response.read()
    assert response.headers["content-type"].startswith("text/event-stream")
    for line in response.iter_lines():
        if line.startswith("data:") and line[5:].strip() != "[DONE]":
            yield json.loads(line[5:])


def check_stream(events, path):
    last = events[-1]
    if path == "responses":
        assert last["type"] == "response.failed", last
        assert last["response"]["error"]["code"] == "server_error", last
        assert not any(e["type"] in ("response.completed", "response.incomplete") for e in events)
    elif path == "messages":
        assert last["type"] == "error" and last["error"]["type"] == "overloaded_error", last
        assert not any(e["type"] == "message_stop" for e in events)
    else:
        assert last["error"]["code"] == "inference_memory_exhausted", last
        assert not any(c.get("finish_reason") in ("length", "stop")
                       for e in events for c in e.get("choices", []))


def check_success(response, path, long):
    assert response.status_code == 200, response.text
    result = response.json()
    if path == "responses":
        assert result["status"] in ("completed", "incomplete"), result
    elif path == "messages":
        assert result["stop_reason"] in ("end_turn", "max_tokens"), result
    else:
        assert result["choices"][0]["finish_reason"] in ("stop", "length"), result
    usage = result["usage"]
    inputs, outputs = ("input", "output") if path in ("responses", "messages") else ("prompt", "completion")
    assert usage[f"{outputs}_tokens"] > 0
    if long:
        assert 30000 <= usage[f"{inputs}_tokens"] <= 40000, usage


@pytest.mark.parametrize("path,stream", [
    ("chat/completions", False), ("completions", False), ("responses", False), ("messages", False),
    ("chat/completions", True), ("completions", True), ("responses", True), ("messages", True),
], ids=["chat", "completions", "responses", "messages",
        "stream-chat", "stream-completions", "stream-responses", "stream-messages"])
def test_oom_recovery(path, stream):
    url, trigger = os.getenv("BIGRABBIT_URL"), os.getenv("BIGRABBIT_OOM_FLAG")
    if not url or not trigger:
        pytest.skip("set BIGRABBIT_URL and BIGRABBIT_OOM_FLAG for an isolated fault-injection server")
    flag = Path(trigger)
    with httpx.Client(base_url=url, timeout=600) as client:
        server = instance(client)
        model = get(client, "/v1/models")["data"][0]["id"]
        large = payload(model, path, True)
        endpoint = "/v1/" + path
        before = idle(client)
        flag.touch(exist_ok=False)
        try:
            response = client.post(endpoint, json=dict(large, stream=stream))
            assert not flag.exists(), "injection was not consumed"
        finally:
            flag.unlink(missing_ok=True)
        if stream:
            check_stream(list(stream_events(response)), path)
        else:
            check_failure(response, path)
        assert instance(client) == server
        released = idle(client, before)
        check_success(client.post(endpoint, json=payload(model, path, False)), path, False)
        check_success(client.post(endpoint, json=large), path, True)
        idle(client, released)
        assert instance(client) == server
