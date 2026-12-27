import json
import os
import time
from urllib.request import Request, urlopen

import pytest


@pytest.fixture
def prefill_server():
    """Use a dedicated idle Qwen4 1M server."""
    base = os.getenv("BIGRABBIT_PREFILL_TEST_URL")
    if not base:
        pytest.skip("Set BIGRABBIT_PREFILL_TEST_URL to an idle Qwen4 server")

    def request(path, payload=None, timeout=600):
        body = json.dumps(payload).encode() if payload is not None else None
        req = Request(base.rstrip("/") + path, body, {"Content-Type": "application/json"})
        with urlopen(req, timeout=timeout) as response:
            assert response.status == 200
            return json.load(response)

    def health():
        info = request("/health")
        assert info["status"] == "ok"
        assert info["instance_id"]
        return info["instance_id"]

    instance = health()
    model = request("/v1/models")["data"][0]["id"]
    run = str(time.time_ns())[::-1]

    def complete(index, words, max_tokens=8):
        # Change the first digit while keeping the prefix token count constant.
        prompt = f"{index}{run}" + " a" * words + "\nReply OK."
        result = request("/v1/chat/completions", {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
        })
        assert health() == instance
        usage = result["usage"]
        assert usage["prompt_tokens_details"]["cached_tokens"] == 0
        assert 0 < usage["completion_tokens"] <= max_tokens
        assert result["choices"][0]["finish_reason"] in ("stop", "length")
        return usage["prompt_tokens"]

    overhead = complete(0, 216) - 216
    return request, complete, overhead


def test_prefill_tail(prefill_server):
    """Use Qwen4 GGUF 1M with 16 slots, overflow, MTP3 and --prefill-layer-group-size 1."""
    _, complete, overhead = prefill_server
    for index, target in enumerate((40960, 39423, 32405, 40455, 216 + overhead), start=1):
        assert complete(index, target - overhead) == target


def test_prefill_returns_when_idle(prefill_server):
    """Use --cache-type naive --kv-placement tiered --max-prefill-length 2048
    --prefill-layer-group-size 2 --speculative-method none.
    """
    request, complete, overhead = prefill_server

    def runtime(timeout=10):
        return request("/v1/cache/status", timeout=timeout)["prefix_cache"]["runtime"]

    state = runtime()
    for index in (1, 2):
        before = state["prefill_claims"]
        assert complete(index, 131073 - overhead, max_tokens=1) == 131073
        deadline = time.monotonic() + 10
        while (remaining := deadline - time.monotonic()) > 0:
            state = runtime(remaining)
            if (before < state["prefill_claims"] == state["prefill_returns"]
                    and state["prefill_claimed_bytes"] == state["prefill_borrowed_bytes"] == 0):
                break
            time.sleep(0.1)
        else:
            pytest.fail(f"Prefill memory did not return to idle after {before} claims: {state}")
