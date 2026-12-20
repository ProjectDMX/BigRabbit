"""Set BIGRABBIT_PREFILL_TEST_URL to an idle Qwen4 GGUF server (default settings,
--max-running-requests 50 --safety-config off, one or two GPUs)."""

import json
import os
import random
import string
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

URL = os.getenv("BIGRABBIT_PREFILL_TEST_URL", "").rstrip("/")


def api(path, **body):
    data = json.dumps(body).encode() if body else None
    request = Request(URL + path, data, {"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=300) as response:
            return json.load(response)
    except HTTPError as error:
        pytest.fail(f"{path} HTTP {error.code} {error.read().decode()}")


def released(previous):
    # The HTTP reply can precede publication of the scheduler's idle snapshot.
    deadline = time.monotonic() + 10
    while True:
        pool = api("/v1/cache/status")["prefix_cache"]["runtime"]
        if pool and pool["prefill_claims"] > previous and pool["prefill_claimed_bytes"] == 0:
            break
        assert time.monotonic() < deadline, pool
        time.sleep(0.1)
    assert pool["prefill_borrowed_bytes"] == 0
    assert pool["held_bytes"] + pool["free_bytes"] + pool["idle_bytes"] == pool["budget_bytes"]
    assert pool["used_bytes"] + pool["waste_bytes"] == pool["held_bytes"]
    return pool


@pytest.mark.skipif(not URL, reason="requires BIGRABBIT_PREFILL_TEST_URL")
def test_prefill_pool():
    stats = api("/v1/stats")
    assert stats["requests"]["active"] == 0
    assert stats["model"]["ctx"] == 1_048_576
    effective = stats["execution"]["effective"]
    assert effective["batching_policy"] == "wave"
    assert effective["dense_quant"] == "gguf"
    assert stats["speculative"]["drafter"] == "mtp"
    assert stats["speculative"]["max_draft_steps"] == 2
    options = dict(model=stats["model"]["id"], temperature=0)
    messages = [{"role": "user", "content": "What is two plus three?"}]
    reply = api("/v1/chat/completions", messages=messages, max_tokens=32, **options)
    assert reply["usage"]["completion_tokens"] > 0
    baseline = pool = released(-1)

    def complete(prompt):
        reply = api("/v1/completions", prompt=prompt, max_tokens=8, ignore_eos=True, **options)
        usage = reply["usage"]
        assert reply["choices"][0]["finish_reason"] == "length"
        assert usage["completion_tokens"] == 8
        assert usage["prompt_tokens"] == len(prompt.split())
        return usage["prompt_tokens_details"]["cached_tokens"]

    # Each space-prefixed letter is one Qwen4 token. Vary prefixes across reruns.
    rng = random.Random(stats["requests"]["completed"])
    concurrent_prefill_batches = ((2791,), (2731, 2812, 2784), (2788, 2788))
    with ThreadPoolExecutor(3) as clients:
        for sizes in ((63, 64, 65), *concurrent_prefill_batches, (8191,), (8192,), (8193,)):
            prompts = [
                " ".join(rng.sample(string.ascii_lowercase, 8)) + " x" * (n - 8) for n in sizes
            ]
            assert list(clients.map(complete, prompts)) == [0] * len(sizes)
            pool = released(pool["prefill_claims"])

    assert complete(prompts[0] + " y" * 2791) > 0
    pool = released(pool["prefill_claims"])
    claims = pool["prefill_claims"] - baseline["prefill_claims"]
    assert pool["prefill_returns"] - baseline["prefill_returns"] == claims
    assert pool["budget_bytes"] == baseline["budget_bytes"]
    assert pool["prefill_borrowed_peak_bytes"] >= baseline["prefill_borrowed_peak_bytes"]
    assert api("/health")["status"] == "ok"
    assert api("/v1/stats")["instance_id"] == stats["instance_id"]
    print(
        "prefill_borrowed_peak_bytes",
        pool["prefill_borrowed_peak_bytes"],
        "kv_host_read_bytes",
        pool["kv_host_read_bytes"] - baseline["kv_host_read_bytes"],
    )
