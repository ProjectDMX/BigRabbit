"""Disconnect right as the last output arrives, while the request may already have left the
decode queue and its final round is still in flight.

Needs the installed br CLI, one CUDA GPU, the native _dmi extension and BIGRABBIT_TEST_MODEL
(single-GPU Qwen3.5, like test_cancel_before_output; BIGRABBIT_TEST_GPU selects the device).
It reuses test_online.py's private server, whose teardown also checks that only complete
requests finalize their non-streaming probe.

Each disconnected request must still produce exactly one report, either complete (checked
like any other online report) or cancelled with scores only on committed positions; the
server must keep serving every protocol afterwards.
"""

from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from test_offline import PRIVATE
from test_online import (CHAT, GENERATE, MESSAGES, MODEL, FLASH_MODEL, RESPONSES, check_online_report,
                         check_stream, payload, post, service, wait_reports)  # noqa: F401

ROUNDS = 6
STREAMED = (CHAT, RESPONSES, MESSAGES, GENERATE)


def carries_output(path, chunk):
    if path == GENERATE:
        return bool(chunk.get("text"))
    if path == RESPONSES:
        return chunk.get("type") == "response.output_text.delta"
    if path == MESSAGES:
        return chunk.get("type") == "content_block_delta"
    return any(choice.get("delta", {}).get("content") or choice.get("delta", {}).get("reasoning_content")
               for choice in chunk.get("choices", []))


def finishes(path, chunk):
    if path == RESPONSES:
        return chunk.get("type") in ("response.output_text.done", "response.completed")
    if path == MESSAGES:
        return chunk.get("type") in ("message_delta", "message_stop")
    if path == CHAT:
        return any(choice.get("finish_reason") for choice in chunk.get("choices", []))
    return False


def disconnect_at_the_end(base, model, path):
    """Read until the eighth output chunk or the first finishing event, then hang up."""
    seen = 0
    with post(base, path, payload(path, model, True)) as stream:
        for line in stream:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            chunk = json.loads(line[5:])
            seen += carries_output(path, chunk)
            if seen >= 8 or finishes(path, chunk):
                break
    return seen


def check_disconnected(row):
    assert row["status"] in ("complete", "cancelled"), row
    if row["status"] == "complete":
        check_online_report(row)
        return
    n, limit = row["prompt_tokens"], row["completion_tokens"]
    assert 0 <= limit <= 8
    finish = row["probes"]["finish"]
    assert finish["scores"] == [] and finish["score"] is None and finish["flagged"] is False
    # Scores stop at the last committed step; they never skip a position or run past it.
    for name in ("risk", "signal"):
        positions = [pos for pos, _ in row["probes"][name]["scores"]]
        assert positions == list(range(len(positions))) and len(positions) <= n + max(limit - 1, 0)


@pytest.mark.skipif(not MODEL or bool(FLASH_MODEL), reason="needs the single-GPU Qwen3.5 model")
@pytest.mark.parametrize("service", [(4096, 4096, 2)], indirect=True)
def test_disconnect_as_the_last_output_arrives(service):
    base, model, report = service
    requests = [path for path in STREAMED for _ in range(ROUNDS)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        seen = list(pool.map(lambda path: disconnect_at_the_end(base, model, path), requests))
    assert all(count > 0 for count in seen), "a stream ended before any output"
    rows = wait_reports(report, len(requests))
    assert len({row["request_id"] for row in rows}) == len(requests)
    for row in rows:
        check_disconnected(row)

    for path in STREAMED:
        with post(base, path, payload(path, model, True)) as stream:
            check_stream(path, stream.read().decode())
    after = wait_reports(report, len(requests) + len(STREAMED))
    for row in after[len(requests):]:
        assert row["status"] == "complete"
        check_online_report(row)
    assert PRIVATE not in report.read_text()
