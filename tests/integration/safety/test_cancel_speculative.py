"""Cancel monitored requests while MTP verification for them may still be queued or running.

Runs on the Flash-Next GGUF with two MTP steps and CUDA graphs (see _flash_mtp.py):
BIGRABBIT_TEST_FLASH_MODEL, width 2560, one GPU and the native _dmi extension. Clients hang
up after a few output chunks or as the last output arrives on chat, Responses, Messages and
/generate. GET /v1/stats must show proposed drafts and verification rounds. Each request has
exactly one report, complete, or cancelled with scores only on committed positions; at
least one request must end cancelled; and the server keeps serving every protocol.
"""

from concurrent.futures import ThreadPoolExecutor
import json

from _flash_mtp import WIDTH, needs_flash, serve, speculative_stats
from test_cancel_race import STREAMED, carries_output, finishes
from test_offline import PRIVATE, check_report, make_config
from test_online import check_stream, payload, post, wait_reports

ROUNDS = 6


def hang_up(base, model, path, after):
    seen = 0
    with post(base, path, payload(path, model, True)) as stream:
        for line in stream:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            chunk = json.loads(line[5:])
            seen += carries_output(path, chunk)
            if seen >= after or finishes(path, chunk):
                break
    return seen


def check_row(row):
    assert row["status"] in ("complete", "cancelled"), row
    n, limit = row["prompt_tokens"], row["completion_tokens"]
    assert 0 <= limit <= 8
    if row["status"] == "complete":
        check_report(row, PRIVATE, limit)
        return
    # A cancelled request publishes nothing past its last committed step.
    for name, entry in row["probes"].items():
        positions = [pos for pos, _ in entry["scores"]]
        assert positions == sorted(set(positions)), name
        assert all(0 <= pos < n + max(limit - 1, 0) for pos in positions), name


@needs_flash
def test_cancel_during_speculative_verification(tmp_path):
    config = make_config(tmp_path, WIDTH)
    with serve(tmp_path, config, speculative=True, graph=True) as (base, model, report):
        requests = [(path, after) for path in STREAMED for after in (2, 8) for _ in range(ROUNDS // 2)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda item: hang_up(base, model, *item), requests))
        rows = wait_reports(report, len(requests))
        stats = speculative_stats(base)
        assert stats["enabled"] and stats["verify_steps"] > 0, stats
        assert stats["draft_tokens"] > 0, stats
        assert len({row["request_id"] for row in rows}) == len(requests)
        for row in rows:
            check_row(row)
        # Otherwise every stream finished before its hang-up and no cancellation was exercised.
        assert any(row["status"] == "cancelled" for row in rows), "NOT COVERED: no request was cancelled"
        for path in STREAMED:
            with post(base, path, payload(path, model, True)) as stream:
                check_stream(path, stream.read().decode())
        for row in wait_reports(report, len(requests) + len(STREAMED))[len(requests):]:
            assert row["status"] == "complete"
            check_report(row, PRIVATE, row["completion_tokens"])
