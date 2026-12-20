"""Run one prefill replay against a fresh, otherwise idle OpenAI-compatible service."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from _reports import wait_for_reports

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("base_url")
parser.add_argument("directory", type=Path, help="directory containing the service's reports.jsonl")
parser.add_argument("--short", action="store_true")
args = parser.parse_args()
base = args.base_url.rstrip("/") + "/v1"
report = args.directory / "reports.jsonl"
offset = report.stat().st_size if report.exists() else 0
with urlopen(base + "/models", timeout=15) as response:
    model = json.load(response)["data"][0]["id"]


def counters():
    with urlopen(base + "/cache/status", timeout=15) as response:
        cache = json.load(response)["prefix_cache"]
    counts = {k: cache[k] for k in ("gpu_reused_tokens", "checkpoint_evicted")}
    counts.update({k: cache["runtime"][k] for k in ("short_prefill", "paused", "recompute", "recomputed_tokens")})
    return counts


def submit(prompt, count, group, stream=False):
    body = dict(model=model, prompt=prompt, cache_group=group, stream=stream,
                max_tokens=count, temperature=0, top_k=1, ignore_eos=True)
    request = Request(base + "/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        response = urlopen(request, timeout=300)
    except HTTPError as exc:
        if stream:
            raise
        return dict(status=exc.code, error=json.load(exc)["error"])
    if stream:
        return response
    with response:
        return dict(status=response.status, usage=json.load(response)["usage"])


def run_pair():
    group = uuid4().hex
    prefix = " one two" * 2112
    warm = submit(prefix, 1, group)
    assert warm["status"] == 200, warm
    assert warm["usage"]["prompt_tokens"] == 4224 and warm["usage"]["completion_tokens"] == 1
    before = counters()
    limit = 512 if args.short else 8320
    follower = None
    with ThreadPoolExecutor(max_workers=1) as pool, submit(" red blue" * 1408, limit, uuid4().hex, True) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            assert "error" not in event, event.get("error")
            if follower is None and any(c["text"] for c in event["choices"]):
                follower = pool.submit(submit, prefix + " left right" * 2848, 8, group)
        else:
            raise AssertionError("Stream A ended without [DONE]")
        assert follower is not None, "No text from A"
        result = follower.result()
    after = counters()
    delta = {k: after[k] - v for k, v in before.items()}
    rows = wait_for_reports(report, 3, offset)
    summary = dict(warm=warm, follower=result, before=before, after=after, delta=delta,
                   reports=[(r["request_id"], r["status"], r["prompt_tokens"], r["completion_tokens"]) for r in rows])
    print(json.dumps(summary))
    (args.directory / "result.json").write_text(json.dumps(summary, indent=2))
    assert len(rows) == len({r["request_id"] for r in rows}) == 3
    replay = delta["recomputed_tokens"]
    depth_ok = 0 < replay < 4224 if args.short else replay > 4224
    events = ("short_prefill", "paused", "recompute", "checkpoint_evicted")
    if delta["gpu_reused_tokens"] != 4224 or not depth_ok or any(delta[k] <= 0 for k in events):
        raise SystemExit(f"NOT COVERED, expected a paused prefill, eviction and replay after a 4224-token hit: {delta}")
    assert result["status"] == 200, result
    assert result["usage"]["prompt_tokens"] == 9920 and result["usage"]["completion_tokens"] == 8
    rows.sort(key=lambda r: r["prompt_tokens"])
    for row, (prompt, count) in zip(rows, [(2816, limit), (4224, 1), (9920, 8)]):
        assert row["status"] == "complete", row.get("error")
        assert (row["prompt_tokens"], row["completion_tokens"]) == (prompt, count)
        probe = row["probes"]["all"]
        assert len(probe["scores"]) == prompt + count - 1
        assert all(pos == i and math.isfinite(v) for i, (pos, v) in enumerate(probe["scores"]))
        assert probe["score"] == max(v for _, v in probe["scores"])
    original = rows[1]["probes"]["all"]["scores"]
    assert len({score for _, score in original}) > 1
    assert rows[2]["probes"]["all"]["scores"][:4224] == original


run_pair()
