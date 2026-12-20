"""Run against br serve --enable-cache-report with a scope=all probe named all."""

import argparse
import json
import math
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from _reports import wait_for_reports

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("base_url", help="server root, e.g. http://127.0.0.1:8000")
parser.add_argument("report", type=Path)
args = parser.parse_args()
api = args.base_url.rstrip("/") + "/v1"
with urlopen(api + "/models") as response:
    model = json.load(response)["data"][0]["id"]

group = uuid4().hex
shared_tokens = 42048
shared = " a" * shared_tokens


def runtime():
    with urlopen(api + "/cache/status") as response:
        return json.load(response)["prefix_cache"]["runtime"]


def run(suffix):
    body = dict(model=model, prompt=shared + suffix, cache_group=group, temperature=0, max_tokens=8)
    request = Request(api + "/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    offset = args.report.stat().st_size if args.report.exists() else 0
    try:
        with urlopen(request) as response:
            usage = json.load(response)["usage"]
    except HTTPError as error:
        raise SystemExit(f"HTTP {error.code}, {error.read().decode()}") from error

    row, = wait_for_reports(args.report, 1, offset)
    hit = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    length = usage["prompt_tokens"]
    count = usage["completion_tokens"]
    print(f"request={row['request_id']} prompt={length} cached={hit} completion={count}", flush=True)
    assert row["status"] == "complete"
    assert row["prompt_tokens"] == length
    assert row["completion_tokens"] == count and 0 < count <= 8
    pairs = row["probes"]["all"]["scores"]
    assert len(pairs) == length + count - 1, f"received {len(pairs)} scores"
    for index, (pos, score) in enumerate(pairs):
        assert pos == index and math.isfinite(score), f"invalid score at position {index}"
    return [value for _, value in pairs], hit, length


original, _, first = run(" b" * 26)
before = runtime()
extended, reused, second = run(" c" * 19026)
after = runtime()
delta = {key: after[key] - before[key] for key in ("paused", "restored", "recompute")}
print(f"Second request cache counter changes {delta}")
assert first < second
if reused != shared_tokens or delta["paused"] <= 0 or delta["restored"] <= 0:
    raise SystemExit(f"Long-prefix pause and restore NOT covered, cached={reused}, expected={shared_tokens}")
assert delta["recompute"] == 0, "The extended request recomputed cached positions"
assert reused < first
assert min(original[:reused]) < max(original[:reused]), "constant scores on the reused prefix"
for pos in range(reused):
    assert original[pos] == extended[pos], f"prefix score mismatch at position {pos}"
print(f"All {reused} reused scores match exactly.")
