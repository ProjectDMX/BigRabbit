"""Bound an unchanged HTTP workload with independent public recorder snapshots."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--collector-directory", type=Path, required=True)
parser.add_argument("--client-command", type=Path, required=True)
parser.add_argument("--base-url", required=True)
parser.add_argument("--trace-meta", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--producer-revision", required=True)
args = parser.parse_args()
sys.path.insert(0, str(args.collector_directory))
from route_cohorts_http import idle_boundary

args.stats_url = args.base_url.rstrip("/") + "/v1/stats"
args.cache_url = args.base_url.rstrip("/") + "/v1/cache/status"
args.timeout, args.saved_stability, args.poll_interval = 600, 0.5, 0.25
command = json.loads(args.client_command.read_text())
args.output.parent.mkdir(parents=True, exist_ok=True)
before = idle_boundary(args)
with args.output.with_suffix(".client.stdout.jsonl").open("w") as stdout:
    with args.output.with_suffix(".client.stderr.log").open("w") as stderr:
        subprocess.run(command, stdout=stdout, stderr=stderr, check=True)
after = idle_boundary(args)
layers = before["trace_meta"]["num_layers"]
first, last = (int(boundary["trace_meta"]["saved"]) for boundary in (before, after))
if first % layers or last % layers or last - first <= 130 * layers:
    raise RuntimeError("No aligned complete window after warmup128 and tail2")
record = {"kind": "cohort", "name": "prose-c16", "family": "prose",
          "offered_concurrency": 16, "max_tokens": 512, "before": before, "after": after,
          "producer_revision": args.producer_revision, "client_command": command,
          "selection": "whole-forward interior; discard common warmup128 and trailing2 forwards",
          "scope": "Actual diagnostic C16 routes; producer is separate from timed replay sources",
          "limitation": "Not a reproduction of the original service generation trajectory"}
args.output.write_text(json.dumps(record) + "\n")
print(json.dumps({"cohort": record["name"], "first": first, "last": last,
                  "producer_revision": args.producer_revision}), flush=True)
