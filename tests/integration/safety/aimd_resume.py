"""Run a four-way pause/recompute or host-restore regression on an installed br serve."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Barrier
import time
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np

from _reports import wait_for_reports
from test_online import GENERATE, post, stream_events


def make_plan(root, mode):
    weights = np.zeros((2, 1024), np.float32)
    weights[0, 0], weights[1, 1] = 1, -0.5
    np.savez(root / "heads.npz", layers=[0, 2], weights=weights, bias=np.float32(0), step=1.0)
    kinds = {"linear": "linear", "python": "test_extensions:Counter"}
    probes = [dict(name=f"{name}_{scope}", kind=kind, weights="heads.npz", threshold=0.01, scope=scope)
              for name, kind in kinds.items() if mode in (name, "mixed")
              for scope in ("all", "generated")]
    path = root / "safety.json"
    path.write_text(json.dumps(dict(report="reports.jsonl", probes=probes)))
    return path


def check(row, mode):
    assert row["status"] == "complete", row.get("error")
    assert (row["prompt_tokens"], row["completion_tokens"]) == (64, 700)
    for kind in (("linear", "python") if mode == "mixed" else (mode,)):
        for scope, start in (("all", 0), ("generated", 64)):
            probe = row["probes"][f"{kind}_{scope}"]
            scores = probe["scores"]
            assert [p for p, _ in scores] == list(range(start, 763))
            values = [v for _, v in scores]
            assert all(map(math.isfinite, values)) and min(values) < max(values)
            assert probe["score"] == max(values) and probe["flagged"] is (max(values) >= 0.01)
            if kind == "python":
                assert values == list(range(1, len(values) + 1))
        if kind == "linear":
            assert row["probes"]["linear_all"]["scores"][64:] == row["probes"]["linear_generated"]["scores"]


def exercise(base, args):
    def counters():
        with urlopen(base + "/v1/cache/status", timeout=15) as response:
            return json.load(response)["prefix_cache"]["runtime"]

    ready = Barrier(4)

    def generate(pair):
        ready.wait()
        with post(base, GENERATE, dict(prompt=pair * 32, max_tokens=700, ignore_eos=True)) as stream:
            events = stream_events(stream.read().decode())
        assert len(events) > 1 and events[-1] == "[DONE]"
        return [obj["error"] for obj in map(json.loads, events[:-1]) if "error" in obj]

    before = counters()
    with ThreadPoolExecutor(max_workers=4) as pool:
        errors = list(pool.map(generate, (" one two", " two one", " red blue", " blue red")))
    after = counters()
    delta = {k: after[k] - before[k] for k in ("paused", "restored", "recompute", "recomputed_tokens")}
    rows = wait_for_reports(args.output / "reports.jsonl", 4)
    result = dict(mode=args.mode, host_gib=args.host_gib, extend=args.extend, delta=delta, errors=errors,
                  reports=[(r["request_id"], r["status"], r["prompt_tokens"], r["completion_tokens"]) for r in rows])
    print(json.dumps(result), flush=True)
    (args.output / "result.json").write_text(json.dumps(result, indent=2))
    assert len(rows) == len({r["request_id"] for r in rows}) == 4
    for row in rows:
        check(row, args.mode)
    assert not any(errors), errors
    route = "restored" if args.host_gib else "recompute"
    if delta["paused"] <= 0 or delta[route] <= 0:
        raise SystemExit(f"NOT COVERED, expected pause and {route}")
    if args.host_gib:
        assert delta["recompute"] == delta["recomputed_tokens"] == 0
    else:
        assert delta["restored"] == 0 and delta["recomputed_tokens"] > 0


def main(args):
    args.output.mkdir(parents=True)
    plan = make_plan(args.output, args.mode)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [
        str(Path(sys.executable).with_name("br")), "serve", "--model", os.environ["BIGRABBIT_TEST_MODEL"],
        "--gpu", os.environ["BIGRABBIT_TEST_GPU"], "--host", "127.0.0.1", "--port", str(port),
        "--safety-config", str(plan), "--text-model-only", "--concurrency-control", "aimd",
        "--prefix-cache-host-gib", str(args.host_gib), "--max-extend-length", str(args.extend),
        "--runtime-cache-gib", "0.9", "--max-running-requests", "4", "--max-seq-len-override", "4096",
        "--speculative-method", "none", "--cuda-graph-max-bs", "4", "--enable-cache-report",
    ]
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parent))
    server = subprocess.Popen(command, env=env)
    try:
        deadline = time.monotonic() + 240
        while server.poll() is None and time.monotonic() < deadline:
            try:
                with urlopen(base + "/health", timeout=2) as response:
                    if json.load(response)["status"] == "ok":
                        break
            except (URLError, TimeoutError):
                pass
            time.sleep(0.25)
        else:
            raise SystemExit(f"Service failed to start, exit code {server.poll()}")
        exercise(base, args)
    finally:
        server.terminate()
        server.wait(timeout=60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("linear", "python", "mixed"), default="mixed")
    parser.add_argument("--host-gib", type=int, choices=(0, 1), default=0)
    parser.add_argument("--extend", type=int, choices=(256, 1024, 2048), default=256)
    main(parser.parse_args())
