r"""Start one real server per case. Use the tested environment's Python and PYTHONPATH.

    python serve.py --model "$FIRST_SHARD" --gpu 0 --output /tmp/default
    python serve.py --model "$FIRST_SHARD" --gpu 0 --output /tmp/13 -- \
        --runtime-cache-gib 13 --speculative-num-steps 2
    python serve.py --model "$FIRST_SHARD" --gpu 0 --output /tmp/135 --steps 3 -- \
        --runtime-cache-gib 13.5 --speculative-num-steps 3
    python serve.py --model "$FIRST_SHARD" --gpu 0 --output /tmp/mtp4 --steps 4 -- \
        --speculative-num-steps 4

    python serve.py --model "$DENSE" --gpu 0 --output /tmp/rebuild --ctx 8192 \
        --tile 512 --policy legacy --steps 0 --rebuild-gib 2 -- --runtime-cache-gib 1 \
        --max-running-requests 4 --max-seq-len-override 8192 --text-model-only \
        --max-prefill-length 512 --speculative-method none

Options before -- specify expectations. Options after -- go to br serve.
"""

import argparse
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path

import requests


def wait_for(read, ready, timeout=60):
    deadline = time.monotonic() + timeout
    while True:
        value = read()
        if ready(value):
            return value
        if time.monotonic() >= deadline:
            raise TimeoutError(value)
        time.sleep(0.25)


def exercise(args, base, process):
    def health():
        if process.poll() is not None:
            raise RuntimeError(f"br exited with {process.returncode}, see {args.output}/server.log")
        try:
            state = requests.get(base + "/health", timeout=5).json()
        except requests.ConnectionError:
            return None
        assert state["status"] != "error", state
        return state["status"] == "ok" and state["maintenance"] == "serving"

    def api(path, **body):
        response = requests.request("POST" if body else "GET", base + path, json=body or None, timeout=600)
        assert response.ok, (path, response.status_code, response.text)
        return response.json()

    def record(name, data):
        (args.output / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")

    wait_for(health, bool, timeout=1200)
    model = api("/v1/models")["data"][0]
    assert model["context_length"] == model["max_model_len"] == args.ctx, model

    def complete(prompt):
        reply = api("/v1/completions", model=model["id"], prompt=prompt, max_tokens=16, temperature=0)
        assert reply["choices"][0]["finish_reason"] in ("length", "stop"), reply
        assert 0 < reply["usage"]["completion_tokens"] <= 16, reply
        return reply["usage"]

    tables = ("page_table", "token_pool")

    def held(pool):
        return tuple(pool["components"][key]["held_bytes"] for key in tables)

    def memory(label, ready=bool):
        pool = wait_for(lambda: api("/v1/cache/status")["prefix_cache"]["runtime"], ready)
        record(label, pool)
        assert pool["held_bytes"] + pool["idle_bytes"] + pool["free_bytes"] == pool["budget_bytes"]
        for key in tables:
            table = pool["components"][key]
            assert 0 <= table["used_bytes"] <= table["held_bytes"], table
        return pool

    complete("hi")
    stats = api("/v1/stats")
    record("ready", stats)
    effective = stats["execution"]["effective"]
    assert stats["model"]["ctx"] == args.ctx
    assert effective["batching_policy"] == args.policy, effective
    assert effective["speculative_num_steps"] == args.steps, effective
    if args.steps:
        assert effective["drafter"] == "mtp", effective
    idle = memory("idle")
    count = 4 if args.ctx >= 1048576 and idle["max_running_requests"] >= 4 else 1
    if count > 1:
        for key in tables:
            table = idle["components"][key]
            assert table["held_bytes"] < table["address_bytes"] // 2 + idle["granularity_bytes"], table
    if args.policy == "wave" and not args.rebuild_gib:
        assert idle["expert_lent_bytes"] > 0

    prefix = " apple" * (args.tile + 128)
    first = complete(prefix)
    assert first["prompt_tokens"] - first["prompt_tokens_details"]["cached_tokens"] > args.tile, first
    with ThreadPoolExecutor(2) as workers:
        repeated = list(workers.map(complete, (prefix + " A", prefix + " B")))
    assert any(item["prompt_tokens_details"]["cached_tokens"] > args.tile // 2 for item in repeated), repeated

    def generate(i):
        body = {"prompt": f"{i} and counting", "max_tokens": 1024, "ignore_eos": True}
        return requests.post(base + "/generate", json=body, stream=True, timeout=120)

    def grown(pool):
        return all(now > before for now, before in zip(held(pool), held(idle)))

    def drained(pool):
        return held(pool) == held(idle)

    with ExitStack() as streams, ThreadPoolExecutor(count) as workers:
        for stream in workers.map(generate, range(count)):
            streams.enter_context(stream)
            assert stream.ok, stream.text
            lines = streams.enter_context(closing(stream.iter_lines(chunk_size=1)))
            event = next(line[6:] for line in lines if line.startswith(b"data: "))
            assert "text" in json.loads(event), event
        memory("streaming", grown if count > 1 else bool)

    wait_for(lambda: api("/v1/stats")["requests"], lambda r: r["cancelled"] == count and not r["active"])
    memory("released", drained)
    complete("after cancellation")
    stats = api("/v1/stats")
    record("final", stats)
    record("requests", api("/v1/requests"))
    if args.steps:
        assert stats["speculative"]["draft_tokens"] > 0
    if args.policy == "wave":
        assert stats["scheduling"]["waves"] > 0
    if args.rebuild_gib:
        result = api("/v1/cache/rebuild", runtime_cache_gib=args.rebuild_gib)
        record("rebuild", result)
        assert result["status"] == "ok", result
        complete("after rebuild")
        rebuilt = memory("rebuilt", drained)
        assert idle["budget_bytes"] < rebuilt["budget_bytes"] <= args.rebuild_gib * 2**30


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ctx", type=int, default=1048576)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--policy", default="wave")
    parser.add_argument("--tile", type=int, default=8192)
    parser.add_argument("--rebuild-gib", type=float, help="Increase the runtime cache cap while idle")
    parser.add_argument("serve", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
        host, port = sock.getsockname()
    cmd = [
        sys.executable, "-m", "bigrabbit.cli", "serve",
        "--model", args.model, "--gpu", args.gpu, "--port", str(port),
        "--safety-config", "off", *args.serve[1:],
    ]
    with (args.output / "server.log").open("w") as log:
        print(shlex.join(cmd), file=log, flush=True)
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            exercise(args, f"http://{host}:{port}", process)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


if __name__ == "__main__":
    main()
