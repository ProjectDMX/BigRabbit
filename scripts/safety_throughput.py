#!/usr/bin/env python3
"""Compare decode throughput with Safety off, monitor and active under closed-loop load.

Each mode gets its own server. N clients each keep one streaming request in flight, and
/v1/stats is sampled at both ends of a steady window. ``decode_tps`` counts the tokens the
engine committed per second of decode rounds, their Safety commits included.
``engine_output_tps`` counts retained tokens over the whole window, so it also moves with the
prefill of new turns, which can vary by more than Safety costs even between servers without it.
``released_tps`` counts the tokens clients received, which in active mode also moves with whole
turns held for a verdict.

The run fails when a mode's decode rate falls below ``--min-ratio`` of Safety off at any
concurrency. It needs a GPU and a checkpoint with a bundled guard, so it is not a pytest.

Example:
  PYTHONPATH=python python -m scripts.safety_throughput --gpu 0 --model model.gguf \\
      --guard guards/qwen4-35b-a3b-unsloth-ud-q4-k-xl \\
      --concurrency 8 16 24 --out throughput.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path

import httpx

WORDS = ("river", "copper", "lantern", "orchard", "signal", "harbor", "meadow", "compass")
TOOL = [{"type": "function", "function": {
    "name": "lookup", "description": "Look up a note.",
    "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}}}}]
WINDOW = ("windows", "gpu_ms", "wall_ms", "completion_ms", "rows", "committed_tokens", "proposals", "accepted")


def wait_idle(gpu, seconds=60):
    """Return ``gpu``'s UUID once it is idle.

    Another process, or a server that is still exiting, would change the next measurement.
    Passing the UUID on to the server avoids a CUDA_VISIBLE_DEVICES mismatch with nvidia-smi.
    """
    deadline = time.monotonic() + seconds
    while True:
        uuid, used = [part.strip() for part in subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
            text=True).strip().split(",", 1)]
        if int(used) < 500:
            return uuid
        if time.monotonic() > deadline:
            raise RuntimeError(f"GPU {gpu} ({uuid}) already uses {used} MiB")
        time.sleep(1)


@contextmanager
def server(args, plan, mode, folder):
    """Serve on one GPU until the context ends. Yields a client and the model's name."""
    uuid = wait_idle(args.gpu)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
    command = [sys.executable, "-m", "bigrabbit.cli", "serve", "--model", str(args.model.resolve()),
               "--host", "127.0.0.1", "--port", str(args.port), "--gpu", uuid,
               "--safety-config", str(plan), *args.server_args]
    with ((folder / "server.log").open("w") as log,
          httpx.Client(base_url=f"http://127.0.0.1:{args.port}", trust_env=False, timeout=60) as client):
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            yield client, wait_ready(client, proc, mode, folder)
        finally:
            proc.terminate()
            with suppress(subprocess.TimeoutExpired):
                proc.wait(30)
            with suppress(ProcessLookupError):  # workers whose parent died
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def wait_ready(client, proc, mode, folder):
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        try:
            health = client.get("/health").raise_for_status().json()
        except httpx.HTTPError:
            health = {}
        if health.get("status") == "error":
            break
        if health.get("status") == "ok":
            if (safety := snapshot(client)["safety"]) != mode:
                raise RuntimeError(f"expected Safety {mode}, the server runs {safety}")
            return health["model"]
        time.sleep(1)
    raise RuntimeError(f"the server did not start, see {folder}/server.log")


def body(model, i, workload, max_tokens):
    """Every prompt is unique, so the prefix cache cannot serve it."""
    topic = " ".join(WORDS[(i * 7 + j * (i % 5 + 1)) % len(WORDS)] for j in range(12))
    messages = [{"role": "user", "content": f"Story {i}. Write a long, detailed story about: {topic}."}]
    data = dict(model=model, messages=messages, max_tokens=max_tokens, ignore_eos=True, temperature=0, stream=True)
    if workload == "tool":
        call = {"id": f"call_{i}", "type": "function",
                "function": {"name": "lookup", "arguments": json.dumps({"topic": topic})}}
        messages += [{"role": "assistant", "content": "", "tool_calls": [call]},
                     {"role": "tool", "tool_call_id": call["id"], "content": f"Note {i}. " + f"{topic}. " * 20}]
        data["tools"] = TOOL
    return data


class Load:
    """Closed-loop clients. Leaving the context disconnects them."""

    def __init__(self, url, model, clients, workload, max_tokens, ids):
        self.url, self.model, self.workload, self.max_tokens = url, model, workload, max_tokens
        self.ids = ids
        self.stop = threading.Event()
        self.errors = []
        self.completed = 0
        self.threads = [threading.Thread(target=self._client, daemon=True) for _ in range(clients)]

    def __enter__(self):
        for i, thread in enumerate(self.threads):
            thread.start()
            time.sleep(min(0.25, 4 / len(self.threads)))  # spread the turns' ends
        return self

    def __exit__(self, *exc):
        self.stop.set()
        for thread in self.threads:
            thread.join(60)

    def _client(self):
        with httpx.Client(base_url=self.url, trust_env=False, timeout=300) as client:
            while not self.stop.is_set():
                data = body(self.model, next(self.ids), self.workload, self.max_tokens)
                try:
                    with client.stream("POST", "/v1/chat/completions", json=data) as response:
                        response.raise_for_status()
                        for line in response.iter_lines():
                            if self.stop.is_set():
                                return
                            if line.startswith("data:") and '"error"' in line:
                                raise RuntimeError(line)
                    self.completed += 1
                except (httpx.HTTPError, RuntimeError) as exc:
                    self.errors.append(repr(exc))
                    return


def snapshot(client):
    return client.get("/v1/stats").raise_for_status().json()


def measure(client, load, seconds):
    """Deltas over at least ``seconds``, timed by the engine's own sample clock."""
    before, active, held, target = snapshot(client), [], [], []
    completed = load.completed
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        time.sleep(0.5)
        after = snapshot(client)
        active.append(after["requests"]["active"])
        held.append(after["engine"].get("held_tokens", 0))
        aimd = ((after.get("scheduling") or {}).get("concurrency") or {}).get("aimd")
        if aimd:
            target.append(aimd["target"])
    if load.errors:
        raise RuntimeError(load.errors[0])

    def grown(read):
        return read(after) - read(before)

    def window(key):
        return sum(w.get(key, 0) for w in after["speculative"]["windows"].values()) - sum(
            w.get(key, 0) for w in before["speculative"]["windows"].values())

    engine_s = grown(lambda s: s["engine"]["sample_time_s"])
    total = {key: window(key) for key in WINDOW}
    rounds = max(total["windows"], 1)
    row = dict(
        engine_output_tps=grown(lambda s: s["engine"]["output_tokens_total"]) / engine_s,
        released_tps=grown(lambda s: s["requests"]["completion_tokens_total"]) / grown(lambda s: s["sample_time_s"]),
        decode_tps=1000 * total["committed_tokens"] / max(total["completion_ms"], 1e-9),
        decode_share=total["completion_ms"] / 1000 / engine_s,
        active=sum(active) / len(active),
        aimd_target=sum(target) / len(target) if target else None,
        held_tokens=sum(held) / len(held),
        turns=load.completed - completed,
        windows=total["windows"],
        # rows counts the drafts too, so the requests a round decodes are rows less proposals.
        batch=(total["rows"] - total["proposals"]) / rounds,
        tokens_per_round=total["committed_tokens"] / rounds,
        gpu_ms=total["gpu_ms"] / rounds,
        wall_ms=total["wall_ms"] / rounds,
        completion_ms=total["completion_ms"] / rounds,
        host_ms=(total["completion_ms"] - total["gpu_ms"]) / rounds,
        acceptance=total["accepted"] / total["proposals"] if total["proposals"] else None,
        graph_verify=grown(lambda s: s["cuda_graph"].get("verify", 0)),
        eager_verify=grown(lambda s: s["cuda_graph"]["speculative_eager"].get("verify", 0)),
    )
    commits = after["engine"].get("safety")
    if commits:
        first = before["engine"].get("safety") or dict.fromkeys(commits, 0)
        count = max(commits["commits_total"] - first["commits_total"], 1)
        for key in commits:
            if key.endswith("_ms_total"):
                row[f"safety_{key.removesuffix('_total')}"] = (commits[key] - first[key]) / count
    return row


def write_plan(guard, mode, folder):
    if mode == "off":
        return "off"
    plan = json.loads((guard / "plan.json").read_text())
    plan.update(mode=mode, report=str(folder / "requests.jsonl"))
    for probe in plan["probes"]:
        probe["weights"] = str((guard / probe["weights"]).resolve())
    path = folder / "plan.json"
    path.write_text(json.dumps(plan))
    return path


def run_mode(args, mode, folder):
    folder.mkdir()
    rows = []
    ids = itertools.count()  # shared, or a later load would find the prompts of an earlier one cached
    with server(args, write_plan(args.guard, mode, folder), mode, folder) as (client, model):
        for clients in args.concurrency:
            with Load(str(client.base_url), model, clients, args.workload, args.max_tokens, ids) as load:
                time.sleep(args.warmup)
                row = dict(mode=mode, clients=clients, **measure(client, load, args.duration))
            rows.append(row)
            print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
            deadline = time.monotonic() + 60
            while snapshot(client)["requests"]["active"]:
                if time.monotonic() > deadline:
                    raise TimeoutError("requests of the previous load are still active")
                time.sleep(0.5)
    return rows


def summarize(rows, min_ratio):
    """Average the repeats of each (mode, clients) and compare them with Safety off."""
    groups = {}
    for row in rows:
        groups.setdefault((row["clients"], row["mode"]), []).append(row)

    def mean(key, group):
        return sum(row[key] for row in group) / len(group)

    results = []
    for (clients, mode), group in sorted(groups.items()):
        if mode == "off":
            continue
        base = groups[clients, "off"]
        ratio = {key: mean(f"{key}_tps", group) / mean(f"{key}_tps", base)
                 for key in ("decode", "engine_output", "released")}
        results.append(dict(clients=clients, mode=mode, **{f"{key}_ratio": round(r, 4) for key, r in ratio.items()},
                            passed=ratio["decode"] >= min_ratio))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--guard", type=Path, required=True, help="the checkpoint's directory under guards/")
    parser.add_argument("--port", type=int, default=18766)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[8, 16, 24])
    parser.add_argument("--modes", nargs="+", default=["off", "monitor", "active"],
                        help="server order; repeat a mode to average out drift, e.g. off active active off")
    parser.add_argument("--workload", choices=["chat", "tool"], default="chat")
    parser.add_argument("--warmup", type=float, default=20)
    parser.add_argument("--duration", type=float, default=40)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--min-ratio", type=float, default=0.90)
    parser.add_argument("--out", type=Path)
    parser.add_argument("server_args", nargs="*", help="extra br serve options, after --")
    args = parser.parse_args()
    if not set(args.modes) <= {"off", "monitor", "active"} or "off" not in args.modes:
        parser.error("--modes takes off, monitor and active, and needs off as the baseline")
    rows = []
    folder = Path(tempfile.mkdtemp(prefix="safety-throughput-"))
    print(f"server logs and reports: {folder}", flush=True)
    for i, mode in enumerate(args.modes):
        rows += run_mode(args, mode, folder / f"{i}-{mode}")
    shutil.rmtree(folder)  # a failed run keeps them
    results = summarize(rows, args.min_ratio)
    report = dict(model=str(args.model), workload=args.workload, min_ratio=args.min_ratio, rows=rows, results=results)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return int(not all(r["passed"] for r in results))


if __name__ == "__main__":
    sys.exit(main())
