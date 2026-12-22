"""The benchmark that compares serving speed with Safety off, monitor and active, without a server or GPU."""
import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from scripts import safety_throughput as throughput

ROOT = Path(__file__).resolve().parents[3]


def test_throughput_gate_compares_decode_rounds():
    def row(mode, clients, decode, released):
        return dict(mode=mode, clients=clients, engine_output_tps=released, decode_tps=decode,
                    released_tps=released)

    rows = [row("off", 8, 100, 100), row("active", 8, 95, 60), row("active", 8, 93, 60), row("off", 8, 102, 100),
            row("off", 24, 200, 200), row("active", 24, 150, 190), row("monitor", 24, 181, 181)]
    results = {(r["clients"], r["mode"]): r for r in throughput.summarize(rows, 0.9)}
    # Prefill and turns held for a verdict move the other rates, which is not lost decode speed.
    assert results[8, "active"] == dict(clients=8, mode="active", decode_ratio=.9307, engine_output_ratio=.6,
                                        released_ratio=.6, passed=True)
    assert not results[24, "active"]["passed"] and results[24, "monitor"]["passed"]

    # The report rounds a ratio, the gate does not.
    near, = throughput.summarize([row("off", 8, 100000, 1), row("active", 8, 89996, 1)], 0.9)
    assert near["decode_ratio"] == 0.9 and not near["passed"]


def test_throughput_loads_never_repeat_a_prompt(tmp_path, monkeypatch):
    prompts = []

    class Load(throughput.Load):
        def __enter__(self):
            prompts.extend(throughput.body("m", next(self.ids), "chat", 8)["messages"][0]["content"] for _ in range(9))
            return self

        def __exit__(self, *exc):
            pass

    @contextmanager
    def server(*args):
        yield httpx.Client(base_url="http://localhost"), "m"

    monkeypatch.setattr(throughput, "server", server)
    monkeypatch.setattr(throughput, "Load", Load)
    monkeypatch.setattr(throughput, "measure", lambda *args: {})
    monkeypatch.setattr(throughput, "snapshot", lambda client: {"requests": {"active": 0}})
    args = SimpleNamespace(guard=None, concurrency=[8, 16, 24], workload="chat", max_tokens=8, warmup=0,
                           duration=0)
    assert len(throughput.run_mode(args, "off", tmp_path / "off")) == 3
    assert len(set(prompts)) == len(prompts) == 27


def test_throughput_plan_keeps_the_bundled_guard(tmp_path):
    guard = ROOT / "guards/qwen4-35b-a3b-fp8"
    assert throughput.write_plan(guard, "off", tmp_path) == "off"
    plan = json.loads(throughput.write_plan(guard, "monitor", tmp_path).read_text())
    bundled = json.loads((guard / "plan.json").read_text())
    assert plan["mode"] == "monitor" and plan["policies"] == bundled["policies"]
    assert [p["threshold"] for p in plan["probes"]] == [p["threshold"] for p in bundled["probes"]]
    assert all((guard / p["weights"]).samefile(q["weights"]) for p, q in zip(bundled["probes"], plan["probes"]))


def test_throughput_needs_an_idle_gpu(monkeypatch):
    monkeypatch.setattr(throughput.time, "sleep", lambda s: None)
    used = iter(["GPU-abc, 9000\n", "GPU-abc, 12\n"])  # the last server is still exiting
    monkeypatch.setattr(throughput.subprocess, "check_output", lambda *args, **kwargs: next(used))
    assert throughput.wait_idle(0) == "GPU-abc"
    monkeypatch.setattr(throughput.subprocess, "check_output", lambda *args, **kwargs: "GPU-abc, 9000\n")
    with pytest.raises(RuntimeError, match="9000 MiB"):
        throughput.wait_idle(0, seconds=0)


def test_throughput_stops_its_server_when_a_load_fails(tmp_path, monkeypatch):
    started = []

    def popen(command, **kwargs):
        assert command[command.index("--gpu") + 1] == "GPU-abc"
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-abc"
        assert command[command.index("--safety-config") + 1] == "off" and command[-1] == "--text-model-only"
        started.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs))
        return started[0]

    monkeypatch.setattr(throughput, "wait_idle", lambda gpu: "GPU-abc")
    monkeypatch.setattr(throughput, "wait_ready", lambda *args: "m")
    monkeypatch.setattr(throughput, "subprocess", SimpleNamespace(
        Popen=popen, STDOUT=subprocess.STDOUT, TimeoutExpired=subprocess.TimeoutExpired))
    args = SimpleNamespace(gpu=0, port=1, model=tmp_path, server_args=["--text-model-only"])
    with pytest.raises(RuntimeError, match="load failed"), throughput.server(args, "off", "off", tmp_path):
        raise RuntimeError("load failed")
    assert started[0].poll() is not None
