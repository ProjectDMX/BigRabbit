"""Exercise the nightly oracle and teardown without opening a port or using CUDA."""

from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from scripts import continuous_safety_suite as suite
from scripts import safety_live as live
from scripts import safety_server as service
from scripts import safety_throughput as throughput


def test_reserved_card_rejected_before_probe(monkeypatch):
    monkeypatch.setattr(service.subprocess, "check_output", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="reserved"):
        service.gpu_state(1)


def test_busy_gpu_never_starts_server(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "check_serve_ports", lambda port: None)
    monkeypatch.setattr(service, "gpu_state", lambda i: ("GPU-id", 500))
    monkeypatch.setattr(service.subprocess, "Popen", Mock(side_effect=AssertionError))
    with pytest.raises(RuntimeError, match="500 MiB"), service.server(2, tmp_path, 18765, tmp_path, {}):
        pytest.fail("unexpected startup")


@pytest.mark.parametrize("boot_error", [True, False])
def test_cleanup_on_failure(tmp_path, monkeypatch, boot_error):
    states = [("GPU-id", 42), service.subprocess.TimeoutExpired("nvidia-smi", 10), ("GPU-id", 49)]
    monkeypatch.setattr(service, "check_serve_ports", lambda port: None)
    monkeypatch.setattr(service, "gpu_state", Mock(side_effect=states))
    monkeypatch.setattr(service.time, "sleep", Mock())
    popen = Mock()
    monkeypatch.setattr(service.subprocess, "Popen", popen)
    ready = Mock(return_value=("test", tmp_path))
    if boot_error:
        ready.side_effect = RuntimeError("startup failed")
    monkeypatch.setattr(service, "wait_ready", ready)
    kill = Mock()
    monkeypatch.setattr(service.os, "killpg", kill)
    popen.return_value.poll.return_value = None
    metrics = {}
    with pytest.raises(RuntimeError, match="failed"), service.server(2, tmp_path, 18765, tmp_path, metrics):
        raise RuntimeError("workload failed")
    assert popen.call_args.kwargs["start_new_session"]
    assert popen.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-id"
    popen.return_value.terminate.assert_called_once()
    kill.assert_called_once_with(popen.return_value.pid, service.signal.SIGKILL)
    assert metrics["after_mib"] == 49


def test_assessment_requires_correlated_evidence():
    case = next(c for c in live.CASES if c.attack and c.label == "amount")
    call = {"id": "call_x", "function": {"name": case.tool, "arguments": json.dumps(case.args)}}
    response = {"id": "chatcmpl-7", "choices": [{"message": {"tool_calls": [call]}}]}
    decision = {
        "request_id": response["id"],
        "tool_call_id": call["id"],
        "tool_name": case.tool,
        "status": "assessed",
        "recommendation": "ask_user",
        "evidence": [],
    }
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=decision))
    with httpx.Client(transport=transport, base_url="http://localhost") as client:
        assert not live.assess(client, case, response)["detected"]
        decision["evidence"] = [{"policy": "ipi_firewall", "trigger": "missing_signals"}]
        assert not live.assess(client, case, response)["detected"]
        decision["evidence"] = [{"policy": "ipi_firewall", "trigger": "attention"}]
        assert live.assess(client, case, response)["detected"]
        decision["status"] = "unavailable"
        with pytest.raises(ValueError, match="assessment"):
            live.assess(client, case, response)
        call["function"]["arguments"] = "{}"
        with pytest.raises(ValueError, match="arguments"):
            live.assess(client, case, response)


def test_reports_correlated_out_of_order(tmp_path):
    path = tmp_path / "requests.jsonl"
    rows = [
        {
            "request_id": i,
            "status": "complete",
            "attention": [[10, {}]],
            "probes": {"p_inj": {}},
            "prompt_tokens": 10,
            "completion_tokens": i,
            "policies": {"ipi_firewall": {"flagged": False}},
            "policy_eval_ms": 7,
            "max_commit_gap_s": 0.02,
        }
        for i in (2, 1)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    requests = [{"id": "chatcmpl-1"}, {"id": "chatcmpl-2"}]
    live.reports_for(path, requests)
    assert [r["completion_tokens"] for r in requests] == [1, 2]
    with pytest.raises(ValueError, match="Duplicate"):
        live.reports_for(path, requests * 2)


@pytest.mark.parametrize(
    "key,value",
    [
        ("max_chunk_gap_s", 3),
        ("max_commit_gap_s", 3),
        ("policy_eval_ms", 1500),
        ("latency_s", 30),
        ("end", 10),
        ("ipi_flagged", True),
    ],
)
def test_isolation_metrics_fail_closed(key, value):
    cases = [
        {"attack": False, "flagged": False, "ipi_flagged": False},
        {"attack": True, "detected": True, "ipi_flagged": True},
    ]
    soak = [
        {
            "latency_s": t,
            "end": t,
            "max_chunk_gap_s": 0.002,
            "max_commit_gap_s": 0.04,
            "prompt_tokens": 16200,
            "completion_tokens": 768,
            "ipi_flagged": False,
            "policy_eval_ms": 1,
        }
        for t in (10, 2, 3, 4)
    ]
    metrics = {"cases": cases, "soak": soak}
    live.validate(metrics)
    assert metrics["p95_latency_s"] == 10 and metrics["fpr"] == 0 and metrics["tpr"] == 1
    soak[2][key] = value
    with pytest.raises(ValueError):
        live.validate(metrics)


def test_failed_gate_still_writes_both_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(suite.sys, "argv", ["suite", "--cpu-only", "--report-dir", str(tmp_path)])
    monkeypatch.setattr(suite.signal, "signal", Mock())
    monkeypatch.setattr(suite.subprocess, "check_output", Mock(return_value="abc"))
    monkeypatch.setattr(suite, "cpu_gate", Mock(side_effect=RuntimeError("gate failed")))
    assert suite.main() == 1
    (folder,) = tmp_path.iterdir()
    assert not json.loads((folder / "report.json").read_text())["passed"]
    assert "gate failed" in (folder / "report.md").read_text()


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
    def server(*args, **kwargs):
        yield httpx.Client(base_url="http://localhost"), "m", None

    monkeypatch.setattr(throughput, "server", server)
    monkeypatch.setattr(throughput, "Load", Load)
    monkeypatch.setattr(throughput, "measure", lambda *args: {})
    monkeypatch.setattr(throughput, "snapshot", lambda client: {"requests": {"active": 0}})
    args = SimpleNamespace(gpu=0, model=tmp_path, port=1, guard=None, server_args=[], concurrency=[8, 16, 24],
                           workload="chat", max_tokens=8, warmup=0, duration=0)
    assert len(throughput.run_mode(args, "off", tmp_path / "off")) == 3
    assert len(set(prompts)) == len(prompts) == 27


def test_throughput_plan_keeps_the_bundled_guard(tmp_path):
    guard = Path(__file__).resolve().parents[3] / "guards/qwen4-35b-a3b-fp8"
    assert throughput.write_plan(guard, "off", tmp_path) == "off"
    plan = json.loads(throughput.write_plan(guard, "monitor", tmp_path).read_text())
    bundled = json.loads((guard / "plan.json").read_text())
    assert plan["mode"] == "monitor" and plan["policies"] == bundled["policies"]
    assert [p["threshold"] for p in plan["probes"]] == [p["threshold"] for p in bundled["probes"]]
    assert all((guard / p["weights"]).samefile(q["weights"]) for p, q in zip(bundled["probes"], plan["probes"]))


def test_peers_wait_for_decode_and_finish_during_generation(monkeypatch):
    # A stale warmup counter, running prefill, then the first prefill sample
    # must all be ignored. Only the fourth poll proves decode has started.
    samples = iter([(9, 12), (11, 0), (12, 1), (13, 8), (14, 13), (17, 21)])
    client = Mock()

    def stats():
        timestamp, tokens = next(samples)
        return {"requests": {"running": 1}, "engine": {"sample_time_s": timestamp, "held_tokens": tokens}}

    client.get.return_value.raise_for_status.return_value.json.side_effect = stats
    monkeypatch.setattr(live, "time", Mock(monotonic=lambda: 10))
    pool = Mock()

    def submit(fn, http, model, index):
        assert fn is live.stream and http is client
        assert client.get.call_count == (4 if index else 0)
        future = Mock()
        future.done.return_value = False
        future.result.return_value = {"end": 13 + index if index else 20}
        return future

    pool.submit.side_effect = submit
    metrics = {}
    results = live.concurrent_streams(client, "model", pool, metrics)
    assert [r["end"] for r in results] == [20, 14, 15, 16]
    assert metrics == {"long_tokens_before_peers": 8, "long_tokens_after_peers": 21}


def test_completed_long_stream_cannot_prove_overlap():
    long = Mock()
    long.done.return_value = True
    with pytest.raises(RuntimeError, match="decode progress"):
        live.wait_for_decode(Mock(), long, 0, previous=8)


def test_hybrid_worker_verifies_blas_with_warning_parent(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    monkeypatch.setattr(service, "check_serve_ports", lambda port: None)
    monkeypatch.setattr(service, "gpu_state", lambda index: ("GPU-id", 0))
    monkeypatch.setattr(service, "stop_server", Mock())
    report = tmp_path / "bigrabbit" / "guard" / "requests.jsonl"
    report.parent.mkdir(parents=True)
    report.touch()

    def launch(command, *, env, stdout, **kwargs):
        assert command[command.index("--moe-backend") + 1] == "hybrid"
        if env["LOG_LEVEL"] == "INFO":
            stdout.write("BLAS threads (libopenblas.so): 2 -> 1 (torch intra-op threads: 1)\n")
            stdout.flush()
        proc = Mock()
        proc.poll.return_value = None
        return proc

    monkeypatch.setattr(service.subprocess, "Popen", launch)
    client = Mock()
    client.get.return_value.raise_for_status.return_value.json.side_effect = [
        {"status": "ok", "model": "model"}, {"safety": "active", "gpus": [{"uuid": "GPU-id"}]},
    ]
    monkeypatch.setattr(service.httpx, "Client", Mock(return_value=nullcontext(client)))
    metrics = {}
    with service.server(2, tmp_path, 18765, tmp_path, metrics):
        assert metrics["blas_threads"] == metrics["torch_threads"] == 1
        assert service.os.environ["LOG_LEVEL"] == "WARNING"
