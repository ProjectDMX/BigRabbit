"""Keep benchmark arithmetic independent from CUDA and the optional video extra."""

from pathlib import Path
import runpy
import sqlite3

import pytest

VIDEO = Path(__file__).resolve().parents[2] / "benchmarks" / "video"
summarize = runpy.run_path(str(VIDEO / "run.py"))["summarize"]
launches = runpy.run_path(str(VIDEO / "trace.py"))["launches"]


def _sample(mode, trial, ms, ok=True):
    return {
        "requested_execution": mode, "trial": trial, "ok": ok, "process_s": 30,
        "forward_ms": [1000, ms, ms], "forwards": 3, "capture_s": 0.1, "warmup_s": 0.2,
    }


def test_matched_control_medians():
    rows = [
        _sample("streamed-graph", 0, 5000), _sample("streamed-graph", 1, 105),
        _sample("streamed-graph", 2, 2000, ok=False), _sample("streamed-graph", 3, 115),
        _sample("resident-graph", 1, 100), _sample("streamed-cyclic", 1, 114),
    ]
    graph = summarize(rows)["streamed-graph"]
    assert graph["forward_ms"] == 110
    assert graph["failed_trials"] == 1
    assert graph["overhead_fraction"] == pytest.approx(0.1)
    assert graph["break_even_forwards"] == 75


def test_no_resident_denominator_or_graph_benefit():
    graph = summarize([_sample("streamed-graph", 1, 32),
                       _sample("streamed-cyclic", 1, 30)])["streamed-graph"]
    assert "overhead_fraction" not in graph
    assert graph["break_even_forwards"] is None


def test_graph_trace_intersection():
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, correlationId, start, end, graphNodeId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (deviceId, correlationId, start, end, graphNodeId, copyKind, bytes);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 42, 10, 30, 1), (0, 42, 20, 40, 2), (0, 42, 60, 80, 3);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (0, 42, 30, 50, 4, 1, 200), (0, 42, 50, 100, NULL, 1, 400);
        """)
        row, = launches(db)
    assert row["overlap_fraction"] == 0.5
    assert row["gap_ms"] == 10 / 1e6
    assert row["h2d_GB_s"] == 10


@pytest.mark.parametrize("options,suffix", [([], ".mp4"), (["--output-format", "webm"], ".webm")])
def test_runner_forwards_reference_options(tmp_path, monkeypatch, options, suffix):
    import json
    import subprocess
    import sys
    from types import SimpleNamespace

    results = tmp_path / "results"
    request = ["--model", "test", "--prompt", "rain", "--vae-dtype", "fp32", "--disable-tf32",
               "--noise-file", "noise.npz", "--validate-schedule", "sigmas.npz"]
    mode = "streamed-cyclic"

    def run(cmd, **kwargs):
        assert cmd[4:4 + len(request)] == request
        output = Path(cmd[cmd.index("--output") + 1])
        assert output.suffix == suffix
        output.write_bytes(b"clip")
        Path(cmd[cmd.index("--metrics") + 1]).write_text(json.dumps({"forwards": 1, "execution": mode}))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["run.py", "--results", str(results), "--repeats", "0",
                                     "--modes", mode, *options, "--", *request])
    assert runpy.run_path(str(VIDEO / "run.py"))["main"]() == 0
    assert json.loads((results / "samples.jsonl").read_text())["ok"]


def test_online_comparison_checks_server_configuration(tmp_path):
    from types import SimpleNamespace

    client = runpy.run_path(str(VIDEO / "serve.py"))
    noise = tmp_path / "noise.npz"
    schedule = tmp_path / "schedule.npz"
    noise.write_bytes(b"reference noise")
    schedule.write_bytes(b"reference schedule")
    args = SimpleNamespace(vae_dtype="fp32", disable_tf32=True, noise_file=noise, validate_schedule=schedule)
    expected = client["expected_settings"](args)
    metrics = {**expected, "validated_schedules": ["video", "audio"]}
    client["verify_settings"](metrics, expected)
    for key in metrics:
        with pytest.raises(ValueError):
            client["verify_settings"]({**metrics, key: None}, expected)
