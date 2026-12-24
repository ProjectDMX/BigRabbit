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
