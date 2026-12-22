"""Exercise report delivery without a CUDA consumer."""

import json
from threading import Event, Thread, current_thread
from time import perf_counter
from types import SimpleNamespace

import pytest

from bigrabbit.safety import runtime
from _reports import wait_for_reports


def monitor(path):
    config = SimpleNamespace(report=path, attention_layers=(), full_prompt=False, probes=[],
                             policies=SimpleNamespace(active=False))
    m = runtime.Monitor(config)
    m.projection = SimpleNamespace(groups={}, cached=(), columns={})
    m.executor = SimpleNamespace(start=lambda uid, prompt: {}, scopes=lambda record: (), run=lambda steps, score: score(),
                                 score=lambda *args: None, finalize=lambda record: None,
                                 cancel=lambda uid: None, close=lambda: None)
    return m


def start(m, uid):
    m.start(uid, [1, 2], None, [], None, None, [])
    return m.records[uid]


def test_ordered_nonblocking_reports(tmp_path, monkeypatch):
    path = tmp_path / "reports.jsonl"
    m = monitor(path)
    entered, release = Event(), Event()
    writers = []
    dumps = json.dumps

    def blocked(report, **options):
        writers.append(current_thread())
        entered.set()
        assert release.wait(5), "finish waited for JSON encoding"
        return dumps(report, **options)

    monkeypatch.setattr(runtime, "json", SimpleNamespace(dumps=blocked))
    try:
        record = start(m, 7)
        binding = SimpleNamespace(pooling="max", strict=False, spec=SimpleNamespace(threshold=.5))
        probe = record.reports["risk"] = runtime.Report(binding)
        probe.scores.append((0, 1.))
        record.attention.append((2, {0: 1.}))
        record.verdicts = {"review": {"pages": [0]}}
        step = SimpleNamespace(uid=7, tokens=[1, 2, 3], start=0, end=2, finished=True, prefix=None)
        errors, _, _ = m.commit([step])
        assert not errors and entered.wait(5)
        assert writers == [m._writer] and writers[0] is not current_thread()
        probe.scores.clear()
        record.attention.clear()
        record.verdicts["review"]["pages"].clear()
        for uid, status in [(1, "cancelled"), (7, "error")]:
            start(m, uid)
            m.finish(uid, status, "failure" if status == "error" else None)
            m.finish(uid, status, None)
        assert not m.records and len(writers) == 1
    finally:
        release.set()
        m.close()
    assert not m._writer.is_alive() and writers == [m._writer] * 3
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert [(r["request_id"], r["status"]) for r in rows] == [(7, "complete"), (1, "cancelled"), (7, "error")]
    assert rows[0]["probes"]["risk"] == {"scores": [[0, 1.]], "score": 1., "flagged": True}
    assert rows[0]["attention"] == [[2, {"0": 1.}]]
    assert rows[0]["policies"] == {"review": {"pages": [0]}}
    assert rows[2]["error"] == "failure"


def test_live_visibility_before_close(tmp_path):
    path = tmp_path / "requests.jsonl"
    path.write_bytes(b"{}\n")
    m = monitor(path)
    try:
        for uid in range(10):
            start(m, uid)
            m.finish(uid, "cancelled", None)
        rows = wait_for_reports(path, 10, offset=3)
        assert [r["request_id"] for r in rows] == list(range(10))
    finally:
        m.close()


@pytest.mark.parametrize("failure", ["write", "encode"])
def test_close_surfaces_writer_failure(tmp_path, failure):
    path = tmp_path / "reports.jsonl"
    m = monitor(tmp_path if failure == "write" else path)
    bad = start(m, 1)
    if failure == "encode":
        bad.attention.append((2, {0: float("nan")}))
    m.finish(1, "cancelled", None)
    start(m, 2)
    m.finish(2, "cancelled", None)
    with pytest.raises(RuntimeError, match="Failed to write safety report") as exc:
        m.close()
    assert not m._writer.is_alive()
    if failure == "write":
        assert isinstance(exc.value.__cause__, OSError)
    else:
        assert isinstance(exc.value.__cause__, ValueError)
        assert json.loads(path.read_text())["request_id"] == 2


def blocked_writer(monkeypatch, m):
    """Hold the writer inside json.dumps until the returned event is set."""
    entered, release = Event(), Event()
    dumps = json.dumps

    def blocked(report, **options):
        entered.set()
        assert release.wait(5), "writer was never released"
        return dumps(report, **options)

    monkeypatch.setattr(runtime, "json", SimpleNamespace(dumps=blocked))
    start(m, 0)
    m.finish(0, "cancelled", None)
    assert entered.wait(5)
    return release


def probe(record, name="risk"):
    binding = SimpleNamespace(pooling="max", strict=False, spec=SimpleNamespace(threshold=.5))
    report = record.reports[name] = runtime.Report(binding)
    return report


def finish_time(record):
    before = perf_counter()
    record.finish("complete")
    return perf_counter() - before


def test_long_finish_does_not_encode(tmp_path, monkeypatch):
    m = monitor(tmp_path / "reports.jsonl")
    release = blocked_writer(monkeypatch, m)
    try:
        record = start(m, 1)
        n = 16384
        probe(record).scores.extend((pos, .25) for pos in range(n))
        record.attention.extend((pos, {0: .5, pos // 16: .5}) for pos in range(1, n + 1))
        record.verdicts = {"ipi_firewall": {"flagged": False, "candidates": []}}
        elapsed = finish_time(record)
        assert elapsed < .05, f"{elapsed * 1000:.1f} ms"
        assert record.attention == []
    finally:
        release.set()
        m.close()
    row = json.loads((tmp_path / "reports.jsonl").read_text().splitlines()[1])
    assert len(row["probes"]["risk"]["scores"]) == len(row["attention"]) == 16384


def test_many_candidates_are_copied_quickly(tmp_path, monkeypatch):
    m = monitor(tmp_path / "reports.jsonl")
    release = blocked_writer(monkeypatch, m)
    candidates = [dict(role="tool_call", start=i, end=i + 1, mass=.5, flagged=bool(i % 2), pages=[0, 1],
                       evidence={"top": [0, 1], "signals": {"p_inj": .75}}) for i in range(500)]
    try:
        record = start(m, 1)
        record.verdicts = {"ipi_firewall": {"flagged": True, "candidates": candidates}}
        elapsed = finish_time(record)
        assert elapsed < .05, f"{elapsed * 1000:.1f} ms"
        # The queued report owns its copy. Later policy mutations cannot change it.
        candidates[0]["pages"].append(9)
        candidates.clear()
    finally:
        release.set()
        m.close()
    row = json.loads((tmp_path / "reports.jsonl").read_text().splitlines()[1])
    written = row["policies"]["ipi_firewall"]["candidates"]
    assert len(written) == 500 and written[0]["pages"] == [0, 1]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("pooled", [False, True])
def test_non_finite_score_is_rejected_at_ingress(tmp_path, value, pooled):
    m = monitor(tmp_path / "reports.jsonl")
    queued = []
    enqueue = m._enqueue
    m._enqueue = lambda report: (queued.append(json.dumps(report, allow_nan=False)), enqueue(report))
    record = start(m, 1)
    report = probe(record)
    report.seen = True
    report.receive(SimpleNamespace(valid=True, probe="risk", score=.75, start_token=0))
    report.receive(SimpleNamespace(valid=True, probe="risk", score=value, start_token=-1 if pooled else 1))
    assert report.error == "invalid score from risk"
    assert report.scores == [(0, .75)] and report.pooled is None
    m.finish(1, "cancelled", None)
    m.close()
    row = json.loads((tmp_path / "reports.jsonl").read_text())
    assert len(queued) == 1 and row["probes"]["risk"]["scores"] == [[0, .75]]


def test_finish_after_close_raises(tmp_path):
    m = monitor(tmp_path / "reports.jsonl")
    start(m, 1)
    start(m, 2)
    m.finish(1, "cancelled", None)
    m.close()
    outcome = []

    def late():
        try:
            m.finish(2, "cancelled", None)
        except RuntimeError as exc:
            outcome.append(str(exc))

    thread = Thread(target=late, daemon=True)
    thread.start()
    thread.join(5)
    assert not thread.is_alive(), "finish after close deadlocked"
    assert outcome == ["Safety monitor is closed"] and not m.records
    assert [json.loads(r)["request_id"] for r in (tmp_path / "reports.jsonl").read_text().splitlines()] == [1]


def test_active_report_times_policy_and_pre_delivery_progress(tmp_path, monkeypatch):
    path = tmp_path / "timings.jsonl"
    m = monitor(path)
    times = iter([5., 5.002, 5.020, 5.025])
    monkeypatch.setattr(runtime, "perf_counter", lambda: next(times))
    try:
        record = start(m, 7)
        m.config.policies.active = True
        monkeypatch.setattr(record, "_evaluate", lambda tokens, finished: None)
        record._advance([1, 2, 3], False)
        record._advance([1, 2, 3, 4], True)
        record.finish("complete")
    finally:
        m.close()
    row = json.loads(path.read_text())
    assert row["policy_eval_ms"] == pytest.approx(7.)
    assert row["max_commit_gap_s"] == pytest.approx(.023)


def test_failed_policy_time_excludes_commit_gap(tmp_path, monkeypatch):
    path = tmp_path / "reports.jsonl"
    m = monitor(path)
    try:
        record = start(m, 7)
        m.config.policies.active = True
        record.last_commit = 1.
        record.max_commit_gap = .25
        clock = 3.
        monkeypatch.setattr(runtime, "perf_counter", lambda: clock)

        def fail(tokens, finished):
            nonlocal clock
            clock += .125
            raise ValueError("policy failed")

        monkeypatch.setattr(record, "_evaluate", fail)
        step = SimpleNamespace(uid=7, tokens=[1, 2, 3], start=0, end=2, finished=True, prefix=None)
        errors, _, _ = m.commit([step])
        assert "policy failed" in errors[7][0]
        assert record.last_commit == 1.
    finally:
        m.close()
    report = json.loads(path.read_text())
    assert report["status"] == "error"
    assert report["policy_eval_ms"] == 125.
    assert report["max_commit_gap_s"] == .25
