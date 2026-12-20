"""/v1/stats lifecycle: loading, missing versus measured zero, idle decay, restart."""

import signal
import time

import pytest

from wire import CHAT, COUNT_TASK, body, call, ctl_popen, drain, end_cursor, get, new_records, stats

REPORT = pytest.mark.parametrize("server", ["report"], indirect=True)


@REPORT
def test_loading_snapshot(server):
    s = server.loading_stats
    if s is None:
        pytest.skip("no /v1/stats answer was observed while loading")
    # monitoring.md: before ready "list fields are [], pool fields are null and counters are 0"; uptime 0.
    assert s["gpus"] == [] and s["ranks"] == [] and s["shared_pool"] is None, s
    assert s["uptime_s"] == 0 and s["engine"] is None and s["execution"]["effective"] is None, s
    assert s["requests"]["completed"] == 0 and s["requests"]["prompt_tokens_total"] == 0, s


@REPORT
def test_missing_engine_report_is_null(server):
    s = server.first_stats
    if s["engine"] is not None:
        pytest.skip("the first engine report arrived before any generation")
    # Until the first engine report, missing measurements are null.
    assert s["throughput"]["engine_output_tps"] is None, s["throughput"]
    assert s["requests"]["engine_output_tokens_total"] is None, s["requests"]


@REPORT
def test_idle_rates_decay_to_measured_zero(server):
    call(server.url, CHAT, body(CHAT, server.model, "Say yes.", 8, False))
    drain(server.url)
    time.sleep(6)
    s = stats(server.url)
    t = s["throughput"]
    # monitoring.md: trailing-window rates "decay to zero when idle"; engine_counts "zeros when idle";
    # phase rates null without work in the window; engine_output_tps null only before the first engine report.
    assert s["engine"] is not None and t["engine_output_tps"] == 0 and t["engine_output_tps"] is not None, t
    assert not any(t["engine_counts"].values()), t
    assert t["prefill_tps"] == t["prefill_compute_tps"] == t["decode_tps"] == 0, t
    assert t["wave_prefill_tps"] is None and t["effective_decode_tps"] is None, t
    # monitoring.md engine.sample_age_s: the age grows while no report arrives.
    assert s["engine"]["sample_age_s"] >= 5, s["engine"]


@REPORT
def test_requests_cursor_pages_forward(server):
    base = server.url
    drain(base)
    cursor = end_cursor(base)
    replies = [call(base, CHAT, body(CHAT, server.model, f"Say {word}.", 4, False)) for word in ("yes", "no")]
    entries, after = new_records(base, cursor)
    # monitoring.md: "Poll with the returned cursor for subsequent records."
    assert [e["id"] for e in entries] == [r.id for r in replies]
    assert get(base, "/v1/requests", since=after, limit=100)["entries"] == []


@pytest.mark.parametrize("server", ["plain"], indirect=True)
def test_restart_changes_instance_and_resets_counters(server):
    if not server.restartable:
        pytest.skip("the server was not started by the tests")
    base = server.url
    call(base, CHAT, body(CHAT, server.model, COUNT_TASK, 16, False))
    before = drain(base)
    watcher = ctl_popen(base, "stats", "--watch", "--interval", "2")
    time.sleep(3)
    server.restart()
    after = stats(base)
    # monitoring.md: instance_id "changes on restart"; "Counters belong to one server process and reset on restart".
    assert after["instance_id"] != before["instance_id"]
    assert after["requests"]["completed"] == 0 and after["requests"]["prompt_tokens_total"] == 0, after["requests"]
    assert get(base, "/v1/requests", since=0, limit=10)["instance_id"] == after["instance_id"]
    time.sleep(5)
    exited = watcher.poll() is not None
    if not exited:
        watcher.send_signal(signal.SIGINT)
    _, err = watcher.communicate(timeout=30)
    # monitoring.md: while the server refuses connections the watch prints `no snapshot: <reason>` and continues;
    # "When instance_id changes, it writes `server restarted; the next interval starts now`".
    assert not exited, err[-500:]
    assert "no snapshot: " in err and "server restarted; the next interval starts now" in err, err[-1000:]
