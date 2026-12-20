"""`br ctl stats`, `br ctl requests` and the server's log lines."""

from contextlib import contextmanager
import re
import signal
import threading
import time

import pytest
import requests

from wire import (CHAT, COUNT_TASK, RESPONSES, body, call, check_rate, close, ctl, ctl_popen, drain, end_cursor, get,
                  json_documents, line_numbers, new_records, stats)

PLAIN = pytest.mark.parametrize("server", ["plain"], indirect=True)
# Cache reporting is on by default, so the default server is the "report" configuration.
DEFAULT = pytest.mark.parametrize("server", ["report"], indirect=True)
HEADER = r"^(\d+\.\d)s  active (\d+)  running (\d+)  queued (\d+)"
NUM = r"([\d.]+|—)"


@contextmanager
def generating(server, budget=500):
    """Keep one long generation running for the duration of the block."""
    thread = threading.Thread(target=call, args=(server.url, CHAT, body(CHAT, server.model, COUNT_TASK, budget, True)))
    thread.start()
    deadline = time.monotonic() + 120
    while not stats(server.url)["requests"]["running"]:
        assert time.monotonic() < deadline, "generation did not start"
        time.sleep(0.2)
    time.sleep(1)
    try:
        yield
    finally:
        thread.join()
        drain(server.url)


def value(text):
    return None if text == "—" else float(text)


def same_ms(printed, actual):
    return (printed is None) == (actual is None) and (actual is None or abs(printed - actual) <= 1)


@pytest.mark.parametrize("server", ["report"], indirect=True)
def test_ctl_requests_prints_each_record(server):
    base = server.url
    drain(base)
    cursor = end_cursor(base)
    call(base, CHAT, body(CHAT, server.model, "Write one short sentence about lanterns.", 24, False))
    call(base, CHAT, body(CHAT, server.model, "Say yes.", 1, True))
    drain(base)
    records = new_records(base, cursor)[0]
    result = ctl(base, "requests", "--since", str(cursor), "--limit", "100")
    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if line.startswith("request ")]
    # cli.md requests: "one completion summary line per request" (help); monitoring.md line format.
    assert len(lines) == len(records) == 2, result.stdout
    log = server.log_text() if server.log else None
    for line, r in zip(lines, records):
        e = r["engine"]
        assert line.startswith(f"request {r['id']} {r['outcome']} status {r['status']}"), (line, r)
        p, c, pct, computed, engine, released = line_numbers(
            rf"input (\d+)  cached (\d+) \(([\d.]+)%\)  computed {NUM}  output engine {NUM} released (\d+)", line)
        assert (int(p), int(c), int(released)) == (r["prompt_tokens"], r["cached_prompt_tokens"], r["completion_tokens"])
        assert close(float(pct), 100 * r["cached_prompt_tokens"] / r["prompt_tokens"], abs_tol=0.006), line
        assert value(computed) == r["prefill_tokens"] and value(engine) == e["output_tokens"], (line, r)
        first, frontend, total = line_numbers(rf"first engine {NUM} ms  first frontend {NUM} ms  total {NUM} ms", line)
        assert same_ms(value(first), e["first_token_ms"]) and same_ms(value(frontend), r["ttft_ms"]), (line, r)
        assert same_ms(value(total), r["duration_ms"]), (line, r)
        # monitoring.md: "`—` marks a value the record does not have (null)"; one output has no decode speed.
        decode_ms, decode_tps = line_numbers(rf"decode {NUM} ms {NUM} tok/s", line)
        assert same_ms(value(decode_ms), r["decode_ms"]), (line, r)
        assert (value(decode_tps) is None) == (r["decode_tps"] is None), (line, r)
        assert r["decode_tps"] is None or close(value(decode_tps), r["decode_tps"], abs_tol=0.51), (line, r)
        if e.get("controller"):
            assert f"{e['controller']} target {e['target']}" in line, line
        # monitoring.md: "the server logs one line with the same content `br ctl requests` prints per record".
        if log is not None:
            assert line in log, line
    assert records[1]["decode_tps"] is None, records[1]
    # monitoring.md: "`br ctl --json requests` prints this document unchanged".
    as_json = ctl(base, "requests", "--since", str(cursor), "--limit", "100", as_json=True)
    assert json_documents(as_json.stdout) == [get(base, "/v1/requests", since=cursor, limit=100)]


@pytest.mark.parametrize("server", ["report"], indirect=True)
def test_rejected_request_is_recorded(server):
    base = server.url
    before = drain(base)
    cursor = end_cursor(base)
    reply = call(base, CHAT, {"model": server.model, "messages": "not a list", "max_tokens": 8})
    after = stats(base)
    # monitoring.md: "rejected: HTTP 4xx"; "Validation failures are included".
    assert 400 <= reply.status < 500, reply
    record, = new_records(base, cursor)[0]
    assert record["status"] == reply.status and record["outcome"] == "rejected", record
    # monitoring.md error: "for a 4xx/5xx response the message of its error body (at most 200 characters; for a
    # request that fails validation, the validation detail)".
    assert record["error"] and len(record["error"]) <= 200, record
    # engine_pending is false "for requests that never reached the engine (rejected ...)".
    assert record["engine"] is None and record["engine_pending"] is False, record
    assert after["requests"]["rejected"] - before["requests"]["rejected"] == 1
    assert after["requests"]["completed"] - before["requests"]["completed"] == 1


@pytest.mark.parametrize("server", ["report"], indirect=True)
def test_non_generation_routes_do_not_count(server):
    base = server.url
    before = drain(base)
    cursor = end_cursor(base)
    requests.get(base + "/health", timeout=30)
    get(base, "/v1/cache/status")
    requests.post(base + "/v1/messages/count_tokens", headers={"anthropic-version": "2023-06-01"}, timeout=30,
                  json={"model": server.model, "messages": [{"role": "user", "content": "hello"}]})
    # monitoring.md: "Health, statistics, cache queries and /v1/messages/count_tokens do not count".
    assert stats(base)["requests"]["completed"] == before["requests"]["completed"]
    assert new_records(base, cursor)[0] == []
    # monitoring.md: /v1/requests returns instance_id "(as in /v1/stats)".
    assert get(base, "/v1/requests", since=cursor, limit=1)["instance_id"] == before["instance_id"]


def check_cli_throughput(t, interval):
    # monitoring.md "Service-wide rates": window_s is the actual server interval, the requested one a delay.
    assert interval <= t["window_s"] < interval + 1.5, t
    w = t["window_s"]
    assert close(t["prefill_tps"], t["input_tokens"] / w) and close(t["decode_tps"], t["decode_tokens"] / w), t
    assert close(t["prefill_compute_tps"], t["prefill_tokens"] / w), t
    c = t["engine_counts"]
    # monitoring.md: engine_output_tps is "engine_counts.output_tokens / window_s, the server interval".
    check_rate(t["engine_output_tps"], c["output_tokens"], w)
    check_rate(t["wave_prefill_tps"], c["wave_prefill_rows"], c["wave_seconds"])
    check_rate(t["effective_decode_tps"], c["decode_tokens"] + c["rider_tokens"], c["decode_seconds"])
    assert t["accepted_draft_tokens"] <= t["draft_tokens"], t


@PLAIN
def test_ctl_stats_json_under_load(server):
    with generating(server):
        result = ctl(server.url, "stats", "--interval", "3", as_json=True)
    assert result.returncode == 0, result.stderr
    t = json_documents(result.stdout)[0]["throughput"]
    check_cli_throughput(t, 3)
    assert t["decode_tokens"] > 0 and t["engine_counts"]["output_tokens"] > 0, t


@PLAIN
def test_ctl_stats_json_idle(server):
    drain(server.url)
    result = ctl(server.url, "stats", "--interval", "2", as_json=True)
    assert result.returncode == 0, result.stderr
    doc = json_documents(result.stdout)[0]
    t = doc["throughput"]
    check_cli_throughput(t, 2)
    # monitoring.md: "The JSON report adds that /v1/telemetry document as telemetry".
    assert [g["uuid"] for g in doc["telemetry"]["gpus"]] == [g["uuid"] for g in doc["gpus"]], doc["telemetry"]
    # monitoring.md: the engine reports once when it goes idle, so an idle interval has no engine growth: a
    # measured zero (null only when a snapshot has no engine report), null phase rates.
    assert not any(t["engine_counts"].values()) and t["decode_tokens"] == 0, t
    assert t["engine_output_tps"] == 0 and t["engine_output_tps"] is not None, t
    assert t["wave_prefill_tps"] is None and t["effective_decode_tps"] is None, t


def check_text_report(text, interval, safety="off"):
    """monitoring.md "Service-wide rates": the text report layout."""
    lines = text.splitlines()
    label = float(line_numbers(HEADER, lines[0])[0])
    assert interval <= label < interval + 1.5, lines[0]
    # monitoring.md: the first line carries "each concurrency strategy's target and Safety's delivery mode".
    assert re.search(r"  aimd target \d+", lines[0]) and f"  Safety {safety}" in lines[0], lines[0]
    phase = next(line for line in lines if line.startswith("Phase tok/s"))
    wave, rows, wave_s, decode, tokens, decode_s = line_numbers(
        rf"Wave prefill {NUM} \((\d+) / ([\d.]+)s\)\s+effective decode {NUM} \((\d+) / ([\d.]+)s\)", phase)
    for rate, num, seconds in ((wave, rows, wave_s), (decode, tokens, decode_s)):
        if float(seconds) == 0:
            assert rate == "—", phase
        else:
            assert abs(float(rate) - int(num) / float(seconds)) <= max(1.0, 0.02 * float(rate)), phase
    assert re.search(rf"^Service tok/s\s+engine output {NUM}\s+released [\d.]+", text, re.M), text
    return lines


@PLAIN
def test_ctl_stats_text_report(server):
    with generating(server):
        result = ctl(server.url, "stats", "--interval", "2")
    assert result.returncode == 0, result.stderr
    lines = check_text_report(result.stdout, 2)
    s = stats(server.url)
    gpus = s["gpus"]
    # monitoring.md: "`br ctl stats` (`ctx=`) and `br monitor` (header) show the limit".
    assert int(line_numbers(r"ctx=([\d,]+)", result.stdout)[0].replace(",", "")) == s["model"]["ctx"], result.stdout
    # monitoring.md: "One GPU line per TP rank".
    assert len([line for line in lines if re.match(r"^GPU \d+  process", line)]) == len(gpus), result.stdout


def watch(server, as_json, seconds=9):
    process = ctl_popen(server.url, "stats", "--watch", "--interval", "2", as_json=as_json)
    time.sleep(seconds)
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=30)
    return out, err


@PLAIN
def test_watch_json_windows_are_contiguous(server):
    with generating(server):
        out, err = watch(server, True)
    docs = json_documents(out)
    assert len(docs) >= 3, (out, err)
    assert len({d["instance_id"] for d in docs}) == 1
    for doc in docs:
        check_cli_throughput(doc["throughput"], 2)
    # Each interval starts at the sample that ended the previous interval.
    t = [d["sample_time_s"] for d in docs]
    w = [d["throughput"]["window_s"] for d in docs]
    assert all(abs(t[i + 1] - w[i + 1] - t[i]) < 0.01 for i in range(len(t) - 1)), list(zip(t, w))


@PLAIN
def test_watch_text_reports(server):
    out, err = watch(server, False)
    reports = [m.start() for m in re.finditer(HEADER, out, re.M)]
    assert len(reports) >= 3, (out, err)
    for start, end in zip(reports, reports[1:] + [len(out)]):
        check_text_report(out[start:end], 2)


@DEFAULT
def test_decode_log_leads_with_phase_rates(server, workload):
    lines = [line for line in server.log_text().splitlines() if "Decode batch" in line]
    assert lines, "no Decode batch line"
    for line in lines:
        # monitoring.md: a `Decode batch` line starts with `phase tok/s: Wave prefill <rate> (<rows> / <s>s)
        # effective decode <rate> (<tokens> / <s>s)`.
        wave, rows, wave_s, decode, tokens, decode_s = line_numbers(
            rf"phase tok/s: Wave prefill {NUM} \((\d+) / ([\d.]+)s\)\s+effective decode {NUM} \((\d+) / ([\d.]+)s\)",
            line)
        assert line.index("phase tok/s") < line.index("Wave prefill")
        for rate, num, seconds in ((wave, rows, wave_s), (decode, tokens, decode_s)):
            if float(seconds) == 0:
                assert rate == "—", line
            else:
                assert abs(float(rate) - int(num) / float(seconds)) <= max(1.0, 0.02 * float(rate)), line


PREFILL = (r"(Prefill|Mixed) batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), "
           r"shared held: [\d.]+/[\d.]+ GiB, #running-req: (\d+), #queue-req: (\d+), "
           r"prefill throughput \(admitted, includes cache, token/s\): ([\d.]+), "
           r"diagnostic prefill compute throughput \(token/s\): ([\d.]+)"
           r"(?:, Wave prefill ([\d.]+) \((\d+) / ([\d.]+)s\))?$")


@DEFAULT
def test_scheduler_log_lines(server, workload):
    assert workload.after["shared_pool"] is not None
    waves_done = stats(server.url)["scheduling"]["waves"]
    lines = [line for line in server.log_text().splitlines() if re.search(r"(Prefill|Mixed|Decode) batch", line)]
    prefill = [line for line in lines if "Decode batch" not in line]
    # monitoring.md: "Each prefill batch, and each wave when it completes, logs one line" in the documented
    # layout, with `shared held: <held>/<budget> GiB` "in place of the fixed pool's #token and token usage".
    matches = [re.search(PREFILL, line.rstrip()) for line in prefill]
    assert prefill and all(matches), prefill[:3]
    # monitoring.md: "every wave logs one line as it completes ... A wave's line ends with that wave's own rate
    # (Wave prefill <rate> (<rows> / <s>s))".
    waves = [m.groups()[-3:] for m in matches if m.group(9)]
    assert len(waves) == waves_done, (len(waves), waves_done, prefill[-3:])
    for rate, rows, seconds in waves:
        assert abs(float(rate) - int(rows) / float(seconds)) <= max(1.0, 0.02 * float(rate)), (rate, rows, seconds)
    assert all(re.search(r"shared held: [\d.]+/[\d.]+ GiB", line) for line in lines), lines[:3]
    assert not any("#token:" in line or "token usage:" in line for line in lines), lines[:3]


@pytest.mark.parametrize("server", ["report", "plain", "monitor", "active"], indirect=True)
def test_safety_mode_reported(server):
    # monitoring.md: `safety` is off, monitor or active; the `br ctl stats` header shows "Safety <mode>".
    assert stats(server.url)["safety"] == server.safety
    result = ctl(server.url, "stats")
    assert result.returncode == 0, result.stderr
    assert f"  Safety {server.safety}" in result.stdout.splitlines()[0], result.stdout


@pytest.mark.parametrize("server", ["report"], indirect=True)
def test_client_id_round_trip(server):
    base = server.url
    drain(base)
    cursor = end_cursor(base)
    sent = []
    for api, stream, client_id in ((CHAT, False, "s1:t2:3"), (CHAT, True, "s1:t2:4"), (CHAT, False, None),
                                   (RESPONSES, False, "s1:t2:5")):
        payload = body(api, server.model, "Say yes.", 4, stream)
        if client_id:
            payload["bigrabbit_client_id"] = client_id
        call(base, api, payload)
        sent.append(client_id if api == CHAT else None)
    drain(base)
    records = new_records(base, cursor)[0]
    # monitoring.md client_id: "a Chat Completions request's optional top-level string bigrabbit_client_id, null
    # otherwise".
    assert [r["client_id"] for r in records] == sent, records
