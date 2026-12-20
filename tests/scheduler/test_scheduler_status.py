from __future__ import annotations

from types import SimpleNamespace

from bigrabbit.scheduler.llm.status import SchedulerStatusReporter, _usage_ratio


_ENGINE_ZERO = dict(output_tokens_total=0, waves_total=0, wave_prefill_rows_total=0,
                    wave_seconds_total=0.0, decode_tokens_total=0, rider_tokens_total=0,
                    decode_seconds_total=0.0)


def _reporter(interval=40, engine=None):
    # `engine` stands in for Worker.engine_counters: tests set its cumulative totals.
    logs: list[str] = []
    clock = {"t": 0.0}
    engine = dict(_ENGINE_ZERO) if engine is None else engine
    rep = SchedulerStatusReporter(
        log=logs.append,
        engine_counters=lambda: dict(engine),
        clock=lambda: clock["t"],
        decode_log_interval=interval,
    )
    return rep, logs, clock


def _req(extend, cached):
    return SimpleNamespace(extend_len=extend, cached_len=cached)


def _prefill_batch(new_tokens, cached_tokens, n_seqs):
    # The reporter must read the schedule-time snapshot (log_new_tokens/log_cached_tokens),
    # NOT the live reqs: by report time forward's complete_one() has advanced them to
    # decode state. Live reqs here carry deliberately-wrong values to prove that.
    reqs = [_req(extend=1, cached=10_000) for _ in range(n_seqs)]
    return SimpleNamespace(
        has_prefill=True, has_decode=False, is_mixed=False,
        prefill_reqs=reqs, decode_reqs=[],
        prompt_admissions=[(uid, 0, 0) for uid in range(n_seqs)],
        log_new_tokens=new_tokens, log_cached_tokens=cached_tokens,
    )


def _decode_batch(n):
    reqs = [_req(1, 0) for _ in range(n)]
    return SimpleNamespace(
        has_prefill=False, has_decode=True, is_mixed=False,
        prefill_reqs=[], decode_reqs=reqs,
    )


def test_prefill_line_reports_tokens_and_throughput():
    rep, logs, clock = _reporter()
    clock["t"] = 0.5  # 30 new tokens over 0.5s -> 60 tok/s
    rep.report_batch(
        _prefill_batch(new_tokens=30, cached_tokens=12, n_seqs=2),
        running_reqs=2, queue_reqs=1, kv_used_pages=50, kv_total_pages=200, page_size=16,
    )
    assert len(logs) == 1
    line = logs[0]
    assert "#new-seq: 2" in line
    assert "#new-token: 30" in line  # snapshot, not the live reqs' extend_len (1 each)
    assert "#cached-token: 12" in line  # snapshot, not the live reqs' cached_len (10000 each)
    assert "token usage: 0.25" in line
    assert "#running-req: 2" in line
    assert "#queue-req: 1" in line
    assert "diagnostic prefill compute throughput (token/s): 60.00" in line


def test_mamba_slots_reported_only_when_provided():
    rep, logs, clock = _reporter()
    clock["t"] = 1.0
    # non-hybrid (mamba_slots=None): no mamba field
    rep.report_batch(
        _prefill_batch(new_tokens=10, cached_tokens=0, n_seqs=1),
        running_reqs=1, queue_reqs=0, kv_used_pages=1, kv_total_pages=10, page_size=1,
    )
    assert "mamba" not in logs[-1]
    # hybrid: #mamba-slot: used/total and usage ratio
    clock["t"] = 2.0
    rep.report_batch(
        _prefill_batch(new_tokens=10, cached_tokens=0, n_seqs=1),
        running_reqs=1, queue_reqs=0, kv_used_pages=1, kv_total_pages=10, page_size=1,
        mamba_slots=(37, 256),
    )
    assert "#mamba-slot: 37/256" in logs[-1]
    assert "mamba usage: 0.14" in logs[-1]


def test_swa_tokens_reported_only_when_provided():
    rep, logs, clock = _reporter(interval=1)
    clock["t"] = 1.0
    # non-SWA (swa_tokens=None): no swa field
    rep.report_batch(
        _prefill_batch(new_tokens=10, cached_tokens=0, n_seqs=1),
        running_reqs=1, queue_reqs=0, kv_used_pages=1, kv_total_pages=10, page_size=1,
    )
    assert "swa" not in logs[-1]
    # SWA: #swa-token: used/total and usage ratio, on both prefill and decode lines
    clock["t"] = 2.0
    rep.report_batch(
        _prefill_batch(new_tokens=10, cached_tokens=0, n_seqs=1),
        running_reqs=1, queue_reqs=0, kv_used_pages=1, kv_total_pages=10, page_size=1,
        swa_tokens=(8448, 76800),
    )
    assert "#swa-token: 8448/76800" in logs[-1]
    assert "swa usage: 0.11" in logs[-1]
    clock["t"] = 3.0
    rep.report_batch(_decode_batch(1), running_reqs=1, queue_reqs=0,
                     kv_used_pages=1, kv_total_pages=10, page_size=1,
                     swa_tokens=(8448, 76800))
    assert "#swa-token: 8448/76800" in logs[-1]
    assert "swa usage: 0.11" in logs[-1]


def test_decode_lines_are_throttled_to_every_nth_forward():
    engine = dict(_ENGINE_ZERO)
    rep, logs, clock = _reporter(interval=3, engine=engine)
    for i, t in enumerate((1.0, 1.5), start=1):
        clock["t"] = t
        rep.report_batch(_decode_batch(2), running_reqs=2, queue_reqs=0,
                         kv_used_pages=60, kv_total_pages=200, page_size=16)
        assert logs == [], f"should not log before the interval (forward {i})"
    # 3rd forward -> log; 6 decode tokens over 2.0s decode time -> 3 tok/s
    engine.update(decode_tokens_total=6, decode_seconds_total=2.0)
    rep.report_batch(_decode_batch(2), running_reqs=2, queue_reqs=4,
                     kv_used_pages=62, kv_total_pages=200, page_size=16)
    assert len(logs) == 1
    line = logs[0]
    assert "#running-req: 2" in line
    assert "#queue-req: 4" in line
    assert "#token: 992" in line  # 62 pages * 16
    assert "token usage: 0.31" in line
    assert "Wave prefill — (0 / 0.00s)" in line
    assert "effective decode 3 (6 / 2.00s)" in line


def test_decode_counter_resets_each_interval():
    engine = dict(_ENGINE_ZERO)
    rep, logs, _ = _reporter(interval=2, engine=engine)
    rep.report_batch(_decode_batch(5), running_reqs=5, queue_reqs=0,
                     kv_used_pages=1, kv_total_pages=10, page_size=1)
    # first emission counts since start: 10 tokens over 2.0s -> 5 tok/s
    engine.update(decode_tokens_total=10, decode_seconds_total=2.0)
    rep.report_batch(_decode_batch(5), running_reqs=5, queue_reqs=0,
                     kv_used_pages=1, kv_total_pages=10, page_size=1)
    assert "effective decode 5 (10 / 2.00s)" in logs[-1]
    # the next line counts only the growth since the previous line
    rep.report_batch(_decode_batch(3), running_reqs=3, queue_reqs=0,
                     kv_used_pages=1, kv_total_pages=10, page_size=1)
    engine.update(decode_tokens_total=16, decode_seconds_total=4.0)  # 6 tokens over 2.0s
    rep.report_batch(_decode_batch(3), running_reqs=3, queue_reqs=0,
                     kv_used_pages=1, kv_total_pages=10, page_size=1)
    assert "effective decode 3 (6 / 2.00s)" in logs[-1]


def test_zero_gap_and_zero_total_are_guarded():
    rep, logs, clock = _reporter(interval=1)
    # zero decode time (null rate) and total == 0 must not raise
    rep.report_batch(_decode_batch(4), running_reqs=4, queue_reqs=0,
                     kv_used_pages=0, kv_total_pages=0, page_size=1)
    line = logs[-1]
    assert "effective decode — (0 / 0.00s)" in line
    assert "token usage: 0.00" in line
    assert "#token: 0" in line  # owned-KV (dsv4) reports 0/0 pages


def test_interval_is_clamped_to_at_least_one():
    rep, _, _ = _reporter(interval=0)
    assert rep.decode_log_interval == 1
    rep_neg, _, _ = _reporter(interval=-5)
    assert rep_neg.decode_log_interval == 1


def test_usage_ratio_guard():
    assert _usage_ratio(0, 0) == 0.0
    assert _usage_ratio(5, 0) == 0.0
    assert _usage_ratio(5, 10) == 0.5
