"""Concurrent streams: engine counters, phase rates and per-request records."""

import pytest

from wire import check_rate, check_record, close, delta, engine_total, released_total

ALL = pytest.mark.parametrize("server", ["report", "plain", "monitor", "active"], indirect=True)
ENGINE_TOTALS = ("output_tokens_total", "wave_prefill_rows_total", "wave_seconds_total",
                 "decode_tokens_total", "rider_tokens_total", "decode_seconds_total")


def check_snapshot(s):
    t, c, e, r = s["throughput"], s["throughput"]["engine_counts"], s["engine"], s["requests"]
    # monitoring.md throughput.window_s: "Length of the trailing window the rates below are averaged over (5)."
    assert t["window_s"] == 5
    # monitoring.md: "Every statistics snapshot satisfies active = running + queued."
    assert r["active"] == r["running"] + r["queued"], r
    # monitoring.md throughput.wave_prefill_tps / effective_decode_tps rows, and null when no such work.
    check_rate(t["wave_prefill_tps"], c["wave_prefill_rows"], c["wave_seconds"])
    check_rate(t["effective_decode_tps"], c["decode_tokens"] + c["rider_tokens"], c["decode_seconds"])
    # Prefill samples the first token, which neither phase includes in its rate.
    assert c["decode_tokens"] + c["rider_tokens"] <= c["output_tokens"], c
    if e is None:
        # monitoring.md engine: "Null (missing, not zero)"; engine_output_tps "null before the first engine report".
        assert t["engine_output_tps"] is None and r["engine_output_tokens_total"] is None
        return
    # monitoring.md requests.engine_output_tokens_total: "Same value as engine.output_tokens_total".
    assert r["engine_output_tokens_total"] == e["output_tokens_total"]
    # monitoring.md throughput.engine_output_tps: "engine_counts.output_tokens / window_s".
    assert close(t["engine_output_tps"], c["output_tokens"] / t["window_s"]), t
    # monitoring.md engine.sample_age_s: "top-level sample_time_s minus it".
    assert close(e["sample_age_s"], s["sample_time_s"] - e["sample_time_s"], abs_tol=0.01), (s["sample_time_s"], e)
    assert e["decode_tokens_total"] + e["rider_tokens_total"] <= e["output_tokens_total"], e
    # monitoring.md engine.held_tokens: "not cumulative ... 0 without an active Safety policy".
    assert e["held_tokens"] >= 0 and (s["safety"] != "off" or e["held_tokens"] == 0), e
    # monitoring.md ranks[].sample_time_s: "on the clock of the top-level sample_time_s; their difference is its age".
    assert all(r["sample_time_s"] <= s["sample_time_s"] for r in s["ranks"]), s["ranks"]


@ALL
def test_stats_snapshots_are_consistent(server, workload):
    samples = [workload.before, *workload.samples, workload.after]
    for s in samples:
        check_snapshot(s)
    for a, b in zip(samples, samples[1:]):
        assert a["instance_id"] == b["instance_id"]
        # monitoring.md sample_time_s: "Monotonic server clock"; counters are cumulative.
        assert b["sample_time_s"] >= a["sample_time_s"]
        if a["engine"] and b["engine"]:
            assert b["engine"]["sample_time_s"] >= a["engine"]["sample_time_s"]
            assert all(b["engine"][k] >= a["engine"][k] for k in ENGINE_TOTALS), (a["engine"], b["engine"])


@ALL
def test_engine_output_reconciles_after_drain(server, workload):
    before, after, records = workload.before, workload.after, list(workload.records.values())
    assert len(records) == 4 and all(r["outcome"] == "successful" for r in records), records
    retained = engine_total(after) - engine_total(before)
    released = released_total(after) - released_total(before)
    # A flush can release buffered tokens without increasing the engine output count.
    assert retained == sum(r["engine"]["output_tokens"] for r in records)
    assert released == sum(r["completion_tokens"] for r in records) == retained
    # monitoring.md engine_pending: false "once every terminal reply came".
    assert not any(r["engine_pending"] for r in records)
    # Count each rider and standalone decode token once, excluding the first token of each request.
    phases = delta(after, before, "engine", "decode_tokens_total") + delta(after, before, "engine", "rider_tokens_total")
    assert phases + len(records) <= retained, (phases, retained)
    assert delta(after, before, "requests", "successful") == delta(after, before, "requests", "completed") == 4
    # engine.held_tokens counts output held back "from requests still running": none after drain.
    assert after["engine"]["held_tokens"] == 0, after["engine"]


@ALL
def test_waves_count_prefill_rows_and_riders(server, workload):
    before, after = workload.before, workload.after
    # monitoring.md scheduling: `waves` completed.
    waves = delta(after, before, "scheduling", "waves")
    if not waves:
        pytest.skip("NOT COVERED: no wave completed during the workload")
    rows = delta(after, before, "engine", "wave_prefill_rows_total")
    # monitoring.md: wave_prefill_rows are prompt rows computed by completed waves, excluding cache hits;
    # wave_seconds their open-to-close time.
    assert rows > 0 and delta(after, before, "engine", "wave_seconds_total") > 0
    assert rows <= delta(after, before, "requests", "prefill_tokens_total")
    assert rows <= sum(r["prompt_tokens"] - r["cached_prompt_tokens"] for r in workload.records.values())
    # Cumulative counts include decode groups that joined a wave.
    if delta(after, before, "scheduling", "rides"):
        assert delta(after, before, "engine", "rider_tokens_total") > 0


@ALL
def test_records_belong_to_their_response(server, workload):
    records = workload.records
    for reply in workload.replies:
        assert reply.status == 200 and reply.error is None, reply
        record = records[reply.id]
        assert record["stream"] is True and record["status"] == 200 and record["outcome"] == "successful"
        assert record["prompt_tokens"] == reply.usage["prompt_tokens"]
        assert record["completion_tokens"] == reply.usage["completion_tokens"]
        # monitoring.md: engine.output_tokens retained before Safety's gate; nothing was halted here.
        assert record["engine"]["output_tokens"] == record["completion_tokens"]
        check_record(record, reply)
    # Different prompt lengths make it possible to detect a mix-up between requests.
    assert len({r["prompt_tokens"] for r in records.values()}) == 4


@ALL
def test_request_stage_rates(server, workload):
    for r in workload.records.values():
        e = r["engine"]
        # monitoring.md "Per-request processing speed": rates are counts over spans, one decimal place.
        if r["decode_ms"]:
            assert close(r["decode_tps"], r["completion_tokens"] / (r["decode_ms"] / 1000)), r
        else:
            assert r["decode_tps"] is None, r
        assert close(r["prefill_tps"], r["prompt_tokens"] / (r["prefill_ms"] / 1000)), r
        assert close(r["prefill_compute_tps"], r["prefill_tokens"] / (r["prefill_ms"] / 1000)), r
        # monitoring.md engine.graph_steps/eager_steps count standalone decode steps; riders count in neither.
        assert e["graph_steps"] + e["eager_steps"] <= e["output_tokens"], e
        assert e["accepted_draft_tokens"] <= e["draft_tokens"], e
        # monitoring.md engine.controller/target: "AIMD by default, both null with --concurrency-control off".
        assert e["controller"] == "aimd" and e["target"] >= 1, e
        # monitoring.md: "Without pauses, recomputation or an aborted chunk, computed_tokens equals
        # prompt_tokens - cached_prompt_tokens"; prefill_tokens are the initial prompt's computed rows.
        if e["paused"] == e["recompute"] == 0:
            assert e["computed_tokens"] == r["prompt_tokens"] - r["cached_prompt_tokens"] == r["prefill_tokens"], r


@ALL
def test_speculative_counts_match_records(server, workload):
    before, after = workload.before, workload.after
    if not after["speculative"]["enabled"]:
        pytest.skip("NOT COVERED: speculative decoding is off on this server")
    records = workload.records.values()
    # monitoring.md: speculative.draft_tokens/accepted_draft_tokens; records: "drafts proposed and accepted".
    assert delta(after, before, "speculative", "draft_tokens") == sum(r["engine"]["draft_tokens"] for r in records)
    assert delta(after, before, "speculative", "accepted_draft_tokens") == sum(
        r["engine"]["accepted_draft_tokens"] for r in records)

