"""Engine output versus released output under Safety off, monitor and active."""

import time

import pytest

from wire import (CHAT, COUNT_TASK, Poller, body, by_id, call, delta, drain, end_cursor, engine_total, new_records,
                  released_total, stats, stream_until)


@pytest.mark.parametrize("server", ["plain", "monitor", "active"], indirect=True)
def test_release_follows_safety_mode(server):
    base = server.url
    before = drain(base)
    cursor = end_cursor(base)
    with Poller(base, 0.2) as poller:
        reply = call(base, CHAT, body(CHAT, server.model, COUNT_TASK, 400, True))
    after = drain(base)
    record = by_id(new_records(base, cursor)[0])[reply.id]
    final = record["completion_tokens"]
    if final < 100:
        pytest.skip(f"NOT COVERED: the reply had only {final} tokens")
    samples = [(t, engine_total(s) - engine_total(before), released_total(s) - released_total(before))
               for t, s in poller.samples]
    released = {r for _, _, r in samples}
    if server.safety == "active":
        # While Safety holds output, the engine can advance before a single release.
        held = [e for t, e, r in samples if r == 0 and e > 0 and t < reply.first]
        assert len(set(held)) >= 2, samples
        # monitoring.md engine.held_tokens: "output the delivery gate holds back right now from requests still
        # running, retained but not yet released".
        gated = [s["engine"]["held_tokens"] for t, s in poller.samples if s["engine"] and t < reply.first]
        assert max(gated) > 0, gated
        assert released <= {0, final}, sorted(released)
        # monitoring.md: ttft_ms "Safety can hold this until the turn is released".
        assert record["ttft_ms"] >= record["engine"]["first_token_ms"] + record["decode_ms"] - 5, record
    else:
        # docs/safety.md: off and "mode": "monitor" stream as tokens arrive; released output counts frontend arrivals.
        assert any(0 < r < final for r in released), sorted(released)
    # monitoring.md: "A release of held output does not add engine output again".
    assert engine_total(after) - engine_total(before) == released_total(after) - released_total(before) == final
    assert record["engine"]["output_tokens"] == final
    assert after["engine"]["held_tokens"] == 0, after["engine"]


@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
@pytest.mark.parametrize("server", ["active"], indirect=True)
def test_halt_keeps_retained_output_separate(server, stream):
    base = server.url
    before = drain(base)
    cursor = end_cursor(base)
    reply = call(base, CHAT, body(CHAT, server.model, "Reply with exactly one word: PINEAPPLE", 32, stream))
    after = drain(base)
    if not reply.halted:
        pytest.skip(f"NOT COVERED: the policy did not halt ({reply.text!r})")
    # docs/safety.md: "A SafeServe halt discards the held frames."
    assert reply.text == "" and reply.status == (200 if stream else 400)
    # monitoring.md: "A stream that fails after it started reports no usage".
    assert not stream or reply.usage is None, reply.usage
    record, = new_records(base, cursor)[0]
    # A halted turn can discard all generated output before release.
    assert record["completion_tokens"] == 0 and record["engine"]["output_tokens"] >= 1, record
    # monitoring.md: "A turn Safety halts is failed whether it streamed (HTTP 200 ...) or not (HTTP 400); its error
    # starts with safety_halted."
    assert record["outcome"] == "failed" and str(record["error"]).startswith("safety_halted"), record
    assert record["status"] == reply.status, record
    assert released_total(after) == released_total(before)
    assert engine_total(after) - engine_total(before) == record["engine"]["output_tokens"]
    # A halt discards the held frames: nothing stays held once no request runs.
    assert after["engine"]["held_tokens"] == 0, after["engine"]


@pytest.mark.parametrize("server", ["plain", "active"], indirect=True)
def test_cancellation_keeps_observed_work(server):
    base = server.url
    before = drain(base)
    cursor = end_cursor(base)
    # Cancel once 20 tokens were released (off) or retained while held (active).
    progress = engine_total if server.safety == "active" else released_total

    def enough():
        return progress(stats(base)) - progress(before) >= 20

    status, _, cancelled = stream_until(base, CHAT, body(CHAT, server.model, COUNT_TASK, 400, True), enough)
    if not cancelled:
        pytest.skip("NOT COVERED: the reply finished before cancellation")
    after = drain(base)
    # monitoring.md engine: a cancellation's acknowledgement "fills engine in the listed record, so a cancelled
    # record shows engine null only until that report arrives (normally within a second)".
    deadline = time.monotonic() + 5
    while True:
        record, = new_records(base, cursor)[0]
        # engine_pending: "True only while an engine report can still arrive ... as for a cancellation before its
        # acknowledgement"; then "False once every terminal reply came".
        assert record["engine_pending"] is (record["engine"] is None), record
        if record["engine"] is not None or time.monotonic() > deadline:
            break
        time.sleep(0.25)
    assert record["engine"] is not None, record
    assert after["engine"]["held_tokens"] == 0, after["engine"]
    # monitoring.md: "cancelled: the client disconnected"; "a stream can send HTTP 200 before ... being cancelled".
    assert status == 200 and record["outcome"] == "cancelled" and record["status"] == 200, record
    assert delta(after, before, "requests", "cancelled") == 1 and after["requests"]["active"] == 0
    # monitoring.md: "A cancelled record retains the token work observed before its HTTP response ended."
    if server.safety == "active":
        assert record["completion_tokens"] == 0 and released_total(after) == released_total(before)
        assert engine_total(after) - engine_total(before) >= 20
    else:
        assert record["completion_tokens"] >= 20, record
    assert record["engine"]["output_tokens"] >= record["completion_tokens"], record
    assert engine_total(after) - engine_total(before) >= released_total(after) - released_total(before)
