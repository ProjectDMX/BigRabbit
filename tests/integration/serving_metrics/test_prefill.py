"""Prefill accounting: admitted, cached and computed input; cold, warm and missed prefixes."""

import uuid

import pytest

from wire import (CHAT, COMPLETIONS, SESSION_TAG, Poller, body, by_id, call, delta, document, drain, end_cursor,
                  new_records)

REUSE = {}  # server name -> cached counts of the same request sequence


@pytest.mark.parametrize("server", ["report", "plain"], indirect=True)
def test_prefix_reuse_and_totals(server):
    base, model = server.url, server.model
    before = drain(base)
    cursor = end_cursor(base)
    first = document(f"p{SESSION_TAG}", 200) + "\nSummarize the reference in one sentence."
    cold = call(base, CHAT, body(CHAT, model, first, 32, False))
    warm = call(base, CHAT, body(CHAT, model, first, 32, False))
    history = [{"role": "user", "content": first}, {"role": "assistant", "content": cold.text}]
    step = call(base, CHAT, body(CHAT, model, "Name one colour from the reference.", 16, False, history))
    miss = call(base, COMPLETIONS, body(COMPLETIONS, model, document(f"m{SESSION_TAG}", 60), 8, False))
    after = drain(base)
    records = by_id(new_records(base, cursor)[0])
    r = [records[x.id] for x in (cold, warm, step, miss)]
    p, c = [x["prompt_tokens"] for x in r], [x["cached_prompt_tokens"] for x in r]
    assert c[0] <= 0.1 * p[0], (p, c)          # cold: the document is not reused
    assert c[1] >= 0.9 * p[1], (p, c)          # warm: the identical prompt is reused
    assert c[2] >= 0.5 * p[0], (p, c)          # the next step of the conversation reuses its prefix
    assert c[3] == 0, (p, c)                   # a prompt with a new first token is a genuine miss
    for x in r:
        # monitoring.md prefill_tokens: "Rows actually computed for the initial prompt, excluding cached rows".
        if x["engine"]["recompute"] == 0 and x["engine"]["paused"] == 0:
            assert x["prefill_tokens"] == x["prompt_tokens"] - x["cached_prompt_tokens"] == x["engine"]["computed_tokens"], x
    assert delta(after, before, "requests", "prompt_tokens_total") == sum(p)
    assert delta(after, before, "requests", "cached_prompt_tokens_total") == sum(c)
    assert delta(after, before, "requests", "prefill_tokens_total") == sum(x["prefill_tokens"] for x in r)
    # Both servers see the same prompts. Reporting must leave reuse unchanged.
    REUSE[server.name] = (c, cold.text)
    if {"report", "plain"} <= REUSE.keys():
        (a, text_a), (b, text_b) = REUSE["report"], REUSE["plain"]
        assert [a[0], a[1], a[3]] == [b[0], b[1], b[3]], (a, b)
        if text_a == text_b:
            assert a[2] == b[2], (a, b)


@pytest.mark.parametrize("server", ["report"], indirect=True)
def test_chunked_prompt_is_admitted_once(server):
    base = server.url
    before = drain(base)
    cursor = end_cursor(base)
    text = document(uuid.uuid4().hex[:8], 800) + "\nSay OK."
    with Poller(base, 0.1) as poller:
        reply = call(base, CHAT, body(CHAT, server.model, text, 8, True))
    after = drain(base)
    record = by_id(new_records(base, cursor)[0])[reply.id]
    full, cached = record["prompt_tokens"], record["cached_prompt_tokens"]
    # cli.md --max-prefill-length: 8192 prompt tokens per tile at most, so this prompt is chunked.
    assert full > 8192, full
    admitted = [delta(s, before, "requests", "prompt_tokens_total") for _, s in poller.samples]
    computed = [delta(s, before, "requests", "prefill_tokens_total") for _, s in poller.samples]
    # monitoring.md: "An admitted long prompt is counted once; its computation is counted as chunks finish."
    assert set(admitted) <= {0, full}, sorted(set(admitted))
    assert computed == sorted(computed) and all(x <= full for x in computed), computed
    assert delta(after, before, "requests", "prefill_tokens_total") == record["prefill_tokens"] == full - cached
    assert record["engine"]["computed_tokens"] == full - cached, record
