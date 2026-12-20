import json
from uuid import uuid4

import pytest

from api_cases import image_order_samples
from cards import expect_words
from client import CHAT, order_options, user


@pytest.mark.parametrize("turns,expected", image_order_samples(), ids=["owl-key", "key-owl"])
def test_iq3_tp2_cold_and_cached_order(server, monkeypatch, turns, expected):
    stats = server.get("stats")
    assert len(stats["gpus"]) == 2, stats["gpus"]
    assert stats["requests"]["active"] == 0, stats["requests"]["active"]
    monkeypatch.setenv("BR_IMAGE_ORDER_THINKING", "off")
    options = order_options(CHAT)
    group = uuid4().hex
    observed = []
    cached = stats["requests"]["cached_prompt_tokens_total"]
    for label, cache_group in [("cold", group), ("replay", group), ("isolated", group + "-new")]:
        answer, count = server.reply(CHAT, turns, budget=512, cache_group=cache_group, **options)
        after = server.get("stats")["requests"]["cached_prompt_tokens_total"]
        observed.append({"request": label, "answer": answer, "prompt_tokens": count, "cached": after - cached})
        cached = after
    first_text = turns[0][1][0]
    _, framing = server.reply(CHAT, user(first_text), budget=1, cache_group=group + "-text", **options)
    print(json.dumps({"expected": expected, "text_framing": framing, "observed": observed}), flush=True)
    cold, replay, isolated = observed
    assert all(row["prompt_tokens"] == 377 for row in observed), observed
    assert cold["cached"] == isolated["cached"] == 0, observed
    assert framing < replay["cached"] <= 377, observed
    for row in observed:
        expect_words(row["answer"], *expected)
