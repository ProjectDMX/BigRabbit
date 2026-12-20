import pytest

from cards import COLORS, expect_words
from client import APIS, CHAT, COUNT, MESSAGES, RESPONSES, streamed_answer, user
from reference import count_samples, history_color_samples, visual_samples


@pytest.mark.parametrize("api", (*APIS, COUNT))
def test_prompt_accounting(server, reference, api):
    expected = reference["counts"]
    observed = {}
    for name, parts in count_samples().items():
        turns = user(*parts)
        observed[name] = server.reply(api, turns, budget=1)[1]
        if api == MESSAGES:
            assert server.reply(COUNT, turns)[1] == observed[name], name
    # Providers can add different fixed chat framing. Every image contributes its full span.
    for name, count in observed.items():
        assert count - observed["text"] == expected[name] - expected["text"], (name, observed, expected)


def test_high_margin_greedy_prefixes(server, reference):
    predictions = reference["greedy"]
    assert all(predictions[k]["prefix"] for k in ("left_red", "left_blue")), (
        "The reference model did not confidently distinguish both layouts.", predictions)
    samples = {name: user(*parts) for name, (parts, _) in visual_samples().items()}
    samples.update({name: turns for name, (turns, _) in history_color_samples().items()})
    for name in predictions:
        prefix = predictions[name]["prefix"]
        if prefix:
            body = server.body(CHAT, samples[name], budget=8)
            body["chat_template_kwargs"] = reference["template"]
            response = server.post(CHAT, body)
            assert response.status_code == 200, response.text[:600]
            answer = response.json()["choices"][0]["message"]["content"] or ""
            assert answer.lstrip().startswith(prefix.lstrip()), (name, prefix, answer, predictions[name])


def nonthinking(api, reference):
    return {CHAT: {"chat_template_kwargs": reference["template"]}, RESPONSES: {"reasoning": {"effort": "none"}},
            MESSAGES: {"thinking": {"type": "disabled"}}}[api]


def check_color(server, reference, api, name, turns, color, stream=False):
    native = reference["greedy"][name]
    assert native["prefix"].strip().lower() == color and min(s["margin"] for s in native["steps"]) >= 1
    options = nonthinking(api, reference)
    if stream:
        with server.post(api, server.body(api, turns, budget=64, stream=True) | options) as response:
            answer = streamed_answer(api, response)
    else:
        answer, _ = server.reply(api, turns, budget=64, **options)
    expect_words(answer, color, vocabulary=COLORS)


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("stream", (False, True), ids=("full", "stream"))
def test_reference_color_transport(server, reference, api, stream):
    samples = visual_samples()
    for name in ("first_red", "first_blue"):
        parts, color = samples[name]
        check_color(server, reference, api, name, user(*parts), color, stream)
