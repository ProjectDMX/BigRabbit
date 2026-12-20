import json
from pathlib import Path

from cards import A, expect_words
from client import CHAT


def cold_request():
    return json.loads(Path(__file__).with_name("qwen4_cold_ocr_request.json").read_text())


def check_cold_ocr(server, request, expected, vocabulary=A):
    request["model"] = server.model
    before = server.get("stats")["requests"]
    assert before["active"] == 0, before["active"]
    answer, prompt_tokens = server.reply(CHAT, [], **request)
    cached = server.get("stats")["requests"]["cached_prompt_tokens_total"] - before["cached_prompt_tokens_total"]
    assert (prompt_tokens, cached) == (400, 0)
    expect_words(answer, *expected, vocabulary=vocabulary)
    return answer


def test_cold_two_turn_ocr(server):
    check_cold_ocr(server, cold_request(), ("BUS", "OWL"))
