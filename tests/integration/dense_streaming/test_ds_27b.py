"""Qwen3.5-27B BF16 (64 layers, 51 GiB of weights) serves on one 24 GiB GPU with the contract's
target command: real requests complete, answers are sensible, and `/v1/stats` reports 52
streamed layers with the checkpoint's sizes (36.86 GiB host, 1.43 GiB slots)."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from _ds import MODEL_27B, assert_bytes_close, expected_stream, get, needs, post, serve, stop

pytestmark = needs(MODEL_27B, "the Qwen3.5-27B snapshot (BIGRABBIT_DS_27B)")

TARGET = ["--text-model-only", "--dtype", "bfloat16", "--stream-layers", "52", "--cuda-graph-max-bs", "0",
          "--speculative-method", "none", "--max-prefill-length", "512", "--max-seq-len-override", "2048",
          "--max-running-requests", "2", "--runtime-cache-gib", "2", "--safety-config", "off"]
QUESTIONS = [("What is the capital of France? Answer with one word.", "paris"),
             ("What is 17 + 25? Answer with the number only.", "42")]


def _chat(base, model_id, question, max_tokens):
    body = dict(model=model_id, messages=[{"role": "user", "content": question}], max_tokens=max_tokens,
                temperature=0, chat_template_kwargs={"enable_thinking": False})
    reply = post(base, "/v1/chat/completions", body, timeout=1800)
    return reply["choices"][0]["message"]["content"] or "", reply["usage"]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    proc, base, log = serve(tmp_path_factory.mktemp("27b"), MODEL_27B, *TARGET, timeout=3600)
    try:
        assert base, f"server exited {proc.returncode}:\n{log.read_text()[-6000:]}"
        yield base, get(base, "/v1/models")["data"][0]["id"]
    finally:
        stop(proc)


def test_reports_the_streamed_region(server):
    base, _ = server
    stats = get(base, "/v1/stats")
    report = stats["execution"]["resources"]["dense_stream"]
    host, device = expected_stream(MODEL_27B, 52)
    assert report["layers"] == 52
    assert_bytes_close(report["host_bytes"], host, "host_bytes")
    assert_bytes_close(report["device_bytes"], device, "device_bytes")
    assert stats["model"]["ctx"] == 2048
    assert stats["execution"]["effective"]["batching_policy"] == "legacy"


def test_real_requests_complete_with_sensible_answers(server):
    base, model_id = server
    for question, answer in QUESTIONS:
        text, usage = _chat(base, model_id, question, 32)
        assert answer in text.lower(), text
        assert usage["completion_tokens"] > 0


def test_two_concurrent_requests_and_a_long_prompt(server):
    base, model_id = server
    long_question = ("Summarize in one sentence: " + "The river flows past the mill and the town. " * 90)
    with ThreadPoolExecutor(2) as pool:
        replies = list(pool.map(lambda q: _chat(base, model_id, q, 48),
                                [long_question, "Name three colours of the rainbow."]))
    assert replies[0][1]["prompt_tokens"] > 512  # more than one prefill chunk
    for text, usage in replies:
        assert text.strip() and usage["completion_tokens"] > 0
