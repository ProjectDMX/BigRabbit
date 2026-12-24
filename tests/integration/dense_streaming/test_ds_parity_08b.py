"""Qwen3.5-0.8B (24 layers): greedy tokens with the last N layers streamed equal N = 0, token by
token, on the same GPU, build, precision and batches with CUDA graphs off. N = 24 also frees
the streamed layers' device memory; N = 25 fails before the weights load."""

import pytest

from _ds import (GiB, MiB, MODEL_08B, SENTENCE, checkpoint_bytes, expected_stream, needs,
                 repeated, run_llm, text_ids)

pytestmark = needs(MODEL_08B, "Qwen3.5-0.8B (BIGRABBIT_TEST_QWEN35_MODEL)")

BASE = dict(max_running_req=2, max_extend_tokens=128, max_seq_len_override=2048, runtime_cache_gib=1,
            cuda_graph_max_bs=0, speculative_method="none", safety_config="off", text_model_only=True,
            concurrency_control="off")
STREAMED = [1, 2, 5, 24]


def jobs():
    sentence = text_ids(MODEL_08B, SENTENCE)
    shared = repeated(sentence, 300)
    return [
        dict(prompts=["The capital of France is", "List three prime numbers:"], max_tokens=24),
        dict(prompts=[repeated(sentence, 600)], max_tokens=16),           # five prefill chunks
        dict(prompts=[shared], max_tokens=8),
        dict(prompts=[shared + text_ids(MODEL_08B, " Then the bells rang.")], max_tokens=8),  # prefix hit
        dict(prompts=["Write a long story about a lighthouse keeper."], max_tokens=96),  # long decode
    ]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("parity08b")
    work = jobs()
    result = {n: run_llm(tmp, MODEL_08B, dict(BASE, stream_layers=n), work) for n in [0, *STREAMED]}
    # Qwen3.5 does not turn speculative decoding on by default, so leaving it unset must run.
    unset = {key: value for key, value in BASE.items() if key != "speculative_method"}
    result["unset_speculative"] = run_llm(tmp, MODEL_08B, dict(unset, stream_layers=5), work)
    return result


def _ok(run):
    assert "error" not in run, run.get("error")
    failed = [job for job in run["jobs"] if isinstance(job, dict)]
    assert not failed, failed[0]["error"]
    return run["jobs"]


@pytest.mark.parametrize("n", [*STREAMED, "unset_speculative"])
def test_tokens_match_resident(runs, n):
    baseline, streamed = _ok(runs[0]), _ok(runs[n])
    for index, (want, got) in enumerate(zip(baseline, streamed)):
        assert got == want, f"job {index} diverged with stream_layers={n}"


def test_all_streamed_frees_the_decoder_layers(runs):
    host, device = expected_stream(MODEL_08B, 24)
    saved = runs[0]["allocated"] - runs[24]["allocated"]
    # The layers leave the GPU; only the two slots come back (plus alignment).
    assert saved >= 0.95 * (host - device) - 32 * MiB, (saved / GiB, (host - device) / GiB)
    assert saved <= host, (saved / GiB, host / GiB)


def test_out_of_range_fails_before_the_weights_load(tmp_path):
    run = run_llm(tmp_path, MODEL_08B, dict(BASE, stream_layers=25))
    assert "error" in run, "stream_layers=25 on a 24-layer model was accepted"
    assert "ValueError: --stream-layers 25: the model has 24 decoder layers" in run["error"], run["error"]
    assert run["gpu_peak"] < 0.25 * checkpoint_bytes(MODEL_08B), run  # embedding plus layers is 1.7 GB
