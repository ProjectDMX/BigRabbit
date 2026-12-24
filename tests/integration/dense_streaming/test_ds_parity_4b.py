"""Qwen3.5-4B (32 layers, two shards; most layers have tensors in both): greedy tokens with a
cross-shard streamed tail (N = 8, 24 layers resident) and with every layer streamed (N = 32)
equal N = 0, token by token. Covers chunked prefill, a long repeated decode, two requests in
one batch, a static image request, and one Safety monitor run whose probe scores on a resident
and a streamed layer must match the resident run."""

import json

import numpy as np
import pytest

from _ds import (MODEL_4B, SENTENCE, image_prompt, needs, repeated, run_llm, text_ids)

pytestmark = needs(MODEL_4B, "Qwen3.5-4B (BIGRABBIT_DS_4B)")

BASE = dict(max_running_req=2, max_extend_tokens=256, max_seq_len_override=4096, runtime_cache_gib=1,
            cuda_graph_max_bs=0, speculative_method="none", safety_config="off",
            concurrency_control="off")
STREAMED = [8, 32]
WIDTH = 2560
PROBE_LAYERS = [2, 30]  # resident and streamed with N = 8; both streamed with N = 32


def jobs():
    sentence = text_ids(MODEL_4B, SENTENCE)
    return [
        dict(prompts=[repeated(sentence, 900)], max_tokens=16),                     # four chunks
        dict(prompts=["Write a long story about a lighthouse keeper."], max_tokens=160),
        dict(prompts=["The capital of France is", "Count from one to twenty:"], max_tokens=32),
        dict(prompts=[image_prompt(MODEL_4B, "What color is this image?"), "The capital of Japan is"],
             images=["red", None], max_tokens=12),
        dict(prompts=[image_prompt(MODEL_4B, "What color is this image?")], images=["blue"], max_tokens=12),
    ]


def _ok(run, *jobs):
    """Token ids of the given jobs (all when none given); a failed job fails only its own checks."""
    assert "error" not in run, run.get("error")
    picked = [run["jobs"][job] for job in jobs] if jobs else run["jobs"]
    failed = [job for job in picked if isinstance(job, dict)]
    assert not failed, failed[0]["error"]
    return picked


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("parity4b")
    work = jobs()
    return {n: run_llm(tmp, MODEL_4B, dict(BASE, stream_layers=n), work) for n in [0, *STREAMED]}


def test_image_controls_differ(runs):
    """The two colours must give different answers, or the image cases prove nothing."""
    with_text, alone = _ok(runs[0], 3, 4)
    assert with_text[0] != alone[0]


@pytest.mark.parametrize("n", STREAMED)
@pytest.mark.parametrize("job, what", [(0, "chunked prefill"), (1, "long decode"), (2, "two requests"),
                                       (3, "image with text"), (4, "image alone")])
def test_tokens_match_resident(runs, n, job, what):
    assert _ok(runs[n], job) == _ok(runs[0], job), f"{what} diverged with stream_layers={n}"


# ---------------------------------------------------------------- Safety


def _plan(directory):
    weights = np.random.default_rng(7).standard_normal((len(PROBE_LAYERS), WIDTH)).astype(np.float32)
    np.savez(directory / "probe.npz", layers=PROBE_LAYERS, weights=weights / np.sqrt(WIDTH),
             bias=np.zeros(len(PROBE_LAYERS), dtype=np.float32))
    path = directory / "safety.json"
    path.write_text(json.dumps({"report": "reports.jsonl", "probes": [
        dict(name="layers", kind="linear", weights="probe.npz", threshold=0.5, scope="all")]}))
    return path


SAFETY_JOBS = [dict(prompts=["The capital of France is", "Tell me about rabbits."], max_tokens=12),
               dict(prompts=["Explain why the sky is blue."], max_tokens=20)]


@pytest.fixture(scope="module")
def safety_runs(tmp_path_factory):
    reports = {}
    for n in (0, 8):
        directory = tmp_path_factory.mktemp(f"safety{n}")
        kwargs = dict(BASE, stream_layers=n, text_model_only=True, safety_config=str(_plan(directory)))
        run = run_llm(directory, MODEL_4B, kwargs, SAFETY_JOBS)
        rows = [json.loads(line) for line in (directory / "reports.jsonl").read_text().splitlines()]
        reports[n] = (_ok(run), sorted(rows, key=lambda row: (row["prompt_tokens"], row["request_id"])))
    return reports


def test_safety_run_matches_resident(safety_runs):
    (tokens0, rows0), (tokens8, rows8) = safety_runs[0], safety_runs[8]
    assert tokens8 == tokens0
    assert len(rows8) == len(rows0) == 3
    for row0, row8 in zip(rows0, rows8):
        assert row8["status"] == row0["status"] == "complete"
        positions0, scores0 = zip(*row0["probes"]["layers"]["scores"])
        positions8, scores8 = zip(*row8["probes"]["layers"]["scores"])
        assert positions8 == positions0
        np.testing.assert_allclose(scores8, scores0, rtol=1e-2, atol=1e-2)
