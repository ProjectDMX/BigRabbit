"""Default N = 0 behaves exactly like the build before this feature: same greedy tokens, same
device allocation (no new copies or device slots) and no extra host copy of the layers.

BIGRABBIT_DS_BASELINE_PYTHON points at the `python/` directory of the base commit (the
merge-base of the feature branch with main); the tree under test is this checkout's.
"""

import os

import pytest

from _ds import GiB, MiB, MODEL_08B, SENTENCE, layer_bytes, needs, repeated, run_llm, text_ids

BASELINE = os.getenv("BIGRABBIT_DS_BASELINE_PYTHON")
pytestmark = [needs(MODEL_08B, "Qwen3.5-0.8B (BIGRABBIT_TEST_QWEN35_MODEL)"),
              pytest.mark.skipif(not BASELINE, reason="set BIGRABBIT_DS_BASELINE_PYTHON to the base tree")]

KWARGS = dict(max_running_req=2, max_extend_tokens=128, max_seq_len_override=2048, runtime_cache_gib=1,
              cuda_graph_max_bs=2, speculative_method="none", safety_config="off", text_model_only=True,
              concurrency_control="off")


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("default")
    sentence = text_ids(MODEL_08B, SENTENCE)
    jobs = [dict(prompts=["The capital of France is", "List three prime numbers:"], max_tokens=24),
            dict(prompts=[repeated(sentence, 400)], max_tokens=16)]
    return {"base": run_llm(tmp, MODEL_08B, KWARGS, jobs, pythonpath=BASELINE),
            "omitted": run_llm(tmp, MODEL_08B, KWARGS, jobs),
            "zero": run_llm(tmp, MODEL_08B, dict(KWARGS, stream_layers=0), jobs)}


@pytest.mark.parametrize("variant", ["omitted", "zero"])
def test_default_matches_the_base_build(runs, variant):
    base, run = runs["base"], runs[variant]
    assert "error" not in base and "error" not in run, (base.get("error"), run.get("error"))
    assert run["jobs"] == base["jobs"]
    # The smallest decoder layer is 35 MiB, so one extra device slot cannot hide in 1 MiB.
    assert abs(run["allocated"] - base["allocated"]) <= MiB, (run["allocated"], base["allocated"])
    # A host copy of the 24 layers would add 0.93 GiB.
    assert run["host_peak_delta"] - base["host_peak_delta"] < sum(layer_bytes(MODEL_08B)) / 4, (
        run["host_peak_delta"] / GiB, base["host_peak_delta"] / GiB)
