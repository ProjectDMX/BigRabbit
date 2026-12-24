"""With N > 0, unsupported settings fail at startup with a specific reason, before the large
weights load: no parameter is changed silently and nothing falls back to full GPU loading.

"Before the weights load" is observed from the failed process: its peak GPU allocation and the
growth of its peak host memory stay far below the checkpoint size.
"""

import os
import re

import pytest

from _ds import BRW_08B, GiB, MODEL_08B, MODEL_4B, MOE_MODEL, checkpoint_bytes, needs, run_llm, serve, stop

VALID = dict(stream_layers=8, max_running_req=2, max_extend_tokens=256, max_seq_len_override=2048,
             runtime_cache_gib=1, cuda_graph_max_bs=0, speculative_method="none", safety_config="off",
             text_model_only=True, concurrency_control="off")


def _rejected(run, model, n, *reasons):
    """The error is a ValueError "--stream-layers N: <reason>" for one of the ``reasons`` regexes."""
    assert "error" in run, "the configuration was accepted"
    message = run["error"]
    prefix = re.escape(f"ValueError: --stream-layers {n}: ")
    assert any(re.search(prefix + reason, message) for reason in reasons), message
    size = checkpoint_bytes(model)
    assert run["gpu_peak"] < GiB, f"GPU peak {run['gpu_peak'] / GiB:.2f} GiB"
    assert run["host_peak_delta"] < 1.5 * GiB + 0.3 * size, f"host peak +{run['host_peak_delta'] / GiB:.2f} GiB"


GRAPHS = "CUDA graphs are not supported; pass --cuda-graph-max-bs 0"
CASES_4B = {
    "out_of_range": (dict(stream_layers=33), "bfloat16", "the model has 32 decoder layers"),
    "speculative": (dict(speculative_method="mtp"), "bfloat16",
                    "speculative decoding is not supported; pass --speculative-method none"),
    "dummy": (dict(use_dummy_weight=True), "bfloat16", "dummy weights are not supported"),
    "dense_fp8": (dict(dense_quantization="fp8"), "bfloat16",
                  "streaming keeps the checkpoint's precision; pass --dense-quant auto"),
    "fp16_run": ({}, "float16", "streaming computes in BF16; pass --dtype bfloat16"),
    "graphs_default": (dict(cuda_graph_max_bs=None), "bfloat16", GRAPHS),
    "graphs_on": (dict(cuda_graph_max_bs=2), "bfloat16", GRAPHS),
    "graph_list": (dict(cuda_graph_bs=[1], cuda_graph_max_bs=0), "bfloat16", GRAPHS),  # a list wins
}


@needs(MODEL_4B, "Qwen3.5-4B (BIGRABBIT_DS_4B)")
@pytest.mark.parametrize("case", list(CASES_4B))
def test_unsupported_setting_is_rejected(tmp_path, case):
    fields, dtype, reason = CASES_4B[case]
    kwargs = {key: value for key, value in {**VALID, **fields}.items() if value is not None}
    run = run_llm(tmp_path, MODEL_4B, kwargs, dtype=dtype)
    _rejected(run, MODEL_4B, kwargs["stream_layers"], re.escape(reason))


@needs(MODEL_4B, "Qwen3.5-4B (BIGRABBIT_DS_4B)")
def test_explicit_wave_keeps_the_existing_rejection(tmp_path):
    """Dense models already refuse --batching-policy wave, with the same message either way."""
    resident = run_llm(tmp_path, MODEL_4B, dict(VALID, stream_layers=0, batching_policy="wave"))
    streamed = run_llm(tmp_path, MODEL_4B, dict(VALID, batching_policy="wave"))
    assert "error" in resident and "error" in streamed, (resident, streamed)
    assert streamed["error"] == resident["error"]


@needs(BRW_08B, "a Qwen3.5-0.8B BRW checkpoint (BIGRABBIT_DS_BRW)")
def test_brw_checkpoint_is_rejected(tmp_path):
    run = run_llm(tmp_path, BRW_08B, dict(VALID, stream_layers=4))
    _rejected(run, BRW_08B, 4, re.escape("streaming needs an unquantized BF16 safetensors checkpoint"))


@needs(MOE_MODEL, "a MoE checkpoint (BIGRABBIT_DS_MOE_MODEL)")
def test_moe_model_is_rejected(tmp_path):
    run = run_llm(tmp_path, MOE_MODEL, dict(VALID, stream_layers=4))
    # Whichever comes first: the model class, its routed experts, or its non-BF16 weights.
    _rejected(run, MOE_MODEL, 4, r"model \S+ does not support layer streaming",
              re.escape("a model with routed experts is not supported"),
              re.escape("streaming needs an unquantized BF16 safetensors checkpoint"))


@needs(MODEL_08B, "Qwen3.5-0.8B (BIGRABBIT_TEST_QWEN35_MODEL)")
def test_server_rejects_default_graphs(tmp_path):
    """`br serve --stream-layers` without --cuda-graph-max-bs 0 exits and says how to fix it."""
    proc, base, log = serve(tmp_path, MODEL_08B, "--stream-layers", "4", "--text-model-only",
                            "--speculative-method", "none", "--runtime-cache-gib", "1",
                            "--safety-config", "off", timeout=600)
    if base:
        stop(proc)
        pytest.fail("the server started with CUDA graphs on")
    assert proc.returncode != 0
    assert f"--stream-layers 4: {GRAPHS}" in log.read_text(), log.read_text()[-4000:]


TP_GPUS = os.getenv("BIGRABBIT_DS_TP_GPUS")


@pytest.mark.skipif(not (TP_GPUS and MODEL_4B), reason="set BIGRABBIT_DS_TP_GPUS to two free cards, e.g. 0,1")
def test_server_rejects_tensor_parallel(tmp_path):
    proc, base, log = serve(tmp_path, MODEL_4B, "--stream-layers", "8", "--tp-size", "2",
                            "--text-model-only", "--cuda-graph-max-bs", "0", "--speculative-method",
                            "none", "--runtime-cache-gib", "1", "--safety-config", "off",
                            gpu=TP_GPUS, timeout=600)
    if base:
        stop(proc)
        pytest.fail("the server started with TP 2")
    assert proc.returncode != 0
    text = log.read_text()
    assert "--stream-layers 8: streaming runs on one GPU (tensor parallel size 1)" in text, text[-4000:]
