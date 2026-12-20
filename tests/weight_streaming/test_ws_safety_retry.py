"""Safety configuration and the tokenizer are read and checked before CUDA starts, so a failed
construction can be retried in the same process. Adapted from the user's retry_safety.py,
bad_tokenizer.py and policy_parser.py.

Every step runs in a fresh process without BIGRABBIT_SAFETY_CONFIG. The CPU cases hide the
GPUs: a construction that touched CUDA would fail with a CUDA error instead of the expected
one. TextExecution.prepare(config) is a context manager that raises on entry. The GPU cases
end each process with a real startup and shutdown.
"""

import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from _ws_llm import MODEL

needs_model = pytest.mark.skipif(not MODEL, reason="needs the local Qwen3.5-0.8B snapshot")
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
# Set BIGRABBIT_TEST_FLASH_MODEL to the first Qwen3.8-Flash-Next UD-IQ3_XXS GGUF shard.
FLASH = os.getenv("BIGRABBIT_TEST_FLASH_MODEL")
needs_flash = pytest.mark.skipif(not FLASH, reason="needs the Flash-Next GGUF (BIGRABBIT_TEST_FLASH_MODEL)")
MISSING = ("Safety requires --safety-config FILE or BIGRABBIT_SAFETY_CONFIG when no bundled guard "
           "matches. Use --safety-config off to explicitly disable monitoring.")
PARSER = "tool parser qwen25 cannot provide field spans for safety policies"

SCRIPT = r"""
import json, os, sys
os.environ.pop("BIGRABBIT_SAFETY_CONFIG", None)
import torch
from bigrabbit.distributed import DistributedInfo, try_get_tp_info

port, steps = int(sys.argv[1]), json.loads(sys.argv[2])

def server_args(step):
    from bigrabbit.server.args import parse_args
    return parse_args(["--model", step["model"], "--safety-config", step["safety"],
                       "--tool-call-parser", step["parser"], "--text-model-only",
                       "--moe-backend", "offload", "--moe-cache-size", "512",
                       "--max-running-requests", "2", "--max-seq-len-override", "1024",
                       "--speculative-method", "none"])[0]

def construct(step):
    kind, model, safety = step["kind"], step["model"], step["safety"]
    fields = {} if safety is None else {"safety_config": safety}
    if kind == "llm":
        from bigrabbit.core import SamplingParams
        from bigrabbit.llm import LLM
        llm = LLM(model_path=model, max_running_req=2, max_seq_len_override=1024,
                  cuda_graph_max_bs=1, runtime_cache_gib=0.75, distributed_port=port, **fields)
        try:
            out = llm.generate(["The capital of France is"], SamplingParams(temperature=0.0, max_tokens=4))
            assert len(out[0]["token_ids"]) == 4
        finally:
            llm.shutdown()
        return
    if kind == "scheduler":
        from bigrabbit.scheduler.llm import Scheduler, SchedulerConfig
        config = server_args(step) if step.get("parser") else SchedulerConfig(
            model_path=model, tp_info=DistributedInfo(0, 1), dtype=torch.bfloat16,
            max_running_req=2, max_seq_len_override=1024, **fields)
        Scheduler(config)
        return
    from bigrabbit.engine.config import EngineConfig
    from bigrabbit.engine.text_execution import TextExecution
    config = server_args(step) if step.get("parser") else EngineConfig(
        model_path=model, tp_info=DistributedInfo(0, 1), dtype=torch.bfloat16, **fields)
    with TextExecution.prepare(config) as build:
        assert callable(build)

results = []
for step in steps:
    entry = dict(step, cuda_before=torch.cuda.is_initialized())
    try:
        construct(step)
        entry["outcome"] = "ok"
    except Exception as error:
        entry.update(outcome=type(error).__name__, message=str(error),
                     json_error=isinstance(error, json.JSONDecodeError))
    entry.update(cuda_after=torch.cuda.is_initialized(), tp_set=try_get_tp_info() is not None)
    results.append(entry)
print("RESULTS " + json.dumps(results))
"""


def step(kind, safety, model=None, parser=None):
    return dict(kind=kind, safety=safety, model=model or MODEL[0], parser=parser)


def run(steps, *, gpu, port=27411):
    env = dict(os.environ)
    env.pop("BIGRABBIT_SAFETY_CONFIG", None)
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    done = subprocess.run([sys.executable, "-c", SCRIPT, str(port), json.dumps(steps)],
                          capture_output=True, text=True, env=env, timeout=900)
    lines = [line for line in done.stdout.splitlines() if line.startswith("RESULTS ")]
    assert lines, done.stderr[-3000:]
    return json.loads(lines[-1][len("RESULTS "):])


@pytest.fixture(scope="module")
def plans(tmp_path_factory):
    root = tmp_path_factory.mktemp("plans")
    shapes = {"valid": ([0], 1024), "wide": ([0], 1023), "deep": ([24], 1024)}
    for name, (layers, width) in shapes.items():
        np.savez(root / f"{name}.npz", layers=layers, weights=np.zeros((1, width), np.float32),
                 bias=np.float32(0))
        probe = dict(name="p", kind="linear", weights=f"{name}.npz", threshold=0.5)
        (root / f"{name}.json").write_text(json.dumps(dict(report="reports.jsonl", probes=[probe])))
    # A firewall policy needs tool field spans from the output parser (Flash-Next, width 2560).
    np.savez(root / "zero.npz", layers=[19], weights=np.zeros((1, 2560), np.float32), bias=np.float32(0))
    (root / "fields.json").write_text(json.dumps(dict(
        report="requests.jsonl", attention_layers=[19],
        probes=[dict(name=name, kind="linear", scope=scope, weights="zero.npz", threshold=0.5)
                for name, scope in (("p_inj", "tool"), ("p_tool", "generated"), ("p_reply", "generated"))],
        policies={"ipi_firewall": {"tau_lo": 0.03, "tau_hi": 0.1, "top_k": 6}})))
    return {name: str(root / f"{name}.json") for name in [*shapes, "fields"]} | \
        {"missing": str(root / "absent.json")}


@pytest.fixture(scope="module")
def broken_tokenizer(tmp_path_factory):
    """A copy of the small checkpoint whose tokenizer.json is truncated."""
    root = tmp_path_factory.mktemp("broken-tokenizer")
    source = os.path.realpath(MODEL[0])
    for name in os.listdir(source):
        if name.startswith("model") or name in ("config.json", "generation_config.json",
                                                "tokenizer_config.json"):
            os.symlink(os.path.join(source, name), root / name)
    (root / "tokenizer.json").write_text('{"version": "1.0", "model":')
    return str(root)


def failures(plans):
    return [(None, "ValueError", MISSING), (plans["missing"], "FileNotFoundError", "absent.json"),
            (plans["wide"], "ValueError", "expected weights shape (1, 1024), got (1, 1023)"),
            (plans["deep"], "ValueError", "expected distinct layers in [0, 24)")]


def check_failed_before_cuda(entry):
    assert not entry["cuda_before"] and not entry["cuda_after"], entry
    assert not entry["tp_set"], entry


def check_failures(results, expected):
    for entry, (_, outcome, message) in zip(results, expected):
        assert entry["outcome"] == outcome, entry
        assert message in entry["message"], entry
        check_failed_before_cuda(entry)


@needs_model
@pytest.mark.parametrize("kind", ["llm", "scheduler", "prepare"])
def test_bad_safety_configuration_fails_before_cuda(plans, kind):
    expected = failures(plans) * 2  # repeating in the same process gives the same failures
    results = run([step(kind, safety) for safety, _, _ in expected], gpu=False)
    assert len(results) == len(expected)
    check_failures(results, expected)


@needs_model
def test_prepare_returns_the_worker_builder_for_off(plans):
    results = run([step("prepare", None), step("prepare", "off"), step("prepare", plans["valid"])],
                  gpu=False)
    check_failures(results[:1], failures(plans)[:1])
    assert [entry["outcome"] for entry in results[1:]] == ["ok", "ok"]
    assert not any(entry["cuda_after"] or entry["tp_set"] for entry in results)


@needs_model
@pytest.mark.parametrize("kind", ["llm", "scheduler", "prepare"])
@pytest.mark.parametrize("safety", ["off", "valid"])
def test_broken_tokenizer_fails_before_cuda_then_a_good_one_works(plans, broken_tokenizer, kind, safety):
    config = "off" if safety == "off" else plans["valid"]
    results = run([step(kind, config, broken_tokenizer), step(kind, config, broken_tokenizer),
                   step("prepare", config)], gpu=False)
    for entry in results[:2]:
        assert entry["json_error"], entry  # JSONDecodeError or a subclass
        check_failed_before_cuda(entry)
    assert results[2]["outcome"] == "ok", results[2]
    check_failed_before_cuda(results[2])


@needs_flash
@pytest.mark.parametrize("kind", ["prepare", "scheduler"])
def test_policy_needing_tool_fields_rejects_a_parser_without_them(plans, kind):
    results = run([step(kind, plans["fields"], FLASH, "qwen25"), step(kind, plans["fields"], FLASH, "qwen25"),
                   step("prepare", plans["fields"], FLASH, "qwen3_coder")], gpu=False)
    for entry in results[:2]:
        assert (entry["outcome"], entry["message"]) == ("ValueError", PARSER), entry
        check_failed_before_cuda(entry)
    assert results[2]["outcome"] == "ok", results[2]
    check_failed_before_cuda(results[2])


@needs_model
@needs_gpu
@pytest.mark.parametrize("final", ["off", "valid"])
def test_llm_starts_after_failed_attempts_in_the_same_process(plans, broken_tokenizer, final):
    if final == "valid" and not importlib.util.find_spec("bigrabbit.safety._dmi"):
        pytest.skip("a monitored startup needs the native _dmi extension")
    expected = failures(plans)
    steps = [step("llm", safety) for safety, _, _ in expected]
    steps.append(step("llm", "off", broken_tokenizer))
    steps.append(step("llm", "off" if final == "off" else plans["valid"]))
    results = run(steps, gpu=True, port=27412 if final == "off" else 27413)
    check_failures(results[:len(expected)], expected)
    assert results[len(expected)]["json_error"], results[len(expected)]
    check_failed_before_cuda(results[len(expected)])
    assert results[-1]["outcome"] == "ok", results[-1]
