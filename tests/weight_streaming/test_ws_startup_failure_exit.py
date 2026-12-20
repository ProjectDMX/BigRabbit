"""A failed LLM construction still lets the process exit cleanly.

Adapted from the user's invalid_budget.py and bad_tokenizer.py: an explicit, far too small
runtime cache makes engine initialization fail after the observer is up, and a truncated
tokenizer.json fails before any device work. LLM(...) must raise the original error, and a
caller that catches it must be able to return normally (exit code 0), with monitoring off
and on alike. Needs a GPU, the small Qwen3.5-0.8B checkpoint and, for monitoring, the
native _dmi extension.
"""

import importlib.util
import json
import os
import subprocess
import sys

import pytest
import torch

from _ws_llm import MODEL

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and MODEL),
                                reason="needs a CUDA device and the local Qwen3.5-0.8B snapshot")

SCRIPT = r"""
import json, sys
from pathlib import Path
import numpy as np
from bigrabbit.llm import LLM

model, mode, directory, fault = sys.argv[1:5]
safety, budget = "off", 0.0001
if fault == "tokenizer":
    copy = Path(directory) / "model"
    copy.mkdir()
    for path in Path(model).resolve().iterdir():
        if path.name.startswith("model") or path.name in ("config.json", "generation_config.json",
                                                          "tokenizer_config.json"):
            (copy / path.name).symlink_to(path)
    (copy / "tokenizer.json").write_text('{"version": "1.0", "model":')
    model, budget = str(copy), 1
if mode == "monitor":
    directory = Path(directory)
    np.savez(directory / "demo.npz", layers=np.array([0]), weights=np.zeros((1, 1024), np.float32),
             bias=np.zeros(1, np.float32))
    plan = dict(mode="monitor", report=str(directory / "report.jsonl"),
                probes=[dict(name="demo", kind="linear", scope="all", weights=str(directory / "demo.npz"),
                             threshold=0.5)])
    (directory / "plan.json").write_text(json.dumps(plan))
    safety = str(directory / "plan.json")
try:
    llm = LLM(model_path=model, max_running_req=2, max_seq_len_override=1024,
              runtime_cache_gib=budget, cuda_graph_max_bs=0, safety_config=safety)
except Exception as error:
    print("RESULT " + json.dumps({"type": type(error).__name__, "message": str(error),
                                  "json_error": isinstance(error, json.JSONDecodeError)}), flush=True)
else:
    print("RESULT " + json.dumps({"type": None, "message": "unexpected startup success"}), flush=True)
    llm.shutdown()
"""


def attempt(mode, directory, fault="budget"):
    env = dict(os.environ)
    env.pop("BIGRABBIT_SAFETY_CONFIG", None)
    done = subprocess.run([sys.executable, "-c", SCRIPT, MODEL[0], mode, str(directory), fault],
                          capture_output=True, text=True, env=env, timeout=900)
    lines = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    result = json.loads(lines[-1][len("RESULT "):]) if lines else None
    return done.returncode, result, done.stderr[-3000:]


@pytest.fixture(scope="module")
def outcomes(tmp_path_factory):
    runs = {"off": attempt("off", tmp_path_factory.mktemp("off"))}
    if importlib.util.find_spec("bigrabbit.safety._dmi"):
        runs["monitor"] = attempt("monitor", tmp_path_factory.mktemp("monitor"))
    return runs


@pytest.mark.parametrize("mode", ["off", "monitor"])
def test_caught_startup_failure_exits_cleanly(outcomes, mode):
    if mode not in outcomes:
        pytest.skip("monitoring needs the native _dmi extension")
    code, result, stderr = outcomes[mode]
    assert result is not None, stderr
    assert result["type"] == "ValueError", result
    assert code == 0, f"exit code {code}\n{stderr}"


def test_both_modes_raise_the_same_original_error(outcomes):
    if "monitor" not in outcomes:
        pytest.skip("monitoring needs the native _dmi extension")
    results = [outcomes[mode][1] for mode in ("off", "monitor")]
    assert all(results), [outcome[2] for outcome in outcomes.values()]
    assert results[0] == results[1]


@pytest.mark.parametrize("mode", ["off", "monitor"])
def test_caught_broken_tokenizer_exits_cleanly(tmp_path, mode):
    if mode == "monitor" and not importlib.util.find_spec("bigrabbit.safety._dmi"):
        pytest.skip("monitoring needs the native _dmi extension")
    code, result, stderr = attempt(mode, tmp_path, "tokenizer")
    assert result is not None and result["json_error"], (result, stderr)
    assert code == 0, f"exit code {code}\n{stderr}"
