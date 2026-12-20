"""Run checks against a small real offline LLM in a fresh process: the worker binds its GPU
before CUDA starts, so the model cannot load in a pytest process that already used CUDA."""

import json
import os
import subprocess
import sys
import textwrap

import torch

# Set BIGRABBIT_TEST_QWEN35_MODEL to the Qwen3.5-0.8B snapshot directory.
SNAPSHOT = os.getenv("BIGRABBIT_TEST_QWEN35_MODEL")
MODEL = [SNAPSHOT] if SNAPSHOT else []
AVAILABLE = torch.cuda.is_available() and bool(MODEL)

PRELUDE = """
import json, re, traceback
import torch
from bigrabbit.core import SamplingParams
from bigrabbit.llm import LLM

llm = LLM(model_path=__MODEL__, dtype=torch.bfloat16, attention_backend="auto",
          max_running_req=2, max_extend_tokens=2048, memory_ratio=0.15,
          max_seq_len_override=2048, distributed_port=__PORT__, safety_config="off")
results = {}

def greedy():
    return SamplingParams(temperature=0.0, max_tokens=8)

def tokens(outputs):
    return [o["token_ids"] for o in outputs]

def check(fn):
    try:
        fn()
        results[fn.__name__] = "ok"
    except BaseException:
        results[fn.__name__] = traceback.format_exc()
    return fn
"""

EPILOGUE = """
llm.worker.shutdown()
print("RESULTS " + json.dumps(results))
"""


def run_checks(body, port):
    """Return {check name: "ok" or its traceback} for every @check function in ``body``."""
    code = (PRELUDE.replace("__MODEL__", repr(MODEL[0])).replace("__PORT__", str(port))
            + textwrap.dedent(body) + EPILOGUE)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env=dict(os.environ), timeout=900)
    lines = [line for line in result.stdout.splitlines() if line.startswith("RESULTS ")]
    assert lines, result.stderr[-3000:]
    return json.loads(lines[-1][len("RESULTS "):])
