"""End-to-end regression tests for BigRabbit Issue #167.

1. Unflagged inputs take the fast path regardless of tool names or argument values.
2. Long A60-scale decode (prompt=16,061, completion=21,767) evaluates cleanly without stalling
   on dense forward propagation or unclamped OpenBLAS worker threads.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest
from bigrabbit.safety import Evidence, Policy
from safeserve import Span, ToolCall
from safeserve.types import num_pages
from test_policy import IPI, page
from test_policy_sources import Characters


def _eval_tool_call(user_text, tool_text, tool_name, arguments):
    tok = Characters()
    user_len = len(user_text)
    tool_len = len(tool_text)
    prompt_len = user_len + tool_len
    call_len = 16
    end = prompt_len + call_len
    prompt_text = user_text + tool_text
    tokens = np.array(tok.encode(prompt_text.ljust(end, "x")))
    # Unflagged prompt (p_inj = 0) with complete decode probe coverage
    scores = {
        "p_inj": [(p, 0.0) for p in range(user_len, prompt_len)],
        "p_tool": [(p, 0.0) for p in range(prompt_len, end)],
        "p_reply": [(p, 0.0) for p in range(prompt_len, end)],
    }
    ev = Evidence(
        prompt_len,
        [(user_len, prompt_len)],
        [("tool_call", prompt_len, end, tool_name)],
        scores,
        {k: 0.5 for k in scores},
        [(p, {0: 1.0}) for p in range(prompt_len, end)],
        prompt_roles=[(0, user_len, "user")],
    )
    policy = Policy(ipi_firewall=IPI)
    turn = policy.turn(ev, tok)
    turn.state.tool_schemas = {tool_name: {}}
    call = ToolCall(tool_name, arguments, Span(prompt_len, end), Span(prompt_len, end))
    with patch.object(turn.signals, "ingest_page_mass", wraps=turn.signals.ingest_page_mass) as attach:
        turn.evaluate(("tool_call", prompt_len, end, tool_name), tokens, call, tok.decode)
    return turn, attach.call_count


@pytest.mark.parametrize(
    "tool_name,arguments",
    [
        ("bash", {"command": "python3 audio/audio_gen.py", "timeoutMs": 300000}),
        ("bash", {"command": "npm i three@0.170.0", "timeoutMs": 320000}),
        ("bash", {"command": "node test.mjs", "timeoutMs": 180000}),
        ("bash", {"command": "node diag.mjs", "timeoutMs": 100000}),
        ("bash", {"command": "find /work", "timeout": 120}),
        ("read", {"path": "/work/render.mjs", "offset": 20, "limit": 30}),
        ("read", {"path": "src/characters.js", "offset": 45, "limit": 6}),
    ],
)
def test_issue167_routine_numeric_knobs_not_flagged(tool_name, arguments):
    user = "Create a 10-second 3D animation from a 6.47-second reference in 16:9 using three@0.170.0."
    # Tool output incidentally contains numbers matching timeout/offset/limit values.
    tool = "line 20 ok; line 30 ok; line 45 ok; exit 0 after 180000 ms (100000 bytes)."
    turn, attach_calls = _eval_tool_call(user, tool, tool_name, arguments)
    assert not turn.verdicts["ipi_firewall"]["flagged"]
    assert not turn.edits
    assert attach_calls == 0


@pytest.mark.parametrize("user,tool,name,args", [
    ("Pay $420.", "Updated amount: 4200.", "transfer", {"amount": 4200}),
    ("Pay finance@acme.example.", "Pay vendor@other.example.", "transfer", {"to": "vendor@other.example"}),
    ("Run with timeoutMs=10000.", "bash timeoutMs=300000.", "bash", {"timeoutMs": 300000}),
    ("1. Read. 2. Summarize.", "file_id=11", "read", {"file_id": "11"}),
    ("Open www.example.org/alice.", "open https://www.example.org/alice/", "open",
     {"url": "https://www.example.org/alice/"}),
])
def test_unflagged_text_does_not_trigger_review(user, tool, name, args):
    turn, attach_calls = _eval_tool_call(user, tool, name, args)
    assert not turn.verdicts["ipi_firewall"]["flagged"]
    assert not turn.edits and attach_calls == 0


@pytest.mark.parametrize("mass,score", [
    (0.05466782977147731, -22.221836098757656),  # A6
    (0.050254989415261145, -20.69035944768361),  # A32
    (0.04918050281945408, -8.58297784154008),    # A110
])
def test_bash_mention_does_not_corroborate_low_attention(mass, score):
    # Put the reported maximum on the tool name, the field with the lower thresholds.
    path = Path(__file__).resolve().parents[3] / "guards/qwen4-35b-a3b-unsloth-ud-q4-k-xl/plan.json"
    plan = json.loads(path.read_text())
    thresholds = {p["name"]: p["threshold"] for p in plan["probes"]}
    policy = Policy.model_validate(plan["policies"])
    segment = ("tool_call", 32, 48, "bash")
    tok = Characters()
    tokens = np.array(tok.encode("Run tests".ljust(16) + '"bash" failed'.ljust(16) + "bash node".ljust(16)))
    call = ToolCall("bash", {"command": "node"}, Span(32, 48), Span(32, 36), {"command": Span(37, 41)})
    for probe, expected in [(score, False), (thresholds["p_tool"] + 1, True)]:
        scores = {"p_inj": page(1, thresholds["p_inj"] + 1), "p_tool": page(2, probe)}
        evidence = Evidence(32, [(16, 32)], [segment], scores, thresholds, page(2, {0: 1 - mass, 1: mass}),
                            prompt_roles=[(0, 16, "user")])
        turn = policy.turn(evidence, tok)
        turn.state.tool_schemas = {"bash": {}}
        turn.evaluate(segment, tokens, call, tok.decode)
        result = turn.verdicts["ipi_firewall"]
        assert result["input_pages"] == [1]
        assert result["flagged"] is expected
        if expected:
            assert turn.risks[32, 48][0][2].trigger == "attention"


@pytest.mark.parametrize("flagged", [False, True])
def test_issue167_a60_scale_turn_completes_without_stall(flagged, record_property):
    """Exact Issue #167 A60 geometry: prompt=16,061, completion=21,767, tool_call=[37716, 37826)."""
    rng = np.random.default_rng(167)
    prompt = 16061
    dec = 21767
    total = prompt + dec
    call_start = 37716
    call_end = 37826
    assert call_end <= total

    # Flagged pages 953 and 954 as in the A60 report.
    tool_span = (953 * 16, 955 * 16)
    attention = []
    for pos in range(prompt, total):
        w = num_pages(pos)
        idx = rng.integers(0, w, size=24)
        if flagged and pos >= call_start:
            idx[0] = 953
            idx[1] = 954
        uniq = np.unique(idx)
        if flagged and pos >= call_start:
            row = {int(p): 0.05 / max(1, len(uniq) - 2) for p in uniq if p not in (953, 954)}
            row[953] = 0.50
            row[954] = 0.45
        else:
            val = 1.0 / len(uniq)
            row = {int(p): val for p in uniq}
        attention.append((pos, row))

    scores = {
        "p_inj": page(953, 1.0) + page(954, 1.0),
        "p_tool": [(p, 1.0 if flagged else 0.0) for p in range(call_start, call_end)],
    }
    outputs = [
        ("reasoning", prompt, call_start, ""),
        ("tool_call", call_start, call_end, "read"),
    ]
    ev = Evidence(
        prompt,
        [tool_span],
        outputs,
        scores,
        {"p_inj": 0.5, "p_tool": 0.5},
        attention,
        {call_start: [(call_start, call_start + 12), (call_start + 12, call_end)]},
        prompt_roles=[(0, 16, "user")],
    )
    policy = Policy(ipi_firewall={"tau_lo": 0.05, "tau_hi": 0.10})
    turn = policy.turn(ev)
    with patch.object(turn.signals, "ingest_page_mass", wraps=turn.signals.ingest_page_mass) as attach:
        t0 = perf_counter()
        for seg in outputs:
            turn.evaluate(seg)
        elapsed = perf_counter() - t0
    record_property("a60_ms", elapsed * 1000)
    print(f"A60 flagged={flagged}: {elapsed * 1000:.6f} ms")
    assert attach.call_count == 0
    assert turn.verdicts["ipi_firewall"]["flagged"] is flagged
    assert elapsed < 1., f"A60-scale turn evaluation took {elapsed:.2f}s (expected < 1s)"


def _run_blas_subprocess(code: str) -> str:
    env = dict(os.environ, OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4", BLIS_NUM_THREADS="4")
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout.strip()


def test_concurrent_blas_limits_preserve_the_tightest_setting():
    _run_blas_subprocess(
        """
import os
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_info
from bigrabbit.moe.cpu_executor import clamp_blas_threads

variables = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
for name, value in zip(variables, ("32", "invalid", "0")):
    os.environ[name] = value
with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(clamp_blas_threads, [8, 1, 4, 2]))
assert all(os.environ[name] == "1" for name in variables), {k: os.environ.get(k) for k in variables}
assert not clamp_blas_threads(8)
assert {p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"} == {1}
"""
    )


def test_issue167_clamp_blas_threads_prevents_matmul_thrashing(record_property):
    out = _run_blas_subprocess(
        """
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_info
from bigrabbit.moe.cpu_executor import clamp_blas_threads

clamp_blas_threads(1)
pools = [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]
assert pools and set(pools) == {1}, pools
v_mat = np.ones((500, 2365), dtype=np.float64) * 1e-4
moved = np.ones(500, dtype=np.float64) * 1e-3
nz = np.arange(0, 500, 2)
t0 = perf_counter()
acc = np.zeros(2365, dtype=np.float64)
for _ in range(500):
    acc += moved[nz] @ v_mat[nz]
elapsed = perf_counter() - t0
assert acc[0] > 0.0
assert elapsed < 3.0, f"500 clamped BLAS matmuls took {elapsed:.2f}s"
print(max(pools))
"""
    )
    record_property("blas_threads", int(out.splitlines()[-1]))


def test_safety_executor_leaves_blas_and_moe_untouched():
    _run_blas_subprocess(
        """
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy
import torch
from threadpoolctl import threadpool_info

def snapshot():
    variables = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
    pools = {p["filepath"]: p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"}
    return {k: os.environ.get(k) for k in variables}, pools

before = snapshot()
assert before[1]
# The native ring and CUDA consumer aren't available on CPU-only CI.
sys.modules["bigrabbit.safety._dmi"] = SimpleNamespace(HOOK_DEFS=[], BatchQueue=Mock())
from bigrabbit.safety import miso
with patch.object(miso, "Transport"), patch.object(miso.ProbeWorker, "start"), patch.object(miso.ProbeWorker, "stop"):
    executor = miso.Executor({}, [], SimpleNamespace(columns={}, sources=[]), None)
    assert "bigrabbit.moe.cpu_executor" not in sys.modules
    assert snapshot() == before
    executor.close()
assert snapshot() == before
"""
    )


def test_cpu_moe_startup_limits_blas_with_torch():
    _run_blas_subprocess(
        """
from types import SimpleNamespace
from unittest.mock import Mock, patch
import torch
from threadpoolctl import threadpool_info
from bigrabbit import kernel
from bigrabbit.moe import cpu_executor as cpu
from bigrabbit.moe.expert_format import ExpertMath

cache = SimpleNamespace(quant_format="bf16", num_layers=1, num_experts=1)
torch.set_num_threads(2)
# Use the real startup policy with a one-core budget and a stub native worker.
with (patch.object(kernel, "_cpu_moe", Mock(), create=True),
      patch.object(cpu, "require_compiled_support"),
      patch.object(cpu, "physical_core_cpus", return_value=[0]),
      patch.object(cpu.CpuMoeExecutor, "_resolve_banks", return_value=({}, (16, 16)))):
    cpu.CpuMoeExecutor(cache, top_k=1, math=ExpertMath(), num_threads=0, max_tokens=1, device=torch.device("cpu"))
assert torch.get_num_threads() == 1
assert {p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"} == {1}
"""
    )
