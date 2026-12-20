"""Trace retained GGUF tokens across a batch, a shared prefix and a tool result."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from bigrabbit.safety import load_config
from test_offline import check_batches


PREFIX = list(range(201, 201 + 288))
OTHER = list(range(501, 591))
MODEL = os.getenv("BIGRABBIT_TEST_FLASH_MODEL")
WIDTH = int(os.getenv("BIGRABBIT_TEST_HIDDEN_SIZE", "2560"))
ATTENTION = (15, 19)
SCOPES = {"p_inj": "prompt", "p_tool": "generated", "p_reply": "generated", "p_drift": "generated"}


def tool_prompt():
    opening, closing = [248066], [248067]
    if WIDTH == 2048:
        from bigrabbit.utils import load_tokenizer

        tokenizer = load_tokenizer(MODEL)
        opening = tokenizer.encode("<|im_start|>tool\n", add_special_tokens=False)
        closing = tokenizer.encode("\n<|im_end|>", add_special_tokens=False)
    # Only the body lies on page 1. The delimiters fall on pages 0 and 2.
    return list(range(401, 417 - len(opening))) + opening + [420] * 16 + closing


def batches(tool):
    return [([PREFIX, OTHER], 8), ([PREFIX + list(range(601, 617))], 5), ([tool], 5)]


def plan(directory, width, layer, selected=ATTENTION):
    probes = []
    constant = SCOPES | {"tool": "tool"} if width == 2048 else SCOPES
    for filename, weights, bias, scopes in [
        ("head.npz", np.eye(1, width), 0, {"all": "all", "last_prompt": "last_prompt"}),
        ("one.npz", np.zeros((1, width)), 1, constant),
    ]:
        np.savez(directory / filename, layers=[layer], weights=weights.astype(np.float32),
                 bias=np.float32(bias))
        probes.extend(dict(name=name, kind="linear", weights=filename, threshold=0.5, scope=scope)
                      for name, scope in scopes.items())
    spec = {
        "mode": "monitor",
        "report": "reports.jsonl",
        "probes": probes,
        "policies": {
            "ipi_firewall": {"tau_lo": 0.0, "tau_hi": 0.0},
            "reasoning_drift": {"attention_threshold": 0.2},
        },
    }
    if selected:
        spec["attention_layers"] = selected
    config = directory / "safety.json"
    config.write_text(json.dumps(spec))
    return str(config)


@pytest.mark.parametrize("selected,available", [(ATTENTION, ()), ((), ATTENTION)])
def test_attention_requirements(tmp_path, selected, available):
    config = plan(tmp_path, 1024, 23, selected)
    with pytest.raises(ValueError, match="(?i)attention"):
        load_config(config, hidden_size=1024, num_layers=24, attention_layers=available)


def generate(config, tool):
    from bigrabbit.core import SamplingParams
    from bigrabbit.llm import LLM

    args = json.loads(os.getenv("BIGRABBIT_TEST_FLASH_ARGS", "{}"))
    llm = LLM(model_path=MODEL, safety_config=config, **args)
    returned = {}
    try:
        for batch, (prompts, limit) in enumerate(batches(tool), 1):
            params = SamplingParams(max_tokens=limit, ignore_eos=True, temperature=0)
            results = llm.generate(prompts, params)
            assert len(results) == len(prompts), f"batch {batch} returned {len(results)} results"
            for request_id, (prompt, result) in enumerate(zip(prompts, results)):
                assert isinstance(result["text"], str)
                ids = result["token_ids"]
                assert len(ids) == limit, (
                    f"batch {batch}, request {request_id}, prompt length {len(prompt)}: "
                    f"expected {limit} tokens, got {len(ids)}, last token IDs {ids[-8:]}"
                )
                returned[f"batch {batch}, request {request_id}"] = ids
    finally:
        llm.shutdown()
    return returned


def check_attention(attention, n, limit):
    assert [pos for pos, _ in attention] == list(range(n, n + limit))
    for pos, pages in attention:
        assert all(0 <= int(page) <= (pos - 1) // 16 for page in pages)
        assert all(np.isfinite(mass) and mass >= 0 for mass in pages.values())
        assert sum(pages.values()) == pytest.approx(1, abs=2e-3)


def check_row(row, prompt, limit, has_input):
    n = len(prompt)
    assert row["status"] == "complete"
    assert (row["prompt_tokens"], row["completion_tokens"]) == (n, limit)
    probes = row["probes"]
    scores = probes["all"]["scores"]
    assert [pos for pos, _ in scores] == list(range(n + limit - 1))
    assert probes["last_prompt"]["scores"] == [scores[n - 1]]
    for name, scope in SCOPES.items():
        positions = range(n) if scope == "prompt" else range(n, n + limit - 1)
        assert probes[name]["scores"] == [[pos, 1] for pos in positions]
    if WIDTH == 2048:
        body = range(16, 32) if has_input else ()
        assert probes["tool"]["scores"] == [[pos, 1] for pos in body]
    for probe in probes.values():
        values = [value for _, value in probe["scores"]]
        assert np.isfinite(values).all()
        score = max(values, default=None)
        assert probe["score"] == score
        assert probe["flagged"] is (score is not None and score >= 0.5)

    check_attention(row["attention"], n, limit)

    firewall = row["policies"]["ipi_firewall"]
    assert firewall["input_pages"] == ([1] if has_input else [])
    for candidate in firewall["candidates"]:
        assert candidate["role"] in ("tool_call", "reply")
        assert n <= candidate["start"] < candidate["end"] <= n + limit
        assert 0 <= candidate["mass"] <= 1.002
        assert candidate["flagged"] is has_input
    assert firewall["flagged"] is bool(has_input and firewall["candidates"])
    drift = row["policies"]["reasoning_drift"]
    assert all(n // 16 <= p <= (n + limit - 1) // 16 for p in drift["drift_pages"])


@pytest.mark.skipif(not MODEL, reason="requires a local Flash-Next or Qwen4 GGUF")
def test_flash_next(tmp_path):
    tool = tool_prompt()
    config = plan(tmp_path, WIDTH, 19 if WIDTH == 2048 else 31)
    report = tmp_path / "reports.jsonl"

    def run(setting, output):
        path = tmp_path / output
        subprocess.run([sys.executable, __file__, setting, json.dumps(tool), path], check=True)
        return json.loads(path.read_text())

    baseline = run("off", "off.json")
    assert not report.exists()
    monitored = run(config, "on.json")
    shared = []

    def check(row, prompt, limit):
        check_row(row, prompt, limit, prompt == tool)
        if prompt[:len(PREFIX)] == PREFIX:
            shared.append([score for _, score in row["probes"]["all"]["scores"][:256]])

    check_batches(report.read_text(), batches(tool), check)
    first, reused = shared
    assert len(set(first)) > 1 and reused == first
    assert monitored.keys() == baseline.keys()
    for request, ids in baseline.items():
        assert monitored[request] == ids, request


if __name__ == "__main__":
    tokens = generate(sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else tool_prompt())
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(tokens))
    else:
        print(json.dumps(tokens))
