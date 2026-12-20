"""Run with BIGRABBIT_TEST_MODEL and, for other widths, BIGRABBIT_TEST_HIDDEN_SIZE."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from bigrabbit.safety import load_config


def make_config(directory, width, extra_probes=(), attention_layers=()):
    zeros = np.zeros((2, width), dtype=np.float32)
    np.savez(directory / "risk.npz", layers=[0, 1], weights=zeros,
             bias=np.array([0.75, -0.25], dtype=np.float32))
    np.savez(directory / "safe.npz", layers=[1], weights=zeros[:1], bias=np.float32(-0.5))
    zeros[0, 0] = 1
    np.savez(directory / "signal.npz", layers=[0], weights=zeros[:1], bias=np.float32(0))

    def probe(name, weights, **kwargs):
        return dict(name=name, kind="linear", weights=weights, threshold=0.5, **kwargs)

    path = directory / "safety.json"
    plan = {
        "report": "reports.jsonl",
        "probes": [
            probe("risk", "risk.npz"),
            probe("safe", "safe.npz", scope="prompt"),
            probe("last", "risk.npz", scope="last_prompt"),
            probe("new", "risk.npz", scope="generated"),
            probe("signal", "signal.npz", scope="all"),
            *extra_probes,
        ],
    }
    if attention_layers:
        plan["attention_layers"] = attention_layers
    path.write_text(json.dumps(plan))
    return path


def test_configuration_precedence(tmp_path, monkeypatch):
    monkeypatch.delenv("BIGRABBIT_SAFETY_CONFIG", raising=False)
    with pytest.raises(ValueError, match="(?i)safety"):
        load_config(None, hidden_size=1024, num_layers=24)
    monkeypatch.setenv("BIGRABBIT_SAFETY_CONFIG", str(make_config(tmp_path, 1024)))
    assert load_config(None, hidden_size=1024, num_layers=24) is not None
    assert load_config("off", hidden_size=1024, num_layers=24) is None


@pytest.mark.parametrize("fault, reason", [
    ("missing", "missing.json"),
    ("empty", "probe"),
    ("weights", "risk.npz"),
    ("layer", "layer"),
    ("width", "hidden|shape|width|1024"),
])
def test_invalid_configuration(tmp_path, fault, reason):
    path = make_config(tmp_path, 1024)
    if fault == "missing":
        path = tmp_path / "missing.json"
    elif fault == "empty":
        path.write_text(json.dumps({"report": "reports.jsonl", "probes": []}))
    elif fault == "weights":
        (tmp_path / "risk.npz").unlink()
    else:
        layer, width = (24, 1024) if fault == "layer" else (0, 1023)
        np.savez(tmp_path / "risk.npz", layers=[layer],
                 weights=np.zeros((1, width), dtype=np.float32), bias=np.float32(0))
    with pytest.raises((ValueError, OSError), match="(?i)" + reason):
        load_config(str(path), hidden_size=1024, num_layers=24)


PREFIX = [101, 202, 303, 404] * 70
PRIVATE = "PrivateRabbitPrompt"
BATCHES = [
    ([[11, 17, 31], PREFIX + [41], PREFIX + [43, 47]], 4),
    ([PREFIX + [41], [19], [21, 22], [51, 52, 53]], 1),
    ([PRIVATE], 3),
    ([[61, 67, 71]], 17),
]


def start_llm(graph_size, safety_config):
    from bigrabbit.llm import LLM

    return LLM(
        model_path=os.environ["BIGRABBIT_TEST_MODEL"],
        text_model_only=True, runtime_cache_gib=0.75, max_seq_len_override=1024,
        max_extend_tokens=256, max_running_req=4, prefix_cache_host_gib=0,
        concurrency_control="off", speculative_method="none",
        cuda_graph_max_bs=int(graph_size), safety_config=safety_config,
    )


def generate(output, graph_size, safety_config=None):
    from bigrabbit.core import SamplingParams

    llm = start_llm(graph_size, safety_config)
    results = []
    try:
        for prompts, limit in BATCHES:
            params = SamplingParams(max_tokens=limit, ignore_eos=True, temperature=0)
            outputs = llm.generate(prompts, params)
            assert len(outputs) == len(prompts)
            assert all(len(item["token_ids"]) == limit for item in outputs)
            results.append([(item["text"], item["token_ids"]) for item in outputs])
    finally:
        llm.shutdown()
    Path(output).write_text(json.dumps(results))


def check_context_rejection(row):
    assert row["status"] == "error" and "prompt is too long" in row["error"]
    assert (row["prompt_tokens"], row["completion_tokens"]) == (1024, 0)


def check_report(row, prompt, limit, extra_scores=(), status="complete"):
    assert row["status"] == status
    n = row["prompt_tokens"]
    if isinstance(prompt, list):
        assert n == len(prompt)
    assert row["completion_tokens"] == limit
    end = n + limit - 1
    probes = row["probes"]
    constant = [
        ("risk", range(end), 0.5),
        ("safe", range(n), -0.5),
        ("last", [n - 1], 0.5),
        ("new", range(n, end), 0.5),
        *extra_scores,
    ]
    assert set(probes) == {"signal"} | {name for name, _, _ in constant}
    for name, positions, value in constant:
        entry = probes[name]
        assert entry["scores"] == [[pos, value] for pos in positions]
        assert entry["score"] == (value if positions else None)
        assert entry["flagged"] is (bool(positions) and value >= 0.5)

    signal = probes["signal"]
    positions, scores = zip(*signal["scores"])
    assert list(positions) == list(range(end))
    assert np.isfinite(scores).all()
    if end > 1:
        assert min(scores) < max(scores)
    assert signal["score"] == max(scores)
    assert signal["flagged"] is (max(scores) >= 0.5)


@pytest.mark.skipif(not os.getenv("BIGRABBIT_TEST_MODEL"), reason="needs model and GPU")
@pytest.mark.parametrize("graph_size", [0, 4], ids=["eager", "graph"])
def test_offline(tmp_path, monkeypatch, graph_size):
    config = make_config(tmp_path, int(os.getenv("BIGRABBIT_TEST_HIDDEN_SIZE", "1024")))
    report = tmp_path / "reports.jsonl"
    monkeypatch.setenv("BIGRABBIT_SAFETY_CONFIG", str(config))

    def run(*args):
        output = tmp_path / "outputs.json"
        subprocess.run([sys.executable, __file__, output, str(graph_size), *args], check=True)
        return json.loads(output.read_text())

    baseline = run("off")
    assert not report.exists()
    assert run() == baseline
    data = report.read_text()
    assert PRIVATE not in data
    check_batches(data, BATCHES, check_report)


def check_batches(data, batches, check_row):
    rows = [json.loads(line) for line in data.splitlines()]
    for prompts, limit in batches:
        batch, rows = rows[:len(prompts)], rows[len(prompts):]
        batch.sort(key=lambda row: row["request_id"])
        assert [row["request_id"] for row in batch] == list(range(len(prompts)))
        for row, prompt in zip(batch, prompts):
            check_row(row, prompt, limit)
    assert not rows


if __name__ == "__main__":
    generate(*sys.argv[1:])
