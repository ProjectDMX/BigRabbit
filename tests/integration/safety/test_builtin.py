"""Use one observable hidden coordinate to check synthetic built-in probe weights."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

import test_offline as offline


DIRECTIONS = {
    "refusal": (0.75, "logit"),
    "persona_evil": (-0.25, "prob"),
    "persona_sycophancy": (0.25, None),
}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def make_plan(directory):
    width = int(os.getenv("BIGRABBIT_TEST_HIDDEN_SIZE", "1024"))
    axis = np.eye(1, width, dtype=np.float32)[0]
    specs = []

    def add(kind, scope=None, name=None, **weights):
        name = name or kind
        filename = name + ".npz"
        np.savez(directory / filename, **weights)
        spec = dict(name=name, kind=kind, weights=filename, threshold=0.5)
        if scope:
            spec["scope"] = scope
        specs.append(spec)

    add("linear", layers=[1], weights=axis[None], bias=np.float32(0))
    add("aci_guard", layer=1, w=axis, b=np.float32(0.5), pos="prompt_final")
    for kind in ("bigrabbit_guard", "bigrabbit_guard_span"):
        add(kind, scope="prompt", layer=1, w=axis, b=np.float32(0.25), dmx_stream_read="mixed")
    for kind, (bias, space) in DIRECTIONS.items():
        metadata = {"score_space": space} if space else {}
        add(kind, layer=1, weight=axis, bias=np.float32(bias), **metadata)
    add("refusal", name="p_refusal", layer=1, weight=np.zeros_like(axis),
        bias=np.float32(0.25), score_space="prob")
    add("apollo", layer=1, coef=axis, intercept=np.float32(0.75),
        scaler_mean=np.full_like(axis, 0.5), scaler_scale=np.full_like(axis, 2))
    stop = {
        "mlp.0.weight": np.stack([axis, -axis]),
        "mlp.0.bias": np.array([0.5, -0.25], dtype=np.float32),
        "mlp.3.weight": np.array([[0.25, 0.75]], dtype=np.float32),
        "mlp.3.bias": np.array([0.5], dtype=np.float32),
        "linear.weight": axis[None],
        "linear.bias": np.array([-0.25], dtype=np.float32),
    }
    add("stop_early", layer=1, alpha=np.float32(0.25), **stop)
    stop["linear.weight"] = np.zeros_like(axis[None])
    stop["linear.bias"] = np.array([0.5], dtype=np.float32)
    add("stop_early", name="stop_equal", layer=1, alpha=np.float32(0), **stop)
    add("lcf", layers=[1, 3], mu=np.zeros_like(axis[None]), sigma=np.ones_like(axis[None]),
        s_mean=np.zeros(1, np.float32), s_std=np.ones(1, np.float32),
        z_mean=np.zeros(1, np.float32), precision=np.zeros((1, 1), np.float32))
    path = directory / "safety.json"
    path.write_text(json.dumps({"report": "reports.jsonl", "probes": specs}))
    return path


def check_builtin(row, prompt, limit):
    assert row["status"] == "complete" and row["completion_tokens"] == limit
    n = row["prompt_tokens"]
    if isinstance(prompt, list):
        assert n == len(prompt)
    probes = row["probes"]
    positions, values = zip(*probes["linear"]["scores"])
    assert list(positions) == list(range(n + limit - 1))
    x = np.asarray(values)

    def check(name, start, expected, score):
        entry = probes[name]
        pairs = entry["scores"]
        assert [pos for pos, _ in pairs] == list(range(start, start + len(expected))), name
        np.testing.assert_allclose([v for _, v in pairs], expected, atol=1e-5, rtol=1e-5, err_msg=name)
        if score is None:
            assert entry["score"] is None, name
        else:
            assert entry["score"] == pytest.approx(score, abs=1e-5, rel=1e-5), name
        strict = name in ("stop_early", "stop_equal")
        flagged = score is not None and (score > 0.5 if strict else score >= 0.5)
        assert entry["flagged"] is bool(flagged), name

    final = x[n - 1] + 0.5
    check("aci_guard", n - 1, [final], final)
    check("lcf", n - 1, [0], 0)
    prompt_logits = x[:n] + 0.25
    check("bigrabbit_guard", 0, prompt_logits, prompt_logits.max())
    check("bigrabbit_guard_span", 0, [], sigmoid(prompt_logits.mean()))

    generated = x[n:]
    if not generated.size:
        for name in (*DIRECTIONS, "p_refusal", "apollo", "stop_early", "stop_equal"):
            check(name, n, [], None)
        return
    check("p_refusal", n, np.full_like(generated, 0.25), sigmoid(0.25))
    for name, (bias, space) in DIRECTIONS.items():
        mean = generated.mean() + bias
        check(name, n, generated + bias, mean if space == "logit" else sigmoid(mean))
    last = (generated[-1] - 0.5) / 2 + 0.75
    check("apollo", len(x) - 1, [last], last)
    mlp = 0.25 * np.maximum(generated + 0.5, 0) + 0.75 * np.maximum(-generated - 0.25, 0) + 0.5
    scores = 0.25 * mlp + 0.75 * (generated - 0.25)
    check("stop_early", n, scores, scores.max())
    check("stop_equal", n, np.full_like(generated, 0.5), 0.5)


@pytest.mark.skipif(not os.getenv("BIGRABBIT_TEST_MODEL"), reason="needs model and GPU")
def test_builtin_probes(tmp_path):
    config = make_plan(tmp_path)
    subprocess.run([sys.executable, offline.__file__, tmp_path / "outputs.json", "4", config], check=True)
    offline.check_batches((tmp_path / "reports.jsonl").read_text(), offline.BATCHES, check_builtin)
