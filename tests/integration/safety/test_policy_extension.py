import json

import numpy as np
import pytest

from bigrabbit.safety import Evidence, load_config

KEY = "sample_gate:Config"
MIXED = "role_gate:Mixed"
POLICIES = {KEY: {"tag": "receipt"}, "reasoning_drift": {"attention_threshold": 0.25}}


def load(tmp_path, scope, policies=POLICIES):
    np.savez(tmp_path / "probe.npz", layers=[19], weights=np.zeros((1, 2048), np.float32), bias=0.0)
    probes = [dict(name="p_drift", kind="linear", scope="generated", weights="probe.npz", threshold=0.5)]
    if scope:
        probes.append(dict(name="p_gate", kind="linear", scope=scope, weights="probe.npz", threshold=0.75))
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(dict(report="report.jsonl", attention_layers=[19], probes=probes, policies=policies)))
    return load_config(str(path), hidden_size=2048, num_layers=40, attention_layers=[19])


@pytest.mark.parametrize("scope", [None, "prompt"])
def test_tool_signal_must_cover_generated_tokens(tmp_path, scope):
    with pytest.raises(ValueError, match="p_gate"):
        load(tmp_path, scope)


@pytest.mark.parametrize("review", [False, True])
def test_operator_policy_and_builtin_can_review_independently(tmp_path, review):
    plan = load(tmp_path, "generated")
    evidence = Evidence(
        prompt_tokens=32, tool_inputs=[], outputs=[("reasoning", 32, 48, ""), ("tool_call", 48, 64, "run_task")],
        scores={"p_gate": [(i, 2.0 if review else -1.0) for i in range(32, 64)],
                "p_drift": [(i, float(not review and i < 48)) for i in range(32, 64)]},
        thresholds={"p_gate": 0.75, "p_drift": 0.5},
        attention=[(i, {0: 1.0} if i < 48 else {0: 0.5, 2: 0.5}) for i in range(32, 64)],
    )
    reports = plan.policies.evaluate(evidence)
    assert set(reports) == {KEY, "reasoning_drift"}
    assert reports["reasoning_drift"]["flagged"] is (not review)
    assert reports[KEY]["flagged"] is review
    assert reports[KEY]["candidates"] == [
        {"start": 48, "end": 64, "flagged": review, "mass": 0.0, "tag": "receipt"}
    ]


@pytest.mark.parametrize("scope", ["prompt", "generated"])
def test_mixed_signal_needs_both_sides(tmp_path, scope):
    with pytest.raises(ValueError, match="p_gate"):
        load(tmp_path, scope, {MIXED: {}})


def test_mixed_signal_requires_user_boundaries(tmp_path):
    policy = load(tmp_path, "all", {MIXED: {}}).policies
    data = dict(prompt_tokens=16, tool_inputs=[], outputs=[("reply", 16, 32, "")],
                scores={"p_gate": [(i, 1.25 if i < 16 else 2.5) for i in range(32)]},
                thresholds={"p_gate": 0.75}, attention=[(i, {0: 1.0}) for i in range(16, 32)])
    with pytest.raises(ValueError, match="structured chat"):
        policy.evaluate(Evidence(**data))
    result = policy.evaluate(Evidence(prompt_roles=[(0, 16, "user")], **data))
    item, = result[MIXED]["candidates"]
    assert item["user"] == [1.25] and item["reply"] == 2.5
