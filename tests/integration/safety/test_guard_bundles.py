"""Bundled guard plans load as shipped, and a broken plan fails before the monitor exists."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from bigrabbit.engine import observations
from bigrabbit.safety import load_config

GUARDS = Path(__file__).resolve().parents[3] / "guards"
BUNDLES = sorted(p.parent for p in GUARDS.glob("*/plan.json"))


def dims(guard):
    plan = json.loads((guard / "plan.json").read_text())
    widths, layers = set(), set(plan["attention_layers"])
    for spec in plan["probes"]:
        with np.load(guard / spec["weights"]) as archive:
            widths.add(archive["weights"].shape[-1])
            layers.update(np.atleast_1d(archive["layers"]).tolist())
    width, = widths
    return plan, width, max(layers) + 1


def test_all_bundles_are_present():
    assert len(BUNDLES) == 9
    assert all((guard / "match.json").is_file() for guard in BUNDLES)


@pytest.mark.parametrize("guard", BUNDLES, ids=lambda g: g.name)
def test_bundled_plan_loads(guard):
    plan, width, layers = dims(guard)
    config = load_config(guard / "plan.json", hidden_size=width, num_layers=layers,
                         attention_layers=tuple(range(layers)))
    assert config.mode == plan["mode"] == "active"
    assert config.attention_layers == tuple(plan["attention_layers"])
    assert [p.spec.name for p in config.probes] == [spec["name"] for spec in plan["probes"]]
    assert config.policies.active and config.full_prompt
    assert config.report == guard / plan["report"]


def match_key(match):
    """What decides whether a bundle matches a checkpoint (the model ID only names a download)."""
    if match["expert_quant"] == "gguf":
        tensors = sorted((t["name"], t["type"], tuple(t["shape"]), tuple(t.get("layers", ())))
                         for t in match["tensors"])
        return "gguf", json.dumps(match["gguf"], sort_keys=True), tuple(tensors)
    if "hf" in match:
        return (
            match["expert_quant"],
            match["dense_precision"],
            json.dumps(match["hf"], sort_keys=True),
        )
    return match["expert_quant"], match["dense_precision"], json.dumps(match["manifest"], sort_keys=True)


def test_match_keys_are_distinct():
    keys = [match_key(json.loads((guard / "match.json").read_text())) for guard in BUNDLES]
    assert len(set(keys)) == len(keys)


SOURCE = GUARDS / "qwen3.8-flash-next-bigrabbit-2bit"


def edit_archive(name, **changes):
    def apply(guard, plan):
        with np.load(guard / f"{name}.npz") as archive:
            data = dict(archive)
        for key, change in changes.items():
            data[key] = change(data[key])
        np.savez(guard / f"{name}.npz", **data)
    return apply


def edit_plan(change):
    return lambda guard, plan: change(plan)


def nan_weights(w):
    w = w.copy()
    w[0, 3] = np.nan
    return w


def drop_probe(name):
    def change(plan):
        plan["probes"] = [p for p in plan["probes"] if p["name"] != name]
    return change


def set_probe(name, **fields):
    def change(plan):
        next(p for p in plan["probes"] if p["name"] == name).update(fields)
    return change


def alias_weights(guard, plan):
    (guard / "logs").mkdir()
    plan["report"] = "logs/../p_inj.npz"


def link_weights(guard, plan):
    (guard / "requests.jsonl").symlink_to(guard / "p_tool.npz")


def link_plan(guard, plan):
    (guard / "requests.jsonl").symlink_to(guard / "plan.json")


FAULTS = {
    "nan_weights": (edit_archive("p_inj", weights=nan_weights), "weights and bias must be finite"),
    "nan_bias": (edit_archive("p_tool", bias=lambda b: b * np.nan), "weights and bias must be finite"),
    "zero_std": (edit_archive("p_refusal", std=lambda s: s * 0), "invalid std"),
    "negative_std": (edit_archive("p_refusal", std=lambda s: -s), "invalid std"),
    "layer_out_of_range": (edit_archive("p_reply", layers=lambda x: x + 40), r"expected distinct layers in \[0, 40\)"),
    "duplicate_layer": (edit_archive("p_tool", layers=lambda x: x * 0 + x[0]), "expected distinct layers"),
    "wrong_width": (edit_archive("p_harm", weights=lambda w: w[:, :-1]), "expected weights shape"),
    "missing_policy_probe": (edit_plan(drop_probe("p_inj")), "policy requires per-token scores from p_inj"),
    "scope_mismatch": (edit_plan(set_probe("p_inj", scope="generated")), "policy requires per-token scores from p_inj"),
    "no_attention_layers": (edit_plan(lambda plan: plan.update(attention_layers=[])),
                            "safety policies require attention_layers"),
    "unobservable_layer": (edit_plan(lambda plan: plan.update(attention_layers=[15, 21])),
                           "attention_layers must be distinct and observable"),
    "infinite_threshold": (edit_plan(set_probe("p_tool", threshold=float("inf"))), "finite"),
    "report_is_weights": (edit_plan(lambda plan: plan.update(report="p_inj.npz")), "report must be separate"),
    "report_reaches_weights": (alias_weights, "report must be separate"),
    "report_links_weights": (link_weights, "report must be separate"),
    "report_links_plan": (link_plan, "report must be separate"),
}


def startup(plan_path):
    """The engine's startup path, for a 40-layer model with indexed attention on 15, 19 and 23."""
    model = SimpleNamespace(num_layers=40, hidden_size=2560, expert_quant=None,
                            attention_group_for_layer=lambda i: SimpleNamespace(index_ratio=4 if i in (15, 19, 23)
                                                                                else 1))
    config = SimpleNamespace(safety_config=str(plan_path), bundled_expert_path=None, use_dummy_weight=False,
                             model_path="model", model_config=model, reasoning_parser="qwen3", tp_info=None)
    return observations.build(config)


def test_startup_accepts_the_bundle(tmp_path):
    guard = tmp_path / "guard"
    shutil.copytree(SOURCE, guard)
    built = startup(guard / "plan.json")
    assert built.attention_layers == (15, 19, 23) and built.delivery == "active"


@pytest.mark.parametrize("fault", FAULTS)
def test_startup_rejects_a_broken_plan(tmp_path, fault):
    guard = tmp_path / "guard"
    shutil.copytree(SOURCE, guard)
    change, message = FAULTS[fault]
    plan = json.loads((guard / "plan.json").read_text())
    change(guard, plan)
    (guard / "plan.json").write_text(json.dumps(plan))
    # Device buffers are allocated when the monitor binds. It must never be built.
    with patch("bigrabbit.safety.runtime.Monitor", side_effect=AssertionError("monitor built")) as monitor:
        with pytest.raises(ValueError, match=message):
            startup(guard / "plan.json")
    assert not monitor.called
