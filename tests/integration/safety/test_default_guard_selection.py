import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from bigrabbit.safety import load_config

MODEL_ID = "Samfisheryu/Qwen3.8-flash-next-nowag-2bit"


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.delenv("BIGRABBIT_SAFETY_CONFIG", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    model = tmp_path / "flash-next-nowag"
    experts = model / "nowag"
    experts.mkdir(parents=True)
    config = {
        "model_type": "qwen4_exp",
        "text_config": {"model_type": "qwen4_exp_text", "hidden_size": 2560, "num_hidden_layers": 48},
    }
    manifest = {
        "format": "nowag_expert_sidecar_v1",
        "source_model": "RadixArk/Qwen3.8-Flash-Next-NVFP4",
        "base_revision": "7b719225242aacd3dbd3f9407468c2ee9a9d2594",
        "model_type": "qwen4_exp",
        "hidden_size": 2560,
        "num_moe_layers": 48,
        "n_bits": 2.0,
        "recovery": {"format": "flash_next_paper2_v1", "fixed_assignments": True, "fixed_codebook": True},
    }
    (model / "config.json").write_text(json.dumps(config))
    (experts / "manifest.json").write_text(json.dumps(manifest))
    return dict(model_path=str(model), expert_path=str(experts), expert_quant="nowag",
                dense_precision="fp8", hidden_size=2560, num_layers=48, attention_layers=(15, 19, 23))


@pytest.mark.parametrize("repo", [None, MODEL_ID])
def test_default_active_guard(checkpoint, tmp_path, repo):
    if repo:
        checkpoint["model_path"] = repo
    plan = load_config(None, **checkpoint)
    assert plan.mode == "active"
    assert "ipi_firewall" in plan.policies.active
    assert plan.report.is_relative_to(tmp_path / "bigrabbit")


def assert_requires_config(checkpoint):
    with pytest.raises(ValueError) as error:
        load_config(None, **checkpoint)
    assert "--safety-config" in str(error.value)
    assert "off" in str(error.value)


@pytest.mark.parametrize("field, value", [
    ("source_model", "Qwen/Qwen4-35B-A3B"),
    ("base_revision", "other"),
    ("format", "other"),
    ("n_bits", 3.0),
    ("recovery", {}),
])
def test_uncalibrated_checkpoint(checkpoint, field, value):
    path = Path(checkpoint["expert_path"]) / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest[field] = value
    path.write_text(json.dumps(manifest))
    assert_requires_config(checkpoint)


@pytest.mark.parametrize("field, value", [("expert_quant", "nvfp4"), ("dense_precision", "bf16")])
def test_uncalibrated_precision(checkpoint, field, value):
    checkpoint[field] = value
    assert_requires_config(checkpoint)


def test_brw_checkpoint(checkpoint):
    (Path(checkpoint["model_path"]) / "bigrabbit_weight.json").write_text("{}")
    assert_requires_config(checkpoint)


@pytest.mark.parametrize("option", [None, ""])
def test_empty_safety_config(checkpoint, monkeypatch, option):
    monkeypatch.setenv("BIGRABBIT_SAFETY_CONFIG", "" if option is None else "off")
    with pytest.raises(ValueError):
        load_config(option, **checkpoint)


def test_hub_id_without_bundled_experts(checkpoint):
    checkpoint.update(model_path=MODEL_ID, expert_path=None)
    assert_requires_config(checkpoint)


def test_external_experts(checkpoint, tmp_path):
    external = shutil.copytree(checkpoint["expert_path"], tmp_path / "nowag")
    checkpoint["expert_path"] = str(external)
    assert_requires_config(checkpoint)


def test_explicit_option_then_environment_then_default(checkpoint, tmp_path, monkeypatch):
    np.savez(tmp_path / "risk.npz", layers=[15], weights=np.zeros((1, 2560), dtype=np.float32), bias=[0.0])
    path = tmp_path / "custom.json"
    path.write_text(json.dumps({
        "mode": "monitor",
        "report": "custom.jsonl",
        "probes": [{"name": "risk", "kind": "linear", "weights": "risk.npz", "threshold": 0.5}],
    }))

    monkeypatch.setenv("BIGRABBIT_SAFETY_CONFIG", "off")
    assert load_config(None, **checkpoint) is None
    assert load_config(str(path), **checkpoint).report == tmp_path / "custom.jsonl"

    monkeypatch.setenv("BIGRABBIT_SAFETY_CONFIG", str(path))
    assert load_config(None, **checkpoint).mode == "monitor"
    assert load_config("off", **checkpoint) is None


@pytest.mark.parametrize(("guard", "hidden_size", "num_layers", "attention_layers"), [
    ("qwen4-35b-a3b-fp8", 2048, 40, (15, 19, 23)),
    ("glm-5.3-flash-nvfp4", 4096, 45, (19, 23, 27, 31)),
])
def test_native_hf_guards_hub_and_local(tmp_path, monkeypatch, guard, hidden_size, num_layers, attention_layers):
    import hashlib
    from types import SimpleNamespace

    from bigrabbit.guards import offers_guard

    monkeypatch.delenv("BIGRABBIT_SAFETY_CONFIG", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))

    spec = json.loads((Path(__file__).resolve().parents[3] / "guards" / guard / "match.json").read_text())
    model_id = spec["model_id"]
    assert offers_guard(model_id) is True

    hub_kwargs = dict(
        model_path=model_id,
        expert_path=None,
        expert_quant=spec["expert_quant"],
        dense_precision=spec["dense_precision"],
        hidden_size=hidden_size,
        num_layers=num_layers,
        attention_layers=attention_layers,
    )
    plan = load_config(None, **hub_kwargs)
    assert plan.mode == "active"
    assert "ipi_firewall" in plan.policies.active
    assert plan.attention_layers == attention_layers
    assert plan.report == tmp_path / "bigrabbit" / guard / "requests.jsonl"

    assert_requires_config({**hub_kwargs, "dense_precision": "bf16"})
    assert_requires_config({**hub_kwargs, "expert_quant": "other"})

    local_dir = tmp_path / f"renamed-{guard}"
    local_dir.mkdir()
    (local_dir / "config.json").write_text(json.dumps(spec["hf"]["config"]))
    weight_map = {"lm_head.weight": "model-00001-of-00002.safetensors"}
    (local_dir / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": spec["hf"]["index_total_size"]},
        "weight_map": weight_map,
    }))
    expected_digest = spec["hf"]["weight_map_sha256"]
    real_sha256 = hashlib.sha256

    def fake_sha256(data):
        if data == json.dumps(weight_map, sort_keys=True, separators=(",", ":")).encode():
            return SimpleNamespace(hexdigest=lambda: expected_digest)
        return real_sha256(data)

    monkeypatch.setattr(hashlib, "sha256", fake_sha256)
    assert offers_guard(str(local_dir)) is True
    local_plan = load_config(None, **{**hub_kwargs, "model_path": str(local_dir)})
    assert local_plan.mode == "active"

    (local_dir / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": spec["hf"]["index_total_size"] + 1},
        "weight_map": weight_map,
    }))
    assert offers_guard(str(local_dir)) is False
    assert_requires_config({**hub_kwargs, "model_path": str(local_dir)})

    (local_dir / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": spec["hf"]["index_total_size"]},
        "weight_map": weight_map,
    }))
    (local_dir / "bigrabbit_weight.json").write_text("{}")
    assert offers_guard(str(local_dir)) is False
    assert_requires_config({**hub_kwargs, "model_path": str(local_dir)})
