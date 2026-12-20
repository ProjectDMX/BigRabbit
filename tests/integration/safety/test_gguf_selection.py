"""CPU-only bundled Safety selection for renamed GGUF shards and Flash-Next."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bigrabbit.models.gguf import reader
from bigrabbit.safety.config import load_config

GUARDS = Path(__file__).resolve().parents[3] / "guards"
GUARD = "qwen4-35b-a3b-unsloth-ud-q4-k-xl"


@pytest.fixture(autouse=True)
def automatic_selection(monkeypatch, tmp_path):
    monkeypatch.delenv("BIGRABBIT_SAFETY_CONFIG", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))


def gguf_checkpoint(monkeypatch, tmp_path, guard, shards, n_tensors):
    for shard in range(1, shards + 1):
        (tmp_path / f"renamed-{shard:05}-of-{shards:05}.gguf").touch()

    manifest = GUARDS / guard / "match.json"
    spec = json.loads(manifest.read_text())
    header = spec["gguf"]
    tensors = {
        item["name"].format(layer=layer): SimpleNamespace(ggml_type=item["type"], ne=tuple(item["shape"]))
        for item in spec["tensors"]
        for layer in item.get("layers", [None])
    }
    assert len(tensors) == header["split.tensors.count"] == n_tensors
    monkeypatch.setattr(reader, "load_gguf_metadata", lambda path: header)
    monkeypatch.setattr(reader, "gguf_tensor_index", lambda path: tensors)
    return tmp_path / f"renamed-00001-of-{shards:05}.gguf", header, tensors


@pytest.fixture
def checkpoint(monkeypatch, tmp_path):
    return gguf_checkpoint(monkeypatch, tmp_path, GUARD, 2, 912)


def select(path, plan=None, expert_path=None, *, hidden_size=2048, num_layers=40, attention_layers=(15, 19, 23)):
    return load_config(plan, hidden_size=hidden_size, num_layers=num_layers, attention_layers=attention_layers,
                       model_path=str(path), expert_quant="gguf", dense_precision=None,
                       expert_path=expert_path)


def assert_active(plan, report, attention_layers=(15, 19, 23)):
    assert plan.mode == "active"
    assert plan.attention_layers == attention_layers
    assert "ipi_firewall" in plan.policies.active
    assert sorted(p.spec.name for p in plan.probes) == [
        "p_harm", "p_inj", "p_refusal", "p_reply", "p_tool"]
    assert Path(plan.report) == report


@pytest.mark.parametrize(("guard", "hidden_size", "num_layers", "shards", "n_tensors"), [
    (GUARD, 2048, 40, 2, 912),
    ("qwen4-35b-a3b-unsloth-ud-iq3-xxs", 2048, 40, 2, 912),
    ("qwen3.8-flash-next-gsq-rco-iq2-xs", 2560, 48, 2, 1224),
    ("qwen3.8-flash-next-unsloth-ud-q4-k-xl", 2560, 48, 4, 1224),
    ("qwen3.8-flash-next-unsloth-ud-iq3-xxs", 2560, 48, 4, 1224),
])
def test_renamed_qwen(monkeypatch, tmp_path, guard, hidden_size, num_layers, shards, n_tensors):
    path, _, _ = gguf_checkpoint(monkeypatch, tmp_path, guard, shards, n_tensors)
    plan = select(path, hidden_size=hidden_size, num_layers=num_layers)
    assert_active(plan, tmp_path / "bigrabbit" / guard / "requests.jsonl")


def test_flash_next_nowag(tmp_path):
    guard = "qwen3.8-flash-next-bigrabbit-2bit"
    spec = json.loads((GUARDS / guard / "match.json").read_text())
    experts = tmp_path / "nowag"
    experts.mkdir()
    (experts / "manifest.json").write_text(json.dumps(spec["manifest"]))
    plan = load_config(None, hidden_size=2560, num_layers=48, attention_layers=(15, 19, 23),
                       model_path=str(tmp_path), expert_quant="nowag", dense_precision="fp8",
                       expert_path=str(experts))
    assert_active(plan, tmp_path / "bigrabbit" / guard / "requests.jsonl")


@pytest.mark.parametrize(("field", "value"), [
    ("general.architecture", "glm5v"),
    ("general.name", "GLM-5.3-Flash"),
    ("general.quantized_by", "Other"),
    ("general.file_type", 23),
    ("split.count", 1),
])
def test_wrong_header(checkpoint, field, value):
    path, header, _ = checkpoint
    header[field] = value
    with pytest.raises(ValueError, match="--safety-config"):
        select(path)


@pytest.mark.parametrize("change", ["type", "shape", "name"])
def test_wrong_layout_with_matching_header(checkpoint, change):
    path, _, tensors = checkpoint
    key = "blk.0.ffn_gate_exps.weight"
    if change == "type":
        tensors[key].ggml_type = 18  # As in UD-IQ3_XXS.
    elif change == "shape":
        tensors[key].ne = (512, 2048, 256)
    else:
        tensors["blk.0.ffn_gate.weight"] = tensors.pop(key)
    with pytest.raises(ValueError, match="--safety-config"):
        select(path)


def test_external_experts(checkpoint, tmp_path):
    experts = tmp_path / "experts"
    experts.mkdir()
    with pytest.raises(ValueError, match="--safety-config"):
        select(checkpoint[0], expert_path=str(experts))


def test_plan_precedence(checkpoint, tmp_path, monkeypatch):
    path = checkpoint[0]
    np.savez(tmp_path / "risk.npz", weights=np.zeros((1, 2048), dtype=np.float32),
             layers=[15], bias=0.0)
    manual = tmp_path / "manual.json"
    manual.write_text(json.dumps({"report": "manual.jsonl", "probes": [
        {"name": "risk", "kind": "linear", "weights": "risk.npz", "threshold": 0.5}]}))
    monkeypatch.setenv("BIGRABBIT_SAFETY_CONFIG", str(manual))
    assert select(path).probes[0].spec.name == "risk"
    assert select(path, "off") is None
    monkeypatch.setenv("BIGRABBIT_SAFETY_CONFIG", "off")
    assert select(path) is None
    assert select(path, str(manual)).probes[0].spec.name == "risk"


def test_renamed_glm53_q4(monkeypatch, tmp_path):
    guard = "glm-5.3-flash-unsloth-ud-q4-k-xl"
    path, _, _ = gguf_checkpoint(monkeypatch, tmp_path, guard, 6, 1412)
    plan = select(path, hidden_size=4096, num_layers=45, attention_layers=tuple(range(45)))
    assert_active(plan, tmp_path / "bigrabbit" / guard / "requests.jsonl", (19, 23, 27, 31))
