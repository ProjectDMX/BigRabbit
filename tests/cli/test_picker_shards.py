import json
import os
import socket
from pathlib import Path

import pytest


def shard(number):
    return f"Qwen4-35B-A3B-UD-Q4_K_XL-{number:05d}-of-00002.gguf"


@pytest.fixture
def picker_options(tmp_path, scenario, present, monkeypatch):
    models = tmp_path / "models"
    repo = models / "models--unsloth--Qwen4-35B-A3B-GGUF"
    separate = scenario in ("revisions", "saved")
    base = repo / "snapshots/old" if separate else models
    quant = base / "UD-Q4_K_XL"
    quant.mkdir(parents=True)
    (quant / shard(present)).write_bytes(b"manual")
    if scenario == "saved":
        first = str(quant / shard(1))
        settings = tmp_path / ".bigrabbit" / "start.json"
        settings.parent.mkdir()
        settings.write_text(json.dumps({
            "model": first, "model_dir": str(models), "local_models": [first],
            "safety_config": "off", "no_dsh": True,
        }))
    if scenario == "mixed" or separate:
        (repo / "refs").mkdir(parents=True)
        (repo / "refs/main").write_text("test-revision")
        snapshot = repo / "snapshots/test-revision/UD-Q4_K_XL"
        snapshot.mkdir(parents=True)
        (snapshot / shard(3 - present)).write_bytes(b"cached")
    options = ["--no-dsh", "--safety-config", "off"]
    if scenario == "download":
        monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:1")
        monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        monkeypatch.setenv("PICKER_TEST_FILES", " ".join(f"UD-Q4_K_XL/{shard(i)}" for i in (1, 2)))
        monkeypatch.setenv("PYTHONPATH", str(Path(__file__).with_name("picker_hub")), prepend=os.pathsep)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return [*options, "--yes", "--port", str(sock.getsockname()[1])]
    return [*options, "--plan"]


@pytest.mark.parametrize(("scenario", "present"), [
    ("mixed", 1), ("mixed", 2),
    ("incomplete", 1), ("incomplete", 2),
    ("download", 1), ("download", 2),
    ("revisions", 1), ("saved", 1),
])
def test_picker_shards(picker, scenario, present, tmp_path):
    picker(b"\x1b[B", "Qwen4-35B-A3B")
    screen = picker(b"\r", "Qwen4-35B-A3B", "Choose a version", "UD-Q4_K_XL")
    plan = picker(b"\r", success=scenario == "mixed")
    local = any("UD-Q4_K_XL" in row and "Local" in row for row in screen.splitlines())
    assert local == (scenario == "mixed")
    if scenario == "download":
        assert (tmp_path / "requests").read_text().splitlines() == [shard(3 - present)]
    elif scenario == "mixed":
        assert any("Model" in row and shard(1) in row for row in plan.splitlines())
        assert "Local model" in plan and "no download" in plan
    else:
        assert "incomplete gguf cache" in plan.casefold() and "1/2 shards" in plan
