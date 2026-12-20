"""Runtime cache rebuild against a real server.

Boots a small dense checkpoint, resizes its shared request cache over HTTP, and checks
that it still generates after a resize and after rejecting an oversized budget.

Gated behind ``needs_weights``:

  BIGRABBIT_REBUILD_TEST_MODEL  small dense local model dir (falls back to BIGRABBIT_TEST_MODEL)
  BIGRABBIT_REBUILD_MIN_FREE_GIB  free-GPU-memory gate (default 20)
  BIGRABBIT_REBUILD_BOOT_TIMEOUT  seconds to wait for "serving" (default 300)
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.needs_weights

BOOT_GIB = 2
SMALL_GIB = 1


def _model_dir() -> Path | None:
    value = os.environ.get("BIGRABBIT_REBUILD_TEST_MODEL") or os.environ.get("BIGRABBIT_TEST_MODEL")
    return Path(value).expanduser() if value else None


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _free_gpu_gib() -> float:
    free, _total = torch.cuda.mem_get_info()
    return free / (1 << 30)


def _post(base: str, path: str, payload: dict, timeout: float = 180.0) -> tuple[int, dict]:
    """(status code, decoded body). A refused rebuild answers 503 with a JSON body, so the
    non-2xx path carries signal and must not raise."""
    request = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode(),
        headers={"content-type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _get(base: str, path: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(base + path, timeout=timeout) as response:
        return json.loads(response.read())


def _wait_until_serving(base: str, proc: subprocess.Popen, deadline: float) -> None:
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            if _get(base, "/v1/cache/status")["state"] == "serving":
                return
        except (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError):
            pass  # not listening yet, or still loading
        time.sleep(2.0)
    raise TimeoutError("server never reached the serving state")


def _serving_budget(status: dict) -> int:
    assert status["state"] == "serving"
    budget = status["geometry"]["runtime_cache_bytes"]
    assert budget == status["prefix_cache"]["runtime"]["budget_bytes"]
    return budget


def _generate(base: str) -> str:
    """A short non-thinking completion — the point is that the engine still runs, not what it says."""
    code, body = _post(
        base,
        "/v1/chat/completions",
        {
            "model": "rebuild-test",
            "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
            "max_tokens": 32,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    assert code == 200, body
    return str(body["choices"][0]["message"]["content"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cache rebuild e2e needs CUDA")
def test_cache_rebuild_resizes_a_live_engine_and_keeps_serving(tmp_path):
    model_dir = _model_dir()
    if model_dir is None:
        pytest.skip("set BIGRABBIT_REBUILD_TEST_MODEL to a small dense local model directory")
    if not model_dir.is_dir():
        pytest.skip(f"model is not downloaded: {model_dir}")

    min_free = float(os.environ.get("BIGRABBIT_REBUILD_MIN_FREE_GIB", "20"))
    free_gib = _free_gpu_gib()
    if free_gib < min_free:
        pytest.skip(f"needs ~{min_free:.0f} GiB free; only {free_gib:.2f} GiB")

    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    log = (tmp_path / "serve.log").open("w")
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "bigrabbit",
            "--model-path", str(model_dir),
            "--served-model-name", "rebuild-test",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--runtime-cache-gib", str(BOOT_GIB),
            "--max-seq-len-override", "512",
            "--max-running-requests", "2",
            "--max-prefill-length", "128",
            "--attention-backend", "triton",
            "--speculative-method", "none",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONPATH": "python"},
    )
    try:
        boot_timeout = float(os.environ.get("BIGRABBIT_REBUILD_BOOT_TIMEOUT", "300"))
        _wait_until_serving(base, proc, time.monotonic() + boot_timeout)

        previous_budget = _serving_budget(_get(base, "/v1/cache/status"))
        assert (SMALL_GIB << 30) < previous_budget <= (BOOT_GIB << 30)
        assert _generate(base)

        for target in (SMALL_GIB, BOOT_GIB):
            code, reply = _post(base, "/v1/cache/rebuild", {"runtime_cache_gib": target})
            assert (code, reply["status"]) == (200, "ok"), reply
            assert reply["num_pages"] == 0
            status = _get(base, "/v1/cache/status")
            budget = _serving_budget(status)
            assert 0 < budget <= (target << 30)
            if target == SMALL_GIB:
                assert budget < previous_budget
            else:
                assert budget > previous_budget
            previous_budget = budget
            assert status["last_rebuild"]["status"] == "ok"
            assert _generate(base)

        too_large = torch.cuda.get_device_properties(0).total_memory // (1 << 30) + 1
        code, reply = _post(base, "/v1/cache/rebuild", {"runtime_cache_gib": too_large})
        assert (code, reply["status"]) == (503, "rejected"), reply
        assert reply["error"]
        assert _serving_budget(_get(base, "/v1/cache/status")) == previous_budget
        assert _generate(base)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)
        log.close()
