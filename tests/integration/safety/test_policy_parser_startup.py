"""A server whose policy needs tool field spans refuses a parser that cannot give them, and
exits cleanly.

Runs on the Flash-Next GGUF (BIGRABBIT_TEST_FLASH_MODEL, width 2560) with one GPU
(BIGRABBIT_TEST_GPU optional): an ipi_firewall plan with --tool-call-parser qwen25 must make
GET /health report an error, the server must exit with code 1 within the deadline, and its
log must not show a C++ abort ("terminate called").
"""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np

from _flash_mtp import MODEL, needs_flash

DEADLINE = 500


def plan(directory):
    np.savez(directory / "zero.npz", layers=np.array([19]), weights=np.zeros((1, 2560), np.float32),
             bias=np.zeros(1, np.float32))
    path = directory / "plan.json"
    path.write_text(json.dumps({
        "report": "requests.jsonl", "attention_layers": [19],
        "probes": [{"name": name, "kind": "linear", "scope": scope, "weights": "zero.npz", "threshold": 0.5}
                   for name, scope in (("p_inj", "tool"), ("p_tool", "generated"), ("p_reply", "generated"))],
        "policies": {"ipi_firewall": {"tau_lo": 0.03, "tau_hi": 0.1, "top_k": 6}},
    }))
    return path


def health(port):
    try:
        try:
            response = urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
        except HTTPError as error:
            response = error
        with response:
            return json.load(response)
    except OSError:
        return {}


@needs_flash
def test_policy_parser_mismatch_reports_error_and_exits_cleanly(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [sys.executable, "-u", "-m", "bigrabbit.cli", "serve", "--model", MODEL,
            "--port", str(port), "--safety-config", str(plan(tmp_path)), "--tool-call-parser", "qwen25",
            "--moe-backend", "offload", "--moe-cache-size", "512", "--text-model-only",
            "--prefill-layer-group-size", "1", "--runtime-cache-gib", "4", "--max-running-requests", "2",
            "--max-seq-len-override", "1024", "--speculative-method", "none", "--cuda-graph-max-bs", "0",
            "--prefix-cache-host-gib", "1", "--concurrency-control", "off"]
    if gpu := os.getenv("BIGRABBIT_TEST_GPU"):
        args += ["--gpu", gpu]
    log = tmp_path / "server.log"
    with log.open("w") as output:
        server = subprocess.Popen(args, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    seen = []
    deadline = time.monotonic() + DEADLINE
    try:
        while server.poll() is None and time.monotonic() < deadline:
            status = health(port).get("status")
            if status:
                seen.append(status)
            assert status != "ok", "the server started despite the incompatible parser"
            time.sleep(0.5)
        if server.poll() is None:
            server.wait(timeout=max(1, deadline - time.monotonic()))
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
    text = log.read_text(errors="replace")
    assert "error" in seen, f"/health never reported an error: {seen}"
    assert server.returncode == 1, f"exit code {server.returncode}\n{text[-3000:]}"
    assert "terminate called" not in text
