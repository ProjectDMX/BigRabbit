"""A monitored Flash-Next server with optional MTP speculation, for the speculative checks.

BIGRABBIT_TEST_FLASH_MODEL is the first shard of the Qwen3.8 Flash-Next GGUF and
BIGRABBIT_TEST_HIDDEN_SIZE its width (2560). The launch follows the existing Flash-Next
acceptance: offload experts with 512 slots, single-layer prefill groups, a 3 GiB runtime
cache, two MTP steps and CUDA graphs. Verification is observed through GET /v1/stats.
"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

import pytest

MODEL = os.getenv("BIGRABBIT_TEST_FLASH_MODEL")
WIDTH = int(os.getenv("BIGRABBIT_TEST_HIDDEN_SIZE", "2560"))
needs_flash = pytest.mark.skipif(not MODEL, reason="needs BIGRABBIT_TEST_FLASH_MODEL (Flash-Next GGUF) and a GPU")


def launch_command(port, safety_config, *, speculative, graph, model=None):
    """The server command line; python -m bigrabbit.cli serve needs no br on PATH."""
    args = [sys.executable, "-m", "bigrabbit.cli", "serve", "--model", model or MODEL,
            "--host", "127.0.0.1", "--port", str(port), "--safety-config", str(safety_config),
            "--max-seq-len-override", "4096", "--max-running-requests", "4",
            "--prefix-cache-host-gib", "0", "--text-model-only", "--concurrency-control", "off",
            "--moe-backend", "offload", "--moe-cache-size", "512", "--batching-policy", "wave",
            "--prefill-layer-group-size", "1", "--kv-placement", "gpu", "--runtime-cache-gib", "3",
            "--cuda-graph-max-bs", "4" if graph else "0"]
    if speculative:
        args += ["--speculative-method", "mtp", "--speculative-num-steps", "2"]
    else:
        args += ["--speculative-method", "none"]
    if gpu := os.getenv("BIGRABBIT_TEST_GPU"):
        args += ["--gpu", gpu]
    return args


@contextmanager
def serve(directory, safety_config, *, speculative, graph):
    """Yield (base URL, served model name, report path) for a private server."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    args = launch_command(port, safety_config, speculative=speculative, graph=graph)
    server = subprocess.Popen(args)
    try:
        deadline = time.monotonic() + 900
        while server.poll() is None and time.monotonic() < deadline:
            try:
                with urlopen(base + "/health", timeout=2) as response:
                    if json.load(response)["status"] == "ok":
                        break
            except (URLError, TimeoutError, ConnectionError):
                pass
            time.sleep(0.5)
        else:
            pytest.fail(f"the server did not become ready, exit code {server.poll()}")
        with urlopen(base + "/v1/models", timeout=10) as response:
            model = json.load(response)["data"][0]["id"]
        yield base, model, Path(directory) / "reports.jsonl"
    finally:
        server.terminate()
        server.wait(timeout=120)


def speculative_stats(base):
    with urlopen(base + "/v1/stats", timeout=10) as response:
        return json.load(response)["speculative"]
