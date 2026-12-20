"""Local HTTP and terminal fixtures for the public CLI."""

import json
import os
import pty
import re
import select
import subprocess
import sys
import termios
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import pytest


@pytest.fixture(scope="session")
def cli_version():
    command = [sys.executable, "-m", "bigrabbit.cli", "--version"]
    return subprocess.check_output(command, text=True).split()[-1]


@pytest.fixture
def daemon_identity(cli_version):
    def build(env):
        return dict(
            daemonId=str(uuid4()),
            safetyOverride=False,
            environment=dict(
                prefix=sys.prefix,
                version=cli_version,
                visibleDevices=env.get("CUDA_VISIBLE_DEVICES"),
                deviceOrder=env.get("CUDA_DEVICE_ORDER"),
            ),
        )

    return build


@pytest.fixture
def listener(daemon_identity):
    @contextmanager
    def listen(port=0, engine=None, env=os.environ):
        identity = daemon_identity(env)
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                calls.append(self.path)
                reply = {"status": "ok"}
                if self.path == "/engine/status":
                    reply = {**identity, "running": engine is not None, "port": engine}
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(reply).encode())

            def do_POST(self):
                calls.append(self.path)
                if self.path != "/generate":
                    return self.send_error(404)
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                time.sleep(2)

        with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, args=(0.02,))
            thread.start()
            try:
                yield server.server_port, calls
            finally:
                server.shutdown()
                thread.join()

    return listen


@pytest.fixture
def visible_gpu():
    def enable(env):
        env["CUDA_VISIBLE_DEVICES"] = "0"
        path = str(Path(__file__).with_name("fake_gpu"))
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (path, env.get("PYTHONPATH"))))

    return enable


@pytest.fixture
def picker_options():
    return ["--plan"]


@pytest.fixture
def picker_env(tmp_path, picker_options, visible_gpu, listener):
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        BIGRABBIT_HOME=str(tmp_path / ".bigrabbit"),
        HF_HOME=str(tmp_path / "hf"),
        HF_HUB_OFFLINE="1" if "--plan" in picker_options else "0",
        CUDA_VISIBLE_DEVICES="",
        TERM="xterm-256color",
    )
    if "--plan" not in picker_options:
        visible_gpu(env)
    with listener(env=env) as (port, _):
        env["BIGRABBIT_DAEMON_URL"] = f"http://127.0.0.1:{port}"
        yield env


@pytest.fixture
def picker(tmp_path, picker_options, picker_env):
    model_dir = tmp_path / "models"

    def saved_files():
        files = list(model_dir.rglob("*.gguf"))
        files.extend((tmp_path / ".bigrabbit").glob("start.json"))
        return {path: path.read_bytes() for path in files}

    original = saved_files()
    master, slave = pty.openpty()
    termios.tcsetwinsize(slave, (48, 150))
    command = [sys.executable, "-m", "bigrabbit.cli", "start", "--choose"]
    command.extend(["--model-dir", str(model_dir), *picker_options])
    process = subprocess.Popen(command, stdin=slave, stdout=slave, stderr=slave, env=picker_env)

    def press(keys, *labels, success=True):
        """Wait for the next redraw containing the labels, or for exit if omitted."""
        os.write(master, keys)
        data = bytearray()
        deadline = time.monotonic() + 10
        while True:
            if time.monotonic() < deadline and select.select([master], [], [], 0.1)[0]:
                data.extend(os.read(master, 65536))
                continue
            output = data.rsplit(b"\x1b[?1049l", 1)[-1]  # Only the plan survives the alternate screen.
            text = re.sub(rb"\x1b\[[0-?]*[ -/]*[@-~]", b"", output).decode(errors="replace")
            if process.poll() is not None:
                assert not labels and (process.returncode == 0) == success, text
                return text
            if labels and all(label.lower() in text.lower() for label in labels):
                return text
            if time.monotonic() >= deadline:
                pytest.fail(f"Waiting for {labels or 'exit'} after {keys!r}: {text}")

    try:
        press(b"", "Choose a model", "Flash-Next", "Qwen4-35B-A3B", "GLM-5.3-Flash", "Local files or Hub ID")
        yield press
        assert saved_files() == original
    finally:
        process.terminate()
        process.wait()
        os.close(master)
        os.close(slave)
