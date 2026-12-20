"""Exercise br start through its command line and the public daemon API."""

import fcntl
import json
import os
import pty
import re
import select
import socket
import struct
import subprocess
import sys
import termios
import threading
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

BR = [sys.executable, "-m", "bigrabbit.cli"]
HUB_MODEL = "Qwen/Qwen3.5-0.8B"
HUB_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
HUB_FILES = ("config.json", "tokenizer.json", "model.safetensors", "README.md")


@pytest.fixture
def daemon(cli_version, daemon_identity):
    state = SimpleNamespace(
        current={}, posts=[], health=[], ready_checks=0, status_checks=0,
        identity=None, legacy=False,
    )

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, code=200):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("X-Repo-Commit", HUB_REVISION)
            self.send_header("ETag", "a" * 40)
            self.send_header("Content-Length", "2")
            self.end_headers()

        def do_GET(self):
            running = bool(state.current)
            pid = 123 if running else None
            port = state.current.get("port")
            body = dict(running=running, pid=pid, port=port)
            if self.path == "/health":
                self.reply(dict(status="ok", version=cli_version, engineRunning=running, uptimeS=1))
            elif self.path == "/engine/status":
                state.status_checks += 1
                if not state.legacy:
                    if state.identity is None:
                        state.identity = daemon_identity(state.env)
                    body.update(state.identity)
                body.update(
                    model=state.current.get("model"),
                    starting=False,
                    stopping=False,
                    lastExitCode=None,
                )
                self.reply(body)
            elif self.path == "/engine/health":
                body.update(daemon="up", reachable=running)
                if running:
                    if state.health:
                        body.update(state.health.pop(0))
                    else:
                        state.ready_checks += 1
                        body.update(status="ok", maintenance="serving")
                self.reply(body)
            elif "/tree/" in self.path:
                self.reply([dict(type="file", path=f, oid="a" * 40, size=2) for f in HUB_FILES])
            elif self.path.startswith("/api/models/"):
                files = [dict(rfilename=f, size=2) for f in HUB_FILES]
                self.reply(dict(id=HUB_MODEL, sha=HUB_REVISION, siblings=files))
            elif "/resolve/" in self.path:
                self.reply({})
            else:
                self.send_error(404)

        def do_POST(self):
            state.posts.append(self.path)
            if self.path != "/engine/start":
                return self.send_error(404)
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if state.current and state.current != request:
                return self.reply(dict(error="serve already running", code="serve_conflict"), 409)
            reused = bool(state.current)
            state.current = request
            self.reply(dict(pid=123, idempotent=reused))

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        state.url = f"http://127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield state
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def cli_env(tmp_path, daemon):
    daemon.env = dict(
        PATH=os.environ["PATH"],
        HOME=str(tmp_path),
        HF_HUB_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="",
        BROWSER="/bin/false",
        PYTHONPATH=str(Path("python").resolve()),
        BIGRABBIT_DAEMON_URL=daemon.url,
    )
    return daemon.env


@pytest.fixture
def start(tmp_path, cli_env):
    def run(*args):
        result = subprocess.run(
            [*BR, "start", *args],
            cwd=tmp_path,
            env=cli_env,
            input="",
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=20,
        )
        assert "Traceback" not in result.stdout
        return result

    return run


def test_help(start):
    result = start("--help")
    assert result.returncode == 0, result.stdout
    flags = "--model --plan --yes --choose --no-dsh --model-dir --gpu --port --safety-config"
    for flag in flags.split():
        assert flag in result.stdout


def test_offline_plan(start, daemon, tmp_path):
    result = start("--plan", "--model-dir", tmp_path / "models")
    assert result.returncode == 0, result.stdout
    assert "Samfisheryu/Qwen3.8-flash-next-nowag-2bit" in result.stdout
    for word in ("safety", "auto", "dsh", "web"):
        assert word in result.stdout.lower()
    assert not daemon.posts
    assert not list(tmp_path.iterdir())


def test_choose_discloses_safety_off_before_enter(picker):
    down, enter = b"\x1b[B", b"\r"
    picker(down * 2, "GLM-5.3-Flash")
    picker(enter, "Choose a version", "NVFP4")
    picker(down, "NVFP4")
    screen = picker(b"s", "Off", "Enter")
    assert any("NVFP4" in row and "Off" in row for row in screen.splitlines())
    plan = picker(enter)
    assert "GLM-5.3-Flash-NVFP4" in plan and "Safety off" in " ".join(plan.split())


@pytest.mark.parametrize("name", ["sample-dir", "sample.gguf"])
def test_local_plan(start, daemon, tmp_path, name):
    model = tmp_path / name
    if model.suffix:
        model.touch()
    else:
        model.mkdir()
    result = start("--plan", "--model", model, "--port", "8123", "--safety-config", "off")
    assert result.returncode == 0, result.stdout
    assert name in result.stdout and "8123" in result.stdout
    assert "off" in result.stdout.lower()
    assert not daemon.posts


def test_missing_path(start, daemon, tmp_path):
    result = start("--plan", "--model", tmp_path / "missing.gguf", "--safety-config", "off")
    assert result.returncode != 0
    assert "missing.gguf" in result.stdout
    assert not daemon.posts


@pytest.fixture
def serve(start, daemon, cli_env, visible_gpu):
    visible_gpu(cli_env)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        daemon.port = sock.getsockname()[1]
    return partial(start, "--port", str(daemon.port), "-y", "--no-dsh")


@pytest.fixture
def local(serve, tmp_path):
    return partial(serve, "--model", tmp_path)


@pytest.mark.parametrize(("env", "error"), [
    ({"CUDA_VISIBLE_DEVICES": ""}, "CUDA_VISIBLE_DEVICES"),
    ({"TEST_GPU_COUNT": "0"}, "GPU"),
    ({"TEST_DRIVER_VERSION": "579.00"}, "580"),
])
def test_local_requires_gpu(local, daemon, cli_env, env, error):
    cli_env.update(env)
    result = local("--safety-config", "off")
    assert result.returncode != 0
    assert error in result.stdout
    assert not daemon.posts


@pytest.mark.parametrize("selected", [
    "0,1",
    "GPU-11111111-1111-4111-8111-111111111111,GPU-22222222-2222-4222-8222-222222222222",
])
def test_gpu_count_exceeds_visible_devices(local, daemon, cli_env, selected):
    cli_env.update(TEST_GPU_COUNT="2", CUDA_VISIBLE_DEVICES="0")
    result = local("--gpu", selected, "--safety-config", "off")
    assert result.returncode != 0, result.stdout
    assert "CUDA_VISIBLE_DEVICES" in result.stdout, result.stdout
    assert not daemon.posts


def test_rejects_unsupported_second_gpu(local, daemon, cli_env):
    cli_env.update(TEST_GPU_COUNT="2", CUDA_VISIBLE_DEVICES="0,1", TEST_SECOND_GPU_T4="1")
    result = local("--gpu", "0,1", "--safety-config", "off")
    assert result.returncode != 0, result.stdout
    assert re.search(r"7\.5|8\.0|sm_?(75|80)", result.stdout, re.I), result.stdout
    assert not daemon.posts


def test_offline_reuse_without_readme(serve, start, daemon, tmp_path):
    from huggingface_hub import snapshot_download

    cache = tmp_path / "cache"
    snapshot = snapshot_download(
        HUB_MODEL, cache_dir=cache, endpoint=daemon.url, ignore_patterns="*.md", token=False
    )
    assert {f.name for f in Path(snapshot).iterdir()} == set(HUB_FILES) - {"README.md"}

    first = serve("--model", HUB_MODEL, "--model-dir", cache, "--safety-config", "off")
    assert first.returncode == 0, first.stdout
    assert daemon.current["model"] == snapshot

    again = start()
    assert again.returncode == 0, again.stdout
    assert f":{daemon.port}" in again.stdout
    assert set(daemon.posts) == {"/engine/start"}


def test_noninteractive_requires_safety_choice(local, daemon):
    result = local()
    assert result.returncode != 0
    assert "safety" in result.stdout.lower()
    assert not daemon.posts


@pytest.mark.parametrize("running", [False, True])
def test_refuses_legacy_daemon(local, daemon, tmp_path, running):
    daemon.legacy = True
    if running:
        daemon.current = dict(model=str(tmp_path), port=daemon.port, args=[])
    result = local("--safety-config", "off")
    assert daemon.status_checks
    assert result.returncode != 0, result.stdout
    assert "daemon" in result.stdout.lower() and "restart" in result.stdout.lower(), result.stdout
    assert not daemon.posts


def test_waits_for_serving_and_reuses_engine(local, daemon, tmp_path):
    daemon.health.append(dict(status="loading", phase="warmup"))
    for _ in range(2):
        before = daemon.ready_checks
        result = local("--safety-config", "off")
        assert result.returncode == 0, result.stdout
        assert f":{daemon.port}" in result.stdout
        assert daemon.ready_checks > before
    assert daemon.current["model"] == str(tmp_path)
    assert daemon.current["port"] == daemon.port
    assert daemon.current["daemonId"] == daemon.identity["daemonId"]
    assert set(daemon.posts) == {"/engine/start"}


def test_engine_error(local, daemon):
    daemon.health.append(dict(status="error", message="unable to load model"))
    result = local("--safety-config", "off")
    assert result.returncode != 0
    assert "unable to load model" in result.stdout


@pytest.mark.parametrize("field", ["model", "port"])
def test_refuses_conflict(local, daemon, tmp_path, field):
    daemon.current = dict(model=str(tmp_path), port=daemon.port, args=[])
    daemon.current[field] = str(tmp_path / "other") if field == "model" else daemon.port + 1
    result = local("--safety-config", "off")
    assert result.returncode != 0
    assert set(daemon.posts) <= {"/engine/start"}
    assert "running" in result.stdout.lower() or field in result.stdout.lower()
