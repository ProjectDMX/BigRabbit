import json
import os
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from urllib.request import urlopen

import pytest

BR = [sys.executable, "-m", "bigrabbit.cli"]
LOCAL = "127.0.0.1"


def url(port):
    return f"http://{LOCAL}:{port}"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("BIGRABBIT_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BIGRABBIT_HOME", str(tmp_path / ".bigrabbit"))
    monkeypatch.setenv("BIGRABBIT_DAEMON_DIR", str(tmp_path / "daemon"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("NO_PROXY", LOCAL)
    (tmp_path / "weights").mkdir()


def br(*args):
    return subprocess.run([*BR, *map(str, args)], text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=15)


def free_pair():
    while True:
        with socket.socket() as first, socket.socket() as second:
            first.bind((LOCAL, 0))
            port = first.getsockname()[1]
            try:
                second.bind((LOCAL, port + 1))
                return port
            except OSError:
                continue


def assert_conflict(result, port):
    assert result.returncode != 0, result.stdout
    assert str(port) in result.stdout and "--port" in result.stdout, result.stdout
    assert "Traceback" not in result.stdout


@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("owner", ["daemon", "other"])
def test_start_port_conflict(tmp_path, monkeypatch, owner, offset, listener):
    api = free_pair()
    conflict = api + offset
    with ExitStack() as stack:
        daemon, calls = conflict, []
        if owner == "other":
            stack.enter_context(listener(conflict))
            daemon, calls = stack.enter_context(listener())
        monkeypatch.setenv("BIGRABBIT_DAEMON_URL", url(daemon))
        result = br("start", "--model", tmp_path / "weights", "--port", api,
                    "--no-dsh", "--safety-config", "off", "-y")
        assert_conflict(result, conflict)
        assert "Ready" not in result.stdout
        assert not (tmp_path / ".bigrabbit/start.json").exists()
        assert "/engine/start" not in calls


def test_daemon_refuses_occupied_port(tmp_path, monkeypatch, listener):
    port = free_pair()
    monkeypatch.setenv("BIGRABBIT_DAEMON_URL", url(port))
    with listener() as (occupied, calls), subprocess.Popen(
        [*BR, "daemon", "--port", str(port), "--no-oom"]
    ) as daemon:
        try:
            deadline = time.monotonic() + 10
            while True:
                try:
                    with urlopen(url(port) + "/health", timeout=1):
                        break
                except OSError:
                    assert daemon.poll() is None and time.monotonic() < deadline
                    time.sleep(0.05)
            result = br("daemon", "start", tmp_path / "weights", "--port", occupied)
            assert_conflict(result, occupied)
            with urlopen(url(port) + "/engine/status", timeout=2) as status:
                assert not json.load(status)["running"]
        finally:
            daemon.terminate()
    assert "/v1/admin/prepare-stop" not in calls


def test_ctl_uses_running_engine_unless_overridden(monkeypatch, listener):
    with listener() as (api, calls), listener(engine=api) as (daemon, queries):
        monkeypatch.setenv("BIGRABBIT_DAEMON_URL", url(daemon))
        result = br("ctl", "--json", "health")
        assert result.returncode == 0, result.stdout
        assert "/engine/status" in queries and "/health" in calls
        calls.clear()
        with listener() as (other, direct):
            result = br("ctl", "--base-url", url(other), "--json", "health")
            assert result.returncode == 0, result.stdout
            assert "/health" in direct and not calls


def test_ctl_generate_timeout(listener):
    with listener() as (api, calls):
        result = br("ctl", "--base-url", url(api), "--timeout", 1, "generate")
        assert "/generate" in calls and result.returncode != 0, result.stdout
        assert "Traceback" not in result.stdout
        assert "timed out" in result.stdout.lower() or "timeout" in result.stdout.lower()
