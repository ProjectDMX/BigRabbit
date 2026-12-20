import errno
import os
import re
import socket
import subprocess
import sys
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer
from itertools import count
from threading import Thread

import pytest


class ModelServer(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/v1/models":
            body = b'{"object":"list","data":[{"id":"demo-model","object":"model","owned_by":"bigrabbit"}]}'
        elif self.path in ("/v1", "/v1/stats"):
            body = b"{}"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def launch(tmp_path):
    args = tmp_path / "dsh.args"
    dsh = tmp_path / "dsh"
    dsh.write_text(f"""#!{sys.executable}
import sys
from pathlib import Path
if "--version" in sys.argv:
    print("0.1.5-rc.3")
if sys.argv[1:] != ["--version"]:
    Path({str(args)!r}).write_text(" ".join(sys.argv[1:]))
""")
    dsh.chmod(0o755)
    npm = tmp_path / "npm"
    npm.write_text("#!/bin/sh\necho 'Unexpected npm call' >&2\nexit 1\n")
    npm.chmod(0o755)
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        DSH_HOME=str(tmp_path / ".dsh"),
        PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        NO_PROXY="127.0.0.1",
    )

    def run(*options):
        command = [sys.executable, "-m", "bigrabbit.cli", "launch", "dsh", "--server", url]
        result = subprocess.run(
            [*command, "-y", "--", *options],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
        )
        return result, args.read_text() if args.exists() else None

    with HTTPServer(("127.0.0.1", 0), ModelServer) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        try:
            yield run
        finally:
            server.shutdown()


@pytest.fixture
def next_port():
    # Reserve the first two ports unless another process already owns them.
    with ExitStack() as sockets:
        for port in count(3080):
            sock = sockets.enter_context(socket.socket())
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
                continue
            if port > 3081:
                sock.close()
                yield port
                return
            sock.listen()


def assert_web(result, args, port):
    assert result.returncode == 0, result.stdout
    assert args and "--profile web" in args and "--no-open" in args
    assert re.findall(r"--port[= ](\d+)", args) == [str(port)]


def test_busy_defaults_use_first_available_port(launch, next_port):
    result, args = launch("--no-open")
    assert_web(result, args, next_port)
    assert str(next_port) in result.stdout


def test_available_explicit_port_is_preserved(launch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    assert_web(*launch("--no-open", "--port", str(port)), port)


@pytest.mark.parametrize("options", [("--port", "0"), ("--port=0",)])
def test_explicit_zero_is_preserved(launch, options):
    assert_web(*launch("--no-open", *options), 0)


@pytest.mark.parametrize("options", [("--port", "3080"), ("--port=3080",)])
def test_explicit_busy_default_fails_without_switching(launch, next_port, options):
    result, args = launch("--no-open", *options)
    assert result.returncode != 0
    assert "3080" in result.stdout and "--port" in result.stdout
    assert "Traceback" not in result.stdout
    assert args is None


@pytest.mark.parametrize("options", [("--dump-config",), ("--version",), ("--profile", "headless")])
def test_commands_without_web_server_do_not_get_a_port(launch, next_port, options):
    result, args = launch(*options)
    assert result.returncode == 0, result.stdout
    assert args and options[-1] in args and "--port" not in args
