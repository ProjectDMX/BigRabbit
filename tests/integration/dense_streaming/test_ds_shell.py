"""The two local shell entries, `br shell --model` and `br serve --shell-mode`, accept a streamed
run when the user turns CUDA graphs off, answer the first prompt typed into the shell, and still
refuse the run with the specific reason when graphs are left on. N = 0 starts as before.

The shell's own exit status is not trusted (a failed start may still exit 0): a start is judged
by `/health`, `/v1/stats` and the request log, a refusal by the text the shell prints. The shell
runs on a pseudo-terminal, as a user would start it.
"""

import fcntl
import os
import pty
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
from urllib.error import URLError

import pytest

from _ds import GPU, MODEL_08B, child_env, free_port, get, needs

pytestmark = needs(MODEL_08B, "Qwen3.5-0.8B (BIGRABBIT_TEST_QWEN35_MODEL)")

# A fixed cache keeps the shell from claiming the whole card.
COMMON = ["--dtype", "bfloat16", "--text-model-only", "--safety-config", "off", "--speculative-method", "none",
          "--runtime-cache-gib", "1", "--max-seq-len-override", "2048"]
STREAM = ["--stream-layers", "5"]
GRAPHS_OFF = ["--cuda-graph-max-bs", "0"]
ENTRIES = {"shell": ["shell"], "serve-shell-mode": ["serve", "--shell-mode"]}
REFUSAL = "--stream-layers 5: CUDA graphs are not supported; pass --cuda-graph-max-bs 0"


class Shell:
    """One shell process on a pseudo-terminal, its screen output collected in the background."""

    def __init__(self, entry, flags):
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        master, terminal = pty.openpty()
        fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 160, 0, 0))
        env = child_env()
        del env["CUDA_VISIBLE_DEVICES"]  # --gpu selects the card
        env["TERM"] = "xterm"
        args = [sys.executable, "-m", "bigrabbit.cli", *ENTRIES[entry], "--model", MODEL_08B, "--gpu", GPU,
                "--host", "127.0.0.1", "--port", str(self.port), *COMMON, *flags]
        self.proc = subprocess.Popen(args, stdin=terminal, stdout=terminal, stderr=terminal, env=env,
                                     start_new_session=True)
        os.close(terminal)
        self.master, self.screen = master, bytearray()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while True:
            try:
                data = os.read(self.master, 65536)
            except OSError:
                return
            if not data:
                return
            self.screen += data

    def text(self):
        return self.screen.decode(errors="replace")

    def type(self, line):
        os.write(self.master, line.encode() + b"\r")

    def healthy(self):
        try:
            return get(self.base, "/health").get("status") == "ok"
        except (URLError, OSError, ValueError):
            return False

    def wait(self, done, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if done():
                return True
            time.sleep(1)
        return False

    def stop(self):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        os.close(self.master)


def _answered(shell):
    try:
        entries = get(shell.base, "/v1/requests?since=0&limit=100")["entries"]
    except (URLError, OSError, ValueError):
        return []
    return [entry for entry in entries if entry.get("outcome") == "successful"
            and (entry.get("completion_tokens") or 0) > 0]


def _first_request(entry, flags):
    shell = Shell(entry, flags)
    try:
        started = shell.wait(lambda: shell.healthy() or shell.proc.poll() is not None, 900)
        assert started and shell.healthy(), f"the shell's engine did not start:\n{shell.text()[-4000:]}"
        stats = get(shell.base, "/v1/stats")
        time.sleep(2)  # let the prompt appear before typing
        shell.type("Reply with one word: hello")
        shell.wait(lambda: bool(_answered(shell)) or not shell.healthy(), 300)
        assert _answered(shell), f"the first prompt got no answer:\n{shell.text()[-4000:]}"
        return stats, shell.text()
    finally:
        shell.stop()


@pytest.mark.parametrize("entry", list(ENTRIES))
def test_streamed_shell_starts_and_answers(entry):
    stats, _ = _first_request(entry, STREAM + GRAPHS_OFF)
    assert stats["execution"]["resources"]["dense_stream"]["layers"] == 5
    assert not stats["execution"]["effective"]["cuda_graph"]["batch_sizes"]


@pytest.mark.parametrize("entry", list(ENTRIES))
def test_streamed_shell_with_graphs_left_on_is_refused(entry):
    shell = Shell(entry, STREAM)
    try:
        # The shell may outlive its failed engine, so wait for the reason itself, not for an exit.
        shell.wait(lambda: REFUSAL in shell.text() or shell.healthy(), 600)
        assert not shell.healthy(), "the shell started with CUDA graphs on"
        assert REFUSAL in shell.text(), shell.text()[-4000:]
    finally:
        shell.stop()


def test_resident_shell_starts_and_answers():
    stats, _ = _first_request("shell", [])
    assert "dense_stream" not in (stats["execution"]["resources"] or {})
