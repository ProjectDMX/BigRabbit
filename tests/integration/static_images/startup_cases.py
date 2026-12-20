"""Standalone CLI cases. Use a known-good local text model and real incompatible files."""

import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess

import pytest


@pytest.mark.parametrize("case", ("missing", "incompatible", "wrong_type"))
def test_explicit_bad_projector_stops_startup(case, tmp_path):
    model = Path(os.environ["BR_IMAGE_MODEL"]).resolve(strict=True)
    if case == "missing":
        companion = tmp_path / "missing-vision-projector.gguf"
        reason = r"not (?:found|exist|a file)|no such file|missing|cannot open|failed to open"
    else:
        env = "BR_IMAGE_INCOMPATIBLE_MMPROJ" if case == "incompatible" else "BR_IMAGE_WRONG_TYPE"
        companion = Path(os.environ[env]).resolve(strict=True)
        reason = r"mismatch|unsupported|incompatible|expect|requires|differ|invalid|wrong|not (?:a|found|support)"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    extra = json.loads(os.environ.get("BR_IMAGE_SERVE_ARGS", '["--max-seq-len-override","2048"]'))
    argv = [os.environ.get("BR_IMAGE_BIN", "br"), "serve", "--model", str(model),
            "--mmproj", str(companion), "--port", str(port), *extra]
    with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, start_new_session=True) as proc:
        try:
            output, _ = proc.communicate(timeout=600)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            output, _ = proc.communicate()
            pytest.fail("Server did not reject the explicit projector.\n" + output[-1200:])
    assert proc.returncode != 0, output[-1200:]
    for line in output.splitlines():
        if companion.name in line or re.search(r"mmproj|vision|projector|visual|patch", line, re.I):
            diagnostic = line.replace(str(companion), "<file>").replace(companion.name, "<file>")
            if re.search(reason, diagnostic, re.I):
                break
    else:
        pytest.fail("No diagnostic explained this projector failure.\n" + output[-1200:])
