"""Public entry points and import boundaries."""

import os
import subprocess
import sys

import pytest

ENTRIES = [
    "bigrabbit.launch",
    "bigrabbit.control_cli",
    "bigrabbit.cli",
    "bigrabbit",
]


def _python(*args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env, timeout=120)


@pytest.mark.parametrize("module", ENTRIES)
def test_help_exits_zero(module):
    result = _python("-m", module, "--help")
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip()


def test_worker_module_does_not_load_text_generation():
    code = (
        "import sys, bigrabbit.worker.worker\n"
        "bad = [m for m in sys.modules for p in ('bigrabbit.engine', 'bigrabbit.kvcache')"
        " if m == p or m.startswith(p + '.')]\n"
        "print(sorted(bad))\n"
    )
    result = _python("-c", code)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip() == "[]"


def test_cli_import_does_not_load_torch():
    result = _python("-c", "import sys, bigrabbit.cli; print('torch' in sys.modules)")
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip() == "False"
