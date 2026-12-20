"""--tool-call-parser offers "auto" plus every parser in the protocol registry, in registry
order, and ServerArgs accepts exactly those values."""

import os
import subprocess
import sys

import pytest

from bigrabbit.protocol.function_call_parser import SUPPORTED_TOOL_CALL_PARSERS
from _ws_llm import MODEL

REGISTRY = ["qwen", "qwen25", "qwen3_coder", "qwen4", "deepseekv32", "deepseekv41", "glm47"]
CHOICES = "{auto,qwen,qwen25,qwen3_coder,qwen4,deepseekv32,deepseekv41,glm47}"
needs_model = pytest.mark.skipif(not MODEL, reason="needs the local Qwen3.5-0.8B snapshot")


def test_registry_names_and_order():
    assert list(SUPPORTED_TOOL_CALL_PARSERS) == REGISTRY


# python -m bigrabbit takes the serve arguments directly; bigrabbit.cli (br) takes "serve".
@pytest.mark.parametrize("entry", [["bigrabbit"], ["bigrabbit.cli", "serve"]], ids=["module", "cli"])
def test_serve_help_lists_auto_then_the_registry(entry):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    done = subprocess.run([sys.executable, "-m", *entry, "--help"], capture_output=True,
                          text=True, env=env, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert f"--tool-call-parser {CHOICES}" in done.stdout


@needs_model
@pytest.mark.parametrize("name", REGISTRY)
def test_server_args_accept_every_registered_parser(name):
    from bigrabbit.server.args import parse_args

    assert parse_args(["--model", MODEL[0], "--tool-call-parser", name])[0].tool_call_parser == name


@needs_model
def test_server_args_accept_auto():
    from bigrabbit.server.args import parse_args

    assert parse_args(["--model", MODEL[0], "--tool-call-parser", "auto"])[0].tool_call_parser in \
        ["auto", *REGISTRY]


@pytest.mark.parametrize("name", ["hermes", "Qwen4", "qwen3", "none", ""])
def test_server_args_reject_other_values(name):
    from bigrabbit.server.args import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--model", "/tmp/unused-model", "--tool-call-parser", name])
