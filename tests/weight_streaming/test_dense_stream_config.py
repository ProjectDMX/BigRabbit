"""`stream_layers` is one keyword-only integer on the base EngineConfig, default 0, inherited by
SchedulerConfig, the server's arguments and the offline LLM; negative values fail when the
config is constructed. CPU only; the command-line cases need the local Qwen3.5-0.8B snapshot."""

import inspect
import os
import re
import subprocess
import sys

import pytest
import torch

from _ws_llm import MODEL
from bigrabbit.distributed import DistributedInfo
from bigrabbit.engine.config import EngineConfig
from bigrabbit.scheduler.llm import SchedulerConfig
from bigrabbit.server.args import parse_args

CONFIGS = [EngineConfig, SchedulerConfig]


def _config(cls, **fields):
    return cls(model_path="/tmp/unused-model", tp_info=DistributedInfo(0, 1), dtype=torch.bfloat16,
               **fields)


@pytest.mark.parametrize("cls", CONFIGS)
def test_field_is_keyword_only_and_defaults_to_zero(cls):
    parameter = inspect.signature(cls).parameters["stream_layers"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default == 0
    assert _config(cls).stream_layers == 0


@pytest.mark.parametrize("cls", CONFIGS)
@pytest.mark.parametrize("value", [0, 1, 52, 64])
def test_non_negative_values_are_kept(cls, value):
    # Range against the model's layer count is checked later, at startup.
    assert _config(cls, stream_layers=value).stream_layers == value


@pytest.mark.parametrize("cls", CONFIGS)
@pytest.mark.parametrize("value", [-1, -52])
def test_negative_values_fail_at_construction(cls, value):
    with pytest.raises(ValueError, match=re.escape(f"--stream-layers must be >= 0, got {value}")):
        _config(cls, stream_layers=value)


MODEL_08B = MODEL[0] if MODEL else None
NO_GPU = dict(os.environ, CUDA_VISIBLE_DEVICES="")
needs_model = pytest.mark.skipif(not MODEL_08B, reason="needs the local Qwen3.5-0.8B snapshot")


@needs_model
def test_server_arguments_inherit_the_field():
    default = parse_args(["--model", MODEL_08B])[0]
    assert isinstance(default, EngineConfig)
    assert default.stream_layers == 0
    assert parse_args(["--model", MODEL_08B, "--stream-layers", "24"])[0].stream_layers == 24


@needs_model
@pytest.mark.parametrize("value", ["-1", "1.5", "all"])
def test_server_rejects_non_integer_or_negative_flags(value):
    with pytest.raises(SystemExit):
        parse_args(["--model", MODEL_08B, "--stream-layers", value])


@needs_model
def test_server_command_rejects_negative_before_any_device_work():
    command = [sys.executable, "-m", "bigrabbit.cli", "serve", "--model", MODEL_08B, "--stream-layers", "-1"]
    result = subprocess.run(command, capture_output=True, text=True, env=NO_GPU, timeout=300)
    assert result.returncode == 2, result.stderr[-4000:]  # an argparse usage error, not a traceback
    assert "error: --stream-layers must be >= 0, got -1" in result.stderr, result.stderr[-4000:]


@needs_model
def test_offline_llm_rejects_negative_before_any_device_work():
    """With no GPU visible, a negative value must surface as the config error, not a CUDA one."""
    code = ("import torch\nfrom bigrabbit.llm import LLM\n"
            f"try:\n    LLM({MODEL_08B!r}, dtype=torch.bfloat16, stream_layers=-1, cuda_graph_max_bs=0,"
            " speculative_method='none', safety_config='off')\n"
            "except ValueError as error:\n    print('REJECTED', error)\n")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=NO_GPU,
                            timeout=300)
    assert "REJECTED" in result.stdout, result.stdout[-2000:] + result.stderr[-4000:]
    assert "--stream-layers must be >= 0, got -1" in result.stdout
