"""Safety wiring in the engine structure: the observer lives in bigrabbit.engine.observations,
safety_config is an EngineConfig field inherited by SchedulerConfig and ServerArgs, and an
empty setting falls back to BIGRABBIT_SAFETY_CONFIG, fails when that is missing too, and
explicit "off" disables monitoring."""

import importlib
import inspect

import pytest
import torch

from bigrabbit.distributed import DistributedInfo, set_tp_info, try_get_tp_info
from bigrabbit.engine.config import EngineConfig
from bigrabbit.scheduler.llm import SchedulerConfig
from bigrabbit.server.args import parse_args
from _ws_llm import MODEL

ENV = "BIGRABBIT_SAFETY_CONFIG"
MISSING = "Safety requires --safety-config FILE or BIGRABBIT_SAFETY_CONFIG"
needs_model = pytest.mark.skipif(not MODEL, reason="needs the local Qwen3.5-0.8B snapshot")


@pytest.fixture(autouse=True)
def _tp():
    if try_get_tp_info() is None:
        set_tp_info(0, 1)


def _config(safety_config, model="/tmp/unused-model"):
    return EngineConfig(model_path=model, tp_info=DistributedInfo(0, 1), dtype=torch.bfloat16,
                        safety_config=safety_config)


def _build(config):
    from bigrabbit.engine.observations import build

    return build(config)


def test_observer_module_lives_in_the_engine():
    observations = importlib.import_module("bigrabbit.engine.observations")
    assert callable(observations.build) and inspect.isclass(observations.Observations)
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("bigrabbit.worker.observations")


def test_engine_takes_an_optional_observer():
    from bigrabbit.engine.engine import Engine

    observer = inspect.signature(Engine).parameters["observer"]
    assert observer.default is None


def test_text_execution_configures_tokens_in_one_place():
    from bigrabbit.engine.text_execution import TextExecution

    assert list(inspect.signature(TextExecution.configure_tokens).parameters)[1:] == [
        "eos_ids", "toolcall_anchor_id"]
    assert not hasattr(TextExecution, "set_stop_tokens")
    assert not hasattr(TextExecution, "abort_target")


@pytest.mark.parametrize("cls", [EngineConfig, SchedulerConfig])
def test_safety_config_is_a_base_config_field(cls):
    assert inspect.signature(cls).parameters["safety_config"].default is None
    config = cls(model_path="/tmp/unused-model", tp_info=DistributedInfo(0, 1),
                 dtype=torch.bfloat16, safety_config="off")
    assert config.safety_config == "off"


@needs_model
def test_server_flag_sets_the_inherited_field():
    assert parse_args(["--model", MODEL[0]])[0].safety_config is None
    args = parse_args(["--model", MODEL[0], "--safety-config", "off"])[0]
    assert args.safety_config == "off"


def test_empty_setting_without_environment_fails(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    with pytest.raises(ValueError, match=MISSING):
        _build(_config(None))


@pytest.mark.parametrize("environment", [None, "off", "/nonexistent/safety.json"])
def test_explicit_off_disables_monitoring(monkeypatch, environment):
    if environment is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, environment)
    assert _build(_config("off")) is None


def test_empty_setting_reads_the_environment(monkeypatch):
    monkeypatch.setenv(ENV, "off")
    assert _build(_config(None)) is None


@needs_model
def test_environment_plan_is_used_when_the_setting_is_empty(monkeypatch):
    monkeypatch.setenv(ENV, "/nonexistent/env-safety.json")
    with pytest.raises(FileNotFoundError, match="env-safety.json"):
        _build(_config(None, MODEL[0]))


@needs_model
def test_explicit_plan_wins_over_the_environment(monkeypatch):
    monkeypatch.setenv(ENV, "off")
    with pytest.raises(FileNotFoundError, match="explicit-safety.json"):
        _build(_config("/nonexistent/explicit-safety.json", MODEL[0]))
