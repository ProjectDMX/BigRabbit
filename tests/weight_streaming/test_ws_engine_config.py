"""The base EngineConfig carries the whole batching configuration; SchedulerConfig and the
server's ServerArgs inherit it and resolve the same model to the same values."""

import os

import pytest
import torch

from bigrabbit.distributed import DistributedInfo
from bigrabbit.engine.config import EngineConfig
from bigrabbit.engine.resolve import resolve_config
from bigrabbit.scheduler.llm import SchedulerConfig
from bigrabbit.server.args import parse_args

# The user's reproduction: single GPU, BF16, offload experts, 1,024 slots, 4 requests,
# 8,192-token context, no speculative decoding.
# Set BIGRABBIT_TEST_QWEN4_GGUF to Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf.
GGUF = os.getenv("BIGRABBIT_TEST_QWEN4_GGUF", "")
USER = dict(dtype=torch.bfloat16, moe_backend="offload", moe_cache_size=1024, max_running_req=4,
            max_seq_len_override=8192, speculative_method="none")
USER_FLAGS = ["--dtype", "bfloat16", "--moe-backend", "offload", "--moe-cache-size", "1024",
              "--max-running-requests", "4", "--max-seq-len-override", "8192",
              "--speculative-method", "none"]
RESOLVED = ("batching_policy", "prefill_layer_group_size", "offload_cache_options",
            "max_extend_tokens", "max_forward_len", "cache_type")
needs_model = pytest.mark.skipif(not os.path.exists(GGUF), reason="set BIGRABBIT_TEST_QWEN4_GGUF")


def _direct(cls, path, **fields):
    return cls(model_path=path, tp_info=DistributedInfo(0, 1), **fields)


def _server(path, *flags):
    return parse_args(["--model", path, *flags])[0]


@pytest.mark.parametrize("cls", [EngineConfig, SchedulerConfig])
def test_defaults_live_on_the_base_config(cls):
    config = _direct(cls, "/tmp/unused-model", dtype=torch.bfloat16)
    assert config.batching_policy == "auto"
    assert config.prefill_layer_group_size == 2
    assert config.max_extend_tokens == 8192
    assert config.cache_type == "radix"
    assert isinstance(config.offload_cache_options, dict)
    assert isinstance(config.max_forward_len, int)


@pytest.mark.parametrize("cls", [EngineConfig, SchedulerConfig])
@pytest.mark.parametrize("size", [0, -1])
def test_group_size_below_one_is_rejected(cls, size):
    with pytest.raises(ValueError, match="prefill_layer_group_size must be >= 1"):
        _direct(cls, "/tmp/unused-model", dtype=torch.bfloat16, prefill_layer_group_size=size)


def test_server_rejects_group_size_below_one():
    with pytest.raises(SystemExit):
        _server("/tmp/unused-model", "--prefill-layer-group-size", "0")


@needs_model
def test_unresolved_values_match_across_the_three_configs():
    configs = [_direct(EngineConfig, GGUF, **USER), _direct(SchedulerConfig, GGUF, **USER),
               _server(GGUF, *USER_FLAGS)]
    values = [{name: getattr(config, name) for name in RESOLVED} for config in configs]
    assert values[0] == values[1] == values[2]


@pytest.fixture(scope="module")
def resolved():
    configs = {"engine": _direct(EngineConfig, GGUF, **USER),
               "scheduler": _direct(SchedulerConfig, GGUF, **USER),
               "server": _server(GGUF, *USER_FLAGS)}
    for config in configs.values():
        resolve_config(config)
    return {name: {field: getattr(config, field) for field in RESOLVED}
            for name, config in configs.items()}


@needs_model
def test_direct_engine_config_resolves_to_wave(resolved):
    engine = resolved["engine"]
    assert engine["batching_policy"] == "wave"
    assert engine["offload_cache_options"] == {"prefill_group_size": 2}


@needs_model
def test_three_configs_resolve_the_same_model_identically(resolved):
    assert resolved["engine"] == resolved["scheduler"] == resolved["server"]


@needs_model
def test_legacy_policy_turns_off_expert_groups():
    config = _direct(EngineConfig, GGUF, batching_policy="legacy", **USER)
    resolve_config(config)
    assert config.batching_policy == "legacy"
    assert config.offload_cache_options == {"prefill_group_size": 0}


# Forward-length bound under automatic concurrency: running_bound is the configured
# max_running_req, or MAX_AUTO_RUNNING when it is left empty.

def _user_config(kind, running, policy=None):
    fields = {**USER, "max_running_req": running}
    flags = [flag for flag in USER_FLAGS]
    at = flags.index("--max-running-requests")
    del flags[at:at + 2]
    if running is not None:
        flags += ["--max-running-requests", str(running)]
    if policy is not None:
        fields["batching_policy"] = policy
        flags += ["--batching-policy", policy]
    if kind == "server":
        return _server(GGUF, *flags)
    return _direct(EngineConfig if kind == "engine" else SchedulerConfig, GGUF, **fields)


KINDS = ["engine", "scheduler", "server"]


@needs_model
@pytest.mark.parametrize("kind", KINDS)
def test_running_bound_follows_the_configured_concurrency(kind):
    from bigrabbit.engine.config import MAX_AUTO_RUNNING

    assert MAX_AUTO_RUNNING == 4096
    assert _user_config(kind, 4).running_bound == 4
    assert _user_config(kind, None).running_bound == MAX_AUTO_RUNNING
    _user_config(kind, None).max_forward_len  # must not raise with concurrency left empty


@needs_model
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("running, policy, expected", [
    (4, None, ("wave", 8192 + 4)),
    (None, None, ("wave", 8192 + 4096)),
    (4, "legacy", ("legacy", 8192)),
    (None, "legacy", ("legacy", 8192)),
])
def test_forward_length_bound_after_resolution(kind, running, policy, expected):
    config = _user_config(kind, running, policy)
    resolve_config(config)
    assert (config.batching_policy, config.max_forward_len) == expected
