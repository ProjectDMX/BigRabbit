"""Type x backend capability matrix: config-time resolution and rejection.

Golden table for the unified validation that replaced the per-model gates: every
model family stub declares its attention types through the group-spec walk, auto
must resolve to the historical winner, and every illegal explicit combination must
be rejected before weights load (in particular DSV4 x generic backends, which used
to pass config and crash post-load).
"""

from types import SimpleNamespace

import pytest
import torch

from bigrabbit.attention import AttnType
from bigrabbit.models.config import (
    DSV4AttentionGroupConfig,
    FullAttentionGroupConfig,
    KVCacheGroupSpec,
    LinearGatedDeltaGroupConfig,
    ModelConfig,
    RotaryConfig,
    SWAAttentionGroupConfig,
)


def _spec(name, attn_type, *, mla=False, sliding_window=None, index_head_dim=0):
    return KVCacheGroupSpec(
        name=name,
        layer_ids=(0, 1),
        num_kv_heads=1,
        head_dim=64,
        sliding_window=sliding_window,
        mla=mla,
        index_head_dim=index_head_dim,
        num_index_layers=2 if index_head_dim else 0,
        attn_type=attn_type,
    )


def _model_config(kind):
    mc = SimpleNamespace(
        model_type=kind,
        single_stream_only=False,
        is_moe=False,
        expert_quant="none",
        has_swa_attention=False,
        has_linear_attention=False,
        num_layers=4,
        rotary_config=SimpleNamespace(max_position=1024),
    )
    if kind == "full":
        specs = (_spec("full", AttnType.FULL),)
    elif kind == "swa":
        mc.has_swa_attention = True
        specs = (
            _spec("full", AttnType.FULL),
            _spec("swa", AttnType.SWA, sliding_window=128),
        )
    elif kind == "dsv4":
        mc.dsv4_args = SimpleNamespace(window_size=128)
        specs = (_spec("dsv4", AttnType.DSV4, sliding_window=128),)
    elif kind == "qsa":
        specs = (_spec("full", AttnType.QSA, index_head_dim=128),)
    elif kind == "linear_hybrid":
        mc.has_linear_attention = True
        mc.linear_attention_group = lambda: None
        specs = (_spec("full", AttnType.FULL),)
    else:
        raise AssertionError(kind)
    mc.kv_cache_group_specs = lambda: specs
    return mc


def _config(kind, **overrides):
    from bigrabbit.distributed import DistributedInfo
    from bigrabbit.engine.config import EngineConfig

    config = EngineConfig(
        model_path="/tmp/bigrabbit-test-model",
        tp_info=DistributedInfo(rank=0, size=1),
        dtype=torch.bfloat16,
        **overrides,
    )
    object.__setattr__(config, "model_config", _model_config(kind))
    return config


def _patch_env(monkeypatch, *, major=9, flashinfer=True, sgl=True):
    from bigrabbit.attention import select

    monkeypatch.setattr(select, "is_sm100_family", lambda: major == 10)
    monkeypatch.setattr(select, "is_sm90_family", lambda: major == 9)
    monkeypatch.setattr(select, "_flashinfer_available", lambda: flashinfer)
    monkeypatch.setattr(select, "_sgl_flash_attn_available", lambda: sgl)


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("full", "fa,fi"),  # sm90 tree
        ("linear_hybrid", "fa,fi"),  # LINEAR never constrains backend choice
        ("swa", "triton"),
        ("dsv4", "dsv4_sparse"),
    ],
)
def test_auto_resolves_per_type(monkeypatch, kind, expected):
    from bigrabbit.engine.resolve import resolve_config

    _patch_env(monkeypatch)
    config = _config(kind, attention_backend="auto")
    resolve_config(config)
    assert config.attention_backend == expected


def test_qsa_rejects_float32_dtype(monkeypatch):
    # --dtype float32 used to pass config validation and die on the pool's
    # itemsize==2 assert only after the model was resident.
    from bigrabbit.engine.resolve import resolve_config

    _patch_env(monkeypatch)
    config = _config("qsa", attention_backend="auto")
    object.__setattr__(config, "dtype", torch.float32)
    with pytest.raises(ValueError, match="16-bit"):
        resolve_config(config)


def test_auto_dsv4_sets_window_page_size(monkeypatch):
    from bigrabbit.engine.resolve import resolve_config

    _patch_env(monkeypatch)
    config = _config("dsv4", attention_backend="auto")
    resolve_config(config)
    assert config.page_size == 128


@pytest.mark.parametrize(
    "kind, backend",
    [
        # reverse gates: type-specific backends on models without the type
        ("full", "dsv4_sparse"),
        # forward gates: generic backends on type-locked models
        ("dsv4", "fi"),  # used to pass config and crash after weights load
        ("dsv4", "fa"),
        ("dsv4", "triton"),
        ("dsv4", "trtllm"),
        ("swa", "fa"),
        ("swa", "fi"),
        # comma pairs are validated per part
        ("swa", "fa,triton"),
        ("swa", "triton,fa"),
        ("dsv4", "dsv4_sparse,fi"),
    ],
)
def test_illegal_combinations_rejected_at_config_time(monkeypatch, kind, backend):
    from bigrabbit.engine.resolve import resolve_config

    _patch_env(monkeypatch, major=10)  # every package/arch gate satisfied
    config = _config(kind, attention_backend=backend)
    with pytest.raises(ValueError, match="does not support"):
        resolve_config(config)


@pytest.mark.parametrize(
    "kind, backend",
    [
        ("dsv4", "dsv4_sparse"),
        ("swa", "triton"),
        ("full", "triton"),
        ("full", "fa,fi"),
    ],
)
def test_legal_explicit_combinations_pass(monkeypatch, kind, backend):
    from bigrabbit.engine.resolve import resolve_config

    _patch_env(monkeypatch)
    config = _config(kind, attention_backend=backend)
    resolve_config(config)
    assert config.attention_backend == backend


def test_hybrid_linear_opt_out_rejects_backend(monkeypatch):
    import dataclasses

    from bigrabbit.attention import attention_backend_info, select
    from bigrabbit.engine.resolve import resolve_config

    _patch_env(monkeypatch)
    real_info = attention_backend_info

    def _info(name):
        info = real_info(name)
        return dataclasses.replace(info, hybrid_linear_ok=False) if name == "fa" else info

    monkeypatch.setattr(select, "attention_backend_info", _info)
    # auto skips the opted-out backend ...
    config = _config("linear_hybrid", attention_backend="auto")
    resolve_config(config)
    assert config.attention_backend == "fi"
    # ... and an explicit choice of it is rejected
    config = _config("linear_hybrid", attention_backend="fa")
    with pytest.raises(ValueError, match="hybrid-linear"):
        resolve_config(config)


def test_trtllm_page_size_coercion_is_part_aware(monkeypatch):
    from bigrabbit.engine.resolve import resolve_config

    _patch_env(monkeypatch, major=10)
    config = _config("full", attention_backend="fi,trtllm", page_size=1)
    resolve_config(config)
    assert config.page_size == 64


def test_validate_rejects_more_than_two_parts():
    from argparse import ArgumentTypeError

    from bigrabbit.attention import validate_attn_backend

    with pytest.raises(ArgumentTypeError, match="At most two"):
        validate_attn_backend("fa,fi,triton")


def test_duck_typed_config_without_spec_walk_defaults_to_full(monkeypatch):
    from bigrabbit.attention.select import required_attn_types

    assert required_attn_types(SimpleNamespace()) == frozenset({AttnType.FULL})
    # dsv4_args alone no longer marks DSV4: the real config declares a DSV4 attention group
    assert required_attn_types(SimpleNamespace(dsv4_args=object())) == frozenset(
        {AttnType.FULL}
    )


def _rotary():
    return RotaryConfig(head_dim=64, rotary_dim=64, max_position=1024, base=1e4, scaling=None)


def _real_hybrid_model_config():
    kwargs = dict(
        num_layers=4,
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim=64,
        hidden_size=512,
        vocab_size=1000,
        intermediate_size=1024,
        rms_norm_eps=1e-6,
        rotary_config=_rotary(),
        hidden_act="silu",
        tie_word_embeddings=False,
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        norm_topk_prob=False,
        model_type="test",
        architectures=["Test"],
    )
    return ModelConfig(
        **kwargs,
        attention_groups=(
            FullAttentionGroupConfig(
                name="full", layer_ids=(0,), num_kv_heads=2, head_dim=64,
                rotary_config=_rotary(),
            ),
            SWAAttentionGroupConfig(
                name="swa", layer_ids=(1,), num_kv_heads=2, head_dim=64,
                rotary_config=_rotary(), sliding_window=128,
            ),
            LinearGatedDeltaGroupConfig(
                name="linear", layer_ids=(2,), num_key_heads=2, num_value_heads=2,
                key_head_dim=64, value_head_dim=64, conv_kernel_dim=4, output_gate=False,
            ),
            DSV4AttentionGroupConfig(
                name="dsv4", layer_ids=(3,), num_kv_heads=1, head_dim=512,
                sliding_window=128,
            ),
        ),
    )


def test_attn_type_for_layer_and_spec_derivation():
    mc = _real_hybrid_model_config()
    assert mc.attn_type_for_layer(0) is AttnType.FULL
    assert mc.attn_type_for_layer(1) is AttnType.SWA
    assert mc.attn_type_for_layer(2) is AttnType.LINEAR
    assert mc.attn_type_for_layer(3) is AttnType.DSV4

    by_name = {s.name: s for s in mc.kv_cache_group_specs()}
    # linear groups own no paged KV spec; the other three map onto their types
    assert set(by_name) == {"full", "swa", "dsv4"}
    assert by_name["full"].attn_type is AttnType.FULL
    assert by_name["swa"].attn_type is AttnType.SWA
    assert by_name["dsv4"].attn_type is AttnType.DSV4
    # a DSV4 spec must never read as SWA or MLA to generic spec walkers
    assert by_name["dsv4"].is_swa is False and by_name["dsv4"].mla is False
