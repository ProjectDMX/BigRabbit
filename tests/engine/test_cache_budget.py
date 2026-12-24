from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


def test_expert_bytes_per_slot_sums_row_bytes_over_banks():
    from bigrabbit.engine.cache_budget import expert_cache_bytes

    sources = {
        "gate_up": [torch.zeros(4, 32, 8, dtype=torch.float16)],  # row = 32*8*2 = 512
        "down": [torch.zeros(4, 8, 16, dtype=torch.float16)],     # row = 8*16*2 = 256
    }
    assert expert_cache_bytes(sources, pool_of_layer=[0], floor=1)(1) == 512 + 256


def _dsv4_adjust_cfg(**over):
    # A DSV4 _adjust_config stub mirroring the real checkpoint (ds_fp4 experts, dsv4_sparse
    # attention, offload MoE backend).
    from types import SimpleNamespace

    from bigrabbit.distributed import DistributedInfo

    from bigrabbit.attention.base import AttnType

    model_config = SimpleNamespace(
        single_stream_only=False, dsv4_args=SimpleNamespace(window_size=128), is_moe=True,
        expert_quant="ds_fp4", has_swa_attention=False, has_linear_attention=False,
        # the real config declares a DSV4 attention group; the backend check reads its specs
        kv_cache_group_specs=lambda: [SimpleNamespace(attn_type=AttnType.DSV4)],
    )

    class Cfg:
        embedding_placement = "gpu"
        tp_info = DistributedInfo(rank=0, size=1)
        moe_cache_auto = True
        moe_cache_size = 0
        runtime_cache_gib = None
        moe_cache_rate = None
        moe_backend = "offload"
        max_running_req = 1
        speculative_num_steps = 0
        cuda_graph_max_bs = 1
        cuda_graph_bs = [1]
        max_seq_len = 1024
        max_extend_tokens = 4096
        batching_policy = "legacy"
        cache_type = "radix"
        page_size = 1
        attention_backend = "dsv4_sparse"
        moe_cpu_layers = None
        nvfp4_backend = "auto"
        stream_layers = 0

        @property
        def model_config(self):
            return model_config

    cfg = Cfg()
    for k, v in over.items():
        object.__setattr__(cfg, k, v)
    return cfg


def _with_nowag_experts(monkeypatch, cfg, path):
    """Resolve ``cfg``'s model config through EngineConfig with ``--nowag-expert-path``,
    the way the server builds it, and make the stub serve the resolved config."""
    from bigrabbit.distributed import DistributedInfo
    from bigrabbit.engine import config as config_module

    parsed = cfg.model_config
    monkeypatch.setattr(
        config_module, "get_model_spec",
        lambda arch: SimpleNamespace(module="stub", parse_config="parse"),
    )
    monkeypatch.setattr(config_module, "_load_attr", lambda module, name: lambda hf: parsed)
    engine_config = config_module.EngineConfig(
        model_path="/tmp/bigrabbit-test-model",
        tp_info=DistributedInfo(rank=0, size=1),
        dtype=torch.bfloat16,
        nowag_expert_path=path,
    )
    object.__setattr__(engine_config, "hf_config", SimpleNamespace(architectures=["Stub"]))
    resolved = engine_config.model_config
    object.__setattr__(cfg, "nowag_expert_path", path)
    type(cfg).model_config = property(lambda self: resolved)
    return cfg


def test_adjust_config_allows_auto_for_dsv4():
    from bigrabbit.engine.resolve import resolve_config

    cfg = _dsv4_adjust_cfg()
    resolve_config(cfg)  # must not raise
    assert cfg.moe_backend == "offload"
    assert cfg.moe_cache_auto is True  # resolved later at engine init, not here
    assert cfg.page_size == 128  # DSV4's KV page is the P-token window page


def test_adjust_config_selects_nowag_experts_for_dsv4_offload(monkeypatch):
    from bigrabbit.engine.resolve import resolve_config

    cfg = _with_nowag_experts(monkeypatch, _dsv4_adjust_cfg(), "/tmp/dsv4-nowag")
    resolve_config(cfg)

    assert cfg.model_config.expert_quant == "nowag"
    assert cfg.model_config.nowag_expert_path == "/tmp/dsv4-nowag"
    assert cfg.moe_backend == "offload"


def test_adjust_config_selects_nowag_experts_for_qwen_offload(monkeypatch):
    from bigrabbit.engine.resolve import resolve_config

    cfg = _dsv4_adjust_cfg(attention_backend="triton")
    cfg.model_config.dsv4_args = None
    del cfg.model_config.kv_cache_group_specs  # plain full attention
    cfg.model_config.model_type = "qwen3_5_moe"
    cfg.model_config.hidden_act = "silu"
    cfg = _with_nowag_experts(monkeypatch, cfg, "/tmp/qwen-nowag")

    resolve_config(cfg)

    assert cfg.model_config.expert_quant == "nowag"
    assert cfg.model_config.nowag_expert_path == "/tmp/qwen-nowag"
    assert cfg.moe_backend == "offload"


def _offload_engine_config(**overrides):
    """A frozen EngineConfig for a quantized-experts MoE checkpoint in the bare-invocation state
    (moe_backend="auto") unless overridden — the shared fixture for the _adjust_config tests."""
    from bigrabbit.distributed import DistributedInfo
    from bigrabbit.engine.config import EngineConfig

    config = EngineConfig(
        model_path="/tmp/bigrabbit-test-model",
        tp_info=DistributedInfo(rank=0, size=1),
        dtype=torch.bfloat16,
        attention_backend="fi",
        batching_policy="legacy",
        **overrides,
    )
    object.__setattr__(
        config,
        "model_config",
        SimpleNamespace(
            has_swa_attention=False,
            has_linear_attention=False,
            is_moe=True,
            num_layers=10,
            num_moe_layers=10,
            num_experts=8,
            expert_quant="nvfp4",  # quantized experts -> must resolve to an offload backend
            moe_backend="auto",
            nowag_expert_path=None,
        ),
    )
    return config


def test_guard_passes_when_size_covers_one_expert_per_layer():
    from bigrabbit.engine.engine import _require_offload_cache_size

    _require_offload_cache_size(cache_size=128, num_experts=128)  # no raise


def test_guard_raises_actionable_error_when_too_small():
    from bigrabbit.engine.engine import _require_offload_cache_size

    with pytest.raises(ValueError) as exc:
        _require_offload_cache_size(cache_size=0, num_experts=128)
    msg = str(exc.value)
    assert "128" in msg and "moe-cache" in msg


def test_adjust_config_defaults_moe_cache_auto_for_auto_resolved_offload_backend():
    """Bare `br serve <BRW MoE checkpoint>`: no --moe-backend, no --moe-cache-* flags at all.

    args.py's parse-time default only fires when the backend is *already*
    offload-family at parse time -- but a bare invocation leaves moe_backend="auto" at parse
    time, and the "auto" -> offload/cpu/hybrid resolution only happens later, in _adjust_config,
    once the model_config (and its expert_quant) is known. This proves the engine-level
    resolution: a quantized-experts model auto-resolving to an offload-family backend also gets
    moe_cache_auto=True, so _init_offload_moe_cache's _require_offload_cache_size guard is never
    reached with moe_cache_size still 0.
    """
    from bigrabbit.engine.resolve import resolve_config
    from bigrabbit.moe import is_offload_moe_backend

    config = _offload_engine_config()
    resolve_config(config)

    # Which member of the family gets picked is not this test's claim: a bare "auto" makes
    # hybrid the candidate wherever this box's CPU MoE executor runs nvfp4 experts, and engine
    # init settles it from the bandwidth profile. Assert the family, not the member.
    assert is_offload_moe_backend(config.moe_backend)
    assert config.moe_cache_auto is True
    assert config.moe_cache_size == 0  # still unresolved -- the scheduler sizes it from VRAM


def test_page_table_width_covers_whole_trailing_pages():
    # _write_page_table writes WHOLE trailing pages, so the width must reach the last
    # page's end, not just the next multiple of 32 (DSV4's P=128 exposed the gap).
    from bigrabbit.engine.engine import _page_table_width

    assert _page_table_width(4001, 128) == 4096   # align32 alone gave 4032 -> OOB
    assert _page_table_width(4096, 128) == 4096   # page-aligned length unchanged
    assert _page_table_width(100, 1) == 128       # page_size 1 degenerates to align32
    assert _page_table_width(33, 128) == 128
    for max_seq_len in (1, 31, 33, 4001, 4095, 4096):
        for page_size in (1, 32, 64, 128):
            w = _page_table_width(max_seq_len, page_size)
            last_col = -(-max_seq_len // page_size) * page_size - 1
            assert w > last_col and w % 32 == 0


def _generic_rotary_cfg(max_position, override):
    from types import SimpleNamespace

    model_config = SimpleNamespace(
        single_stream_only=False, is_moe=False, expert_quant="none",
        has_swa_attention=False, has_linear_attention=False,
        rotary_config=SimpleNamespace(max_position=max_position),
    )

    class Cfg:
        embedding_placement = "gpu"
        moe_cache_auto = False
        moe_cache_size = 0
        runtime_cache_gib = None
        moe_cache_rate = None
        moe_backend = "auto"
        max_running_req = 4
        speculative_num_steps = 0
        cuda_graph_max_bs = 2
        cuda_graph_bs = [1, 2]
        max_seq_len = 1024
        max_extend_tokens = 8192
        batching_policy = "legacy"
        cache_type = "radix"
        page_size = 1
        attention_backend = "triton"
        nvfp4_backend = "auto"
        max_seq_len_override = None
        stream_layers = 0

        @property
        def model_config(self):
            return model_config

    cfg = Cfg()
    object.__setattr__(cfg, "max_seq_len_override", override)
    return cfg


def test_adjust_config_rejects_override_past_rope_table():
    from bigrabbit.engine.resolve import resolve_config

    with pytest.raises(ValueError, match="rope table"):
        resolve_config(_generic_rotary_cfg(max_position=1024, override=2048))


def test_adjust_config_allows_override_at_rope_table_boundary():
    from bigrabbit.engine.resolve import resolve_config

    resolve_config(_generic_rotary_cfg(max_position=1024, override=1024))  # must not raise


def test_adjust_config_rope_gate_applies_to_dsv4():
    # No model-name exemption: DSV4 serves up to its config's max_position like any model.
    from types import SimpleNamespace

    from bigrabbit.engine.resolve import resolve_config

    cfg = _dsv4_adjust_cfg(max_seq_len_override=10_000_000)
    cfg.model_config.rotary_config = SimpleNamespace(max_position=1024)
    with pytest.raises(ValueError, match="rope table"):
        resolve_config(cfg)
