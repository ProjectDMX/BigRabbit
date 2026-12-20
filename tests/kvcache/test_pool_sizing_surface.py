"""Cache pool family selection and startup memory budget."""

from types import SimpleNamespace

import pytest

from bigrabbit.attention import AttnType
from bigrabbit.kvcache import resolve_pool_class
from bigrabbit.models.config import KVCacheGroupSpec


def _spec(name, attn_type, *, mla=False, index_head_dim=0, sliding_window=None):
    return KVCacheGroupSpec(
        name=name, layer_ids=(0, 1), num_kv_heads=2, head_dim=64,
        sliding_window=sliding_window, mla=mla, index_head_dim=index_head_dim,
        num_index_layers=2 if index_head_dim else 0, attn_type=attn_type,
    )


def _model_config(specs, **attrs):
    mc = SimpleNamespace(has_swa_attention=False, dsv4_args=None, **attrs)
    mc.kv_cache_group_specs = lambda: specs
    return mc


def test_resolve_pool_class_follows_attn_type():
    from bigrabbit.kvcache.dsv4_paged_pool import DSV4PagedKVCache
    from bigrabbit.kvcache.hybrid_swa_pool import HybridSWAKVCache
    from bigrabbit.kvcache.mha_pool import MHAKVCache

    cases = [
        ((_spec("full", AttnType.FULL),), MHAKVCache),
        ((_spec("full", AttnType.FULL), _spec("swa", AttnType.SWA, sliding_window=128)),
         HybridSWAKVCache),
        ((_spec("dsv4", AttnType.DSV4, sliding_window=128),), DSV4PagedKVCache),
    ]
    for specs, expected in cases:
        assert resolve_pool_class(_model_config(specs)) is expected

    # duck-typed configs without the spec walk are generic (dsv4_args alone no longer marks DSV4)
    assert resolve_pool_class(SimpleNamespace(dsv4_args=object())) is MHAKVCache
    assert resolve_pool_class(SimpleNamespace()) is MHAKVCache


def test_startup_kv_budget_composition():
    # The engine-side budget must stay ratio*old - (old - new); a sign/order slip here
    # mis-sizes every model's startup KV pool with the whole CPU suite green.
    from bigrabbit.engine.engine import _startup_kv_budget

    assert _startup_kv_budget(0.9, 1000, 400) == int(0.9 * 1000) - 600
    assert _startup_kv_budget(1.0, 1000, 1000) == 1000


def test_create_kv_pool_builds_the_right_family():
    import dataclasses

    import torch

    from bigrabbit.distributed import set_tp_info, try_get_tp_info
    from bigrabbit.kvcache import create_kv_pool
    from bigrabbit.kvcache.hybrid_swa_pool import HybridSWAKVCache
    from bigrabbit.kvcache.mha_pool import MHAKVCache
    from bigrabbit.kvcache.runtime_pool import PhysicalBlocks

    if not torch.cuda.is_available():
        pytest.skip("the service pool uses CUDA virtual memory")
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)

    mc = SimpleNamespace(
        has_swa_attention=False, has_linear_attention=False, dsv4_args=None,
        num_layers=2, num_kv_heads=1, head_dim=8,
    )
    mc.kv_cache_group_specs = lambda: (_spec("full", AttnType.FULL),)
    config = SimpleNamespace(
        model_config=mc, page_size=1, cache_type="radix", max_running_req=2,
        max_seq_len=64, kv_dtype="bf16", kv_placement="gpu",
    )
    swa_specs = (
        dataclasses.replace(_spec("full", AttnType.FULL), layer_ids=(0,)),
        dataclasses.replace(_spec("swa", AttnType.SWA, sliding_window=4), layer_ids=(1,)),
    )
    mc2 = SimpleNamespace(
        has_swa_attention=True, has_linear_attention=False, dsv4_args=None, num_layers=2,
    )
    mc2.kv_cache_group_specs = lambda: swa_specs
    config2 = SimpleNamespace(
        model_config=mc2, page_size=1, cache_type="swa_radix", max_running_req=2,
        max_seq_len=64, kv_dtype="bf16", kv_placement="gpu",
        max_extend_tokens=64,
    )
    device = torch.device("cuda", torch.cuda.current_device())
    for cfg, expected in ((config, MHAKVCache), (config2, HybridSWAKVCache)):
        runtime = PhysicalBlocks(32 << 20, device, torch.cuda.current_stream())
        try:
            pool = create_kv_pool(cfg, num_pages=8, device=device, dtype=torch.bfloat16, runtime=runtime)
            assert isinstance(pool, expected)
            if isinstance(pool, HybridSWAKVCache):
                assert pool.swa_num_tokens > 1
        finally:
            runtime.close()
