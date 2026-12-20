from __future__ import annotations

import torch

from bigrabbit.distributed import set_tp_info, try_get_tp_info


def _init_tp() -> None:
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)


def _mha_pool(num_pages=4):
    from bigrabbit.kvcache.mha_pool import MHAKVCache

    _init_tp()
    return MHAKVCache(
        num_kv_heads=8, num_layers=3, head_dim=64,
        num_pages=num_pages, page_size=16, dtype=torch.float16, device=torch.device("cpu"),
    )


def test_mha_kv_cache_rebuild_changes_pages_preserves_identity():
    pool = _mha_pool()
    buf_id_before = id(pool)
    assert pool._kv_buffer.shape == (2, 3, 4, 16, 8, 64)

    pool.rebuild(10)

    assert id(pool) == buf_id_before  # same object
    assert pool._kv_buffer.shape == (2, 3, 10, 16, 8, 64)
    # views and storage shape refreshed
    assert pool._k_buffer.shape == (3, 10, 16, 8, 64)
    assert pool._v_buffer.shape == (3, 10, 16, 8, 64)
    assert pool._storage_shape == (10 * 16, 8, 64)
    # k_cache view derives from the new buffer
    assert pool.k_cache(0).shape == (10, 16, 8, 64)


def _hybrid_groups():
    from bigrabbit.models.config import KVCacheGroupSpec

    full = KVCacheGroupSpec(name="full", layer_ids=(0, 2), num_kv_heads=8, head_dim=64, sliding_window=None)
    swa = KVCacheGroupSpec(name="swa", layer_ids=(1,), num_kv_heads=8, head_dim=64, sliding_window=128)
    return [full, swa]


def test_hybrid_swa_rebuild_resizes_both_groups_preserves_identity():
    from bigrabbit.kvcache.hybrid_swa_pool import HybridSWAKVCache

    _init_tp()
    pool = HybridSWAKVCache(
        groups=_hybrid_groups(), num_layers=3, num_full_pages=4, page_size=16,
        num_swa_tokens=32, dtype=torch.float16, device=torch.device("cpu"),
    )
    pool_id = id(pool)
    mapping_before = pool.layers_mapping
    assert pool.full_kv_pool.buffer.shape == (2, 2, 4, 16, 8, 64)
    assert pool.swa_kv_pool.buffer.shape == (2, 1, 32, 1, 8, 64)

    pool.rebuild(num_full_pages=10, num_swa_tokens=48)

    assert id(pool) == pool_id
    assert pool.layers_mapping is mapping_before  # mapping unchanged
    assert pool.full_kv_pool.buffer.shape == (2, 2, 10, 16, 8, 64)
    assert pool.swa_kv_pool.buffer.shape == (2, 1, 48, 1, 8, 64)
    assert pool._full_num_tokens == 10 * 16
    assert pool._swa_num_tokens == 48
    assert pool.full_kv_pool.storage_shape == (10 * 16, 8, 64)
    assert pool.swa_kv_pool.storage_shape == (48, 8, 64)
    # storages dict points at the new pools
    assert pool._storages["full"] is pool.full_kv_pool
    assert pool._storages["swa"] is pool.swa_kv_pool


def test_linear_state_pool_rebuild_resizes_preserves_identity_and_dtypes():
    from bigrabbit.kvcache.linear_state_pool import LinearStatePool
    from bigrabbit.models.config import LinearGatedDeltaGroupConfig

    _init_tp()
    group = LinearGatedDeltaGroupConfig(
        name="linear", layer_ids=(0, 1, 2), num_key_heads=4, num_value_heads=8,
        key_head_dim=16, value_head_dim=16, conv_kernel_dim=4, output_gate=True,
    )
    pool = LinearStatePool(group=group, num_slots=10, dtype=torch.bfloat16, device=torch.device("cpu"))
    pid = id(pool)
    conv_dtype, rec_dtype = pool.conv_states.dtype, pool.recurrent_states.dtype
    _, _, conv_dim, km1 = pool.conv_states.shape
    _, _, v_heads, k_dim, v_dim = pool.recurrent_states.shape
    assert pool.num_slots == 10 and pool.num_free_slots == 9  # slot 0 is the padding sink

    pool.rebuild(25)

    assert id(pool) == pid  # identity preserved (ctx.linear_state_pool stays valid)
    assert pool.num_slots == 25 and pool.num_free_slots == 24
    assert sorted(pool._free_slots) == list(range(1, 25))
    assert pool.conv_states.shape == (3, 25, conv_dim, km1)
    assert pool.recurrent_states.shape == (3, 25, v_heads, k_dim, v_dim)
    assert pool.conv_states.dtype == conv_dtype  # conv keeps model dtype (bf16)
    assert pool.recurrent_states.dtype == rec_dtype  # recurrent keeps fp32

    pool.rebuild(6)  # shrink also works
    assert pool.num_slots == 6 and pool.num_free_slots == 5


def test_dsv4_pool_sizes_unit_bytes_and_page_table_binding():
    from types import SimpleNamespace
    from unittest import mock

    from bigrabbit.kvcache.dsv4_cost_model import (
        dsv4_kv_unit_bytes,
        dsv4_pool_sizes,
        dsv4_window_unit_bytes,
    )
    from bigrabbit.kvcache.dsv4_paged_pool import DSV4PagedKVCache
    from bigrabbit.models.deepseek_v4 import config as v4_config
    from bigrabbit.models.deepseek_v4.args import DeepseekV4Args

    P, mrr = 128, 1
    args = DeepseekV4Args(
        n_layers=4, compress_ratios=(0, 4, 128, 4), head_dim=64, index_head_dim=32, window_size=P,
    )
    with mock.patch.object(v4_config, "load_args", return_value=args):
        model_config = v4_config.parse_config(SimpleNamespace(_name_or_path="unused"))
    group = model_config.dsv4_group()
    pool = DSV4PagedKVCache(
        sizes=dsv4_pool_sizes(num_pages=4, swa_ratio=0.5, P=P),
        group=group, device=torch.device("cpu"), dtype=torch.bfloat16, n_scratch=mrr + 1,
    )
    pool._init_paged_state(mrr, True)  # the engine's create_kv_pool step
    assert pool.sizes.full_token == 4 * P
    assert pool.window_pool[0].shape[0] == pool.sizes.n_win_slots
    assert pool.unit_bytes() == (dsv4_kv_unit_bytes(group, P), dsv4_window_unit_bytes(group, P))

    page_table = torch.zeros((mrr + 1, 64), dtype=torch.int32)
    pool.attach_page_table(page_table)
    assert pool.full_loc_map is page_table


def test_every_kv_pool_answers_the_rebuild_surface():
    """The engine drives every pool through this one surface; a pool that skips an
    implementation must fail loudly at import/instantiation, not at rebuild time."""
    from bigrabbit.kvcache.dsv4_paged_pool import DSV4PagedKVCache
    from bigrabbit.kvcache.hybrid_swa_pool import HybridSWAKVCache
    from bigrabbit.kvcache.mha_pool import MHAKVCache

    for cls in (MHAKVCache, HybridSWAKVCache, DSV4PagedKVCache):
        assert not cls.__abstractmethods__, f"{cls.__name__}: {sorted(cls.__abstractmethods__)}"
    # Only DSV4 rebinds the model and re-points a page table; the rest inherit the defaults.
    assert DSV4PagedKVCache.needs_rebind_on_rebuild
    assert not any(
        cls.needs_rebind_on_rebuild
        for cls in (MHAKVCache, HybridSWAKVCache)
    )
    assert _mha_pool().attach_page_table(torch.zeros(1)) is None  # base no-op
