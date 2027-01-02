"""CPU tests for the L3 disk-backed persistent prefix cache tier."""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from bigrabbit.cli.cache_report import format_shared_pool
from bigrabbit.core import Req, SamplingParams
from bigrabbit.distributed import DistributedInfo, set_tp_info, try_get_tp_info
from bigrabbit.engine.cache import CacheManager, Transfer
from bigrabbit.engine.config import EngineConfig
from bigrabbit.kvcache.disk_store import (
    build_cache_fingerprint,
    model_fingerprint_from_config,
)
from bigrabbit.kvcache.host_budget import (
    default_prefix_cache_disk_dir,
    explicit_disk_budget_bytes,
    validate_disk_gib,
    validate_disk_min_tokens,
)
from bigrabbit.kvcache.hybrid_swa_pool import HybridSWAKVCache
from bigrabbit.kvcache.linear_state_pool import LinearStatePool
from bigrabbit.kvcache.mha_pool import MHAKVCache
from bigrabbit.kvcache.prefix_store import disk_budget_bytes
from bigrabbit.metrics_report import shared_pool
from bigrabbit.models.config import KVCacheGroupSpec, LinearGatedDeltaGroupConfig
from bigrabbit.server.args import parse_args


def _init_tp() -> None:
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)


def _pend(uid: int, ids: list[int], cache_group: str = ""):
    t = torch.tensor(ids, dtype=torch.int32)
    return SimpleNamespace(
        uid=uid,
        input_ids=t,
        input_len=len(ids),
        prompt_len=len(ids),
        mm_embeds=None,
        cache_group=cache_group,
        paused=None,
        readmitted=False,
        sampling_params=SamplingParams(max_tokens=4),
    )


def _make_mha_pool(num_pages: int = 16, page_size: int = 4) -> MHAKVCache:
    _init_tp()
    return MHAKVCache(
        num_kv_heads=2,
        num_layers=2,
        head_dim=8,
        num_pages=num_pages,
        page_size=page_size,
        dtype=torch.float16,
        device=torch.device("cpu"),
    )


def _make_hybrid_pools(
    num_full_pages: int = 16,
    page_size: int = 4,
    num_swa_tokens: int = 64,
    num_linear_slots: int = 16,
):
    _init_tp()
    groups = [
        KVCacheGroupSpec(name="full", layer_ids=(0,), num_kv_heads=2, head_dim=8, sliding_window=None),
        KVCacheGroupSpec(name="swa", layer_ids=(1,), num_kv_heads=2, head_dim=8, sliding_window=page_size),
    ]
    swa_pool = HybridSWAKVCache(
        groups=groups,
        num_layers=2,
        num_full_pages=num_full_pages,
        page_size=page_size,
        dtype=torch.float16,
        device=torch.device("cpu"),
        num_swa_tokens=num_swa_tokens,
        window_page_size=page_size,
    )
    linear_group = LinearGatedDeltaGroupConfig(
        name="linear",
        layer_ids=(0,),
        num_key_heads=2,
        num_value_heads=4,
        key_head_dim=8,
        value_head_dim=8,
        conv_kernel_dim=4,
        output_gate=True,
    )
    linear_pool = LinearStatePool(
        group=linear_group,
        num_slots=num_linear_slots,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        tp_size=1,
    )
    return swa_pool, linear_pool


def _make_paged_cm(
    disk_dir: Path,
    *,
    num_pages: int = 12,
    page_size: int = 4,
    host_bytes: int = 16 * 1024,
    disk_bytes: int = 1024 * 1024,
    disk_min_tokens: int = 4,
    model_fingerprint: dict | None = None,
    mha_pool: MHAKVCache | None = None,
) -> tuple[CacheManager, MHAKVCache, torch.Tensor]:
    pool = mha_pool or _make_mha_pool(num_pages=num_pages, page_size=page_size)
    page_table = torch.zeros((8, num_pages * page_size + 16), dtype=torch.int32)
    host_buf = torch.empty(host_bytes, dtype=torch.uint8)
    cm = CacheManager(
        num_pages=num_pages,
        page_size=page_size,
        page_table=page_table,
        type="radix",
        swa_pool=pool,
        host_bytes=host_bytes,
        host_required=True,
        disk_bytes=disk_bytes,
        disk_dir=str(disk_dir),
        disk_min_tokens=disk_min_tokens,
        disk_required=True,
        model_fingerprint=model_fingerprint or {"model_id": "test/mha", "revision": "r1"},
        tp_rank=0,
        host_buf=host_buf,
    )
    return cm, pool, page_table


def _make_hybrid_cm(
    disk_dir: Path,
    *,
    num_pages: int = 12,
    page_size: int = 4,
    num_swa_tokens: int = 48,
    num_linear_slots: int = 16,
    host_bytes: int = 32 * 1024,
    disk_bytes: int = 1024 * 1024,
    disk_min_tokens: int = 4,
    policy: str = "baseline",
    model_fingerprint: dict | None = None,
) -> tuple[CacheManager, HybridSWAKVCache, LinearStatePool, torch.Tensor]:
    swa_pool, linear_pool = _make_hybrid_pools(
        num_full_pages=num_pages,
        page_size=page_size,
        num_swa_tokens=num_swa_tokens,
        num_linear_slots=num_linear_slots,
    )
    page_table = torch.zeros((8, num_pages * page_size + 16), dtype=torch.int32)
    host_buf = torch.empty(host_bytes, dtype=torch.uint8)
    cm = CacheManager(
        num_pages=num_pages,
        page_size=page_size,
        page_table=page_table,
        type="hybrid_radix",
        linear_state_pool=linear_pool,
        swa_pool=swa_pool,
        sliding_window_size=page_size,
        policy=policy,
        host_bytes=host_bytes,
        host_required=True,
        disk_bytes=disk_bytes,
        disk_dir=str(disk_dir),
        disk_min_tokens=disk_min_tokens,
        disk_required=True,
        model_fingerprint=model_fingerprint or {"model_id": "test/hybrid", "revision": "r1"},
        tp_rank=0,
        host_buf=host_buf,
    )
    return cm, swa_pool, linear_pool, page_table


def _drain_backup_to_disk(cm: CacheManager) -> None:
    for _ in range(100):
        cm.poll()
        if not cm.host_work:
            break
    cm.flush_disk()


def _drive_restore(cm: CacheManager, req_pend, table_idx: int):
    handle = cm.match_req(req_pend)
    assert handle.matched_len > 0
    assert handle.restore_len > 0
    req_pend.chunked_req = None
    res = Transfer.COPYING
    for _ in range(200):
        res = cm.start_restore(req_pend, handle, growth=None, table=None)
        if res == Transfer.READY:
            break
        cm.poll()
        time.sleep(0.002)
        handle = cm.match_req(req_pend)
    assert res == Transfer.READY
    handle = cm.match_req(req_pend)
    assert handle.cached_len == handle.matched_len
    assert handle.restore is None
    matched = handle.get_matched_indices()
    cm.rows[table_idx, : len(matched)] = matched
    cm.admitted(req_pend, handle)
    cm.count_reuse(req_pend.uid, handle.cached_len)
    return handle


def _populate_paged_req(
    cm: CacheManager,
    pool: MHAKVCache,
    uid: int,
    table_idx: int,
    ids: list[int],
    seed_offset: float,
) -> tuple[list[torch.Tensor], list[int]]:
    pend = _pend(uid, ids)
    handle = cm.match_req(pend)
    req = Req(
        input_ids=pend.input_ids,
        table_idx=table_idx,
        cached_len=handle.cached_len,
        output_len=0,
        uid=uid,
        sampling_params=pend.sampling_params,
        cache_handle=handle,
    )
    cm.lock(handle)
    cm.allocate_paged([req])
    req.complete_one()
    locs = cm.rows[table_idx, : len(ids)].tolist()
    pages = sorted({loc // cm.page_size for loc in locs})
    views = pool.paged_views()
    for v_idx, v in enumerate(views):
        for p in pages:
            v[p].copy_(
                torch.arange(v[p].numel(), dtype=torch.float32).reshape(v[p].shape).to(v.dtype) * 0.01
                + seed_offset
                + v_idx * 10.0
                + p
            )
    saved_pages = [torch.stack([v[p].clone() for p in pages]) for v in views]
    cm.cache_req(req, finished=True)
    _drain_backup_to_disk(cm)
    return saved_pages, pages


def test_paged_kv_spill_and_restart_survival(tmp_path: Path):
    disk_dir = tmp_path / "disk_cache"
    ids = list(range(100, 112))  # 12 tokens = 3 pages (page_size=4)
    cm, pool, _ = _make_paged_cm(disk_dir, num_pages=6, page_size=4, host_bytes=64 * 1024)
    saved_views, orig_pages = _populate_paged_req(cm, pool, uid=1, table_idx=0, ids=ids, seed_offset=1.25)

    # Second request forces GPU eviction to Host/Disk
    _populate_paged_req(cm, pool, uid=2, table_idx=1, ids=list(range(200, 212)), seed_offset=50.0)
    st1 = cm.status()
    assert st1["disk_enabled"] is True
    assert st1["disk_written_bytes"] > 0
    assert st1["disk_used_bytes"] > 0
    cm.close()

    # Fresh CacheManager on the same disk_dir with freshly zeroed GPU pool & host buffer
    cm2, pool2, pt2 = _make_paged_cm(disk_dir, num_pages=6, page_size=4, host_bytes=64 * 1024)
    for v in pool2.paged_views():
        v.zero_()

    pend = _pend(uid=3, ids=ids + [999])
    handle = _drive_restore(cm2, pend, table_idx=2)
    assert handle.cached_len == len(ids)

    restored_locs = pt2[2, : len(ids)].tolist()
    restored_pages = [p // cm2.page_size for p in restored_locs[:: cm2.page_size]]
    assert len(restored_pages) == len(orig_pages)
    for v_idx, v in enumerate(pool2.paged_views()):
        restored = torch.stack([v[p] for p in restored_pages])
        assert torch.equal(restored, saved_views[v_idx])

    st2 = cm2.status()
    assert st2["disk_hits"] >= 1
    assert st2["disk_reused_tokens"] == len(ids)
    assert st2["disk_read_bytes"] > 0
    cm2.close()


def test_hybrid_swa_and_gdn_state_restart_survival(tmp_path: Path):
    disk_dir = tmp_path / "hybrid_disk"
    ps = 4
    ids = list(range(10, 22))  # 12 tokens = 3 pages
    cm, swa_pool, linear_pool, pt = _make_hybrid_cm(
        disk_dir, num_pages=10, page_size=ps, num_swa_tokens=40, num_linear_slots=12, host_bytes=64 * 1024
    )

    pend = _pend(uid=1, ids=ids)
    handle = cm.match_req(pend)
    req = Req(
        input_ids=pend.input_ids,
        table_idx=0,
        cached_len=handle.cached_len,
        output_len=0,
        uid=1,
        sampling_params=pend.sampling_params,
        cache_handle=handle,
    )
    cm.lock(handle)
    cm.allocate_paged([req])
    req.complete_one()
    live_slot = linear_pool.alloc(1)[0]
    req.linear_slot_idx = live_slot

    # Fill deterministic patterns into full paged KV, SWA window KV, and linear conv+recurrent state
    full_locs = pt[0, : len(ids)]
    full_pages = sorted({loc // ps for loc in full_locs.tolist()})
    for v_idx, v in enumerate(swa_pool.paged_views()):
        for p in full_pages:
            v[p].fill_(float(v_idx + 1) + 0.5 * p)
    saved_full = [torch.stack([v[p].clone() for p in full_pages]) for v in swa_pool.paged_views()]

    win_units = swa_pool.window_units(full_locs).tolist()
    win_views = swa_pool.window_views()
    for v_idx, v in enumerate(win_views):
        for idx in win_units:
            v[idx].fill_(float(v_idx + 5) + 0.25 * idx)
    saved_win = [torch.stack([v[idx].clone() for idx in win_units]) for v in win_views]

    conv_pattern = (
        torch.arange(linear_pool.conv_states[:, live_slot].numel(), dtype=torch.float32)
        .reshape(linear_pool.conv_states[:, live_slot].shape)
        .to(linear_pool.conv_states.dtype)
        * 0.125
        + 1.0
    )
    rec_pattern = (
        torch.arange(linear_pool.recurrent_states[:, live_slot].numel(), dtype=torch.float32)
        .reshape(linear_pool.recurrent_states[:, live_slot].shape)
        .to(linear_pool.recurrent_states.dtype)
        * 0.0625
        + 2.0
    )
    linear_pool.conv_states[:, live_slot].copy_(conv_pattern)
    linear_pool.recurrent_states[:, live_slot].copy_(rec_pattern)

    cm.cache_req(req, finished=True)
    _drain_backup_to_disk(cm)
    assert cm.status()["disk_used_bytes"] > 0
    cm.close()

    # Restart on fresh CacheManager with zeroed GPU pools
    cm2, swa_pool2, linear_pool2, pt2 = _make_hybrid_cm(
        disk_dir, num_pages=10, page_size=ps, num_swa_tokens=40, num_linear_slots=12, host_bytes=64 * 1024
    )
    for v in swa_pool2.paged_views():
        v.zero_()
    for v in swa_pool2.window_views():
        v.zero_()
    linear_pool2.conv_states.zero_()
    linear_pool2.recurrent_states.zero_()

    pend2 = _pend(uid=3, ids=ids + [999])
    handle2 = _drive_restore(cm2, pend2, table_idx=1)
    assert handle2.cached_len == len(ids)
    assert handle2.state is not None

    # Verify full paged KV restored identically
    restored_full_locs = pt2[1, : len(ids)]
    restored_pages = [loc // ps for loc in restored_full_locs.tolist()[::ps]]
    for v_idx, v in enumerate(swa_pool2.paged_views()):
        assert torch.equal(torch.stack([v[p] for p in restored_pages]), saved_full[v_idx])

    # Verify SWA window units restored identically for the trailing sliding window
    # (sliding_window_size == page_size -> last page live, earlier out-of-window pages stay at sentinel 0).
    restored_win_units = swa_pool2.window_units(restored_full_locs).tolist()
    assert restored_win_units[:-1] == [0, 0]
    assert restored_win_units[-1] > 0
    for v_idx, v in enumerate(swa_pool2.window_views()):
        assert torch.equal(v[restored_win_units[-1]], saved_win[v_idx][-1])

    # Verify GDN conv_states and recurrent_states restored identically
    restored_slot = handle2.state
    assert torch.equal(linear_pool2.conv_states[:, restored_slot], conv_pattern)
    assert torch.equal(linear_pool2.recurrent_states[:, restored_slot], rec_pattern)
    cm2.close()


def test_partial_prefix_split_survives_restart(tmp_path: Path):
    disk_dir = tmp_path / "split_disk"
    ids = list(range(1, 17))  # 16 tokens = 4 pages (ps=4)
    cm, pool, _ = _make_paged_cm(disk_dir, num_pages=8, page_size=4, host_bytes=64 * 1024)
    saved_views, _ = _populate_paged_req(cm, pool, uid=1, table_idx=0, ids=ids, seed_offset=3.0)
    cm.close()

    cm2, pool2, pt2 = _make_paged_cm(disk_dir, num_pages=8, page_size=4, host_bytes=64 * 1024)
    # Match only the first 8 tokens + divergent suffix -> forces radix split of disk-backed node
    pend = _pend(uid=2, ids=ids[:8] + [500, 501, 502, 503])
    handle = _drive_restore(cm2, pend, table_idx=0)
    assert handle.cached_len == 8
    restored_pages = [loc // 4 for loc in pt2[0, :8].tolist()[::4]]
    for v_idx, v in enumerate(pool2.paged_views()):
        assert torch.equal(torch.stack([v[p] for p in restored_pages]), saved_views[v_idx][:2])
    cm2.close()


def test_model_fingerprint_mismatch_rejects_stale_cache(tmp_path: Path):
    disk_dir = tmp_path / "fp_disk"
    ids = list(range(1, 13))
    cm, pool, _ = _make_paged_cm(
        disk_dir, model_fingerprint={"model_id": "org/model", "revision": "rev-1"}
    )
    _populate_paged_req(cm, pool, uid=1, table_idx=0, ids=ids, seed_offset=7.0)
    assert cm.status()["disk_used_bytes"] > 0
    cm.close()

    # Different revision -> old cache must be rejected cleanly
    cm2, _, _ = _make_paged_cm(
        disk_dir, model_fingerprint={"model_id": "org/model", "revision": "rev-2"}
    )
    assert cm2.status()["disk_used_bytes"] == 0
    assert cm2.status()["disk_rejected_files"] >= 1
    assert cm2.match_req(_pend(uid=2, ids=ids)).cached_len == 0
    cm2.close()


def test_min_tokens_threshold_and_lru_eviction(tmp_path: Path):
    disk_dir = tmp_path / "lru_disk"
    # 1) min_tokens = 12: 8-token prefix skipped, 12-token prefix persisted
    cm, pool, _ = _make_paged_cm(
        disk_dir, num_pages=16, page_size=4, host_bytes=64 * 1024, disk_bytes=1024 * 1024, disk_min_tokens=12
    )
    _populate_paged_req(cm, pool, uid=1, table_idx=0, ids=list(range(1, 9)), seed_offset=1.0)
    assert cm.status()["disk_used_bytes"] == 0

    _populate_paged_req(cm, pool, uid=2, table_idx=1, ids=list(range(100, 112)), seed_offset=2.0)
    one_entry_bytes = cm.status()["disk_used_bytes"]
    assert one_entry_bytes > 0
    cm.close()

    # 2) Tight disk budget fitting 2 entries (2.5 * one_entry_bytes): insert A, B; hit A; insert C -> B evicted
    budget = int(one_entry_bytes * 2.5)
    disk_dir2 = tmp_path / "lru_disk_tight"
    cm2, pool2, _ = _make_paged_cm(
        disk_dir2, num_pages=16, page_size=4, host_bytes=64 * 1024, disk_bytes=budget, disk_min_tokens=4
    )
    ids_a = list(range(10, 22))
    ids_b = list(range(30, 42))
    ids_c = list(range(50, 62))

    _populate_paged_req(cm2, pool2, uid=1, table_idx=0, ids=ids_a, seed_offset=10.0)
    _populate_paged_req(cm2, pool2, uid=2, table_idx=1, ids=ids_b, seed_offset=20.0)

    # Touch A so B becomes the LRU entry
    h_a = cm2.match_req(_pend(uid=9, ids=ids_a + [999]))
    assert h_a.matched_len == len(ids_a)

    # Write C -> evicts B
    _populate_paged_req(cm2, pool2, uid=3, table_idx=2, ids=ids_c, seed_offset=30.0)
    st = cm2.status()
    assert st["disk_evicted_bytes"] > 0
    assert st["disk_used_bytes"] <= budget
    cm2.close()

    # Restart: A and C survive, B was evicted
    cm3, _, _ = _make_paged_cm(
        disk_dir2, num_pages=16, page_size=4, host_bytes=64 * 1024, disk_bytes=budget, disk_min_tokens=4
    )
    assert cm3.match_req(_pend(uid=10, ids=ids_a + [999])).matched_len == len(ids_a)
    assert cm3.match_req(_pend(uid=11, ids=ids_b + [999])).matched_len == 0
    assert cm3.match_req(_pend(uid=12, ids=ids_c + [999])).matched_len == len(ids_c)
    cm3.close()


def test_corrupted_files_and_atomic_write_resilience(tmp_path: Path):
    disk_dir = tmp_path / "corrupt_disk"
    ids = list(range(1, 13))
    cm, pool, _ = _make_paged_cm(disk_dir, num_pages=8, page_size=4, host_bytes=64 * 1024)
    _populate_paged_req(cm, pool, uid=1, table_idx=0, ids=ids, seed_offset=5.0)
    cm.close()

    # Verify no leftover temp files
    leftover_tmp = [p for p in disk_dir.rglob("*") if ".tmp" in p.name]
    assert leftover_tmp == []

    # 1) Truncate blob file before startup -> startup cleanly rejects corrupted blobs
    blob_files = sorted(disk_dir.rglob("*.bin"))
    assert len(blob_files) >= 1
    for bf in blob_files:
        bf.write_bytes(b"\x00\x01\x02")

    cm2, _, _ = _make_paged_cm(disk_dir, num_pages=8, page_size=4, host_bytes=64 * 1024)
    assert cm2.status()["disk_rejected_files"] >= 1
    assert cm2.match_req(_pend(uid=2, ids=ids + [999])).matched_len == 0
    cm2.close()

    # 2) Corrupt blob file AFTER startup load -> runtime read drops entry gracefully
    disk_dir_rt = tmp_path / "corrupt_runtime_disk"
    cm_ok, pool_ok, _ = _make_paged_cm(disk_dir_rt, num_pages=8, page_size=4, host_bytes=64 * 1024)
    _populate_paged_req(cm_ok, pool_ok, uid=1, table_idx=0, ids=ids, seed_offset=5.0)
    cm_ok.close()

    cm_rt, _, _ = _make_paged_cm(disk_dir_rt, num_pages=8, page_size=4, host_bytes=64 * 1024)
    pend_rt = _pend(uid=2, ids=ids + [999])
    h_rt = cm_rt.match_req(pend_rt)
    assert h_rt.matched_len == len(ids)
    for bf in disk_dir_rt.rglob("*.bin"):
        bf.write_bytes(b"\x00\x01\x02")
    cm_rt.start_restore(pend_rt, h_rt, growth=None, table=None)
    for _ in range(100):
        cm_rt.poll()
        if cm_rt.status()["disk_rejected_files"] >= 1:
            break
        time.sleep(0.002)
    assert cm_rt.status()["disk_rejected_files"] >= 1
    assert cm_rt.match_req(_pend(uid=3, ids=ids + [999])).matched_len == 0
    cm_rt.close()

    # 3) Corrupt manifest.json -> fresh startup recovers without raising
    manifest_files = list(disk_dir_rt.rglob("manifest.json"))
    assert len(manifest_files) == 1
    manifest_files[0].write_text("{broken json", encoding="utf-8")
    cm3, _, _ = _make_paged_cm(disk_dir_rt, num_pages=8, page_size=4, host_bytes=64 * 1024)
    assert cm3.status()["disk_used_bytes"] == 0
    cm3.close()


def test_continuation_policy_prunes_disk_state_safely(tmp_path: Path):
    disk_dir = tmp_path / "cont_disk"
    ps = 4
    cm, _swa_pool, linear_pool, _pt = _make_hybrid_cm(
        disk_dir,
        num_pages=10,
        page_size=ps,
        num_swa_tokens=40,
        num_linear_slots=12,
        host_bytes=64 * 1024,
        policy="continuation",
    )
    ids = list(range(1, 9))
    pend = _pend(uid=1, ids=ids)
    handle = cm.match_req(pend)
    req = Req(
        input_ids=pend.input_ids,
        table_idx=0,
        cached_len=handle.cached_len,
        output_len=0,
        uid=1,
        sampling_params=pend.sampling_params,
        cache_handle=handle,
    )
    cm.lock(handle)
    cm.allocate_paged([req])
    req.complete_one()
    live = linear_pool.alloc(1)[0]
    req.linear_slot_idx = live
    cm.cache_req(req, finished=True)
    _drain_backup_to_disk(cm)
    before_bytes = cm.status()["disk_used_bytes"]
    assert before_bytes > 0

    ids_child = ids + list(range(9, 13))
    pend2 = _pend(uid=2, ids=ids_child)
    h2 = cm.match_req(pend2)
    target = h2.restore or h2.node
    assert target is not None and target.disk is not None
    cm.tree.drop_disk_node(target)
    cm.flush_disk()
    assert cm.status()["disk_used_bytes"] < before_bytes
    for node in list(cm.tree._nodes()):
        cm.tree.drop_disk_node(node)
    cm.flush_disk()
    assert cm.status()["disk_used_bytes"] == 0
    cm.close()


def test_metrics_and_cache_report_formatting(tmp_path: Path):
    disk_dir = tmp_path / "metrics_disk"
    cm, pool, _ = _make_paged_cm(disk_dir, num_pages=8, page_size=4, host_bytes=64 * 1024)
    _populate_paged_req(cm, pool, uid=1, table_idx=0, ids=list(range(1, 13)), seed_offset=2.0)
    st = cm.status()
    cm.close()

    runtime_stub = {
        "budget_bytes": 1024 * 1024,
        "held_bytes": 64 * 1024,
        "used_bytes": 64 * 1024,
        "waste_bytes": 0,
        "idle_bytes": 0,
        "free_bytes": 960 * 1024,
        "components": {"kv": {"held_bytes": 64 * 1024}},
    }
    pool_metrics = shared_pool({**st, "runtime": runtime_stub})
    assert pool_metrics is not None
    assert pool_metrics["disk_budget_bytes"] == 1024 * 1024
    assert pool_metrics["disk_used_bytes"] == st["disk_used_bytes"]
    assert pool_metrics["disk_evicted_bytes"] == 0
    formatted = "\n".join(format_shared_pool(pool_metrics))
    assert "disk " in formatted

    no_disk_metrics = shared_pool({
        "runtime": runtime_stub,
        "host_used_bytes": 0,
        "host_budget_bytes": 0,
    })
    assert no_disk_metrics is not None
    assert no_disk_metrics["disk_budget_bytes"] == 0
    assert "disk " not in "\n".join(format_shared_pool(no_disk_metrics))


def test_cli_args_and_config_validation(tmp_path: Path):
    fake_cfg = SimpleNamespace(
        model_type="qwen3_moe",
        architectures=["Qwen3MoeForCausalLM"],
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=1024,
        tie_word_embeddings=True,
        to_dict=lambda: {"torch_dtype": "bfloat16"},
    )

    with (
        patch("bigrabbit.utils.cached_load_hf_config", return_value=fake_cfg),
        patch("bigrabbit.server.args.load_tokenizer", return_value=SimpleNamespace(chat_template=None)),
    ):
        sa_default, _ = parse_args(["--model", str(tmp_path)])
        assert sa_default.prefix_cache_disk_gib == 0.0
        assert sa_default.prefix_cache_disk_dir is None
        assert sa_default.prefix_cache_disk_min_tokens == 1024

        custom_dir = tmp_path / "pc_dir"
        sa_custom, _ = parse_args([
            "--model", str(tmp_path),
            "--prefix-cache-disk-gib", "1.5",
            "--prefix-cache-disk-dir", str(custom_dir),
            "--prefix-cache-disk-min-tokens", "256",
        ])
        assert sa_custom.prefix_cache_disk_gib == 1.5
        assert sa_custom.prefix_cache_disk_dir == str(custom_dir)
        assert sa_custom.prefix_cache_disk_min_tokens == 256

    tp = DistributedInfo(rank=0, size=1)
    cfg_off = EngineConfig(
        model_path=str(tmp_path), tp_info=tp, dtype=torch.bfloat16, prefix_cache_disk_gib=0.0
    )
    assert disk_budget_bytes(cfg_off) == 0

    cfg_on = EngineConfig(
        model_path=str(tmp_path),
        tp_info=tp,
        dtype=torch.bfloat16,
        prefix_cache_disk_gib=2.0,
        prefix_cache_disk_dir=str(tmp_path / "d"),
        prefix_cache_disk_min_tokens=512,
    )
    assert disk_budget_bytes(cfg_on) == 2 * (1 << 30)
    assert explicit_disk_budget_bytes(0.5) == 1 << 29
    assert validate_disk_gib(0.0) is None
    assert validate_disk_min_tokens(0) is None
    assert Path(default_prefix_cache_disk_dir()).name == "prefix_cache"

    with pytest.raises(ValueError):
        validate_disk_gib(-1.0)
    with pytest.raises(ValueError):
        validate_disk_min_tokens(-5)
    with pytest.raises(ValueError):
        EngineConfig(model_path=str(tmp_path), tp_info=tp, dtype=torch.bfloat16, prefix_cache_disk_gib=-0.5)
    with pytest.raises(ValueError):
        EngineConfig(model_path=str(tmp_path), tp_info=tp, dtype=torch.bfloat16, prefix_cache_disk_min_tokens=-1)

    fp_cfg = model_fingerprint_from_config(cfg_on)
    assert fp_cfg["tp_size"] == 1
    assert fp_cfg["tp_rank"] == 0
    comp_stub = SimpleNamespace(
        name="kv",
        storage_kind="paged",
        row_bytes=lambda: [16],
        views=lambda: [torch.empty((2, 4), dtype=torch.bfloat16)],
    )
    fp_cache = build_cache_fingerprint(
        {"paged": [comp_stub], "window": None, "state": None},
        page_size=16,
        model_fingerprint=fp_cfg,
        tp_size=2,
        tp_rank=0,
    )
    assert fp_cache["page_size"] == 16
    assert fp_cache["tp_size"] == 2
    assert fp_cache["model"] == fp_cfg
