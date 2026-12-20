from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

if TYPE_CHECKING:
    from bigrabbit.engine import Engine


def compute_cache_unit_bytes(engine: "Engine") -> Dict[str, int]:
    """Per-unit VRAM byte cost of each runtime cache, measured from the real allocated pool
    tensors so the desktop cache panel can show a true VRAM delta per slider step:

      kv_bytes_per_token   -- total paged-KV bytes (across every attention layer) for one token
      moe_bytes_per_expert -- bytes of one MoE expert-cache (offload bank) slot
      mamba_bytes_per_slot -- bytes of one SSM/GDN recurrent-state slot (all linear layers)

    Each is 0 when the model has no such cache (dense / non-hybrid / non-offload MoE) or the pool
    can't be measured. Best-effort and total: any failure degrades that unit to 0 and never raises
    -- this runs on the readiness path and must not block startup.
    """

    def _kv_swa() -> tuple[int, int]:
        # KV (full pool) + SWA (window pool) per-token bytes come from the pool itself: the
        # generic pools measure their live buffers, DSV4 reads its per-tier cost model. This
        # layer never branches on the model. 0/0 for a fake engine or a model without the pool.
        pool = engine.kv_cache
        if pool is None:
            return 0, 0
        kv, swa = pool.unit_bytes()
        return int(kv), int(swa)

    def _moe() -> int:
        cache = engine.moe_offload_cache
        if cache is None or not cache.pool_caches:
            return 0
        # One slot's bytes: row bytes summed over the format's banks, averaged over layers
        # (== cache_budget.expert_bytes_per_slot on the source rows).
        return int(cache._expert_row_bytes)

    def _mamba() -> int:
        pool = engine.linear_state_pool
        if pool is None:
            return 0
        return int(pool.bytes_per_slot())

    out = {
        "kv_bytes_per_token": 0,
        "moe_bytes_per_expert": 0,
        "mamba_bytes_per_slot": 0,
        "swa_bytes_per_token": 0,
    }
    try:
        out["kv_bytes_per_token"], out["swa_bytes_per_token"] = _kv_swa()
    except Exception:  # noqa: BLE001 -- best-effort; a bad read must never block readiness
        pass
    for key, fn in (("moe_bytes_per_expert", _moe), ("mamba_bytes_per_slot", _mamba)):
        try:
            out[key] = fn()
        except Exception:  # noqa: BLE001 -- best-effort; a bad read must never block readiness
            out[key] = 0
    return out


def _pool_budget_free_vram_bytes(engine: "Engine") -> int:
    """The pool-budget baseline captured in ``Engine.__init__``: free VRAM after weights
    loaded, before any runtime cache pool was allocated (``_post_weights_free``). This is the
    honest "spend it all on one pool" budget for the desktop slider upper bounds — stable for
    the process lifetime, unaffected by allocator caching / CUDA graphs / later rebuilds.
    0 when unavailable (fake engines in tests, capture failed). Never raises."""
    try:
        return max(0, int(engine._post_weights_free or 0))
    except Exception:  # noqa: BLE001
        return 0


def compute_cache_floors(engine: "Engine") -> Dict[str, int]:
    """Minimum size of an explicitly resizable expert cache."""
    cache = engine.moe_offload_cache
    if cache is None or cache.slot_units is not None:
        return {"moe_experts": 0}
    return {"moe_experts": cache.num_pools * cache.num_experts}


def compute_cache_pools(engine: "Engine") -> Dict[str, int]:
    """Publish the physical budget and logical address capacity at readiness and rebuild."""
    pools = {
        "num_pages": 0, "num_mamba_slots": 0, "num_swa_pages": 0,
        "page_size": 0, "swa_page_size": 0, "moe_cache_size": 0,
        "address_pages": 0, "address_mamba_slots": 0, "runtime_cache_bytes": 0,
    }
    try:
        pools["page_size"] = engine.config.page_size
        pools["address_pages"] = engine.num_pages
        pools["runtime_cache_bytes"] = engine.runtime.total_bytes
        if engine.linear_state_pool is not None:
            pools["address_mamba_slots"] = engine.linear_state_pool.num_slots - 1
        if engine.moe_offload_cache is not None:
            pools["moe_cache_size"] = engine.moe_offload_cache.cache_size
        window = engine.kv_cache.window_pages()
        if window is not None:
            pools["swa_page_size"] = window[0]
    except Exception:  # noqa: BLE001 -- best-effort; readiness must not depend on this
        pass
    return pools


def compute_gdn_state_geometry(engine: "Engine") -> Dict[str, Any]:
    """Physical GDN state storage by kind and the pool that backs it."""
    geo: Dict[str, Any] = {"active": False, "buffer_len": 0, "request_capacity": 0}
    geo.update(dict.fromkeys((
        "state_budget_bytes", "checkpoint_bytes", "record_bytes", "conv_workspace_bytes",
        "metadata_bytes", "state_workspace_bytes", "reserved_bytes"), 0))
    pool = engine.linear_state_pool
    if pool is None:
        return geo
    size = plain = lambda t: t.numel() * t.element_size()
    runtime = getattr(engine, "runtime", None)
    if runtime is not None:  # views span address space; count the memory held under them
        size = lambda t: runtime.held_bytes([t])
    geo["checkpoint_bytes"] = size(pool.conv_states) + size(pool.recurrent_states)
    replay = pool.replay
    if replay is not None:
        graph = [t for t in (replay.start, replay.stats, replay.graph_rows, replay.graph_slots,
                             replay.graph_cu) if t is not None]
        geo.update(active=True, buffer_len=replay.ring, request_capacity=replay.rows,
                   record_bytes=size(replay.u) + size(replay.k) + size(replay.g),
                   conv_workspace_bytes=size(replay.window) if replay.window is not None else 0,
                   metadata_bytes=sum(plain(t) for t in graph))  # never in the runtime
    geo["reserved_bytes"] = (geo["checkpoint_bytes"] + geo["record_bytes"]
                             + geo["conv_workspace_bytes"] + geo["metadata_bytes"])
    geo["state_budget_bytes"] = runtime.total_bytes if runtime is not None else geo["reserved_bytes"]
    return geo


def compute_dflash_geometry(engine: "Engine") -> Dict[str, Any]:
    draft = getattr(engine, "dflash", None)
    if draft is not None:
        return draft.geometry()
    return dict(active=False, weight_bytes=0, context_bytes=0, full_context_bytes=0,
                window_context_bytes=0, metadata_bytes=0, workspace_bytes=0, reserved_bytes=0)


def compute_cache_status_meta(engine: "Engine") -> Dict[str, Any]:
    """Full readiness ("meta", …) payload for the desktop cache panel: the per-unit VRAM costs
    (compute_cache_unit_bytes) plus the post-weights pre-pool free-VRAM baseline (the sliders'
    ideal-max budget), the per-pool floors, and the actual pool sizes allocated at load.
    Best-effort/total -- each piece independently degrades to 0/{} and this never raises
    (it runs on readiness)."""
    meta: Dict[str, Any] = dict(compute_cache_unit_bytes(engine))
    meta["free_vram_bytes"] = _pool_budget_free_vram_bytes(engine)
    meta["floors"] = compute_cache_floors(engine)
    meta["pools"] = compute_cache_pools(engine)
    meta["cuda_graph"] = engine.graph_runner.stats_snapshot()
    meta["gdn_replayssm"] = compute_gdn_state_geometry(engine)
    meta["dflash"] = compute_dflash_geometry(engine)
    meta["experts"] = getattr(engine, "expert_geometry", None)
    cfg = engine.config
    # Exact total cache VRAM budget (all pools) the engine honors: memory_ratio of the
    # post-weights baseline minus weights — the same figure the rebuild fit-check uses, with
    # fixed=0 so it's the whole-cache ceiling (KV + MoE + Mamba + SWA), not the KV+MoE remainder.
    # Lets the desktop show the real ceiling instead of reverse-deriving it from the per-pool
    # limits. 0 when the baseline wasn't captured (fake engines in tests).
    from bigrabbit.engine.cache_budget import net_cache_budget_bytes as _net_budget

    try:
        _baseline = int(engine._baseline_free or 0)
        _weights = int(engine._weights_bytes or 0)
        _mr = float(cfg.memory_ratio) if cfg is not None else 1.0
        meta["cache_budget_bytes"] = max(0, _net_budget(_mr, _baseline, _weights, 0)) if _baseline > 0 else 0
    except Exception:  # noqa: BLE001 -- best-effort; readiness must not depend on this
        meta["cache_budget_bytes"] = 0
    return meta
