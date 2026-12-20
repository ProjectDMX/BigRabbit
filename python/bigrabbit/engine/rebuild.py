"""Resize an idle text execution's caches and restore the last serving geometry on failure."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from bigrabbit.kvcache.base import CacheRebuildRejected
from bigrabbit.utils import init_logger, mem_GB

if TYPE_CHECKING:
    from bigrabbit.engine.text_execution import TextExecution

logger = init_logger(__name__)


@torch.inference_mode()
def rebuild_cache(
    flow: TextExecution, *, moe_cache_size: int | None = None, runtime_cache_gib: float | None = None
) -> None:
    """Quiesce the old pools, rebuild graphs, then bind the new page and token tables."""
    engine = flow.engine
    parallel = flow.config.tp_info.size > 1
    flow.worker.drain()
    if parallel:
        engine.tp_cpu_group.barrier().wait()

    # Publishing completed transfers can start one last backup of idle prefixes.
    flow.cache.poll()
    flow.cache.drain()
    flow.batches.clear_views()
    engine.rebuild_runtime_cache(moe_cache_size=moe_cache_size, runtime_cache_gib=runtime_cache_gib)
    if runtime_cache_gib is not None:
        flow.cache.rebuild(engine.num_pages, engine.page_table, page_units=engine.page_units)
        pool = engine.linear_state_pool
        flow.table.rebuild(engine.page_table, rows=pool.replay if pool is not None else None)
        flow.cache.check_integrity()
    if parallel:
        engine.tp_cpu_group.barrier().wait()


def resize(
    flow: TextExecution, *, moe_cache_size: int | None, runtime_cache_gib: float | None
) -> tuple[str, str | None]:
    """Return the outcome before the caller reports it, so a send failure cannot trigger rollback."""
    engine = flow.engine
    prior = {}
    if moe_cache_size is not None and engine.moe_offload_cache is not None:
        prior["moe_cache_size"] = engine.moe_offload_cache.cache_size
    if runtime_cache_gib is not None:
        prior["runtime_cache_gib"] = flow.config.runtime_cache_gib

    engine.rebuild_teardown_started = False
    try:
        rebuild_cache(flow, moe_cache_size=moe_cache_size, runtime_cache_gib=runtime_cache_gib)
    except CacheRebuildRejected as exc:
        logger.warning(f"Cache rebuild rejected: {exc}")
        return "rejected", str(exc)
    except Exception as exc:
        reason = repr(exc)
        if not engine.rebuild_teardown_started:
            logger.error(f"Cache rebuild failed before teardown: {reason}")
            return "rejected", reason
        if flow.config.tp_info.size > 1:
            # A single rank cannot re-enter the rebuild barriers on behalf of its peers.
            logger.error(f"Parallel cache rebuild failed: {reason}")
            return "failed", reason
    else:
        _log_geometry(flow, "Cache rebuilt")
        return "ok", None

    # Leave the exception scope so failed allocations are collectible during rollback.
    logger.error(f"Cache rebuild failed: {reason}. Restoring the previous geometry.")
    try:
        rebuild_cache(flow, **prior)
    except Exception as exc:
        logger.error(f"Cache rollback failed: {exc!r}")
        return "failed", f"{reason}; rollback to the prior geometry also failed: {exc!r}"
    _log_geometry(flow, "Cache rolled back")
    return "rejected", f"rebuild failed and was rolled back: {reason}"


def _log_geometry(flow: TextExecution, event: str) -> None:
    engine = flow.engine
    parts = [f"shared runtime {mem_GB(engine.runtime.total_bytes)}"]
    moe = engine.moe_offload_cache
    if moe is not None:
        parts.append(f"MoE cache {moe.cache_size}/{moe.num_layers * moe.num_experts}"
                     f" ({mem_GB(moe.resident_bytes)})")
    logger.info_rank0(f"{event}: " + ", ".join(parts))
