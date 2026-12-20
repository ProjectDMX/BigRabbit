"""Per-rank measurements and service metadata."""

import time

import torch

from bigrabbit.gpu_select import gpu_identity


def rank_status(engine, cache: dict) -> dict:
    """This TP rank's own device bytes by owner and what its dense weights run as, read from
    its engine without a collective. ``cache`` is this rank's ``CacheManager.status()``; its
    cache and expert banks live inside ``runtime_bytes`` under a shared runtime.
    Format-shared expert buffers remain outside it. ``weights_bytes``, ``expert_shared_bytes``,
    ``cuda_graph_bytes`` and ``precision`` are fixed at startup or rebuild; other bytes are live."""
    config = engine.config
    mc, rank, device = config.model_config, config.tp_info.rank, engine.device
    experts = engine.expert_geometry["ranks"][rank] if engine.expert_geometry else {}
    offload = engine.moe_offload_cache
    plan, source = mc.dense_precision, str(engine.dtype).removeprefix("torch.")

    def runs_as(scheme: str) -> str:
        return plan if plan != "source" else source if scheme == "none" else scheme

    gguf = mc.dense_quant == "gguf"  # the projections run in the types the GGUF stores

    return {
        "rank": rank,
        "sample_time_s": time.monotonic(),
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        # Free memory lost over loading, read as the TP minimum like every engine budget;
        # resident experts and drafters included.
        "weights_bytes": engine._weights_bytes,
        "vision_weight_bytes": getattr(engine, "vision_weight_bytes", 0),
        "expert_cache_bytes": offload.resident_bytes if offload is not None else 0,
        "expert_shared_bytes": experts["shared_device_bytes"] if offload is not None else 0,
        "cache_bytes": {c["name"]: c["device_allocated_bytes"] for c in cache["components"]},
        "runtime_bytes": engine.runtime.total_bytes if engine.runtime is not None else 0,
        # Free memory lost over capture, drafter graphs and native graph objects included; its
        # TP maximum is execution.resources.cuda_graph_device_bytes.
        "cuda_graph_bytes": engine._graph_local_bytes,
        "workspace_bytes": engine.expert_workspace_bytes + cache["transfer_device_bytes"],
        "precision": {
            "attention": "gguf" if gguf else runs_as(mc.attn_quant),
            "dense_mlp": runs_as(mc.dense_quant),
            "shared_experts": runs_as(mc.shared_expert_quant or mc.dense_quant),
            "lm_head": runs_as(mc.lm_head_quant),
        },
        "fp8_decode_gemv": engine.fp8_gemv_report(),
    }


class TextStatus:
    """Read live counters once per report. Only coordinated snapshots gather across ranks."""

    def __init__(self, engine, cache, results) -> None:
        self.engine = engine
        self.cache = cache
        self.results = results

    def mamba_slots(self) -> tuple[int, int] | None:
        # Shared pools report physical bytes. Their slot counts are virtual addresses.
        if not self.cache.state_cache or self.cache.page_units is not None:
            return None
        total = self.cache.linear_state_pool.num_slots - 1
        return total - self.cache.mamba_available_size, total

    def swa_tokens(self) -> tuple[int, int] | None:
        if not self.cache.swa_paged or self.cache.page_units is not None:
            return None
        total = self.cache.swa_capacity
        return total - self.cache.swa_available_size, total

    def shared_pool(self) -> tuple[int, int] | None:
        """The shared runtime's held and budget bytes from the latest published cache status
        (about once a second while the scheduler works), so no log line scans the pool; None
        for fixed pools."""
        runtime = self.cache.last_runtime
        return (runtime["held_bytes"], runtime["budget_bytes"]) if runtime is not None else None

    def gpu_bytes(self) -> int:
        device = self.engine.device
        return torch.cuda.memory_reserved(device) if device.type == "cuda" else 0

    def sample(self, decode: bool) -> dict:
        return dict(self.counters(decode), resources=self.engine.resource_status())

    def counters(self, decode: bool) -> dict:
        pool = self.engine.linear_state_pool
        replay = pool.replay if pool is not None else None
        decoder = self.results.batches.speculative
        return dict(
            cuda_graph=self.engine.graph_runner.stats_snapshot(),
            gdn_replayssm=replay.snapshot() if replay is not None else None,
            speculative=(decoder or self.results.windows).snapshot() if decode else None,
        )

    def engine_counters(self) -> dict:
        """Cumulative output and phase counters, host values only."""
        return dict(sample_time_s=time.monotonic(), **self.results.totals())

    def rank_snapshot(self) -> tuple[dict, dict]:
        """This rank's GPU identity and status, for the startup report."""
        return gpu_identity(self.engine.device.index), rank_status(self.engine, self.cache.status())

    def startup_snapshot(self) -> dict:
        from bigrabbit.kvcache.cache_status import compute_cache_status_meta

        meta = compute_cache_status_meta(self.engine)
        meta["execution"] = self.engine.execution_status()
        if self.results.batches.speculative is not None:
            meta["speculative"] = self.results.batches.speculative.snapshot()
        return meta

    def ranks(self, cache: dict) -> list:
        local = rank_status(self.engine, cache)
        size = self.engine.config.tp_info.size
        if size == 1:
            return [local]
        ranks = [None] * size
        torch.distributed.all_gather_object(ranks, local, group=self.engine.tp_cpu_group)
        return ranks

    def rebuilt(self, cache: dict) -> dict:
        from bigrabbit.kvcache.cache_status import (
            compute_cache_pools,
            compute_dflash_geometry,
            compute_gdn_state_geometry,
        )

        engine = self.engine
        return dict(
            pools=compute_cache_pools(engine),
            gdn_replayssm=compute_gdn_state_geometry(engine),
            dflash=compute_dflash_geometry(engine),
            prefix_cache=cache,
            execution=engine.execution_status(),
            experts=engine.expert_geometry,
            ranks=[rank_status(engine, cache)] if engine.config.tp_info.size == 1 else None,
        )
