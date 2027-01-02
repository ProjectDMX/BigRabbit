"""Runtime metrics for /v1/stats. The FrontendManager owns one StatsTracker and feeds it
every UserReply (the single chokepoint in listen()). kv/mamba/vram keep their last-known-value
semantics like ShellStats; throughput uses an independent sliding-window rate (NOT cumulative
average like tok_s), so idle polls decay to zero by wall clock."""

from __future__ import annotations

import time
from collections import deque
from typing import Any

from bigrabbit.metrics_report import ENGINE_COUNTERS, engine_delta, phase_rates, shared_pool


class StatsTracker:
    def __init__(self, window_s: float = 5.0) -> None:
        self.window_s = window_s
        self._decode = deque()
        self._input = deque()
        self._prefill = deque()
        self._engine = deque()  # (engine sample time, counter growth since the previous one)
        self.engine = None  # the scheduler's latest engine counters; None until the first
        self._inflight: set[int] = set()
        self.running_uids: set[int] = set()
        self._requests: dict[int, Any] = {}
        self.prompt_tokens_total = 0
        self.cached_prompt_tokens_total = 0
        self.prefill_tokens_total = 0
        self.completion_tokens_total = 0
        self.kv_used_pages = 0
        self.kv_total_pages = 0
        self.mamba_used_slots = 0
        self.mamba_total_slots = 0
        self.swa_used_tokens = 0
        self.swa_total_tokens = 0
        self.vram_bytes = 0
        # ReplaySSM counters as of the latest generation reply (GdnReplay.counts).
        self.gdn_replayssm = dict.fromkeys(("ar_tokens", "draft_tokens", "verify_tokens",
                                            "flushes", "flushed_records", "snapshot_exports"), 0)
        self.gdn_replayssm.update(flush_gpu_ms=0.0, export_gpu_ms=0.0)
        self.prefix_cache = None  # scheduler CacheManager.status() as of the latest reply
        # Memory-relief events (pause / restore / recompute) as the terminal engine
        # reports counted them per request, cumulative for the process lifetime — the
        # engine's OOM-relief signal for /metrics. Fed from the same UserReply
        # .engine_record the request ring summarizes per request; no new collection.
        self.recovery_events = dict.fromkeys(("paused", "restored", "recompute"), 0)
        self.resources = None  # Engine.resource_status() as of the latest reply
        self.scheduling = None  # the wave policy's counters as of the latest report
        self.cuda_graph = {"enabled": False, "target_decode": 0, "draft": 0, "verify": 0,
                           "speculative_eager": {"draft": 0, "verify": 0, "verify_range": 0},
                           "replay_shapes": [], "capture_seconds": 0.0, "extra_reserved_bytes": 0}
        self.speculative = {"draft_tokens": 0, "accepted_draft_tokens": 0, "verify_steps": 0,
                            "verify_rounds": {"inwave": 0, "outwave": 0},
                            "verify_requests": {"inwave": 0, "outwave": 0},
                            "fallback_requests": {}}

    @property
    def active(self) -> int:
        return len(self._inflight)

    @property
    def running(self) -> int:
        return len(self.running_uids & self._inflight)

    @property
    def inflight_uids(self) -> tuple[int, ...]:
        """Stable snapshot used by prepare-stop to abort every still-admitted request."""
        return tuple(sorted(self._inflight))

    def on_new_user(self, uid: int, request: Any = None) -> None:
        self._inflight.add(uid)
        if request is not None:
            self._requests[uid] = request
            request.submitted = True
            request.open_uids.add(uid)

    def on_abort(self, uid: int) -> None:
        if request := self._requests.get(uid):
            request.cancelled = True

    def on_failure(self, uid: int) -> None:
        if (request := self._requests.get(uid)) and not request.closed:
            request.record.outcome = "failed"

    def observe(self, reply: Any, now: float | None = None) -> None:
        t = time.monotonic() if now is None else now
        if getattr(reply, "cuda_graph", None) is not None:
            self.cuda_graph = reply.cuda_graph
        if getattr(reply, "resources", None) is not None:
            self.resources = reply.resources
        if getattr(reply, "speculative", None) is not None:
            self.speculative.update(reply.speculative)
        if getattr(reply, "gdn_replayssm", None) is not None:
            self.gdn_replayssm = reply.gdn_replayssm
        if getattr(reply, "prefix_cache", None) is not None:
            self.prefix_cache = reply.prefix_cache
        if getattr(reply, "scheduling", None) is not None:
            self.scheduling = reply.scheduling
        request = self._requests.get(reply.uid)
        if request is not None:
            request.observe(reply, t)
        if getattr(reply, "completion_tokens_delta", 0) > 0:
            self._add(self._decode, t, reply.completion_tokens_delta)
            self.completion_tokens_total += reply.completion_tokens_delta
        if getattr(reply, "prompt_tokens_delta", 0) > 0:
            self._add(self._input, t, reply.prompt_tokens_delta)
            self.cached_prompt_tokens_total += reply.cached_tokens
            self.prompt_tokens_total += reply.prompt_tokens_delta
        if getattr(reply, "kv_total_pages", 0) > 0:  # ignore 0/0 (prompt reply, owned-KV)
            self.kv_used_pages = reply.kv_used_pages
            self.kv_total_pages = reply.kv_total_pages
        if getattr(reply, "mamba_total_slots", 0) > 0:  # hybrid (GDN) only
            self.mamba_used_slots = reply.mamba_used_slots
            self.mamba_total_slots = reply.mamba_total_slots
        if getattr(reply, "swa_total_tokens", 0) > 0:  # SWA (window pool) only
            self.swa_used_tokens = reply.swa_used_tokens
            self.swa_total_tokens = reply.swa_total_tokens
        if getattr(reply, "gpu_mem_bytes", 0) > 0:
            self.vram_bytes = reply.gpu_mem_bytes
        if (engine_record := getattr(reply, "engine_record", None)) is not None:
            # The terminal reply carries the request's engine record; its pause/restore/
            # recompute counts are the memory-relief events (see recovery_events).
            for key in self.recovery_events:
                value = engine_record.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    self.recovery_events[key] += value
        if getattr(reply, "finished", False):
            self._inflight.discard(reply.uid)
            self.running_uids.discard(reply.uid)
            self._requests.pop(reply.uid, None)

    def observe_prefill(self, tokens: int, now: float | None = None) -> None:
        if tokens:
            self.prefill_tokens_total += tokens
            self._add(self._prefill, time.monotonic() if now is None else now, tokens)

    def observe_engine(self, engine: dict) -> None:
        self._add(self._engine, engine["sample_time_s"], engine_delta(engine, self.engine))
        self.engine = engine

    def engine_window(self, now: float) -> dict:
        """Engine counter growth reported in the trailing window."""
        self._trim(self._engine, now)
        return {k: sum(delta[k] for _t, delta in self._engine) for k in ENGINE_COUNTERS}

    def _add(self, window, now: float, tokens) -> None:
        window.append((now, tokens))
        self._trim(window, now)

    def _trim(self, window, now: float) -> None:
        while window and window[0][0] <= now - self.window_s:
            window.popleft()

    def _rate(self, window, now: float | None) -> float:
        self._trim(window, time.monotonic() if now is None else now)
        return sum(n for _ts, n in window) / self.window_s

    def prefill_tps(self, now: float | None = None) -> float:
        return self._rate(self._input, now)

    def decode_tps(self, now: float | None = None) -> float:
        return self._rate(self._decode, now)

    def prefill_compute_tps(self, now: float | None = None) -> float:
        return self._rate(self._prefill, now)


def _runtime_limits(state: Any) -> dict:
    stats = getattr(state, "stats", None)
    return ((stats.prefix_cache if stats is not None else None) or {}).get("runtime") or {}


def input_modalities(state: Any) -> list[str]:
    if getattr(state.config, "supports_images", False) and _runtime_limits(state).get("image_token_limit") != 0:
        return ["text", "image"]
    return ["text"]


def enforced_context(state: Any) -> int:
    """The longest request the engine accepts: the configured maximum, or less when the shared
    runtime cannot hold it (the engine then logs "The GPU holds a N-token context")."""
    return _runtime_limits(state).get("context_tokens") or state.config.max_seq_len


def derive_model_card(state: Any) -> dict:
    """attn enum + moe bool from the model config, ctx as the engine enforces it."""
    config = state.config
    mc = config.model_config
    if getattr(mc, "has_linear_attention", False):
        attn = "hybrid_linear"
    elif getattr(mc, "has_swa_attention", False):
        attn = "hybrid_swa"
    else:
        attn = "mha"
    return {
        "id": config.served_model_name,
        "ctx": enforced_context(state),
        "input_modalities": input_modalities(state),
        "attn": attn,
        "moe": bool(getattr(mc, "is_moe", False)),
    }


def _swa_page_size(config: Any) -> int:
    """The window pool's own page unit: P (window_size) for DSV4, 1 token for radix-SWA.
    Mirrors compute_cache_pools' swa_page_size."""
    mc = getattr(config, "model_config", None)
    group = mc.dsv4_group() if mc is not None else None
    return group.sliding_window if group is not None else 1


def build_stats(state: Any, p95_ms: int, ttft_mean_ms: int) -> dict:
    """Full /v1/stats doc. throughput is 0 when idle; kv/mamba/swa are null
    when their total is 0 (owned-KV / non-hybrid / non-SWA). kv and swa share one shape:
    pages + the pool's own page_size (tokens = pages x page_size). gpus: one
    {index, name, uuid, total_bytes} entry per TP rank, and ranks one rank_status entry
    per TP rank as of the last idle, wave open, TP1 rebuild or readiness (vram_bytes stays
    rank 0's live figure), both [] until the readiness metadata arrives."""
    from .request_ring import request_latencies, request_outcomes

    tr: StatsTracker = state.stats
    config = state.config
    ready_at = getattr(state, "ready_at", None)
    sample_time = time.monotonic()
    engine = tr.engine
    window = tr.engine_window(sample_time)
    uptime_s = max(0, int(sample_time - ready_at)) if ready_at is not None else 0
    pools = getattr(state, "cache_pools", None) or {}
    kv = (
        {"used_pages": tr.kv_used_pages, "total_pages": tr.kv_total_pages,
         "page_size": pools.get("page_size") or getattr(config, "page_size", 1)}
        if tr.kv_total_pages > 0 else None
    )
    mamba = (
        {"used_slots": tr.mamba_used_slots, "total_slots": tr.mamba_total_slots}
        if tr.mamba_total_slots > 0 else None
    )
    sps = _swa_page_size(config)
    # SD fields describe what the worker resolved, never this process's unresolved request.
    execution = getattr(state, "execution", None) or {
        "requested": {name: getattr(config, name, None) for name in (
            "batching_policy", "speculative_num_steps", "speculative_draft_model_path",
            "speculative_phase")},
        "effective": None,
        "fallback_reasons": [],
    }
    steps = (execution["effective"] or {}).get("speculative_num_steps") or 0
    swa = (
        {"used_pages": tr.swa_used_tokens // sps, "total_pages": tr.swa_total_tokens // sps,
         "page_size": sps}
        if tr.swa_total_tokens > 0 else None
    )
    return {
        "instance_id": getattr(state, "instance_id", None),
        "safety": getattr(state, "safety", None),
        "sample_time_s": sample_time,
        "model": derive_model_card(state),
        "uptime_s": uptime_s,
        "kv": kv,
        "mamba": mamba,
        "swa": swa,
        "vram_bytes": tr.vram_bytes,
        "shared_pool": shared_pool(tr.prefix_cache),
        "gpus": list(getattr(state, "gpus", None) or []),
        "ranks": list(getattr(state, "ranks", None) or []),
        "cuda_graph": tr.cuda_graph,
        "gdn_replayssm": {
            "active": bool((getattr(state, "gdn_geometry", None) or {}).get("active")),
            **tr.gdn_replayssm,
        },
        # Ready and rebuild publish resources with execution; replies refresh them after.
        "execution": {**execution, "resources": tr.resources or execution.get("resources")},
        "speculative": {
            "enabled": bool(steps),
            "max_draft_steps": steps,
            "draft_length_histogram": [0] * (steps + 1),
            **tr.speculative,
        },
        "scheduling": tr.scheduling,
        "engine": engine and {**engine, "sample_age_s": sample_time - engine["sample_time_s"]},
        "throughput": {
            "window_s": tr.window_s,
            **phase_rates(window),
            "engine_output_tps": round(window["output_tokens"] / tr.window_s, 1) if engine else None,
            "engine_counts": window,
            "prefill_tps": round(tr.prefill_tps(sample_time), 1),
            "decode_tps": round(tr.decode_tps(sample_time), 1),
            "prefill_compute_tps": round(tr.prefill_compute_tps(sample_time), 1),
        },
        "latency": request_latencies(),
        "requests": {
            "active": tr.active,
            "running": tr.running,
            "queued": tr.active - tr.running,
            **request_outcomes(),
            "p95_ms": p95_ms,
            "ttft_mean_ms": ttft_mean_ms,
            "prompt_tokens_total": tr.prompt_tokens_total,
            "cached_prompt_tokens_total": tr.cached_prompt_tokens_total,
            "prefill_tokens_total": tr.prefill_tokens_total,
            "completion_tokens_total": tr.completion_tokens_total,
            "engine_output_tokens_total": engine["output_tokens_total"] if engine else None,
        },
    }
