"""Read-only control-plane endpoints consumed by the desktop app: /health (lifecycle),
/v1/stats (runtime metrics, Task 6), /v1/requests (request log ring, Task 5).

All handlers read a shared FrontendManager snapshot via ``get_state``; nothing here touches
the scheduler or blocks. Registered on the app alongside the OpenAI/Anthropic/Responses routes.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from fastapi import FastAPI, HTTPException


def require_instance(state: Any, expected: str | None) -> None:
    """Clients that pin this process must reconnect after a server replacement."""
    if expected is not None and expected != state.instance_id:
        raise HTTPException(
            status_code=409,
            detail={"code": "instance_changed", "message": "The server changed. Reconnect before continuing."},
            headers={"X-BigRabbit-Error": "instance_changed"},
        )


def build_health(state: Any, version: str) -> dict:
    """Full-lifecycle health doc: loading -> ok -> error."""
    instance_id = getattr(state, "instance_id", None)
    fatal = getattr(state, "fatal_error", None)
    if fatal:
        doc = {"status": "error", "message": fatal, "instance_id": instance_id}
        # The classified death (G-a): category / retryable / context-poisoning beside the
        # raw message, so a client or operator can tell an OOM death from a device-side
        # assert without re-parsing prose. Absent on builds/paths that never classified.
        record = getattr(state, "failure_record", None)
        if record is not None:
            doc["failure"] = record.to_log_dict()
        return doc

    mstate = getattr(state, "maintenance_state", "serving")
    config = getattr(state, "config", None)
    model = getattr(config, "served_model_name", None)

    if mstate == "loading":
        lp = getattr(state, "load_progress", None)
        return {
            "status": "loading",
            "phase": lp.phase if lp is not None else "other",
            "progress": {
                "done_bytes": lp.done_bytes if lp is not None else 0,
                "total_bytes": lp.total_bytes if lp is not None else 0,
                **({"label": lp.desc} if getattr(lp, "total_bytes", 0) else {}),
                **({"step": lp.step} if getattr(lp, "step", None) else {}),
            },
            # Worker acks ready N/M (G12 G-c): the same counts the 503 gate's loading
            # snapshot carries, so a client polling /health and one that got a gate 503
            # see one truth about how far the load has got.
            **({"workers_ready": lp.ready, "workers_expected": lp.expected}
               if lp is not None and getattr(lp, "expected", 0) else {}),
            "model": model,
            "instance_id": instance_id,
        }

    ready_at = getattr(state, "ready_at", None)
    uptime_s = max(0, int(time.monotonic() - ready_at)) if ready_at is not None else 0
    execution = getattr(state, "execution", None) or {}
    warnings = [f["detail"] for f in execution.get("fallback_reasons", ()) if f["reason"] == "drafter_unavailable"]
    return {
        "status": "ok",
        "model": model,
        "instance_id": instance_id,
        "uptime_s": uptime_s,
        **({"warnings": warnings} if warnings else {}),
        "maintenance": mstate,
        "version": version,
    }


def register_control_routes(
    app: FastAPI,
    get_state: Callable[[], Any],
    get_model_sampling: Callable[[], dict] | None = None,
) -> None:
    @app.get("/health")
    async def health():
        return build_health(get_state(), app.version)

    from . import request_ring

    @app.get("/v1/requests")
    async def list_requests(since: int = 0, limit: int = 100):
        limit = max(1, min(limit, 512))
        entries, next_cursor = request_ring.requests_since(since, limit)
        return {"instance_id": getattr(get_state(), "instance_id", None),
                "entries": entries, "next_cursor": next_cursor}

    from .telemetry import Telemetry

    telemetry = Telemetry(
        lambda: [gpu["uuid"] for gpu in getattr(get_state(), "gpus", None) or []],
        lambda: [p.pid for p in getattr(get_state(), "backend_processes", None) or []])

    @app.get("/v1/telemetry")
    async def hardware():
        return await asyncio.to_thread(telemetry.sample)

    from .stats import build_stats

    @app.get("/v1/stats")
    async def stats():
        doc = build_stats(
            get_state(), request_ring.requests_p95_ms(), request_ring.requests_ttft_mean_ms()
        )
        # Surface the model's recommended sampling (from its generation_config.json / GGUF
        # metadata) so clients can seed their sampling controls per-model instead of guessing.
        if get_model_sampling is not None:
            doc["model"]["sampling"] = get_model_sampling() or {}
        return doc
