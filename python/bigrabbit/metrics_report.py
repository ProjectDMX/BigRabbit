"""Engine metric definitions shared by /v1/stats, br ctl, the shell and the scheduler log."""

from __future__ import annotations

ENGINE_COUNTERS = ("output_tokens", "wave_prefill_rows", "wave_seconds", "decode_tokens",
                   "rider_tokens", "decode_seconds")


def engine_delta(after: dict, before: dict | None) -> dict:
    """Counter growth between two engine snapshots (``before`` None: since start)."""
    return {k: after[f"{k}_total"] - (before[f"{k}_total"] if before else 0)
            for k in ENGINE_COUNTERS}


def ratio(count: float, seconds: float) -> float | None:
    return round(count / seconds, 1) if seconds > 0 else None


def phase_rates(delta: dict) -> dict:
    """Counts and times summed over one interval, then divided: a wave owns all of its time,
    riders add their tokens to decode at no decode time."""
    return {"wave_prefill_tps": ratio(delta["wave_prefill_rows"], delta["wave_seconds"]),
            "effective_decode_tps": ratio(delta["decode_tokens"] + delta["rider_tokens"],
                                          delta["decode_seconds"])}


def format_phase(delta: dict) -> str:
    rates = phase_rates(delta)
    return (f"Wave prefill {format_value(rates['wave_prefill_tps'])} "
            f"({delta['wave_prefill_rows']} / {delta['wave_seconds']:.2f}s)    "
            f"effective decode {format_value(rates['effective_decode_tps'])} "
            f"({delta['decode_tokens'] + delta['rider_tokens']} / {delta['decode_seconds']:.2f}s)")


def shared_pool(prefix_cache: dict | None) -> dict | None:
    """Physical bytes of the shared GPU runtime by state, and held bytes per component (regions
    grouped by the name before their first dot: ``experts.w13`` and ``experts.w2`` are
    ``experts``); None for fixed pools."""
    runtime = (prefix_cache or {}).get("runtime")
    if runtime is None:
        return None
    components: dict[str, int] = {}
    for name, region in runtime["components"].items():
        group = name.split(".")[0]
        components[group] = components.get(group, 0) + region["held_bytes"]
    return {**{key: runtime[key] for key in ("budget_bytes", "held_bytes", "used_bytes",
                                             "waste_bytes", "idle_bytes", "free_bytes")},
            "components": components,
            "host_used_bytes": prefix_cache["host_used_bytes"],
            "host_budget_bytes": prefix_cache["host_budget_bytes"],
            # Cumulative host bytes eviction reclaimed; absent in older status objects.
            "host_evicted_bytes": prefix_cache.get("host_evicted_bytes", 0),
            "disk_used_bytes": prefix_cache.get("disk_used_bytes", 0),
            "disk_budget_bytes": prefix_cache.get("disk_budget_bytes", 0),
            "disk_evicted_bytes": prefix_cache.get("disk_evicted_bytes", 0)}


def format_value(value, unit: str = "") -> str:
    if value is None:
        return "—"
    return f"{value:g}{unit}" if isinstance(value, float) else f"{value}{unit}"


def format_request(entry: dict) -> str:
    """One /v1/requests record on one line: counts, stage spans and engine events."""
    prompt, cached = entry.get("prompt_tokens") or 0, entry.get("cached_prompt_tokens") or 0
    hit = f" ({100 * cached / prompt:.2f}%)" if prompt else ""
    engine = entry.get("engine") or {}
    line = (f"request {entry.get('id') or entry.get('path')} {entry.get('outcome')} "
            f"status {format_value(entry.get('status'))}  input {prompt}  cached {cached}{hit}  "
            f"computed {format_value(engine.get('computed_tokens'))}  "
            f"output engine {format_value(engine.get('output_tokens'))} "
            f"released {entry.get('completion_tokens') or 0}  |  "
            f"prefill {format_value(entry.get('prefill_ms'), ' ms')} "
            f"{format_value(entry.get('prefill_compute_tps'))} computed tok/s  "
            f"decode {format_value(entry.get('decode_ms'), ' ms')} {format_value(entry.get('decode_tps'))} tok/s  |  "
            f"first engine {format_value(engine.get('first_token_ms'), ' ms')}  "
            f"first frontend {format_value(entry.get('ttft_ms'), ' ms')}  "
            f"total {format_value(entry.get('duration_ms'), ' ms')}")
    if engine:
        if engine["controller"] is not None:
            line += f"  |  {engine['controller']} target {engine['target']}"
        line += (f"  |  paused {engine['paused']} restored {engine['restored']} "
                 f"recompute {engine['recompute']}  graph {engine['graph_steps']} "
                 f"eager {engine['eager_steps']}")
        if engine["draft_tokens"]:
            line += f"  drafts accepted {engine['accepted_draft_tokens']}/{engine['draft_tokens']}"
    if entry.get("error"):
        line += f"  |  error {entry['error']}"
    return line
