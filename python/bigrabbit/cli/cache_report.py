"""Shared cache status for the shell and control CLI."""

from __future__ import annotations

from bigrabbit.metrics_report import shared_pool


def _int(source: dict, key: str) -> int:
    """Read an int out of a server document defensively: a missing key, a null, and a 0 all
    mean the same thing here -- "nothing to report" -- and none of them may raise."""
    try:
        return int((source or {}).get(key, 0) or 0)
    except (TypeError, ValueError):
        return 0


def format_percent(rate: float) -> str:
    percent = rate * 100
    if abs(percent - round(percent)) < 1e-9:
        return f"{percent:.0f}%"
    return f"{percent:.1f}%"


def format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1 << 30:
        return f"{num_bytes / (1 << 30):.1f} GiB"
    return f"{num_bytes / (1 << 20):.1f} MiB"


def pool_components(pool: dict) -> tuple[list[tuple[str, int]], int]:
    """Components holding at least 1% of the budget, largest first, and the rest's sum."""
    small = pool["budget_bytes"] / 100
    held = sorted(pool["components"].items(), key=lambda item: -item[1])
    return [(name, n) for name, n in held if n >= small], sum(n for _, n in held if n < small)


def format_shared_pool(pool: dict) -> list[str]:
    """Physical bytes by state, then held bytes by component (see pool_components) and the
    host tier."""
    large, other = pool_components(pool)
    parts = [f"{name} {format_bytes(n)}" for name, n in large]
    if other:
        parts.append(f"other {format_bytes(other)}")
    if pool["host_budget_bytes"]:
        parts.append(f"host {format_bytes(pool['host_used_bytes'])}"
                     f"/{format_bytes(pool['host_budget_bytes'])}")
    if pool.get("disk_budget_bytes"):
        parts.append(f"disk {format_bytes(pool.get('disk_used_bytes', 0))}"
                     f"/{format_bytes(pool['disk_budget_bytes'])}")
    return [f"shared held {format_bytes(pool['held_bytes'])}/{format_bytes(pool['budget_bytes'])}"
            f"  used {format_bytes(pool['used_bytes'])}  idle {format_bytes(pool['idle_bytes'])}"
            f"  free {format_bytes(pool['free_bytes'])}",
            "  ".join(parts)]


def cache_rate(cache_size: int, geometry: dict) -> float | None:
    """MoE residency: cached slots / the model's total routed experts (experts per layer x MoE
    layers, the same basis the engine sizes the cache against). None for a non-MoE model, or a
    server that reports no expert counts."""
    total = _int(geometry, "num_experts") * _int(geometry, "num_moe_layers")
    if total <= 0 or cache_size <= 0:
        return None
    return cache_size / total


def expert_slots(doc: dict) -> tuple[int, int]:
    """(slots, bytes) of resident experts in a /v1/cache/status document."""
    geometry = doc.get("geometry") or {}
    runtime = (doc.get("prefix_cache") or {}).get("runtime") or {}
    if "expert_owned_slots" in runtime:
        # Slots prefill activations borrow now are not the experts'.
        return (_int(runtime, "expert_owned_slots") + _int(runtime, "expert_lent_slots")
                - _int(runtime, "prefill_claimed_slots"),
                _int(runtime, "expert_owned_bytes") + _int(runtime, "expert_lent_bytes")
                - _int(runtime, "prefill_claimed_bytes"))
    ranks = doc.get("ranks") or []
    return (_int(geometry, "moe_cache_size"),
            _int(ranks[0], "expert_cache_bytes") if ranks else 0)


def format_cache_status(doc: dict, *, prefix: str = "cache: ") -> str:
    """Read physical usage from the shared runtime, independent of its address capacity."""
    geometry = doc.get("geometry") or {}
    runtime = (doc.get("prefix_cache") or {}).get("runtime") or {}
    total = _int(runtime, "budget_bytes") or _int(geometry, "runtime_cache_bytes")
    header = f"{prefix}state={doc.get('state', 'serving')}"
    if total:
        header += f", shared cache {format_bytes(total)}"
    lines = [header]
    pool = shared_pool(doc.get("prefix_cache"))
    if pool is not None:
        lines.extend("  " + line for line in format_shared_pool(pool))
    slots, held = expert_slots(doc)
    if slots:
        detail = f"  moe  {slots} slots ({geometry.get('moe_cache_policy') or 'lru'}"
        rate = cache_rate(slots, geometry)
        if rate is not None:
            detail += f", {format_percent(rate)}"
        detail += ")"
        if held:
            detail += f"  {format_bytes(held)}"
        bounds = (geometry.get("limits") or {}).get("moe_experts") or {}
        if bounds.get("max"):
            detail += f"  estimated range {bounds['min']}..{bounds['max']}"
        lines.append(detail)
    return "\n".join(lines)
