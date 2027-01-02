"""GET /metrics in the Prometheus text exposition format (0.0.4).

The data is not new: every number here is already collected in this process —
the request-metrics ring (counts, outcomes, latencies), the StatsTracker (token
totals, running/waiting, KV pages, prefix-cache status, the engine's memory
relief events) — and the request ring / stats endpoints expose it as JSON.
This module is the export: the same facts rendered as ``# HELP`` / ``# TYPE``
families a Prometheus scrape (or any text-format parser) can read.

Naming follows the usual conventions (snake_case, counters suffixed ``_total``,
gauges unsuffixed) under a ``bigrabbit_`` prefix, so it never collides with
the ``vllm:`` / ``strata:`` families a sibling server exports. Every sample
carries a ``model_name`` label (the served model), matching the convention of
exporting one model's numbers per server process.

Auth: the endpoint follows the server's API-key configuration — open when no
key is configured, key-required otherwise (metrics are operational data and
must not be readable anonymously once a key exists). The decision logic below
mirrors the server's auth convention (``Authorization: Bearer <key>`` wins,
``x-api-key`` is the fallback, constant-time comparison); it lives here, stdlib
only, so the mirror test can exercise it under a bare ``python3`` and the route
layer (``api_server.py``) just wires the decision into the response.

Everything in this module is pure and dependency-free (stdlib only): the
collector reads the live state duck-typed, the renderer formats families, and
the auth gate decides one request. No FastAPI, no torch.
"""

from __future__ import annotations

import hmac
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, NamedTuple

# The exposition version Prometheus and OpenMetrics parsers agree on.
CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

# Latency families are summaries over the request ring's window (the ring keeps
# the most recent records; quantiles are over that window, not all-time).
_SUMMARY_QUANTILES = ("0.5", "0.95", "0.99")


class AuthDecision(NamedTuple):
    """One scrape's auth outcome. ``allow`` is the gate; ``code`` is
    machine-readable (``disabled``/``authorized``/``missing_key``/
    ``invalid_key``); ``message`` never mentions which keys exist."""

    allow: bool
    code: str
    message: str


_MISSING_MESSAGE = (
    "Missing API key. Send 'Authorization: Bearer <key>' or the 'x-api-key' header."
)
_INVALID_MESSAGE = "Invalid API key."


def extract_api_key(headers: dict) -> str | None:
    """The key a request presents, or ``None``.

    ``Authorization: Bearer <key>`` wins; ``x-api-key`` is the fallback.
    Header names and the Bearer scheme are matched case-insensitively. A bare
    ``Bearer`` or an empty value counts as absent."""
    lowered = {str(name).lower(): value for name, value in headers.items()}
    parts = lowered.get("authorization", "").split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
        return parts[1].strip()
    return lowered.get("x-api-key", "").strip() or None


def check_metrics_auth(headers: dict, api_keys: Iterable[str]) -> AuthDecision:
    """Decide one scrape against the configured keys.

    No keys configured means the endpoint is open (``disabled``): auth off is
    byte-for-byte the old behaviour. With keys, the presented key must match
    one; the comparison is constant-time and every key is compared whatever
    the outcome, so neither validity nor which key matched is recoverable from
    response timing. A key stored as text may have been sent as UTF-8 or
    latin-1 bytes; both encodings are tried."""
    keys: list[str] = []
    for item in api_keys or ():
        for part in str(item).split(","):  # a value may hold several comma-separated keys
            part = part.strip()
            if part and part not in keys:
                keys.append(part)
    if not keys:
        return AuthDecision(True, "disabled", "")
    presented = extract_api_key(headers)
    if presented is None:
        return AuthDecision(False, "missing_key", _MISSING_MESSAGE)
    raw = presented.encode("latin-1", "replace")
    matched = False
    for key in keys:
        matched |= hmac.compare_digest(raw, key.encode("utf-8"))
        try:
            matched |= hmac.compare_digest(raw, key.encode("latin-1"))
        except UnicodeEncodeError:
            pass
    if matched:
        return AuthDecision(True, "authorized", "")
    return AuthDecision(False, "invalid_key", _INVALID_MESSAGE)


# ------------------------------------------------------------------ exposition


@dataclass
class Family:
    """One metric family: its name, type, help text and samples. A family with
    no samples is dropped by :func:`render` (an empty family tells a scraper
    nothing and some strict parsers reject it)."""

    name: str
    kind: str  # "counter" | "gauge" | "summary"
    help: str
    samples: list = field(default_factory=list)  # [(labels tuple, value), ...]


def _escape_help(text: str) -> str:
    """HELP text escapes backslash and newline (quotes are literal there)."""
    return str(text).replace("\\", "\\\\").replace("\n", "\\n")


def _escape_label(text: str) -> str:
    """Label values escape backslash, double quote and newline."""
    return str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_value(value: Any) -> str | None:
    """The exposition text for one value, or ``None`` when it is not one:
    bools, strings and NaN/Inf are not samples (a missing reading exports no
    sample rather than a fabricated number)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return repr(round(value, 6))
    return str(int(value))


def _format_labels(labels: tuple) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{name}="{_escape_label(value)}"' for name, value in labels)
    return "{" + inner + "}"


def render(families: Iterable[Family]) -> str:
    """The text for one scrape: one HELP/TYPE pair per family before its
    samples, families without samples omitted."""
    out: list[str] = []
    for fam in families:
        rows = []
        for labels, value in fam.samples:
            text = _format_value(value)
            if text is not None:  # a missing reading exports no sample
                rows.append(f"{fam.name}{_format_labels(labels)} {text}")
        if not rows:
            continue
        out.append(f"# HELP {fam.name} {_escape_help(fam.help)}")
        out.append(f"# TYPE {fam.name} {fam.kind}")
        out.extend(rows)
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ collection


def _num(value: Any) -> float | int | None:
    """A number the tracker holds, or None (bools excluded: True is not 1 here)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def collect_metrics(state: Any, ring: Any) -> list[Family]:
    """One scrape's families, read from what the server already collects:

    * ``ring`` — the request-ring module (counts, outcome tallies, latency window)
    * ``state.stats`` — the StatsTracker (token totals, running/waiting, KV
      pages, prefix-cache status incl. the host tier, engine relief events)
    * ``state`` lifecycle fields (``ready_at``, ``config.served_model_name``)

    Duck-typed throughout: every reader tolerates a missing attribute (the
    server is still loading) by exporting no sample for that family."""
    families: list[Family] = []
    tr = getattr(state, "stats", None)
    config = getattr(state, "config", None)
    model = str(getattr(config, "served_model_name", None) or "bigrabbit")
    lab = (("model_name", model),)

    def counter(name: str, help_: str, value: Any, labels: tuple = ()) -> None:
        families.append(Family(name, "counter", help_, [(labels, value)]))

    def gauge(name: str, help_: str, value: Any, labels: tuple = ()) -> None:
        families.append(Family(name, "gauge", help_, [(labels, value)]))

    # -- requests: counts and outcomes (all-time, since the process started)
    outcomes = {}
    try:
        outcomes = dict(ring.request_outcomes() or {})
    except Exception:  # noqa: BLE001 -- a ring that cannot answer exports nothing
        outcomes = {}
    if outcomes.get("completed") is not None:
        counter("bigrabbit_requests_completed_total",
                "Generation requests recorded since the server started.",
                outcomes["completed"], lab)
    outcome_samples = [((*lab, ("outcome", outcome)), outcomes[outcome])
                       for outcome in ("successful", "rejected", "failed", "cancelled")
                       if outcomes.get(outcome) is not None]
    if outcome_samples:
        families.append(Family("bigrabbit_requests_total", "counter",
                               "Generation requests by outcome.", outcome_samples))

    # -- tokens: prompt / generated / prefix-cache (cumulative)
    prompt_tokens = _num(getattr(tr, "prompt_tokens_total", None)) if tr is not None else None
    completion_tokens = _num(getattr(tr, "completion_tokens_total", None)) if tr is not None else None
    cached_tokens = _num(getattr(tr, "cached_prompt_tokens_total", None)) if tr is not None else None
    if prompt_tokens is not None:
        counter("bigrabbit_prompt_tokens_total", "Prompt tokens seen across requests.",
                prompt_tokens, lab)
        # vLLM's convention: a prefix-cache query is a prompt token looked up.
        counter("bigrabbit_prefix_cache_queries_total",
                "Prompt tokens looked up in the prefix cache.", prompt_tokens, lab)
    if completion_tokens is not None:
        counter("bigrabbit_generation_tokens_total", "Tokens generated across requests.",
                completion_tokens, lab)
    if cached_tokens is not None:
        counter("bigrabbit_prefix_cache_hits_total",
                "Prompt tokens the prefix cache already held.", cached_tokens, lab)
        if prompt_tokens:
            gauge("bigrabbit_prefix_cache_hit_ratio",
                  "Share of prompt tokens the prefix cache already held (hits / queries).",
                  round(cached_tokens / prompt_tokens, 4), lab)

    # -- queue depth and KV occupancy (gauges, last-known values)
    if tr is not None:
        running = _num(getattr(tr, "running", None))
        active = _num(getattr(tr, "active", None))
        if running is not None:
            gauge("bigrabbit_requests_running", "Requests generating or reading now.",
                  running, lab)
        if running is not None and active is not None:
            gauge("bigrabbit_requests_waiting",
                  "Admitted requests waiting for their turn.", max(0, active - running), lab)
        kv_used = _num(getattr(tr, "kv_used_pages", None))
        kv_total = _num(getattr(tr, "kv_total_pages", None))
        if kv_used is not None and kv_total:
            gauge("bigrabbit_kv_cache_usage_perc",
                  "The fixed KV pool's occupancy (1 = full). Absent for a shared runtime.",
                  round(kv_used / kv_total, 4), lab)

        # -- memory-relief events (the engine's OOM relief, per the terminal reports)
        recovery = getattr(tr, "recovery_events", None) or {}
        for key, name, help_ in (
                ("paused", "bigrabbit_engine_pause_events_total",
                 "Requests the engine paused to relieve memory pressure."),
                ("restored", "bigrabbit_engine_restore_events_total",
                 "Paused requests restored from the host tier."),
                ("recompute", "bigrabbit_engine_recompute_events_total",
                 "Requests recomputed after their KV was evicted.")):
            value = _num(recovery.get(key))
            if value is not None:
                counter(name, help_, value, lab)

        # -- host KV tier and the shared GPU runtime (prefix-cache status)
        prefix_cache = getattr(tr, "prefix_cache", None) or {}
        host_used = _num(prefix_cache.get("host_used_bytes"))
        host_budget = _num(prefix_cache.get("host_budget_bytes"))
        if host_used is not None:
            gauge("bigrabbit_host_kv_used_bytes", "Host (CPU RAM) KV tier bytes in use.",
                  host_used, lab)
        if host_budget:
            gauge("bigrabbit_host_kv_budget_bytes", "Host (CPU RAM) KV tier budget.",
                  host_budget, lab)
        if "host_evicted_bytes" in prefix_cache:
            counter("bigrabbit_host_kv_evicted_bytes_total",
                    "Cumulative host KV bytes eviction has reclaimed.",
                    prefix_cache["host_evicted_bytes"], lab)
        runtime = prefix_cache.get("runtime") or {}
        used = _num(runtime.get("used_bytes"))
        budget = _num(runtime.get("budget_bytes"))
        if used is not None and budget:
            gauge("bigrabbit_shared_pool_usage_perc",
                  "The shared GPU runtime's occupancy (used / budget).",
                  round(used / budget, 4), lab)

    # -- uptime (lifecycle: 0 while loading, wall of monotonic time since ready)
    ready_at = getattr(state, "ready_at", None)
    if ready_at is not None:
        gauge("bigrabbit_uptime_seconds", "Seconds since the server became ready.",
              max(0, int(time.monotonic() - ready_at)), lab)

    # -- latency summaries over the ring's window (quantiles, not histograms:
    # the ring stores finished-request timings, not buckets)
    try:
        latencies = dict(ring.request_latencies() or {})
    except Exception:  # noqa: BLE001 -- a ring that cannot answer exports nothing
        latencies = {}
    for name, key, help_ in (
            ("bigrabbit_request_duration_milliseconds", "e2e_ms",
             "Request duration over the recent request window (the ring's last records)."),
            ("bigrabbit_time_to_first_token_milliseconds", "ttft_ms",
             "Time to the first token over the recent request window.")):
        summary = latencies.get(key) or {}
        count = summary.get("count")
        if not count:
            continue
        samples = [((*lab, ("quantile", q)), summary[f"p{int(float(q) * 100)}"])
                   for q in _SUMMARY_QUANTILES if summary.get(f"p{int(float(q) * 100)}") is not None]
        samples.append((lab, count))  # the summary's observation count
        families.append(Family(name, "summary", help_, samples))
    return families