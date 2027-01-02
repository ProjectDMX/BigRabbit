"""How much pinned host memory the host KV tier gets when the operator did not say.

Stdlib only on purpose: the sizing rule is a pure function of the machine's memory
figures, so it stays unit-testable without torch (see tests/mirror). ``prefix_store``
wraps these functions with the ``/proc`` reads and the TP-rank agreement.
"""
from __future__ import annotations

import os

GIB = 1 << 30

# One rule for every machine, applied to the host as a whole and then shared by the
# TP workers on it: a share of the memory that is free after the model is loaded,
# bounded by a share of the machine's RAM (co-located services keep their quarter)
# and by an absolute ceiling (the tier is one pinned allocation per worker at
# startup). The maintainer review of PR #32 asked to drop the old 64 GiB gate and
# the raise-only-vs-legacy floor: the formula below applies everywhere, small
# machines included.
ADAPTIVE_SHARE_OF_FREE_NUM = 2  # 40% of the memory free after loading
ADAPTIVE_SHARE_OF_FREE_DEN = 5
ADAPTIVE_SHARE_OF_TOTAL_DEN = 4  # never more than a quarter of the machine's RAM
ADAPTIVE_CAP_BYTES = 64 * GIB


def default_host_budget_bytes(available: int, total: int | None = None, workers: int = 1) -> int:
    """The auto host-tier budget for one worker, from the host's memory figures.

    The host-wide budget is ``min(40% of available, 25% of total, ADAPTIVE_CAP_BYTES)``
    -- ``total is None`` (MemTotal unreadable) drops the 25% term -- and host memory is
    shared by every TP worker on this host, so each worker gets ``host // workers``
    (integer division; a host budget below the worker count disables the tier per
    worker). ``workers`` defaults to 1; ``prefix_store`` passes the engine's TP size.
    An explicit ``--prefix-cache-host-gib`` never goes through here: it is used as
    given, per worker, and is not divided.
    """
    free_share = (max(available, 0) * ADAPTIVE_SHARE_OF_FREE_NUM) // ADAPTIVE_SHARE_OF_FREE_DEN
    terms = [free_share, ADAPTIVE_CAP_BYTES]
    if total is not None:
        terms.append(max(total, 0) // ADAPTIVE_SHARE_OF_TOTAL_DEN)
    host_budget = min(terms)
    return host_budget // max(workers, 1)


def clamp_to_cgroup_memory(available: int, total: int | None,
                           headroom: int | None, limit: int | None) -> tuple[int, int | None]:
    """Clamp the /proc/meminfo figures to this container's cgroup memory limit.

    Inside a memory-limited container /proc/meminfo reports the host's figures, but
    the process can only address the cgroup limit -- and the tier's budget becomes
    one pinned allocation at startup, so over-estimating fails the start. ``headroom``
    (``cgroup_mem_headroom``: limit minus current usage, floored at 0) bounds what is
    still allocatable and so caps the free term; ``limit`` (``cgroup_mem_limit``)
    bounds the addressable RAM the quarter-of-total term should use. Both are None
    outside a container (no limit file, unreadable or ``max``), which passes the
    figures through unchanged; a container limit only ever lowers them, never raises
    them, so a non-container host is bit-for-bit unaffected.
    """
    if headroom is not None:
        available = min(available, headroom)
    if limit is not None and total is not None:
        total = min(total, limit)
    return available, total


def explicit_host_budget_bytes(gib: float) -> int:
    """An explicit ``--prefix-cache-host-gib``, used as given and never clamped to
    the auto rule; EngineConfig rejects negative values when it validates."""
    return int(gib * GIB)


def validate_host_gib(value: float) -> None:
    """Reject a negative ``--prefix-cache-host-gib``; 0 disables the host tier."""
    if value < 0:
        raise ValueError(f"--prefix-cache-host-gib must be >= 0, got {value}")


def explicit_disk_budget_bytes(gib: float) -> int:
    """An explicit ``--prefix-cache-disk-gib`` in bytes; 0 disables the disk tier."""
    return int(gib * GIB)


def validate_disk_gib(value: float) -> None:
    """Reject a negative ``--prefix-cache-disk-gib``; 0 disables the disk tier."""
    if value < 0:
        raise ValueError(f"--prefix-cache-disk-gib must be >= 0, got {value}")


def validate_disk_min_tokens(value: int) -> None:
    """Reject a negative ``--prefix-cache-disk-min-tokens``."""
    if value < 0:
        raise ValueError(f"--prefix-cache-disk-min-tokens must be >= 0, got {value}")


def default_prefix_cache_disk_dir() -> str:
    """Default directory for persistent disk prefix cache when ``--prefix-cache-disk-dir`` is omitted."""
    env_dir = os.environ.get("BIGRABBIT_PREFIX_CACHE_DIR")
    if env_dir:
        return env_dir
    cache_home = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache_home, "bigrabbit", "prefix_cache")

