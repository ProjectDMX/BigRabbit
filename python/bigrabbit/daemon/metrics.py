"""The engine's OWN footprint. Boundary: only the serve tree's RAM/VRAM — system-wide host
telemetry is not this daemon's job.

RAM = summed PSS across the serve process group (shared pages counted once, the honest number).
VRAM = per-process GPU memory for those pids, via NVML, else parsed from ``nvidia-smi``
(another PID namespace), else 0. All best-effort and off the event loop — a missing GPU or
absent NVML returns 0, never an error."""

from __future__ import annotations

import subprocess
import threading
import time
from typing import Callable

import pynvml

from bigrabbit import nvml

from . import osproc


def engine_footprint(pid: int | None) -> dict:
    if pid is None:
        return {"ramBytes": 0, "vramBytes": 0, "pids": []}
    pids = osproc.tree_pids(pid)
    ram = sum(osproc.read_pss_bytes(p) for p in pids)
    vram = vram_bytes_for_pids(pids)
    return {"ramBytes": ram, "vramBytes": vram, "pids": pids}


class FootprintCache:
    """Single-flight + short-TTL cache over ``engine_footprint``. Clients poll metrics frequently
    and an NVML/nvidia-smi probe can take seconds on a busy GPU; without this, every poll pays
    that cost and can back up the proxy executor. Concurrent callers within the TTL collapse to
    one probe."""

    def __init__(self, *, ttl_s: float = 2.0, now: Callable[[], float] = time.monotonic) -> None:
        self._ttl = ttl_s
        self._now = now
        self._lock = threading.Lock()
        self._cache: dict[int | None, tuple[float, dict]] = {}

    def get(self, pid: int | None) -> dict:
        with self._lock:
            hit = self._cache.get(pid)
            if hit is not None and (self._now() - hit[0]) < self._ttl:
                return hit[1]
            val = engine_footprint(pid)
            self._cache[pid] = (self._now(), val)
            return val


def vram_bytes_for_pids(pids: list[int]) -> int:
    want = set(pids)
    if not want:
        return 0
    usage = _nvml_process_vram()
    if usage is None:
        usage = _smi_process_vram()
    if not usage:
        return 0
    return sum(nbytes for p, nbytes in usage.items() if p in want)


def _nvml_process_vram() -> dict[int, int] | None:
    """PID -> device bytes summed over every GPU; None when NVML lists nothing, so the
    nvidia-smi fallback still runs."""
    out: dict[int, int] = {}
    for index in range(nvml.read(pynvml.nvmlDeviceGetCount) or 0):
        handle = nvml.read(pynvml.nvmlDeviceGetHandleByIndex, index)
        for pid, used in nvml.process_memory(handle).items():
            out[pid] = out.get(pid, 0) + used
    return out or None


def _smi_process_vram() -> dict[int, int]:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if out.returncode != 0:
        return {}
    usage: dict[int, int] = {}
    for line in out.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        usage[int(parts[0])] = usage.get(int(parts[0]), 0) + int(parts[1]) * 1024 * 1024  # MiB
    return usage
