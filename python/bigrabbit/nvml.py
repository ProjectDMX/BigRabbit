"""NVML readings, with one NVML session per process: nvmlInit on every call costs seconds on a
busy GPU."""

from __future__ import annotations

import functools

import pynvml


@functools.cache
def _ready() -> bool:
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return False
    return True


def read(query, *args):
    """``query(*args)``; None without a working driver or when the device does not report it."""
    if not _ready():
        return None
    try:
        return query(*args)
    except pynvml.NVMLError:
        return None


def process_memory(handle) -> dict[int, int]:
    """PID -> device bytes of the compute processes on one device; {} when unreadable."""
    processes = read(pynvml.nvmlDeviceGetComputeRunningProcesses, handle) if handle else None
    return {p.pid: p.usedGpuMemory for p in processes or () if p.usedGpuMemory}
