"""Hardware readings for /v1/telemetry: the server's GPUs through NVML, host CPU, RAM and
disks through /proc. Sampled when asked, at most once a second, in the API process: the
scheduler never waits for it. A reading the hardware or driver does not give is None."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pynvml

from bigrabbit import nvml

_MIN_INTERVAL_S = 1.0


def _gpu(uuid: str, pids: list[int]) -> dict:
    handle = nvml.read(pynvml.nvmlDeviceGetHandleByUUID, uuid)
    if handle is None:
        return {"uuid": uuid, "available": False}
    util = nvml.read(pynvml.nvmlDeviceGetUtilizationRates, handle)
    memory = nvml.read(pynvml.nvmlDeviceGetMemoryInfo, handle)
    processes = nvml.process_memory(handle)
    mine = [processes[pid] for pid in pids if pid in processes]
    power = nvml.read(pynvml.nvmlDeviceGetPowerUsage, handle)
    limit = nvml.read(pynvml.nvmlDeviceGetEnforcedPowerLimit, handle)
    pci = nvml.read(pynvml.nvmlDeviceGetPciInfo, handle)
    tx = nvml.read(pynvml.nvmlDeviceGetPcieThroughput, handle, pynvml.NVML_PCIE_UTIL_TX_BYTES)
    rx = nvml.read(pynvml.nvmlDeviceGetPcieThroughput, handle, pynvml.NVML_PCIE_UTIL_RX_BYTES)
    return {
        "uuid": uuid, "available": True,
        "utilization_pct": util.gpu if util is not None else None,
        "temperature_c": nvml.read(pynvml.nvmlDeviceGetTemperature, handle, pynvml.NVML_TEMPERATURE_GPU),
        "power_w": power / 1000 if power is not None else None,
        "power_limit_w": limit / 1000 if limit is not None else None,
        # The host's name for the card: the server's CUDA index can be renumbered.
        "pci_bus_id": pci.busId if pci is not None else None,
        "pcie_generation": nvml.read(pynvml.nvmlDeviceGetCurrPcieLinkGeneration, handle),
        "pcie_width": nvml.read(pynvml.nvmlDeviceGetCurrPcieLinkWidth, handle),
        # NVML reports KB/s over its own ~20 ms sample; tx leaves the GPU, rx arrives.
        "pcie_tx_bytes_per_s": tx * 1024 if tx is not None else None,
        "pcie_rx_bytes_per_s": rx * 1024 if rx is not None else None,
        "memory_used_bytes": memory.used if memory is not None else None,
        # None when NVML lists none of the server's PIDs (a server inside a container).
        "server_process_bytes": sum(mine) if mine else None,
        "memory_total_bytes": memory.total if memory is not None else None,
    }


def _cpu_ticks() -> tuple[int, int]:
    """(busy, total) jiffies of all CPUs since boot; idle and iowait are not busy."""
    ticks = [int(t) for t in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]]
    return sum(ticks) - ticks[3] - ticks[4], sum(ticks)


def _disk_bytes() -> tuple[int, int]:
    """(read, written) bytes of physical disks since boot: devices with a /sys/block/*/device,
    so partitions, loop, RAID and device-mapper volumes are not counted twice."""
    read = written = 0
    for line in Path("/proc/diskstats").read_text().splitlines():
        fields = line.split()
        if os.path.exists(f"/sys/block/{fields[2]}/device"):
            read, written = read + int(fields[5]) * 512, written + int(fields[9]) * 512
    return read, written


def _memory() -> dict:
    info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    kib = lambda key: int(info[key].split()[0]) * 1024
    return {"ram_total_bytes": kib("MemTotal"),
            "ram_used_bytes": kib("MemTotal") - kib("MemAvailable")}


def _physical_cores() -> int:
    cores, physical = set(), None
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "physical id":
            physical = value.strip()
        elif key.strip() == "core id":
            cores.add((physical, value.strip()))
    return len(cores)


class Telemetry:
    def __init__(self, gpu_uuids, pids) -> None:
        # Both called each sample: the GPUs and the worker processes are known once ready.
        self._gpu_uuids, self._pids = gpu_uuids, pids
        self._lock = threading.Lock()
        self._last: tuple | None = None  # (time, cpu ticks, disk bytes, document)
        self._cores = (os.cpu_count(), _physical_cores())

    def sample(self) -> dict:
        with self._lock:
            now = time.monotonic()
            if self._last is not None and now - self._last[0] < _MIN_INTERVAL_S:
                return self._last[3]
            cpu, disk = _cpu_ticks(), _disk_bytes()
            host = {"logical_cpus": self._cores[0], "physical_cores": self._cores[1],
                    **_memory(), "rate_window_s": None, "cpu_utilization_pct": None,
                    "disk_read_bytes_per_s": None, "disk_write_bytes_per_s": None}
            if self._last is not None:
                then, (busy, total), (read, written), _ = self._last
                seconds = now - then
                host.update(rate_window_s=seconds,
                            cpu_utilization_pct=round(100 * (cpu[0] - busy) / (cpu[1] - total), 1),
                            disk_read_bytes_per_s=(disk[0] - read) / seconds,
                            disk_write_bytes_per_s=(disk[1] - written) / seconds)
            pids = self._pids()
            doc = {"sample_time_s": now, "gpus": [_gpu(uuid, pids) for uuid in self._gpu_uuids()],
                   "host": host}
            self._last = (now, cpu, disk, doc)
            return doc
