"""GET /v1/telemetry hardware readings and the `br monitor` view."""

import fcntl
import os
import pty
import re
import select
import struct
import subprocess
import termios
import time

import pytest

from wire import CLIENT_PATH, PYTHON, close, get, stats

REPORT = pytest.mark.parametrize("server", ["report"], indirect=True)
GPU_FIELDS = ("pci_bus_id", "utilization_pct", "temperature_c", "power_w", "power_limit_w", "pcie_generation",
              "pcie_width", "pcie_rx_bytes_per_s", "pcie_tx_bytes_per_s", "server_process_bytes", "memory_used_bytes",
              "memory_total_bytes")


def fresh(base):
    """A sample taken now: the API returns the cached sample within a second of the last one."""
    time.sleep(1.1)
    return get(base, "/v1/telemetry")


@REPORT
def test_telemetry_fields(server):
    t = fresh(server.url)
    # monitoring.md: gpus[] "One entry per server GPU, in /v1/stats gpus[] order".
    assert [g["uuid"] for g in t["gpus"]] == [g["uuid"] for g in stats(server.url)["gpus"]], t["gpus"]
    for g in t["gpus"]:
        if not g["available"]:
            # "available (false when NVML cannot open the device, and then no other field)".
            assert set(g) == {"uuid", "available"}, g
            continue
        assert set(GPU_FIELDS) <= g.keys(), g
        # "Any reading the driver or hardware does not give is null, never 0."
        assert all(g[k] is None or g[k] >= 0 for k in GPU_FIELDS if k != "pci_bus_id"), g
        assert g["utilization_pct"] is None or g["utilization_pct"] <= 100, g
        assert g["memory_used_bytes"] <= g["memory_total_bytes"], g
        if g["power_w"] is not None and g["power_limit_w"] is not None:
            assert g["power_limit_w"] > 0, g
    h = t["host"]
    assert 1 <= h["physical_cores"] <= h["logical_cpus"] and 0 < h["ram_used_bytes"] <= h["ram_total_bytes"], h
    # "rate_window_s: Time since the previous sample; null on the first", rates over that window.
    if h["rate_window_s"] is None:
        assert h["cpu_utilization_pct"] is None and h["disk_read_bytes_per_s"] is None, h
    else:
        assert 0 <= h["cpu_utilization_pct"] <= 100 and h["disk_read_bytes_per_s"] >= 0, h
        assert h["disk_write_bytes_per_s"] >= 0, h


@REPORT
def test_telemetry_sampling_interval(server):
    first = fresh(server.url)
    again = get(server.url, "/v1/telemetry")
    # monitoring.md: "at most once a second (a request within a second of the last sample returns that sample)".
    assert again["sample_time_s"] == first["sample_time_s"]
    time.sleep(1.2)
    later = get(server.url, "/v1/telemetry")
    gap = later["sample_time_s"] - first["sample_time_s"]
    assert gap >= 1.0
    # host.rate_window_s: "Time since the previous sample".
    assert close(later["host"]["rate_window_s"], gap, abs_tol=0.01), (later["host"], gap)
    # sample_time_s: "same clock as /v1/stats".
    assert abs(stats(server.url)["sample_time_s"] - later["sample_time_s"]) < 5


def nvidia_smi():
    fields = "uuid,pci.bus_id,memory.total,memory.used,memory.reserved,power.limit,temperature.gpu"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return {row[0]: row[1:] for row in (line.split(", ") for line in out.splitlines())}


def meminfo_total():
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemTotal:"))


@REPORT
def test_telemetry_matches_host_readings(server):
    if not server.same_host:
        pytest.skip("the tests do not run on the server's host (set BR_METRICS_SAME_HOST=1)")
    t = fresh(server.url)
    smi = nvidia_smi()
    for g in t["gpus"]:
        assert g["available"], g
        bus, total, used, reserved, limit, temp = smi[g["uuid"]]
        # Both readings come from NVML on the same host.
        assert g["pci_bus_id"].lower() == bus.lower(), (g, bus)
        assert abs(g["memory_total_bytes"] - int(total) * 2**20) <= 2**20, (g, total)
        # memory_used_bytes: "NVML's total minus free, so it includes the memory the driver reserves, which
        # nvidia-smi lists apart as Reserved".
        assert abs(g["memory_used_bytes"] - (int(used) + int(reserved)) * 2**20) <= 256 * 2**20, (g, used, reserved)
        assert abs(g["power_limit_w"] - float(limit)) <= 1, (g, limit)
        assert abs(g["temperature_c"] - int(temp)) <= 3, (g, temp)
    # host.ram_total_bytes is MemTotal; logical_cpus the host's CPU threads.
    assert t["host"]["ram_total_bytes"] == meminfo_total()
    assert t["host"]["logical_cpus"] == os.cpu_count()


@REPORT
def test_monitor_renders_and_quits(server):
    before = stats(server.url)["instance_id"]
    pid, fd = pty.fork()
    if pid == 0:
        os.environ.update(PYTHONPATH=CLIENT_PATH, TERM="xterm-256color", COLUMNS="160", LINES="48")
        os.execv(PYTHON, [PYTHON, "-m", "bigrabbit.cli", "monitor", "--base-url", server.url])
    screen = b""

    def read(seconds):
        nonlocal screen
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if select.select([fd], [], [], 0.2)[0]:
                try:
                    screen += os.read(fd, 65536)
                except OSError:
                    return

    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 48, 160, 0, 0))
    status = None
    try:
        read(8)
        for key in b"231":
            os.write(fd, bytes([key]))
            read(2)
        os.write(fd, b"q")
        deadline = time.monotonic() + 10
        while status is None and time.monotonic() < deadline:
            read(0.5)
            done, code = os.waitpid(pid, os.WNOHANG)
            status = code if done else None
    finally:
        if status is None:
            os.kill(pid, 9)
            os.waitpid(pid, 0)
        os.close(fd)
    # monitoring.md: "q quits and leaves the server running"; the header shows the model.
    assert status is not None and os.waitstatus_to_exitcode(status) == 0, screen[-2000:]
    text = re.sub(rb"\x1b(\[[0-9;?<>=$]*[ -/]*[@-~]|\][^\x07\x1b]*(\x07|\x1b\\)|[@-_])", b"", screen)
    assert server.model[:16].encode() in text, text[-3000:]
    assert stats(server.url)["instance_id"] == before
