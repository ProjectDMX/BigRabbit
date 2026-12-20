"""GPU memory: the shared pool, per-rank process and PyTorch readings, `br ctl cache` and `br ctl stats`."""

from pathlib import Path
import re
import subprocess

import pytest

from wire import CHAT, SIZE, body, call, ctl, drain, get, line_numbers, same_size

MEMORY = pytest.mark.parametrize("server", ["report"], indirect=True)
FIELDS = ("budget_bytes", "held_bytes", "used_bytes", "waste_bytes", "idle_bytes", "free_bytes")


@pytest.fixture
def idle(server):
    """Stats and cache status read together after at least one reply, with the engine idle."""
    call(server.url, CHAT, body(CHAT, server.model, "Say yes.", 4, False))
    s = drain(server.url)
    return s, get(server.url, "/v1/cache/status")


@MEMORY
def test_pool_accounting(server, idle):
    s, cache = idle
    # monitoring.md kv: "in this release every engine places its caches on the shared runtime, so kv, mamba and
    # swa are null and shared_pool reports the memory".
    assert s["kv"] is None and s["mamba"] is None and s["swa"] is None and s["shared_pool"] is not None, s
    pool, runtime = s["shared_pool"], cache["prefix_cache"]["runtime"]
    for p in (pool, runtime):
        # monitoring.md: "held_bytes + idle_bytes + free_bytes = budget_bytes and used_bytes + waste_bytes = held_bytes".
        assert p["held_bytes"] + p["idle_bytes"] + p["free_bytes"] == p["budget_bytes"], p
        assert p["used_bytes"] + p["waste_bytes"] == p["held_bytes"], p
    # monitoring.md shared_pool: "the components' held bytes sum to held_bytes".
    assert sum(pool["components"].values()) == pool["held_bytes"], pool
    assert pool["host_used_bytes"] <= pool["host_budget_bytes"], pool
    # Compare the pool and component totals in the same idle snapshot.
    assert {k: pool[k] for k in FIELDS} == {k: runtime[k] for k in FIELDS}, (pool, runtime)


def gpu_processes(root):
    """nvidia-smi used memory (bytes) of the server process tree, by GPU uuid."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    totals = {}
    for line in out.splitlines():
        pid, uuid, used = (x.strip() for x in line.split(","))
        pid = int(pid)
        while pid > 1 and pid != root:
            stat = Path(f"/proc/{pid}/stat")
            pid = int(stat.read_text().rsplit(")", 1)[1].split()[1]) if stat.exists() else 0
        if pid == root:
            totals[uuid] = totals.get(uuid, 0) + (int(used) << 20)
    return totals


@MEMORY
def test_server_process_memory(server, idle):
    s, _ = idle
    pool, gpus = s["shared_pool"], get(server.url, "/v1/telemetry")["gpus"]
    for rank, gpu in zip(s["ranks"], gpus):
        # monitoring.md ranks[]: allocated tensors within the reserved pool; a shared runtime's blocks are mapped
        # outside both. /v1/telemetry server_process_bytes: what NVML charges the server's worker processes on that
        # GPU, "CUDA contexts and libraries included, not just PyTorch's pool".
        assert rank["allocated_bytes"] <= rank["reserved_bytes"], rank
        if gpu.get("server_process_bytes") is not None:
            outside = pool["held_bytes"] if len(s["ranks"]) == 1 else 0
            assert gpu["server_process_bytes"] >= rank["reserved_bytes"] + outside, (gpu, rank, pool)
    readings = {g["uuid"]: g.get("server_process_bytes") for g in gpus}
    if server.process is None or None in readings.values():
        pytest.skip("no process tree, or NVML lists none of the server's PIDs (server_process_bytes null)")
    measured = gpu_processes(server.process.pid)
    for uuid, value in readings.items():
        assert abs(measured.get(uuid, 0) - value) <= max(256 << 20, 0.03 * value), (uuid, measured, readings)


@MEMORY
def test_ctl_cache_prints_physical_bytes(server, idle):
    s, _ = idle
    result = ctl(server.url, "cache")
    assert result.returncode == 0, result.stderr
    check_shared_lines(result.stdout, s["shared_pool"])


def check_shared_lines(text, pool):
    """monitoring.md "Shared GPU memory accounting": the two `shared held` lines."""
    lines = text.splitlines()
    i = next(n for n, line in enumerate(lines) if "shared held" in line)
    held, budget, used, idle, free = line_numbers(
        rf"shared held ({SIZE})/({SIZE})  used ({SIZE})  idle ({SIZE})  free ({SIZE})", lines[i])
    for printed, key in ((held, "held"), (budget, "budget"), (used, "used"), (idle, "idle"), (free, "free")):
        assert same_size(printed, pool[f"{key}_bytes"]), (lines[i], pool)
    parts = re.findall(rf"(\w+) ({SIZE})(?:/({SIZE}))?", lines[i + 1])
    names = [name for name, _, _ in parts if name not in ("other", "host")]
    # "lists components by held bytes, largest first; those under 1% of the budget are summed as other".
    big = sorted((v, k) for k, v in pool["components"].items() if v >= 0.01 * pool["budget_bytes"])
    assert names == [k for _, k in reversed(big)], (lines[i + 1], pool["components"])
    for name, printed, _ in parts:
        if name in pool["components"]:
            assert same_size(printed, pool["components"][name]), (lines[i + 1], pool)
    # "When a host prefix tier exists, its used/budget host RAM follows."
    assert any(n == "host" for n, _, _ in parts) == (pool["host_budget_bytes"] > 0), lines[i + 1]


@MEMORY
def test_ctl_stats_gpu_lines(server, idle):
    s, _ = idle
    result = ctl(server.url, "stats")
    assert result.returncode == 0, result.stderr
    gpu_lines = [line for line in result.stdout.splitlines() if re.match(r"^GPU \d+  ", line)]
    assert len(gpu_lines) == len(s["ranks"]), result.stdout
    telemetry = get(server.url, "/v1/telemetry")["gpus"]
    for line, gpu, rank, hw in zip(gpu_lines, s["gpus"], s["ranks"], telemetry):
        # monitoring.md: one GPU line per TP rank; `process` is /v1/telemetry gpus[].server_process_bytes,
        # "process unavailable when it is null".
        index, process, allocated, reserved = line_numbers(
            rf"^GPU (\d+)  process (unavailable|{SIZE})  torch allocated ({SIZE})  reserved ({SIZE})", line)
        assert int(index) == gpu["index"], (line, gpu)
        # monitoring.md: "the line ends with their age, (as of N s ago)".
        assert re.search(r"\(as of \d+(\.\d+)? s ago\)$", line.rstrip()), line
        if hw.get("server_process_bytes") is None:
            assert process == "unavailable", line
        else:
            assert same_size(process, hw["server_process_bytes"]), (line, hw)
        assert same_size(allocated, rank["allocated_bytes"]) and same_size(reserved, rank["reserved_bytes"]), line
    check_shared_lines(result.stdout, s["shared_pool"])
