"""Own one loopback br serve process group and its private automatic guard reports."""

import os
import re
import signal
import subprocess
import sys
import time
from contextlib import contextmanager, suppress

import httpx
from bigrabbit.ports import check_serve_ports


def gpu_state(index):
    if index < 0 or index == 1:
        raise ValueError("GPU 1 is reserved. Select another physical GPU index.")
    output = subprocess.check_output(
        ["nvidia-smi", "-i", str(index), "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    uuid, used = output.strip().split(", ")
    return uuid, int(used)


def stop_server(proc):
    # The frontend ordinarily reaps its own workers. Also handle a dead frontend.
    if proc.poll() is None:
        proc.terminate()
        with suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=15)
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=10)


def wait_ready(client, proc, uuid, folder, metrics, plan=None, mode="active"):
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited {proc.returncode}, see {folder}/server.log")
        try:
            health = client.get("/health", timeout=3).raise_for_status().json()
        except httpx.TransportError:
            health = {}
        if health.get("status") == "error":
            raise RuntimeError(health)
        if health.get("status") == "ok":
            break
        time.sleep(1)
    else:
        raise TimeoutError("br serve startup timed out")
    stats = client.get("/v1/stats").raise_for_status().json()
    if stats.get("safety") != mode or [gpu["uuid"] for gpu in stats["gpus"]] != [uuid]:
        raise RuntimeError(f"Expected {mode} safety on the selected physical GPU")
    if plan is not None:
        return health["model"], None
    reports = list(folder.glob("bigrabbit/*/requests.jsonl"))
    if len(reports) != 1:
        raise RuntimeError("Expected exactly one automatically selected guard")
    log = (folder / "server.log").read_text(errors="replace")
    if not re.search(r"BLAS threads \([^)]*openblas[^)]*\): \d+ -> 1 \(torch intra-op threads: 1\)", log):
        raise RuntimeError("Could not verify single-threaded OpenBLAS and Torch in the CPU MoE worker")
    metrics.update(guard=reports[0].parent.name, safety="active", blas_threads=1, torch_threads=1)
    return health["model"], reports[0]


@contextmanager
def server(index, model, port, folder, metrics, *, plan=None, mode="active", options=("--cuda-graph-max-bs", "4")):
    """``plan`` None serves the bundled guard. Otherwise it is a --safety-config value that runs in ``mode``."""
    if not model.exists():
        raise FileNotFoundError(model)
    check_serve_ports(port)
    uuid, used = gpu_state(index)
    metrics.update(gpu=index, uuid=uuid, before_mib=used, model=str(model), port=port)
    if used >= 500:
        raise RuntimeError(f"GPU {index} already uses {used} MiB")
    # Start with two OpenBLAS threads so the test observes the actual clamp.
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=uuid,
        XDG_STATE_HOME=str(folder),
        HF_HUB_OFFLINE="1",
        # This hybrid worker logs its measured clamp at INFO. Keep the
        # diagnostic enabled independently of the parent test runner.
        LOG_LEVEL="INFO",
        OPENBLAS_NUM_THREADS="2",
        OMP_NUM_THREADS="1",
    )
    env.pop("BIGRABBIT_SAFETY_CONFIG", None)
    command = [
        sys.executable,
        "-m",
        "bigrabbit.cli",
        "serve",
        "--model",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--gpu",
        uuid,
        "--moe-backend",
        "hybrid",
        *options,
    ]
    if plan is not None:
        command += ["--safety-config", str(plan)]
    with (
        (folder / "server.log").open("w") as log,
        httpx.Client(
            base_url=f"http://127.0.0.1:{port}",
            trust_env=False,
            timeout=180,
        ) as client,
    ):
        proc = subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            name, path = wait_ready(client, proc, uuid, folder, metrics, plan, mode)
            yield client, name, path
        finally:
            stop_server(proc)
            # Driver queries can briefly block while releasing pinned host memory.
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                try:
                    current, used = gpu_state(index)
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                    time.sleep(1)
                    continue
                if current != uuid:
                    raise RuntimeError("GPU identity changed during teardown")
                metrics["after_mib"] = used
                if used < 500:
                    break
                time.sleep(1)
            else:
                raise RuntimeError(f"Could not confirm GPU {index} returned to idle")
