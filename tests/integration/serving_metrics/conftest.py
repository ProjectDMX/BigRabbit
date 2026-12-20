"""Servers for the serving metrics tests.

Each test names the server configurations it needs through the indirect `server` parameter:

    report   Safety off, cache report on (the default)
    plain    Safety off, --no-enable-cache-report
    monitor  Safety policy, "mode": "monitor", --no-enable-cache-report
    active   Safety policy, "mode": "active", cache report on

Environment:
    BR_METRICS_URL_<NAME>   use a running server for that configuration (BR_METRICS_LOG_<NAME>: its log);
                       when any BR_METRICS_URL_* is set, no server is started
    BR_METRICS_MODEL        absolute path to a local Qwen4-35B-A3B model for automatic startup
    BR_METRICS_GPU          visible index passed to --gpu (default 0)
    CUDA_VISIBLE_DEVICES  maps those indices to physical IDs or UUIDs for nvidia-smi.
                          An empty list disables local startup.
    BR_METRICS_PORT, BR_METRICS_SERVE_ARGS, BR_METRICS_START_TIMEOUT
    BR_METRICS_PACKAGE, BR_METRICS_PYTHON   override the checkout's python directory and current interpreter
    BR_METRICS_GPU_MIN_FREE_MIB, BR_METRICS_GPU_OTHER_MAX_MIB  a shared GPU's start rule, in place of "<1 GiB used"
    BR_METRICS_EVENTS       file that receives one line per server start, ready and stop
    BR_METRICS_SAME_HOST=1  the tests run on the server's host (compare /v1/telemetry with nvidia-smi and /proc);
                       implied when the tests start the servers

Run:
    BR_METRICS_MODEL="$MODEL" python -m pytest tests/integration/serving_metrics -v
"""

import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import threading
import time
import uuid

import numpy as np
import pytest
import requests

import wire

HERE = Path(__file__).resolve().parent
MODEL = os.environ.get("BR_METRICS_MODEL")
GPU = os.environ.get("BR_METRICS_GPU", "0")
PORT = int(os.environ.get("BR_METRICS_PORT", "19130"))
EXTRA = shlex.split(os.environ.get("BR_METRICS_SERVE_ARGS", ""))
EXTERNAL = any(k.startswith("BR_METRICS_URL_") for k in os.environ)
CONFIGS = {
    "report": dict(safety="off", report=True),
    "plain": dict(safety="off", report=False),
    "monitor": dict(safety="monitor", report=False),
    "active": dict(safety="active", report=True),
}
WORKLOADS = {}


class Server:
    def __init__(self, name, url, log=None, process_args=None, scratch=None):
        self.name, self.url, self.log = name, url, log
        self.safety, self.report = CONFIGS[name]["safety"], CONFIGS[name]["report"]
        self.process_args, self.scratch, self.process = process_args, scratch, None
        self.loading_stats = None
        if process_args:
            self._start()
        self.first_stats = wire.stats(url)
        self.model = wire.get(url, "/v1/models")["data"][0]["id"]

    @property
    def restartable(self):
        return self.process is not None

    @property
    def same_host(self):
        return self.process is not None or os.environ.get("BR_METRICS_SAME_HOST") == "1"

    def log_text(self):
        if not self.log or not Path(self.log).exists():
            pytest.skip("no server log for this configuration")
        return Path(self.log).read_text(errors="replace")

    def _start(self):
        if not gpu_idle():
            pytest.skip(f"GPU {GPU} is busy")
        env = {**os.environ, "PYTHONPATH": os.pathsep.join((wire.PACKAGE, str(HERE))),
               "PATH": os.path.dirname(wire.PYTHON) + os.pathsep + os.environ["PATH"]}
        with open(self.log, "a") as log:
            self.process = subprocess.Popen([wire.PYTHON, "-m", "bigrabbit.cli", "serve", *self.process_args],
                                            stdout=log, stderr=subprocess.STDOUT, env=env, cwd=self.scratch,
                                            start_new_session=True)
        event("start", self.name, self.process.pid)
        try:
            self._wait_ready()
        except BaseException:
            self.stop()  # an interrupted or failed start must not leave the server running
            raise

    def _wait_ready(self):
        deadline = time.monotonic() + float(os.environ.get("BR_METRICS_START_TIMEOUT", "1800"))
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                tail = Path(self.log).read_text(errors="replace")[-3000:]
                pytest.fail(f"server {self.name} exited during startup:\n{tail}")
            try:
                if requests.get(self.url + "/health", timeout=5).json().get("status") == "ok":
                    event("ready", self.name, self.process.pid)
                    return
                if self.loading_stats is None:
                    self.loading_stats = wire.stats(self.url)
            except (requests.RequestException, ValueError):
                pass
            time.sleep(1)
        pytest.fail(f"server {self.name} did not become ready")

    def stop(self):
        if self.process is None or self.process.poll() is not None:
            return
        for sig, wait in ((signal.SIGINT, 90), (signal.SIGTERM, 30), (signal.SIGKILL, 30)):
            try:
                os.killpg(self.process.pid, sig)
                self.process.wait(wait)
                event("stopped", self.name, self.process.pid)
                return
            except subprocess.TimeoutExpired:
                continue
            except ProcessLookupError:
                return

    def restart(self):
        self.stop()
        self.loading_stats = None
        self._start()
        self.first_stats = wire.stats(self.url)


def event(kind, name, pid):
    """Append a server start/ready/stop line (epoch seconds) to BR_METRICS_EVENTS, for whoever coordinates the GPU."""
    path = os.environ.get("BR_METRICS_EVENTS")
    if path:
        with open(path, "a") as f:
            f.write(f"{time.time():.0f} {kind} {name} pid {pid}\n")


def gpu_idle(wait=60):
    """Three reads in a row: under 1 GiB used and no compute process (waits for our own stopped server)."""
    physical = GPU
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        if visible in ("", "-1"):
            pytest.skip("no visible GPU for local startup")
        devices = visible.split(",")
        physical = ",".join(devices[int(index)].strip() for index in GPU.split(","))
    deadline = time.monotonic() + wait
    while not _three_idle_reads(physical):
        if time.monotonic() > deadline:
            return False
        time.sleep(5)
    return True


def _query(physical, field):
    out = subprocess.run(["nvidia-smi", "-i", physical, field, "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split()
    return [float(x.strip(",")) for x in out if x.strip(",")]


def _three_idle_reads(physical):
    # On a GPU shared with another user: at least BR_METRICS_GPU_MIN_FREE_MIB free and the other processes' memory
    # not above BR_METRICS_GPU_OTHER_MAX_MIB (taken while none of ours runs).
    min_free, other_max = os.environ.get("BR_METRICS_GPU_MIN_FREE_MIB"), os.environ.get("BR_METRICS_GPU_OTHER_MAX_MIB")
    for _ in range(3):
        if min_free:
            free = _query(physical, "--query-gpu=memory.free")
            others = _query(physical, "--query-compute-apps=used_memory")
            if not free or min(free) < float(min_free) or (other_max and sum(others) > float(other_max)):
                return False
            time.sleep(1)
            continue
        used = _query(physical, "--query-gpu=memory.used")
        apps = _query(physical, "--query-compute-apps=pid")
        if not used or max(used) >= 1024 or apps:
            return False
        time.sleep(1)
    return True


def safety_plan(root, mode):
    """The test policy targets Qwen4-35B-A3B with width 2048 at layer 19."""
    np.savez(root / "p_reply.npz", layers=[19], weights=np.zeros((1, 2048), np.float32), bias=np.float32(0))
    plan = dict(mode=mode, report="requests.jsonl", attention_layers=[19],
                probes=[dict(name="p_reply", kind="linear", scope="generated", weights="p_reply.npz", threshold=0.5)],
                policies={"reply_gate:Config": {"word": "PINEAPPLE"}})
    path = root / f"plan-{mode}.json"
    path.write_text(json.dumps(plan))
    return str(path)


@pytest.fixture(scope="session")
def server(request, tmp_path_factory):
    name = request.param
    url = os.environ.get(f"BR_METRICS_URL_{name.upper()}")
    if url:
        yield Server(name, url.rstrip("/"), os.environ.get(f"BR_METRICS_LOG_{name.upper()}"))
        return
    if EXTERNAL:
        pytest.skip(f"no BR_METRICS_URL_{name.upper()} given")
    if not MODEL or not GPU:
        pytest.skip("local startup requires BR_METRICS_MODEL and a visible GPU")
    scratch = tmp_path_factory.mktemp(name)
    config = CONFIGS[name]
    args = ["--model", MODEL, "--gpu", GPU, "--port", str(PORT),
            "--safety-config", "off" if config["safety"] == "off" else safety_plan(scratch, config["safety"]),
            *([] if config["report"] else ["--no-enable-cache-report"]), *EXTRA]
    instance = Server(name, f"http://127.0.0.1:{PORT}", str(scratch / "serve.log"), args, scratch)
    try:
        yield instance
    finally:
        instance.stop()


@pytest.fixture
def workload(server):
    """Four staggered concurrent streams with long, distinct prompts, run once per server process."""
    key = (server.name, server.first_stats["instance_id"])
    if key not in WORKLOADS:
        WORKLOADS[key] = run_workload(server)
    return WORKLOADS[key]


class Workload:
    pass


def run_workload(server):
    base = server.url
    wire.drain(base)
    cursor = wire.end_cursor(base)
    result = Workload()
    result.before = wire.stats(base)
    # (sentences, max_tokens): the first decodes long enough for the later prompts to form waves it rides.
    specs = [(120, 320), (250, 128), (350, 160), (150, 96)]
    replies = [None] * len(specs)

    def send(i):
        sentences, budget = specs[i]
        text = wire.document(f"w{i}-{uuid.uuid4().hex[:8]}", sentences) + "\n" + wire.COUNT_TASK
        replies[i] = wire.call(base, wire.CHAT, wire.body(wire.CHAT, server.model, text, budget, True))

    threads = []
    with wire.Poller(base) as poller:
        for i in range(len(specs)):
            threads.append(threading.Thread(target=send, args=(i,)))
            threads[-1].start()
            time.sleep(1.2)
        for thread in threads:
            thread.join()
    result.after = wire.drain(base)
    result.samples = [s for _, s in poller.samples]
    result.replies = replies
    result.records = wire.by_id(wire.new_records(base, cursor)[0])
    return result


def pytest_collection_modifyitems(items):
    """Run each configuration's tests together, so every server starts once."""
    order = list(CONFIGS)
    items.sort(key=lambda item: order.index(item.callspec.params["server"])
               if hasattr(item, "callspec") and "server" in item.callspec.params else -1)
