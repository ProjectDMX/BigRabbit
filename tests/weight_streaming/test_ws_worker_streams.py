"""Worker and bind_device stream contract; each case runs in a fresh process so CUDA starts
uninitialized, as bind_device requires."""

import os
import subprocess
import sys
import textwrap

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

PRELUDE = """
import torch
from types import SimpleNamespace
from bigrabbit.distributed import DistributedInfo
from bigrabbit.worker.worker import Worker, bind_device

cfg = SimpleNamespace(tp_info=DistributedInfo(rank=0, size=1))

class Flow:
    def __init__(self):
        self.events = []
    def release_inputs(self):
        self.events.append("release")
    def shutdown(self):
        self.events.append("shutdown")

def busy(stream, out):
    # ~0.1 s of GPU time before the write, so a missing stream wait reads the old value
    with torch.cuda.stream(stream):
        torch.cuda._sleep(200_000_000)
        out.fill_(1)

def make_worker():
    built = []
    def build(config, worker):
        built.append((config, worker))
        return Flow()
    return Worker(cfg, build), built
"""


def _run(body):
    code = PRELUDE + textwrap.dedent(body) + "\nprint('OK')\n"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env=dict(os.environ), timeout=300)
    assert result.returncode == 0 and result.stdout.strip().endswith("OK"), result.stderr[-3000:]


def test_bind_device_returns_device_and_current_execution_stream():
    _run("""
    device, stream = bind_device(cfg)
    assert device.type == "cuda" and device.index == torch.cuda.current_device()
    assert isinstance(stream, torch.cuda.Stream)
    assert torch.cuda.current_stream() == stream
    """)


def test_bind_device_after_cuda_init_asserts():
    _run("""
    torch.zeros(1, device="cuda")
    try:
        bind_device(cfg)
    except AssertionError:
        pass
    else:
        raise SystemExit("no AssertionError")
    """)


def test_bind_device_with_parallel_info_already_set_raises():
    _run("""
    from bigrabbit.distributed import set_tp_info
    set_tp_info(0, 1)
    try:
        bind_device(cfg)
    except RuntimeError:
        pass
    else:
        raise SystemExit("no RuntimeError")
    """)


def test_construction_builds_flow_and_leaves_preparation_stream_current():
    _run("""
    w, built = make_worker()
    assert len(built) == 1 and built[0][0] is cfg and built[0][1] is w
    assert isinstance(w.flow, Flow)
    assert w.device.type == "cuda"
    assert isinstance(w.execution, torch.cuda.Stream) and isinstance(w.stream, torch.cuda.Stream)
    assert w.execution != w.stream
    assert torch.cuda.current_stream() == w.stream
    for name in ("gpu", "execute", "engine", "cache", "table", "batches", "decode", "results", "wave", "requests"):
        assert not hasattr(w, name), name
    """)


def test_execution_stream_context_waits_for_preparation():
    _run("""
    w, _ = make_worker()
    x = torch.zeros(1, device=w.device)
    busy(w.stream, x)
    with w.execution_stream():
        assert torch.cuda.current_stream() == w.execution
        y = x.clone()
    torch.cuda.synchronize()
    assert y.item() == 1
    """)


def test_wait_for_execution_orders_preparation_after_execution_and_releases_inputs():
    _run("""
    w, _ = make_worker()
    x = torch.zeros(1, device=w.device)
    busy(w.execution, x)
    w.wait_for_execution()
    y = x.clone()
    torch.cuda.synchronize()
    assert y.item() == 1
    assert w.flow.events == ["release"]
    """)


def test_drain_waits_for_work_on_both_streams():
    _run("""
    w, _ = make_worker()
    events = []
    for stream in (w.execution, w.stream):
        busy(stream, torch.zeros(1, device=w.device))
        ev = torch.cuda.Event()
        ev.record(stream)
        events.append(ev)
    w.drain()
    assert all(ev.query() for ev in events)
    assert w.flow.events == []
    """)


def test_shutdown_drains_then_shuts_the_flow_down():
    _run("""
    w, _ = make_worker()
    busy(w.execution, torch.zeros(1, device=w.device))
    ev = torch.cuda.Event()
    ev.record(w.execution)
    seen = []
    w.flow.shutdown = lambda: seen.append(ev.query())
    w.shutdown()
    assert seen == [True]
    """)
