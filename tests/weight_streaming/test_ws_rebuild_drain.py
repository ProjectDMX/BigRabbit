"""Rebuild drains outstanding device work before touching the caches."""

from types import SimpleNamespace

import torch

from bigrabbit.engine import rebuild
from bigrabbit.engine.batches import BatchBuilder
from bigrabbit.engine.text_execution import TextExecution
from bigrabbit.scheduler.llm.scheduler import Scheduler


def _flow(calls, *, fail=False):
    config = SimpleNamespace(tp_info=SimpleNamespace(size=1), max_extend_tokens=100_000,
                             speculative_num_steps=0, runtime_cache_gib=1.0, moe_cache_size=None)

    def engine_rebuild(**sizes):
        calls.append("engine_rebuild")
        if fail:
            raise RuntimeError("budget too large")

    engine = SimpleNamespace(
        device=torch.device("cpu"), config=config, rebuild_runtime_cache=engine_rebuild,
        num_pages=32, page_units=None, page_table=None, linear_state_pool=None,
        ctx=SimpleNamespace(token_pool=None),
    )
    table = SimpleNamespace(page_table=None, token_pool=None, rebuild=lambda pt, rows: None)
    cache = SimpleNamespace(
        prefill_chunk_budget=5000, rebuild=lambda num_pages, page_table, page_units: None,
        check_integrity=lambda: None, copies_inflight=False,
        poll=lambda: calls.append("poll"), drain=lambda: calls.append("cache_drain"),
    )
    flow = TextExecution.__new__(TextExecution)
    flow.worker = SimpleNamespace(flow=flow, drain=lambda: calls.append("worker_drain"))
    flow.engine, flow.device, flow.config = engine, engine.device, config
    flow.cache, flow.table, flow.wave = cache, table, None
    flow.batches = BatchBuilder(engine, cache, table)
    return flow


def test_scheduler_rebuild_cache_drains_the_worker_first(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    calls = []
    flow = _flow(calls)
    sched = Scheduler.__new__(Scheduler)
    sched._inflight = []
    sched.pause_manager = None
    sched.config = flow.config
    sched.prefill_manager = SimpleNamespace(runnable=False)
    sched.decode_manager = SimpleNamespace(runnable=False)
    sched.flow = flow
    sched.worker = flow.worker
    sched.prefill_budget = 5000

    Scheduler.rebuild_cache(sched, runtime_cache_gib=2.0)
    assert calls[0] == "worker_drain"
    assert calls.count("worker_drain") == 1
    assert "engine_rebuild" in calls


def test_resize_rejected_before_teardown_drains_once(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    calls = []
    flow = _flow(calls, fail=True)
    status, message = rebuild.resize(flow, moe_cache_size=None, runtime_cache_gib=2.0)
    assert status == "rejected"
    assert "budget too large" in message
    assert calls[0] == "worker_drain" and calls.count("worker_drain") == 1
    assert calls.index("worker_drain") < calls.index("engine_rebuild")
