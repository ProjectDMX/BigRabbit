"""The cache-rebuild path where it has an in-process seam: the scheduler's idle gate and the
pool/table re-point it performs. The destructive orchestration underneath (graph teardown, pool
resize, page-table refresh, graph re-capture) has no seam worth stubbing and is covered against a
real server by tests/e2e/test_cache_rebuild.py; the maintenance state machine the HTTP layer runs
on top lives in tests/server/test_rebuild_maintenance.py."""

from __future__ import annotations

import torch


def _page_table(max_running_reqs: int, width: int) -> torch.Tensor:
    return torch.zeros((max_running_reqs + 1, width), dtype=torch.int32, device=torch.device("cpu"))


def _setup_context(page_size: int) -> None:
    """Initialize global context if not already done."""
    from bigrabbit.core import Context, get_global_ctx, set_global_ctx

    try:
        get_global_ctx()
    except AssertionError:
        # Create minimal context
        ctx = Context(page_size=page_size)
        set_global_ctx(ctx)


def test_cache_manager_rebuild_resets_pages_and_prefix():
    from bigrabbit.engine.cache import CacheManager

    _setup_context(page_size=2)

    pt = _page_table(4, 64)
    cm = CacheManager(num_pages=8, page_size=2, page_table=pt, type="radix")
    # mutate state so we can prove rebuild resets it
    cm.free_slots = cm.free_slots[:3]

    new_pt = _page_table(4, 128)
    cm.rebuild(num_pages=20, page_table=new_pt)

    assert cm.num_pages == 20
    assert cm.page_table is new_pt
    assert cm.free_slots.tolist() == [i * 2 for i in range(20)]
    assert cm.tree.kv_tokens == 0
    cm.check_integrity()  # must pass: free_pages(20) + cache_pages(0) == num_pages(20)


def test_table_manager_rebuild_reallocs_token_pool_and_frees_slots():
    from bigrabbit.engine.table import TableManager

    pt = _page_table(4, 64)
    tm = TableManager(max_running_reqs=4, page_table=pt)
    tm.allocate(); tm.allocate()  # consume 2 slots

    new_pt = _page_table(4, 128)
    tm.rebuild(new_pt)

    assert tm.page_table is new_pt
    assert tm.token_pool.shape == new_pt.shape
    assert tm.available_size == 4  # all slots free again


def _stub_scheduler(*, prefill_runnable: bool, decode_runnable: bool, pending: object | None):
    """A Scheduler shell (no __init__/GPU) wired just enough to drive normal_loop's
    rebuild-drain branch. _execute_pending_rebuild is replaced with a recorder."""
    from types import SimpleNamespace

    from .cpu_scheduler import scheduler_shell

    sched = scheduler_shell()
    sched.flow = SimpleNamespace(
        cache=SimpleNamespace(host_work=False), wave_active=False, finish_prefill=lambda: None,
    )
    sched.worker = SimpleNamespace(flow=sched.flow)
    sched.prefill_manager = SimpleNamespace(runnable=prefill_runnable)
    sched.decode_manager = SimpleNamespace(runnable=decode_runnable)
    sched._pending_rebuild = pending
    sched.receive_msg = lambda blocking: []
    sched._schedule_next_batch = lambda: None
    sched._process_last_data = lambda data: None
    sched._advance_pauses = lambda: None
    calls = []

    def _exec():
        calls.append(True)
        sched._pending_rebuild = None

    sched._execute_pending_rebuild = _exec
    return sched, calls


def test_normal_loop_executes_pending_rebuild_when_idle():
    # Non-overlap mode (DISABLE_OVERLAP_SCHEDULING) must drain a queued rebuild at the idle
    # safe point, else it hangs until the HTTP request times out.
    from bigrabbit.scheduler.llm.scheduler import Scheduler

    sched, calls = _stub_scheduler(prefill_runnable=False, decode_runnable=False, pending=object())
    Scheduler.normal_loop(sched)
    assert calls == [True]
    assert sched._pending_rebuild is None


def test_normal_loop_defers_pending_rebuild_while_busy():
    # A queued rebuild must NOT run while prefill/decode is still in flight.
    from bigrabbit.scheduler.llm.scheduler import Scheduler

    pending = object()
    sched, calls = _stub_scheduler(prefill_runnable=False, decode_runnable=True, pending=pending)
    Scheduler.normal_loop(sched)
    assert calls == []
    assert sched._pending_rebuild is pending  # still queued


def test_rebuild_cache_refreshes_prefill_budget(monkeypatch):
    # A rebuild that shrank the DSV4 window pool must shrink Scheduler.prefill_budget to the new
    # prefill_chunk_budget, or the next long prompt is chunked against the stale (larger) cap.
    from types import SimpleNamespace

    from bigrabbit.scheduler.llm.scheduler import Scheduler
    from bigrabbit.engine.batches import BatchBuilder
    from bigrabbit.engine.text_execution import TextExecution
    from bigrabbit.worker.worker import Worker

    from .cpu_scheduler import scheduler_shell

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)

    sched = scheduler_shell()
    sched.prefill_manager = SimpleNamespace(runnable=False)
    sched.decode_manager = SimpleNamespace(runnable=False)
    sched.config = SimpleNamespace(
        tp_info=SimpleNamespace(size=1), max_extend_tokens=100_000, speculative_num_steps=0,
    )
    calls = []
    engine = SimpleNamespace(
        device=torch.device("cpu"), config=sched.config,
        rebuild_runtime_cache=lambda **kw: calls.append("engine_rebuild"), num_pages=32,
        page_units=None, page_table=None, linear_state_pool=None, ctx=SimpleNamespace(token_pool=None),
    )
    # The fixture keeps the table identity across the budget change.
    table = SimpleNamespace(page_table=None, token_pool=None, rebuild=lambda pt, rows: None)
    # The manager reports the chunk limit for the resized window pool.
    cache_manager = SimpleNamespace(
        prefill_chunk_budget=5000, rebuild=lambda num_pages, page_table, page_units: None,
        check_integrity=lambda: None, copies_inflight=False,
        poll=lambda: calls.append("poll"), drain=lambda: calls.append("drain"),
    )
    sched.worker = Worker.__new__(Worker)
    sched.worker.device = engine.device
    worker = sched.flow = sched.worker.flow = TextExecution.__new__(TextExecution)
    worker.worker = sched.worker
    worker.engine, worker.device, worker.config = engine, engine.device, sched.config
    worker.cache, worker.table, worker.wave = cache_manager, table, None
    worker.batches = BatchBuilder(engine, cache_manager, table)
    sched.prefill_budget = min(sched.config.max_extend_tokens, cache_manager.prefill_chunk_budget)
    assert sched.prefill_budget == 5000

    cache_manager.prefill_chunk_budget = 1000  # the (stubbed) engine rebuild shrank the pool
    Scheduler.rebuild_cache(sched, runtime_cache_gib=1)
    assert sched.prefill_budget == 1000  # tracks the shrunk cap, not the stale 5000
    assert calls == ["poll", "drain", "engine_rebuild"]  # finished copies published before pools rebuild
