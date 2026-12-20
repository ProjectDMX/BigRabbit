"""Real scheduler and worker request handling with a CPU engine stub."""

import math
from types import SimpleNamespace

import torch

from bigrabbit.scheduler.llm.decode import DecodeManager
from bigrabbit.scheduler.llm.prefill import PrefillManager
from bigrabbit.scheduler.llm.scheduler import Scheduler
from bigrabbit.engine.batches import BatchBuilder
from bigrabbit.engine.requests import RequestResources
from bigrabbit.engine.results import Results
from bigrabbit.engine.status import TextStatus
from bigrabbit.engine.text_execution import TextExecution
from bigrabbit.worker.worker import Worker


def scheduler_shell():
    sched = Scheduler.__new__(Scheduler)
    sched._inflight = []
    sched._pending_abort_acks = set()
    sched._abort_tombstones = {}
    sched.pause_manager = None
    return sched


def cpu_scheduler(cache, table=None):
    sched = scheduler_shell()
    sched.config = SimpleNamespace(page_size=1, speculative_num_steps=0)
    sched.worker = Worker.__new__(Worker)
    worker = sched.flow = sched.worker.flow = TextExecution.__new__(TextExecution)
    worker.engine = SimpleNamespace(
        config=sched.config, device=torch.device("cpu"),
        graph_runner=SimpleNamespace(stats_snapshot=dict),
        linear_state_pool=cache.linear_state_pool,
        resource_status=lambda: {
            "speculative_graph_reserved_bytes": 0, "cpu_executor_pinned_io_bytes": 0,
        },
    )
    worker.cache, worker.table, worker.wave = cache, table, None
    worker.batches = BatchBuilder(worker.engine, cache, table)
    worker.results = Results(worker.batches)
    worker.config = sched.config
    worker.device = worker.engine.device
    worker.status = TextStatus(worker.engine, worker.cache, worker.results)
    sched.decode_manager = DecodeManager(page_size=1)
    sched.prefill_manager = PrefillManager(RequestResources(cache, table), sched.decode_manager)
    sched.thinking = None
    sched.finished_reqs = set()
    sched.eos_token_ids = set()
    sched.toolcall_anchor_id = None
    sched._primary_prefill_tokens = {}
    sched.image_prefill_limit = 0
    sched.selector = None
    sched.status_reporter = SimpleNamespace(report_batch=lambda *_, **__: None)
    sched._match_stop_str = lambda _req: None
    sched._prefix_status_at = -math.inf
    return sched
