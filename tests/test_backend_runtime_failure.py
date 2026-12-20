from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Event
from types import SimpleNamespace

import pytest

from bigrabbit.server.supervisor import BackendHandle, LoadProgress, run_backend_supervisor


@pytest.mark.parametrize("shutdown", [False, True])
def test_supervisor_after_ready(shutdown):
    acks = Queue()
    acks.put("ready")
    ready, stopped = Event(), Event()
    worker = SimpleNamespace(name="scheduler", is_alive=lambda: not stopped.is_set())
    failures = []
    reason = "OutOfMemoryError: CUDA out of memory"

    with ThreadPoolExecutor(max_workers=1) as pool:
        supervisor = pool.submit(
            run_backend_supervisor,
            BackendHandle(acks, [worker]),
            LoadProgress(),
            ready.set,
            failures.append,
            poll=0.01,
            is_shutting_down=stopped.is_set,
        )
        try:
            assert ready.wait(2)
            if shutdown:
                stopped.set()
            else:
                acks.put(("error", reason))
            supervisor.result(timeout=1)
        finally:
            stopped.set()

    if shutdown:
        assert not failures
    else:
        assert len(failures) == 1 and reason in failures[0]
