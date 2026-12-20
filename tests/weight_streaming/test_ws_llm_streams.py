"""Offline LLM on a small real model: text device work enters the worker's execution stream
and hands back to the preparation stream on exit."""

import pytest
from _ws_llm import AVAILABLE, run_checks

pytestmark = pytest.mark.skipif(not AVAILABLE, reason="needs CUDA and the local Qwen3.5-0.8B snapshot")

CHECKS = """
from contextlib import contextmanager

PROMPTS = ["The capital of France is", "1, 2, 3, 4,"]

@check
def flow_and_worker_are_wired_together():
    assert llm.flow is llm.worker.flow
    assert llm.flow.worker is llm.worker
    assert llm.flow.tokenizer.encode("hello")  # the tokenizer is visible on the flow
    assert not hasattr(llm.worker, "execute") and not hasattr(llm.worker, "gpu")

@check
def generation_runs_device_work_inside_the_execution_stream():
    baseline = llm.generate(PROMPTS, greedy())
    real = llm.worker.execution_stream
    events = []

    @contextmanager
    def recording():
        with real():
            events.append(("enter", torch.cuda.current_stream() == llm.worker.execution))
            yield
        events.append(("exit", torch.cuda.current_stream() == llm.worker.stream))

    llm.worker.execution_stream = recording
    try:
        observed = llm.generate(PROMPTS, greedy())
    finally:
        del llm.worker.execution_stream
    assert tokens(observed) == tokens(baseline)
    assert events, "generation never entered the execution stream"
    assert all(ok for _, ok in events), events
    assert events.count(("enter", True)) == events.count(("exit", True))
"""

NAMES = ["flow_and_worker_are_wired_together", "generation_runs_device_work_inside_the_execution_stream"]


@pytest.fixture(scope="module")
def results():
    return run_checks(CHECKS, 24311)


@pytest.mark.parametrize("name", NAMES)
def test_llm_streams(results, name):
    assert results.get(name) == "ok", results.get(name)
