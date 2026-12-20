"""CPU tests for sampled-token settlement under overlap scheduling."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import torch

from bigrabbit.core import Batch, Req, SamplingParams
from bigrabbit.engine.engine import ForwardOutput
from bigrabbit.message import DetokenizeMsg
from bigrabbit.scheduler.llm.scheduler import Scheduler

from .cpu_scheduler import cpu_scheduler


def _scheduler(*, eos_token_ids=()):
    sent = []
    freed = []
    cache_manager = SimpleNamespace(
        linear_state_pool=None,
        swa_paged=False, state_cache=False,
        page_usage=lambda: (0, 32),
        residency=None,
        record_output=lambda tokens: None,
        lazy_free_region=lambda: nullcontext(),
        cache_req=lambda _req, *, finished: None,
        status=lambda: {},
    )
    scheduler = cpu_scheduler(cache_manager)
    scheduler.eos_token_ids = set(eos_token_ids)
    scheduler.send_result = sent.extend

    def free_req(req):
        freed.append(req)
        req.table_idx = -1

    scheduler.flow.results.release = free_req
    return scheduler, scheduler.decode_manager, sent, freed


def _request(*, max_tokens=3, stop_strs=None):
    return Req(
        input_ids=torch.tensor([10, 11], dtype=torch.int32),
        table_idx=0,
        cached_len=0,
        output_len=max_tokens,
        uid=7,
        sampling_params=SamplingParams(
            max_tokens=max_tokens,
            stop_strs=[] if stop_strs is None else stop_strs,
        ),
        cache_handle=SimpleNamespace(),
    )


def _launch(batch, decode_manager):
    """Model Engine.forward_batch: advance launched state before settling last_data."""
    for req in batch.reqs:
        req.complete_one()
    decode_manager.filter_reqs(batch.reqs)


def _drain(scheduler, batch, token):
    last_data = (
        SimpleNamespace(batch=batch),
        ForwardOutput(
            None,
            torch.tensor([token], dtype=torch.int32),
            SimpleNamespace(synchronize=lambda: None),
        ),
    )
    Scheduler._process_last_data(scheduler, last_data)


def _token_replies(sent):
    return [message for message in sent if isinstance(message, DetokenizeMsg)]


def test_overlap_length_keeps_the_last_launched_token():
    scheduler, decode_manager, sent, freed = _scheduler()
    req = _request(max_tokens=3)

    last_batch = Batch(reqs=[req], decode_size=0)
    _launch(last_batch, decode_manager)

    # Each overlap iteration launches ongoing first, then settles last_batch.
    ongoing_batch = decode_manager.schedule_next_batch()
    assert ongoing_batch is not None
    _launch(ongoing_batch, decode_manager)
    _drain(scheduler, last_batch, 101)

    last_batch = ongoing_batch
    ongoing_batch = decode_manager.schedule_next_batch()
    assert ongoing_batch is not None
    _launch(ongoing_batch, decode_manager)
    _drain(scheduler, last_batch, 102)

    # All three forwards are now launched, but only two sampled tokens are settled.
    assert not req.can_decode
    assert req.input_ids.tolist() == [10, 11, 101, 102]
    assert req.table_idx != -1
    assert not _token_replies(sent)[-1].finished

    _drain(scheduler, ongoing_batch, 103)

    replies = _token_replies(sent)
    assert [message.next_token for message in replies] == [101, 102, 103]
    assert [message.finished for message in replies] == [False, False, True]
    assert replies[-1].finish_reason == "length"
    assert req.input_ids.tolist() == [10, 11, 101, 102, 103]
    assert freed == [req]


def test_non_overlap_length_still_returns_exact_budget():
    scheduler, decode_manager, sent, freed = _scheduler()
    req = _request(max_tokens=3)

    batch = Batch(reqs=[req], decode_size=0)
    for token in (101, 102, 103):
        _launch(batch, decode_manager)
        _drain(scheduler, batch, token)
        batch = decode_manager.schedule_next_batch()

    replies = _token_replies(sent)
    assert [message.next_token for message in replies] == [101, 102, 103]
    assert [message.finished for message in replies] == [False, False, True]
    assert replies[-1].finish_reason == "length"
    assert batch is None
    assert freed == [req]


def test_overlap_eos_still_wins_and_drops_speculative_next_token():
    scheduler, decode_manager, sent, freed = _scheduler(eos_token_ids={42})
    req = _request(max_tokens=3)

    last_batch = Batch(reqs=[req], decode_size=0)
    _launch(last_batch, decode_manager)
    ongoing_batch = decode_manager.schedule_next_batch()
    assert ongoing_batch is not None
    _launch(ongoing_batch, decode_manager)

    _drain(scheduler, last_batch, 42)
    _drain(scheduler, ongoing_batch, 99)

    replies = _token_replies(sent)
    assert len(replies) == 1
    assert replies[0].next_token == 42
    assert replies[0].finished and replies[0].finish_reason == "stop"
    assert req.input_ids.tolist() == [10, 11, 42]
    assert freed == [req]


def test_stop_string_still_wins_when_it_meets_the_length_limit():
    scheduler, decode_manager, sent, freed = _scheduler()
    req = _request(max_tokens=1, stop_strs=["END"])
    scheduler._match_stop_str = lambda _req: "END"
    batch = Batch(reqs=[req], decode_size=0)

    _launch(batch, decode_manager)
    _drain(scheduler, batch, 77)

    reply = _token_replies(sent)[0]
    assert reply.finished and reply.finish_reason == "stop"
    assert reply.matched_stop == "END"
    assert freed == [req]
