"""Observable executor state after a wave fails while opening or advancing.

The collaborators are mocks: a failure is injected at one step and the executor must
re-raise it, drop the wave and cancel the expert session if it was opened. No prefill
execution session is involved any more.
"""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from bigrabbit.core import Batch, Req, SamplingParams
from bigrabbit.engine.geometry import Geometry
from bigrabbit.engine.resident_execution import ResidentWaveExecutor


def _executor(stage_count=2):
    batches, experts = mock.MagicMock(), mock.MagicMock()
    experts.preferred_group_size.return_value = 2
    experts.open_resident_wave.return_value.stage_count = stage_count
    return ResidentWaveExecutor(batches, experts), batches, experts


def _batch():
    req = Req(input_ids=torch.arange(1, 65, dtype=torch.int32), table_idx=0, cached_len=0,
              output_len=4, uid=1, sampling_params=SamplingParams(max_tokens=4),
              cache_handle=SimpleNamespace())
    return Batch(reqs=[req], decode_size=0)


def _assert_dropped(executor):
    assert executor.active is False
    assert executor.wave_reqs == []
    with pytest.raises(RuntimeError):
        executor.prefill_batch


def _open(executor):
    executor.open_wave(_batch(), Geometry(64, 32, 2), None)


# Each injector makes one step raise.
OPEN_STEPS = {
    "build wave input": lambda b, e, err: setattr(b.wave_input, "side_effect", err),
    "initialize prefill state": lambda b, e, err: setattr(
        b.engine.layered_execution_adapter.initialize_prefill_state, "side_effect", err),
    "open expert session": lambda b, e, err: setattr(e.open_resident_wave, "side_effect", err),
}

ADVANCE_STEPS = {
    "begin stage": lambda b, e, err: setattr(e.open_resident_wave.return_value.begin, "side_effect", err),
    "begin layer group": lambda b, e, err: setattr(
        b.engine.layered_execution_adapter.begin_group, "side_effect", err),
    "run layer group": lambda b, e, err: setattr(
        b.engine.layered_execution_adapter.advance_group, "side_effect", err),
    "complete stage": lambda b, e, err: setattr(
        e.open_resident_wave.return_value.complete, "side_effect", err),
}


def test_fresh_executor_has_no_wave():
    executor, _, _ = _executor()
    _assert_dropped(executor)


@pytest.mark.parametrize("step", OPEN_STEPS)
def test_open_wave_failure_drops_the_wave_and_cancels_sessions(step):
    executor, batches, experts = _executor()
    err = RuntimeError(f"boom at {step}")
    OPEN_STEPS[step](batches, experts, err)
    with pytest.raises(RuntimeError) as raised:
        _open(executor)
    assert raised.value is err
    _assert_dropped(executor)
    session = experts.open_resident_wave.return_value
    session_opened = step != "open expert session" and experts.open_resident_wave.called
    assert session.cancel.call_count == (1 if session_opened else 0)
    batches.cache.open_prefill_execution.assert_not_called()

    OPEN_STEPS[step](batches, experts, None)
    opened = experts.open_resident_wave.call_count
    _open(executor)
    assert executor.active is True
    assert experts.open_resident_wave.call_count == opened + 1


@pytest.mark.parametrize("step", ADVANCE_STEPS)
def test_advance_wave_failure_drops_the_wave_and_cancels_sessions(step):
    executor, batches, experts = _executor()
    _open(executor)
    assert executor.active is True
    err = RuntimeError(f"boom at {step}")
    ADVANCE_STEPS[step](batches, experts, err)
    with pytest.raises(RuntimeError) as raised:
        executor.advance_wave()
    assert raised.value is err
    _assert_dropped(executor)
    experts.open_resident_wave.return_value.cancel.assert_called_once()
    batches.cache.open_prefill_execution.assert_not_called()

    ADVANCE_STEPS[step](batches, experts, None)
    _open(executor)
    assert executor.active is True
