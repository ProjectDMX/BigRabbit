"""BigRabbit uses the published SafeServe package without patches."""
import pytest
import safeserve

import bigrabbit.third_party.safeserve as alias
from bigrabbit.safety.gate import FrameGate


def test_former_path_exports_the_same_objects():
    assert alias.__all__ == safeserve.__all__
    assert all(getattr(alias, name) is getattr(safeserve, name) for name in safeserve.__all__)


def test_gate_releases_frames_in_order():
    gate = FrameGate()
    frames = [object(), object()]
    for frame in frames:
        gate.push_frame(frame)
    assert gate.close(True) == frames
    with pytest.raises(ValueError, match="open turn gate"):
        gate.push_frame("late")


def test_gate_drops_frames_of_a_refused_turn():
    gate = FrameGate()
    gate.push_frame("held")
    assert gate.close(False) == []
    with pytest.raises(ValueError, match="open turn gate"):
        gate.push_frame("late")
