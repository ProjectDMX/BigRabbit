"""After cancel(), reads and writes queued on the current stream run after every copy the
stream already submitted, including a group whose copy raised after submitting only part of
its banks. Reusing the storage therefore never reads stale data and is never overwritten
by an in-flight copy. Adapted from the user's public-contract probe."""

import pytest
import torch

from bigrabbit.runtime.streaming import WeightStream

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

DELAY = 100_000_000  # GPU sleep cycles before each copy, long enough to expose a missing wait


class CopyFailed(Exception):
    pass


class Group:
    """One item with two banks. A failing copy submits bank 0, then raises on the host."""

    def __init__(self, *, fail=False, delay=True):
        self.fail, self.delay = fail, delay
        self.source = torch.tensor([[1], [2]], dtype=torch.int32, pin_memory=True)
        self.banks = torch.zeros_like(self.source, device="cuda")
        self.seen = torch.full_like(self.banks, -1)

    def prepare(self, slot, ahead):
        return 1

    def copy(self, slot, offset):
        if self.delay:
            torch.cuda._sleep(DELAY)
        self.banks[0].copy_(self.source[0], non_blocking=True)
        if self.fail:
            raise CopyFailed
        self.banks[1].copy_(self.source[1], non_blocking=True)

    def activate(self, slot):
        pass

    def release(self, slot):
        # The owner reads the storage back, then reuses it, on the current stream.
        self.seen.copy_(self.banks)
        self.banks.fill_(9)

    def result(self):
        torch.cuda.synchronize()
        return self.seen.flatten().tolist(), self.banks.flatten().tolist()


@pytest.fixture(autouse=True)
def _own_compute_stream():
    with torch.cuda.stream(torch.cuda.Stream()):
        yield


def test_control_shows_overlap_without_a_stream_wait():
    """Without a wait the release overtakes the delayed copy, so the cases below can tell."""
    control = Group()
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        control.copy(None, 0)
    control.release(None)
    assert control.result() != ([1, 2], [9, 9])


@pytest.mark.parametrize("ahead", [False, True], ids=["current", "prefetch"])
@pytest.mark.parametrize("fail", [False, True], ids=["whole", "partial"])
def test_cancel_orders_reuse_after_submitted_copies(ahead, fail):
    stream = WeightStream(torch.cuda.Stream(), items=2)
    group = Group(fail=fail)
    if ahead:
        stream.begin(Group(delay=False))
        stream.wait(0)
    torch.cuda.synchronize()
    raised = False
    try:
        if ahead:
            assert stream.hint_next(group), "a single-item prefetch was declined"
        else:
            stream.begin(group)
    except CopyFailed:
        raised = True
    finally:
        stream.cancel()
    seen, final = group.result()
    assert raised == fail
    assert seen == [1, 0 if fail else 2], "the release read the storage before the copy landed"
    assert final == [9, 9], "an in-flight copy overwrote the reused storage"
    assert stream.current is None and stream.prefetched is None
