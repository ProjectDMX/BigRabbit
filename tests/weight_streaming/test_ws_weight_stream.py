"""WeightStream driven by a hand-written weight group (prepare/copy/activate/release)."""

import pytest
import torch

from bigrabbit.runtime.streaming import WeightStream

ITEMS = 2
SLOW = 200_000_000  # GPU sleep cycles, ~0.1 s: long enough to expose a missing wait

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


class Group:
    """One weight group. Equality by name decides whether begin reuses it."""

    def __init__(self, name, log, *, fits=True, fail_prepare=False, fail_copy_at=None,
                 device=None, slow=(), on_release=None):
        self.name, self.log, self.fits = name, log, fits
        self.fail_prepare, self.fail_copy_at = fail_prepare, fail_copy_at
        self.device, self.slow, self.on_release = device, set(slow), on_release
        self.buffers, self.done = {}, {}

    def __eq__(self, other):
        return isinstance(other, Group) and other.name == self.name

    def __hash__(self):
        return hash(self.name)

    def value(self, offset):
        return float(10 * (ord(self.name[0]) - ord("a") + 1) + offset + 1)

    def prepare(self, slot, ahead):
        self.log.append(("prepare", self.name, slot, ahead))
        if ahead and not self.fits:
            return None
        self.log.append(("mapped", self.name, slot))
        if self.device is not None:
            self.buffers[slot] = [torch.zeros(1, device=self.device) for _ in range(ITEMS)]
        if self.fail_prepare:
            raise RuntimeError("prepare failed")
        return ITEMS

    def copy(self, slot, offset):
        self.log.append(("copy", self.name, slot, offset))
        if offset == self.fail_copy_at:
            raise RuntimeError("copy failed")
        if self.device is not None:
            if offset in self.slow:
                torch.cuda._sleep(SLOW)
            self.buffers[slot][offset].fill_(self.value(offset))
            event = torch.cuda.Event()
            event.record()
            self.done[offset] = event

    def activate(self, slot):
        self.log.append(("activate", self.name, slot))

    def release(self, slot):
        self.log.append(("release", self.name, slot))
        if self.on_release is not None:
            self.on_release(self, slot)


def _entries(log, kind, name=None):
    return [e for e in log if e[0] == kind and (name is None or e[1] == name)]


def _slot(log, name):
    return _entries(log, "prepare", name)[-1][2]


# ---- synchronous path (copy_stream=None) ----------------------------------------------

def test_begin_loads_then_activates():
    log = []
    stream = WeightStream(None, ITEMS)
    assert stream.current is None and stream.prefetched is None
    a = Group("a", log)
    stream.begin(a)
    assert log[0][:2] == ("prepare", "a") and log[0][3] is False
    slot = log[0][2]
    assert sorted(e[3] for e in _entries(log, "copy", "a")) == list(range(ITEMS))
    assert _entries(log, "activate", "a") == [("activate", "a", slot)]
    assert log.index(("activate", "a", slot)) > max(log.index(e) for e in _entries(log, "copy"))
    assert stream.current == a and stream.prefetched is None


def test_begin_equal_group_is_reused_without_reloading():
    log = []
    stream = WeightStream(None, ITEMS)
    stream.begin(Group("a", log))
    before = list(log)
    stream.begin(Group("a", log))  # equal, distinct object
    assert log == before


def test_begin_another_group_while_active_raises_without_changes():
    log = []
    stream = WeightStream(None, ITEMS)
    a = Group("a", log)
    stream.begin(a)
    before = list(log)
    with pytest.raises(RuntimeError):
        stream.begin(Group("b", log))
    assert log == before and stream.current == a


def test_sync_hint_next_is_always_false():
    log = []
    stream = WeightStream(None, ITEMS)
    stream.begin(Group("a", log))
    for fits in (True, False):
        assert stream.hint_next(Group("b", log, fits=fits)) is False
        assert stream.prefetched is None
    assert not [e for e in log if e[1] == "b" and e[0] in ("copy", "activate", "release")]


def test_complete_without_active_group_raises():
    stream = WeightStream(None, ITEMS)
    with pytest.raises(RuntimeError):
        stream.complete()


def test_complete_without_prefetch_returns_current_and_returns_none():
    log = []
    stream = WeightStream(None, ITEMS)
    stream.begin(Group("a", log))
    stream.wait(0)
    stream.wait(0)
    assert stream.complete() is None
    assert _entries(log, "release", "a") == [("release", "a", _slot(log, "a"))]
    assert stream.current is None and stream.prefetched is None
    stream.begin(Group("b", log))
    assert stream.current == Group("b", log)


def test_cancel_returns_current_group():
    log = []
    stream = WeightStream(None, ITEMS)
    stream.begin(Group("a", log))
    stream.cancel()
    assert _entries(log, "release", "a") == [("release", "a", _slot(log, "a"))]
    assert stream.current is None and stream.prefetched is None


def test_forget_drops_without_release():
    log = []
    stream = WeightStream(None, ITEMS)
    stream.begin(Group("a", log))
    stream.forget()
    assert _entries(log, "release") == []
    assert stream.current is None and stream.prefetched is None
    stream.begin(Group("b", log))
    assert stream.current == Group("b", log)


@pytest.mark.parametrize("failure", [{"fail_prepare": True}, {"fail_copy_at": 1}, {"fail_copy_at": 0}])
def test_failure_inside_begin_is_reclaimed_by_cancel(failure):
    log = []
    stream = WeightStream(None, ITEMS)
    broken = Group("a", log, **failure)
    with pytest.raises(RuntimeError):
        stream.begin(broken)
    stream.cancel()
    assert _entries(log, "release", "a") == [("release", "a", _slot(log, "a"))]
    assert _entries(log, "activate", "a") == []
    assert stream.current is None and stream.prefetched is None
    stream.begin(Group("b", log))
    assert stream.current == Group("b", log)


# ---- copy stream ----------------------------------------------------------------------

@needs_cuda
def test_hint_next_prefetches_and_complete_promotes_without_recopy():
    log = []
    stream = WeightStream(torch.cuda.Stream(), ITEMS)
    a, b = Group("a", log, device="cuda"), Group("b", log, device="cuda")
    stream.begin(a)
    assert stream.hint_next(b) is True
    assert stream.prefetched == b
    assert _entries(log, "prepare", "b")[0][3] is True
    copies = len(_entries(log, "copy", "b"))
    assert copies == ITEMS
    assert stream.complete() is None
    assert stream.current == b and stream.prefetched is None
    assert _entries(log, "release", "a") == [("release", "a", _slot(log, "a"))]
    assert len(_entries(log, "copy", "b")) == copies
    assert _entries(log, "release", "b") == []
    for offset in range(ITEMS):
        stream.wait(offset)
        assert b.buffers[_slot(log, "b")][offset].item() == b.value(offset)
    assert stream.complete() is None


@needs_cuda
def test_hint_next_without_space_changes_nothing():
    log = []
    stream = WeightStream(torch.cuda.Stream(), ITEMS)
    a = Group("a", log, device="cuda")
    stream.begin(a)
    before = list(log)
    assert stream.hint_next(Group("b", log, fits=False, device="cuda")) is False
    added = log[len(before):]
    assert log[:len(before)] == before
    assert [e[0] for e in added] == ["prepare"] and added[0][3] is True
    assert stream.prefetched is None and stream.current == a
    assert stream.complete() is None


@needs_cuda
def test_hint_next_state_errors():
    log = []
    stream = WeightStream(torch.cuda.Stream(), ITEMS)
    with pytest.raises(RuntimeError):
        stream.hint_next(Group("a", log, device="cuda"))
    stream.begin(Group("a", log, device="cuda"))
    assert stream.hint_next(Group("b", log, device="cuda")) is True
    with pytest.raises(RuntimeError):
        stream.hint_next(Group("c", log, device="cuda"))
    stream.cancel()


@needs_cuda
def test_wait_orders_reads_after_only_that_item():
    log = []
    stream = WeightStream(torch.cuda.Stream(), ITEMS)
    a = Group("a", log, device="cuda", slow={1})
    torch.cuda.synchronize()
    # A fresh compute stream, so nothing earlier in the process is queued ahead of the read.
    with torch.cuda.stream(torch.cuda.Stream()):
        stream.begin(a)
        slot = _slot(log, "a")
        stream.wait(0)
        first = a.buffers[slot][0].clone()
        read = torch.cuda.Event()
        read.record()
        read.synchronize()
        assert first.item() == a.value(0)
        assert not a.done[1].query(), "reading item 0 waited for item 1"
        stream.wait(1)
        stream.wait(1)
        second = a.buffers[slot][1].clone()
        torch.cuda.synchronize()
        assert second.item() == a.value(1)
        stream.cancel()


def _overwrite_on_release(group, slot):
    # The owner reuses the slot on the current stream as soon as it gets it back.
    for buffer in group.buffers[slot]:
        buffer.fill_(-1.0)


@needs_cuda
def test_cancel_returns_both_groups_only_after_their_copies():
    log = []
    stream = WeightStream(torch.cuda.Stream(), ITEMS)
    a = Group("a", log, device="cuda", slow={1}, on_release=_overwrite_on_release)
    b = Group("b", log, device="cuda", slow={0, 1}, on_release=_overwrite_on_release)
    torch.cuda.synchronize()
    stream.begin(a)
    assert stream.hint_next(b) is True
    stream.cancel()  # b was never read
    torch.cuda.synchronize()
    assert {e[1] for e in _entries(log, "release")} == {"a", "b"}
    assert len(_entries(log, "release")) == 2
    for group in (a, b):
        for buffer in group.buffers[_slot(log, group.name)]:
            assert buffer.item() == -1.0, "a copy landed after the slot was handed back"
    assert stream.current is None and stream.prefetched is None


@needs_cuda
def test_complete_returns_current_after_its_copy_and_prior_reads():
    log = []
    stream = WeightStream(torch.cuda.Stream(), ITEMS)
    a = Group("a", log, device="cuda", slow={1}, on_release=_overwrite_on_release)
    torch.cuda.synchronize()
    stream.begin(a)
    slot = _slot(log, "a")
    stream.wait(1)
    read = a.buffers[slot][1].clone()
    assert stream.complete() is None
    torch.cuda.synchronize()
    assert read.item() == a.value(1)
    assert all(buffer.item() == -1.0 for buffer in a.buffers[slot])


@needs_cuda
@pytest.mark.parametrize("failure", [{"fail_prepare": True}, {"fail_copy_at": 1}])
def test_prefetch_failure_is_reclaimed_by_cancel(failure):
    log = []
    stream = WeightStream(torch.cuda.Stream(), ITEMS)
    stream.begin(Group("a", log, device="cuda"))
    with pytest.raises(RuntimeError):
        stream.hint_next(Group("b", log, device="cuda", **failure))
    stream.cancel()
    torch.cuda.synchronize()
    assert {e[1] for e in _entries(log, "release")} == {"a", "b"}
    assert stream.current is None and stream.prefetched is None
    stream.begin(Group("c", log, device="cuda"))
    stream.cancel()
