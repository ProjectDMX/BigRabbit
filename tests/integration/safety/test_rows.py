"""Reassemble per-request probe rows from transport packets."""

import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from bigrabbit.engine.observations import Observations
from bigrabbit.safety.observations import Prefix, Rows

HIDDEN, LINEAR = ("hidden", 1), ("linear", 3)


def rows(n, width=2, offset=0.):
    return torch.arange(n * width, dtype=torch.float32).reshape(n, width) + offset


def linear(n, width=2, offset=0.):
    return rows(n, width, offset).numpy()


def make(cached=(LINEAR,), windows=None):
    # Layer 3 projects two head groups. Each group arrives as its own packet.
    projection = SimpleNamespace(groups={3: [object(), object()]}, cached=list(cached))
    return projection, Rows(projection, windows or {})


def test_add_rewinds_between_complete_rows():
    _, r = make()
    old, new = rows(12), rows(12, offset=100.)
    r.add(HIDDEN, 0, old[:10])
    r.add(HIDDEN, 10, old[10:])
    # Re-admission restarts prefill at a shorter cache hit.
    r.add(HIDDEN, 4, new[4:])
    assert len(r.pending[HIDDEN]) == 1
    assert torch.equal(r.take(HIDDEN, 4, 12), new[4:])


def test_add_keeps_head_groups_of_one_row_together():
    _, r = make()
    first, second = linear(8), linear(8, offset=50.)
    r.add(LINEAR, 0, first)
    # The second head group starts at the same position. It is not a rewind.
    r.add(LINEAR, 0, second)
    assert len(r.pending[LINEAR]) == 2
    assert np.array_equal(r.take(LINEAR, 0, 8), np.concatenate([first, second], axis=1))


def test_add_at_exact_boundary_appends():
    _, r = make()
    x = rows(12)
    r.add(HIDDEN, 0, x[:8])
    r.add(HIDDEN, 8, x[8:])
    assert len(r.pending[HIDDEN]) == 2
    assert torch.equal(r.take(HIDDEN, 0, 12), x)


def test_take_across_packets():
    _, r = make()
    x = rows(20)
    for a, b in ((0, 5), (5, 6), (6, 20)):
        r.add(HIDDEN, a, x[a:b])
    assert torch.equal(r.take(HIDDEN, 3, 20), x[3:])
    assert not r.pending[HIDDEN]


def test_take_skips_stale_packets():
    _, r = make()
    x = rows(10)
    r.add(HIDDEN, 0, x[:4])
    r.add(HIDDEN, 4, x[4:])
    assert torch.equal(r.take(HIDDEN, 4, 10), x[4:])


def test_take_reports_a_gap():
    _, r = make()
    x = rows(10)
    r.add(HIDDEN, 0, x[:4])
    r.add(HIDDEN, 6, x[6:])
    with pytest.raises(ValueError, match=r"missing observation for \('hidden', 1\) at position 4"):
        r.take(HIDDEN, 0, 10)
    _, r = make()
    with pytest.raises(ValueError, match="at position 0"):
        r.take(HIDDEN, 0, 1)


def test_take_drops_rows_past_the_committed_end():
    _, r = make()
    draft, verified = rows(10), rows(4, offset=100.)
    # Rows past the accepted tokens belong to rejected speculation.
    r.add(HIDDEN, 0, draft)
    assert torch.equal(r.take(HIDDEN, 0, 6), draft[:6])
    r.add(HIDDEN, 6, verified)
    assert torch.equal(r.take(HIDDEN, 6, 10), verified)


def packets(r, x, start, end):
    """Send ``x[start:end]`` as two head groups, split into random packets."""
    cuts = sorted({start, end, *random.sample(range(start, end), min(2, end - start))})
    for a, b in zip(cuts, cuts[1:]):
        r.add(LINEAR, a, x[a:b, :2])
        r.add(LINEAR, a, x[a:b, 2:])


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("reused", [0, 7])
def test_inputs_history_covers_the_request(seed, reused):
    random.seed(seed)
    projection, r = make(windows={HIDDEN: ((5, 9),)})
    x = linear(40, width=4)
    prefix = None
    if reused:
        head, tail = Prefix(reused, torch.from_numpy(x[:reused])).split(3)
        prefix = [head, tail]
    ends = sorted(random.sample(range(reused + 1, 40), 3)) + [40]
    start = 0
    for end in ends:
        packets(r, x, reused if prefix else start, end)
        window = max(start, 5), min(end, 9)
        if window[0] < window[1]:
            r.add(HIDDEN, window[0], rows(window[1] - window[0]))
        inputs, data = r.inputs(projection, start, end, end == 40, prefix)
        # The retained history always covers exactly [0, end).
        assert sum(len(blocks[0]) for blocks in r.history) == end
        first, value = inputs[LINEAR]
        assert first == start
        assert np.array_equal(value, x[start:end] if not prefix else x[:end])
        if start == 0 or end == 40:
            assert len(r.history) == 1 and np.array_equal(data, x[:end])
        else:
            assert data is None
        assert (inputs[HIDDEN][0] if HIDDEN in inputs else None) == (
            window[0] if window[0] < window[1] else None)
        start, prefix = end, None


def test_rows_less_prefix_is_rejected():
    projection, r = make()
    r.add(LINEAR, 4, linear(4))
    r.add(LINEAR, 4, linear(4))
    with pytest.raises(ValueError, match="reused prefix has no observation rows"):
        r.inputs(projection, 0, 8, True, [Prefix(4)])
    assert r.history == []


class Backend:
    def __init__(self, errors):
        self.errors = errors
        self.config = SimpleNamespace(policies=SimpleNamespace(active={}), mode="monitor")
        self.attention_layers, self.full_prompt = (), True

    def commit(self, steps):
        data = {s.uid: rows(s.end) for s in steps if s.uid not in self.errors}
        return dict(self.errors), {}, data

    prefix = staticmethod(Prefix)


def request(uid, prompt=8):
    return SimpleNamespace(uid=uid, input_ids=torch.zeros(prompt + 1, dtype=torch.long), prompt_len=prompt,
                           reused_prefix=None, prefix_data=None)


@pytest.mark.parametrize("primary", [True, False])
def test_errored_request_offers_no_prefix(primary):
    failed = {1: "safety monitoring failed: boom"}
    tp = SimpleNamespace(is_primary=lambda: primary, size=1 if primary else 2)
    observations = Observations(Backend(failed), tp)
    observations.group = None
    reqs = [request(0), request(1), request(2)]
    batch = SimpleNamespace(reqs=reqs)

    def broadcast(shared, src, group):
        # Rank zero's verdicts reach every rank.
        shared[0] = dict(failed)

    with patch("torch.distributed.broadcast_object_list", side_effect=broadcast) as sent:
        errors, _ = observations.commit(batch, [1, 1, 1], [])
    assert errors == failed and sent.called is not primary
    assert reqs[1].prefix_data is None
    for req in (reqs[0], reqs[2]):
        assert req.prefix_data.length == 8
        assert (req.prefix_data.rows is not None) is primary
