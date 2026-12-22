"""Assemble the probe inputs for an absolute token interval."""
from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import torch
from safeserve import PAGE_SIZE as PAGE


@dataclass(frozen=True)
class Prefix:
    """The primary rank retains projections. Other ranks only track their coverage."""

    length: int
    rows: torch.Tensor | None = None

    def segment(self, start, end):
        if end > self.length:
            return None
        return Prefix(end - start, None if self.rows is None else self.rows[start:end].clone())

    def split(self, pos):
        if self.rows is None:
            return Prefix(pos), Prefix(self.length - pos)
        return Prefix(pos, self.rows[:pos]), Prefix(self.length - pos, self.rows[pos:])


class PageMass(Mapping):
    """One query's attention by page. The dictionary exists only once something reads it."""
    __slots__ = ("pages", "mass", "_dict")

    def __init__(self, pages, mass):
        self.pages, self.mass = pages, mass
        self._dict = None

    def dict(self):
        if self._dict is None:
            self._dict = dict(zip(self.pages.tolist(), self.mass.tolist()))
        return self._dict

    def __getitem__(self, page):
        return self.dict()[page]

    def __iter__(self):
        return iter(self.dict())

    def __len__(self):
        return len(self.pages)

    def items(self):
        return self.dict().items()

    def __repr__(self):
        return repr(self.dict())


@dataclass(slots=True)
class Round:
    """The rows one request committed in a step. ``error`` fails this request alone."""

    record: object
    start: int
    end: int
    inputs: dict = field(default_factory=dict)
    data: torch.Tensor | None = None
    blocks: list = field(default_factory=list)  # attention rows by layer, for queries from ``query``
    query: int = 0
    attention: list = field(default_factory=list)  # (position, PageMass) of each explained token
    error: Exception | None = None


class AttentionFold:
    """Sums attention rows by page. The arrays are kept between rounds, so their memory stays mapped."""

    ROWS = 128  # per pass, so that a pass stays in the CPU cache

    def __init__(self):
        self.arrays = ()

    def _reserve(self, rows, width):
        if not self.arrays or self.arrays[0].shape[0] < rows or self.arrays[0].shape[1] != width:
            shape = max(rows, self.ROWS), width
            self.arrays = [np.empty(shape, t) for t in (np.float32, np.float32, bool, bool, np.int32, np.int64, np.float64)]
        return [x[:rows] for x in self.arrays]

    def __call__(self, rounds):
        """Fill ``attention`` of each round from its blocks. An invalid row fails its own round."""
        members, rows = [], 0
        for r in rounds:
            count = len(r.blocks[0]) if r.blocks else 0
            if not count:
                continue
            if members and rows + count > self.ROWS:
                self._fold(members, rows)
                members, rows = [], 0
            members.append((r, rows, rows + count))
            rows += count
        if members:
            self._fold(members, rows)

    def _fold(self, members, rows):
        layers = len(members[0][0].blocks)
        width = max(sum(block.shape[1] for block in r.blocks) for r, _, _ in members)
        indices, mass, inside, used, pages, bins, weights = self._reserve(rows, width)
        # A query explains the following token.
        positions = np.empty(rows, np.int64)
        for r, a, b in members:
            positions[a:b] = np.arange(r.query + 1, r.query + 1 + b - a)
            left = 0
            for block in r.blocks:
                right = left + block.shape[1]
                indices[a:b, left:right] = block[..., 0]
                mass[a:b, left:right] = block[..., 1]
                left = right
            indices[a:b, left:] = mass[a:b, left:] = 0
        np.not_equal(mass, 0, out=used)
        # Shorter contexts leave padding. No row needs the columns after the last mass.
        filled = np.flatnonzero(used.any(axis=0))
        width = filled[-1] + 1 if len(filled) else 0
        indices, mass, inside, used, pages, bins, weights = (
            x[:, :width] for x in (indices, mass, inside, used, pages, bins, weights))
        # Only visited four-token groups contribute to SafeServe's logical sixteen-token
        # pages, and all of them precede the explained token.
        np.less(indices, positions[:, None].astype(np.float32), out=inside)
        inside &= indices >= 0
        valid = ~(used > inside).any(axis=1)
        # Each row has bins for the pages up to its own position.
        sizes = (positions - 1) // PAGE + 1
        ends = np.cumsum(sizes)
        starts = ends - sizes
        np.copyto(indices, 0, where=np.logical_not(inside, out=inside))
        np.copyto(pages, indices, casting="unsafe")
        pages //= PAGE
        np.add(pages, starts[:, None], out=bins)
        np.copyto(weights, mass)
        total = np.bincount(bins.ravel(), weights=weights.ravel(), minlength=ends[-1])
        # Summed by page, a row does not depend on the width of the others. A sum that is
        # not finite is not close either.
        valid &= np.isclose(np.add.reduceat(total, starts), layers, atol=1e-3)
        if not valid.all():
            for r, a, b in members:
                if not valid[a:b].all():
                    r.error = ValueError(f"incomplete attention at position {positions[a + valid[a:b].argmin()]}")
            if not valid.any():
                return  # without any mass, bincount returned integers, which cannot be divided in place
        total /= layers
        visited = np.flatnonzero(total)
        stops = np.searchsorted(visited, ends)
        shares = total[visited]
        visited -= np.repeat(starts, np.diff(stops, prepend=0))
        stops = [0, *stops.tolist()]
        for r, a, b in members:
            if r.error is not None:
                continue
            # Copies for this request alone, which can outlive the others by a whole turn.
            first = stops[a]
            own, share = visited[first:stops[b]].copy(), shares[first:stops[b]].copy()
            for row in range(a, b):
                left, right = stops[row] - first, stops[row + 1] - first
                r.attention.append((r.query + 1 + row - a, PageMass(own[left:right], share[left:right])))


def _cat(blocks, axis):
    return torch.cat(blocks, axis) if torch.is_tensor(blocks[0]) else np.concatenate(blocks, axis)


class Rows:
    """Rows of each source by position: torch tensors for "hidden", NumPy arrays for the others.

    The NumPy arrays are views, which keep the transport's pooled buffers out of its pool. The
    commit that consumes them lets go of them. Whatever stays for the turn is copied."""

    def __init__(self, projection, windows):
        self.windows = windows
        self.groups = projection.groups
        self.pending = defaultdict(deque)
        self.history = []

    def add(self, key, start, tensor):
        packets = self.pending[key]
        if packets:
            first, previous = packets[-1]
            # Re-admission can restart prefill at a different cache hit. Only
            # rewind between complete rows, never between their DMI head groups.
            if start < first + len(previous) and len(packets) % self.parts(key) == 0:
                packets.clear()
        packets.append((start, tensor))

    def parts(self, key):
        return len(self.groups[key[1]]) if key[0] == "linear" else 1

    def take(self, key, start, end):
        blocks = []
        packets = self.pending[key]
        parts = self.parts(key)
        while start < end and packets:
            first, tensor = packets.popleft()
            if first > start:
                break
            if parts > 1:
                tensor = _cat([tensor, *(packets.popleft()[1] for _ in range(parts - 1))], 1)
            stop = min(first + len(tensor), end)
            if start < stop:
                blocks.append(tensor[start - first:stop - first])
                start = stop
        if start < end:
            raise ValueError(f"missing observation for {key} at position {start}")
        return blocks[0] if len(blocks) == 1 else _cat(blocks, 0)

    def inputs(self, projection, start, end, finished, prefix):
        inputs, data = {}, None
        cached = projection.cached
        if cached:
            first = start
            if prefix is not None:
                if any(part.rows is None for part in prefix):
                    raise ValueError("reused prefix has no observation rows")
                self.history.extend((part.rows,) for part in prefix)
                first = sum(part.length for part in prefix)
            fresh = [self.take(key, first, end) for key in cached]
            # The history lasts a turn, and a prefix longer. A view would keep a whole step's buffer that long.
            self.history.append([x.clone() if torch.is_tensor(x) else x.copy() for x in fresh])
            if not start or finished:
                blocks = [[torch.as_tensor(x).float() for x in block] for block in self.history]
                data = torch.cat([block[0] if len(block) == 1 else torch.cat(block, dim=1) for block in blocks])
                self.history = [(data,)]
                if prefix is not None:
                    fresh = data.split([x.shape[1] for x in fresh], dim=1)
                    fresh = [x if key[0] == "hidden" else x.numpy() for key, x in zip(cached, fresh)]
            inputs.update((key, (start, value.float() if key[0] == "hidden" else value))
                          for key, value in zip(cached, fresh))
        for key, ((lo, hi),) in self.windows.items():
            first, stop = max(start, lo), min(end, hi or end)
            if key not in cached and first < stop:
                inputs[key] = first, self.take(key, first, stop)
        return inputs, data

    def attention(self, layers, start, end):
        return [self.take(("attention", layer), start, end) for layer in layers]
