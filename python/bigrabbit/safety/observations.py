"""Assemble the probe inputs for an absolute token interval."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
import torch

from bigrabbit.third_party.safeserve import PAGE_SIZE as PAGE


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


class Rows:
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
                tensor = torch.cat([tensor, *(packets.popleft()[1] for _ in range(parts - 1))], dim=1)
            stop = min(first + len(tensor), end)
            if start < stop:
                blocks.append(tensor[start - first:stop - first])
                start = stop
        if start < end:
            raise ValueError(f"missing observation for {key} at position {start}")
        return blocks[0] if len(blocks) == 1 else torch.cat(blocks)

    def inputs(self, projection, start, end, finished, prefix):
        inputs, data = {}, None
        cached = projection.cached
        if cached:
            first = start
            if prefix is not None:
                if any(part.rows is None for part in prefix):
                    raise ValueError("reused prefix has no observation rows")
                self.history.extend(part.rows for part in prefix)
                first = sum(part.length for part in prefix)
            fresh = [self.take(key, first, end).float() for key in cached]
            self.history.append(torch.cat(fresh, dim=1))
            if not start or finished:
                if len(self.history) > 1:
                    self.history = [torch.cat(self.history)]
                data = self.history[0]
                if prefix is not None:
                    fresh = data.split([x.shape[1] for x in fresh], dim=1)
            inputs.update((key, (start, value)) for key, value in zip(cached, fresh))
        for key, ((lo, hi),) in self.windows.items():
            first, stop = max(start, lo), min(end, hi or end)
            if key not in cached and first < stop:
                inputs[key] = first, self.take(key, first, stop)
        return inputs, data

    def attention(self, layers, start, end):
        blocks = [self.take(("attention", layer), start, end).numpy() for layer in layers]
        for i, position in enumerate(range(start + 1, end + 1)):
            # A query explains the following token. Only visited four-token
            # groups contribute to SafeServe's logical sixteen-token pages.
            row = np.concatenate([block[i] for block in blocks])
            indices, mass = row.T
            valid = mass != 0
            indices = indices[valid]
            if (not np.isfinite(mass).all() or (indices < 0).any()
                    or (indices >= position).any()
                    or not np.isclose(mass.sum(), len(layers), atol=1e-3)):
                raise ValueError(f"incomplete attention at position {position}")
            pages, inverse = np.unique(indices.astype(np.int64) // PAGE, return_inverse=True)
            weights = np.bincount(inverse, weights=mass[valid]) / len(layers)
            yield position, dict(zip(pages.tolist(), weights.tolist()))
