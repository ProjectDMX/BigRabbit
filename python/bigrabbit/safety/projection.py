"""Project rows in the target forward, including during graph capture."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from .probes import PREFIX_SCOPES


class Projection:
    def __init__(self, probes, device):
        from . import _dmi

        by_layer = defaultdict(list)
        self.columns = defaultdict(dict)
        self.sources = defaultdict(set)
        for probe in probes:
            for layer in probe.layers:
                self.sources[probe.key(layer)].add(probe.spec.scope)
                if probe.heads:
                    # Two readouts of a single guard artifact share one in-graph head.
                    heads = by_layer[layer]
                    weight, bias = probe.heads[layer]
                    col = next((i for i, (w, b) in enumerate(heads)
                                if bias == b and np.array_equal(weight, w)), len(heads))
                    if col == len(heads):
                        heads.append((weight, bias))
                    self.columns[layer][probe.spec.name] = col
        self.layers = {layer for _, layer in self.sources}
        self.cached = [key for key, scopes in self.sources.items() if scopes & PREFIX_SCOPES]
        self.groups = {}
        for layer, heads in by_layer.items():
            self.groups[layer] = []
            for start in range(0, len(heads), _dmi.max_heads):
                group = heads[start:start + _dmi.max_heads]
                weights, bias = zip(*group)
                size = _dmi.arena_size(len(group), len(weights[0]))
                arena = torch.empty(size, device=device, dtype=torch.float32)
                params = np.concatenate((*weights, bias))
                arena[:len(params)].copy_(torch.from_numpy(params))
                self.groups[layer].append((arena, len(group)))

    def capture(self, transport, batch, layer, hidden, last_indices):
        x = hidden.reshape(-1, hidden.shape[-1])
        for source in ("linear", "hidden"):
            key = (source, layer)
            if key not in self.sources:
                continue
            terminal = last_indices is not None and key not in self.cached
            rows = x
            if terminal:
                if (self.sources[key] == {"generated"} and not batch.decode_size
                        and all(req.device_len <= req.prompt_len for req in batch.reqs)):
                    continue
                rows = x.index_select(0, last_indices)
            elif self.sources[key] == {"last_prompt"}:
                continue
            if source == "linear":
                for head in self.groups[layer]:
                    transport.capture(batch, layer, rows, terminal, head=head)
            else:
                transport.capture(batch, layer, rows, terminal)
