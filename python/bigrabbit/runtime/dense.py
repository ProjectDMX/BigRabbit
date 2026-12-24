"""Keep consecutive dense layers in pinned host memory and copy each whole layer onto one of
two device slots just before it runs: even layers use slot 0, odd layers slot 1, so the next
layer copies while the current one computes.

A layer's device views stay bound to its slot; they hold its weights only while that layer
runs through ``run``.
"""

from __future__ import annotations

import torch
from bigrabbit.kernel.pinned import alloc_registered_bytes

from .streaming import WeightStream

_ALIGN = 256


def _align(nbytes: int) -> int:
    return -(-nbytes // _ALIGN) * _ALIGN


def _view(storage: torch.Tensor, offset: int, target: torch.Tensor) -> torch.Tensor:
    nbytes = target.numel() * target.element_size()
    return storage.narrow(0, offset, nbytes).view(target.dtype).view(target.shape)


class _Layer:
    """One layer's pinned bytes and the slot they are copied into."""

    def __init__(self, host: torch.Tensor, slot: torch.Tensor):
        self.host, self.slot = host, slot

    def prepare(self, slot: int, ahead: bool) -> int:
        return 1

    def copy(self, slot: int, offset: int) -> None:
        self.slot[:self.host.numel()].copy_(self.host, non_blocking=True)

    def activate(self, slot: int) -> None:
        pass

    def release(self, slot: int) -> None:
        pass


class DenseStream:
    def __init__(self, layouts: list[dict[str, torch.Tensor]], device: torch.device, *,
                 synchronous: bool = False, cyclic: bool = False):
        """``layouts``: per layer in execution order, each parameter name to its target
        (meta) tensor."""
        if not layouts or any(not layout for layout in layouts):
            raise ValueError("each streamed layer needs a nonempty layout")
        self.cyclic = cyclic and len(layouts) % 2 == 0 and not synchronous
        offsets, sizes = [], []
        for layout in layouts:
            offset, starts = 0, {}
            for name, target in layout.items():
                starts[name] = offset
                offset = _align(offset + target.numel() * target.element_size())
            offsets.append(starts)
            sizes.append(offset)
        slots = [torch.empty(max(sizes[parity::2]), dtype=torch.uint8, device=device)
                 for parity in range(min(len(sizes), 2))]
        self._host: dict[str, torch.Tensor] = {}
        self._device: dict[str, torch.Tensor] = {}
        self._layers = []
        for i, (layout, starts, size) in enumerate(zip(layouts, offsets, sizes)):
            try:
                host = alloc_registered_bytes(size)
            except RuntimeError as exc:
                import os
                available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
                raise RuntimeError(f"cannot pin layer {i}: {size} bytes, total {sum(sizes)} bytes, "
                                   f"approximately {available} bytes free host RAM") from exc
            slot = slots[i % 2]
            for name, target in layout.items():
                self._host[name] = _view(host, starts[name], target)
                self._device[name] = _view(slot, starts[name], target)
            self._layers.append(_Layer(host, slot))
        self._copy = None if synchronous else torch.cuda.Stream(device)
        self._stream = WeightStream(self._copy, items=1)
        self.first_bytes = sizes[0]
        self.layers = len(layouts)
        self.host_bytes = sum(sizes)
        self.device_bytes = sum(slot.numel() for slot in slots)

    def stage(self, name: str, source: torch.Tensor) -> torch.Tensor | None:
        """Write a CPU ``source`` into the host copy of ``name`` and return its device view;
        None when ``name`` is not streamed."""
        host = self._host.get(name)
        if host is None:
            return None
        if source.shape != host.shape:
            raise ValueError(f"{name}: checkpoint shape {tuple(source.shape)}, "
                             f"model shape {tuple(host.shape)}")
        host.copy_(source)
        return self._device[name]

    def prime(self):
        """Stage block zero outside a cyclic graph, with no outstanding side-stream work."""
        if self.cyclic:
            # Prime on the execution stream. An event recorded on an external
            # copy stream before capture would create an illegal graph dependency.
            self._layers[0].copy(0, 0)
            self._stream.current = self._layers[0]

    def cancel(self):
        """Join any outstanding prefetch on the current compute stream."""
        self._stream.cancel()

    def reset(self):
        """Drain and discard lookahead, including a partially submitted forward."""
        # Captured events may be invalid after a failed capture. Dense layers
        # own fixed storage, so drain both streams and discard all event state.
        if self._copy is not None:
            self._copy.synchronize()
        torch.cuda.current_stream().synchronize()
        self._stream = WeightStream(self._copy, items=1)

    def run(self, i: int, fn, *args, **kwargs):
        """Run one layer in order. A cyclic pass leaves block zero ready for reuse."""
        stream = self._stream
        try:
            stream.begin(self._layers[i])
            if i + 1 < self.layers:
                stream.hint_next(self._layers[i + 1])
            elif self.cyclic:
                stream.hint_next(self._layers[0])
            stream.wait(0)
            out = fn(*args, **kwargs)
            stream.complete()
            if self.cyclic and i + 1 == self.layers:
                # Rejoin the final copy before graph capture ends.
                stream.wait(0)
        except BaseException:
            stream.cancel()
            raise
        return out
