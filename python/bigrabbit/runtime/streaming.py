"""Copy weight groups onto the device ahead of their readers.

A provider hands over groups in execution order. The stream keeps the group being read and
at most one group prefetched behind it, each in its own plan slot (0 or 1) with one ready
event per item. A group decides what its items and slots mean:

- ``prepare(slot, ahead)`` plans the copies on the compute stream and returns the item count;
  a prefetch (``ahead``) that does not fit returns None and changes nothing.
- ``copy(slot, offset)`` enqueues one item's copy on the current stream.
- ``activate(slot)`` makes a prepared group the one being read.
- ``release(slot)`` gives its storage back, after its copies and last reads.
"""

from __future__ import annotations

import torch


class WeightStream:
    def __init__(self, copy_stream: torch.cuda.Stream | None, items: int) -> None:
        """``copy_stream`` None copies synchronously on the current stream (CPU)."""
        self._copy = copy_stream
        if copy_stream is not None:
            self._ready = [[torch.cuda.Event() for _ in range(items)] for _ in range(2)]
            self._planned = torch.cuda.Event()
            self._released = torch.cuda.Event()
        self._items = [0, 0]
        self._slot = 0
        self.current = None
        self.prefetched = None

    def begin(self, group) -> None:
        """Make ``group`` the one being read, loading it unless it already is."""
        if group == self.current:
            return
        if self.current is not None:
            raise RuntimeError("another weight group is still active")
        if self._copy is not None:
            # The storage a released group kept may be reused only after its last reads; waiting
            # on an event never recorded is a no-op.
            torch.cuda.current_stream().wait_event(self._released)
        # Owned before it changes anything, so cancel() releases it after any failure.
        self._slot, self.current, self._items[0] = 0, group, 0
        self._items[0] = group.prepare(0, False)
        self._copy_items(group, 0)
        group.activate(0)

    def hint_next(self, group) -> bool:
        """Start copying ``group`` beside the current one; False when it does not fit."""
        if self._copy is None:
            return False
        if self.current is None:
            raise RuntimeError("next-group prefetch requires an active weight group")
        if self.prefetched is not None:
            raise RuntimeError("a next weight group is already prefetched")
        slot = 1 - self._slot
        self.prefetched, self._items[slot] = group, 0
        items = group.prepare(slot, True)
        if items is None:
            self.prefetched = None
            return False
        self._items[slot] = items
        self._copy_items(group, slot)
        return True

    def wait(self, offset: int) -> None:
        """Order the current stream's reads of item ``offset`` after its copy."""
        if self._copy is not None:
            torch.cuda.current_stream().wait_event(self._ready[self._slot][offset])

    def complete(self) -> None:
        """Release the current group after its last submitted reads and promote the prefetched
        one, if any."""
        if self.current is None:
            raise RuntimeError("no weight group is active")
        self._release(self.current, self._slot)
        self.current, group = None, self.prefetched
        if group is not None:
            self.prefetched = None
            self._slot = 1 - self._slot
            self.current = group
            group.activate(self._slot)

    def cancel(self) -> None:
        """Release both groups, read or not, once their submitted copies are done."""
        if self._copy is not None:
            # A group may have enqueued part of an item before raising, without its ready
            # event: order reuse after everything on the copy stream, both groups included.
            torch.cuda.current_stream().wait_stream(self._copy)
        if self.current is not None:
            self._release(self.current, self._slot)
            self.current = None
        if self.prefetched is not None:
            self._release(self.prefetched, 1 - self._slot)
            self.prefetched = None

    def forget(self) -> None:
        """Drop both groups without releasing them: their owner reset the storage."""
        self.current = self.prefetched = None

    def _copy_items(self, group, slot: int) -> None:
        items, self._items[slot] = self._items[slot], 0
        if self._copy is None:
            for offset in range(items):
                group.copy(slot, offset)
                self._items[slot] += 1
            return
        self._planned.record()
        self._copy.wait_event(self._planned)
        with torch.cuda.stream(self._copy):
            for offset in range(items):
                group.copy(slot, offset)
                self._ready[slot][offset].record(self._copy)
                # Only recorded copies are waited for on release.
                self._items[slot] += 1

    def _release(self, group, slot: int) -> None:
        if self._copy is not None:
            stream = torch.cuda.current_stream()
            for event in self._ready[slot][:self._items[slot]]:
                stream.wait_event(event)
        group.release(slot)
        if self._copy is not None:
            self._released.record()
