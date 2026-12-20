"""Request index tensors and the allocator for their live rows."""

from __future__ import annotations

import torch
from bigrabbit.kvcache.runtime_pool import PhysicalBlocks, Units
from bigrabbit.utils import div_ceil


def table_blocks(rows: int, dummy: int, width: int, granularity: int) -> int:
    """Both tables, packed from row zero, plus the last (padding) row.

    Short contexts can share a physical block with the padding row.
    """
    stride = 4 * width
    active = div_ceil(rows * stride, granularity)
    end = div_ceil((dummy + 1) * stride, granularity)
    return 2 * (active + end - max(active, dummy * stride // granularity))


class RequestTables:
    """Stable, contiguous int32 views. Attention snapshots can read a whole active row."""

    def __init__(self, dummy: int, width: int):
        self.dummy, self.width = dummy, width

    def bind(self, runtime: PhysicalBlocks):
        dummy, width = self.dummy, self.width
        shape, stride = (dummy + 1, width), 4 * width
        pages = runtime.region("page_table", shape[0] * stride)
        tokens = runtime.region("token_pool", shape[0] * stride)
        self.page_table = pages.tensor(shape, (width, 1), torch.int32)
        self.token_pool = tokens.tensor(shape, (width, 1), torch.int32)
        self.units = Units([(region, 0, stride, stride) for region in (pages, tokens)])
        # Graph capture uses the padding request and kernels receive the view bases.
        self.units.pin([0, dummy])


class TableManager:
    def __init__(self, max_running_reqs: int, page_table: torch.Tensor, rows=None, *,
                 storage: RequestTables | None = None) -> None:
        self._max_running_reqs = max_running_reqs
        self._storage = storage
        self.rebuild(page_table, rows)

    def rebuild(self, page_table: torch.Tensor, rows=None) -> None:
        """Bind the current views after an idle rebuild, or allocate a standalone token table."""
        self.page_table = page_table
        self.row_units = []
        if self._storage is None:
            self.token_pool = torch.zeros_like(page_table, dtype=torch.int32)
        else:
            self.token_pool = self._storage.token_pool
            self.row_units.append(self._storage.units)
        if rows is not None and rows.units is not None:
            self.row_units.append(rows.units)
        self._free_slots = list(range(self._max_running_reqs))
        if self.row_units:
            self._free_slots.reverse()

    @property
    def available_size(self) -> int:
        return len(self._free_slots)

    @property
    def empty(self) -> bool:
        return self.available_size == self._max_running_reqs

    def allocate(self) -> int:
        """A non-shared cache has no physical claim to commit."""
        return self._free_slots.pop()

    def peek(self) -> int | None:
        """The row the next allocation takes (not taken yet)."""
        return self._free_slots[-1] if self._free_slots else None

    def take(self, slot: int) -> None:
        """Record ``peek``'s row as allocated once its per-row storage is held."""
        assert self._free_slots.pop() == slot

    def free(self, slot: int) -> None:
        self._free_slots.append(slot)
        if self.row_units:
            self._free_slots.sort(reverse=True)  # pack live rows into the lowest blocks
        for units in self.row_units:
            units.release([slot])
