"""Prefill activations on expert slots the cache gives up for them.

The fixed prefix aliases expert slots mapped at startup. The runtime can lend more
blocks immediately after it, so a single segment may span the boundary.
Small-pool segments stay off the arena, so tensors components cache across calls do not keep
it claimed.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib

import numpy as np
import torch

from bigrabbit.kvcache.runtime_pool import PhysicalBlocks, Units
from bigrabbit.utils import div_ceil


class PrefillArena:
    def __init__(self, blocks: PhysicalBlocks, handles: list[int]):
        self.device, g = blocks.device, blocks.granularity
        self.size = len(handles) * g
        region = blocks.region("prefill_activations", blocks.capacity_bytes)
        region.alias_prefix(handles)
        self.base = region.base
        self.extension = Units([(region, self.size, g, g)])
        self.peak = 0
        self.denied = False
        self._ext = importlib.import_module("bigrabbit.kernel._pinned_tensor")
        self._lib = ctypes.CDLL(self._ext.__file__)
        self._lib.br_arena_set.argtypes = [ctypes.c_size_t] * 3 + [ctypes.py_object]
        self._lib.br_arena_begin.argtypes = [ctypes.c_int64]
        self._lib.br_arena_outstanding.argtypes = [ctypes.c_int64]
        self._lib.br_arena_outstanding.restype = ctypes.c_size_t
        self._lib.br_arena_live_end.restype = ctypes.c_size_t
        self._allocator = torch.cuda.memory.CUDAPluggableAllocator(
            self._ext.__file__, "br_arena_alloc", "br_arena_free")
        self.pool = None  # one MemPool per claim: only a deleted pool gives its segments back
        self._generation = 0  # the allocator's tag for the current pool's segments
        self._retired: dict[int, tuple] = {}  # deleted pools with segments left: tag -> id
        self.claimed = 0

    @property
    def live(self) -> int:
        return int(self._lib.br_arena_live_end())

    @property
    def borrowed(self) -> int:
        return self.extension.held * self.extension.blocks.granularity

    def extend(self, nbytes: int) -> int:
        """Admission can recall loans. Mid-layer growth can only take unheld blocks."""
        units = self.extension
        count = div_ceil(nbytes, units.blocks.granularity)
        if count > units.held and self.size + nbytes <= units.blocks.total_bytes:
            units.acquire(np.arange(units.held, count))
            self.peak = max(self.peak, self.borrowed)
        capacity = self.borrowed
        self.denied = capacity < nbytes
        return capacity

    @contextlib.contextmanager
    def route(self):
        """Allocations of this thread go to the arena."""
        self.peak = max(self.peak, self.borrowed)
        grow = self.extend  # keep the bound method alive throughout use_mem_pool
        self._lib.br_arena_set(self.base, self.claimed + self.borrowed, self.size, grow)
        if self.pool is None:
            self._generation += 1
            self._lib.br_arena_begin(self._generation)
            self.pool = torch.cuda.MemPool(self._allocator.allocator())
        with torch.cuda.use_mem_pool(self.pool, self.device):
            yield

    def release(self) -> int:
        """Drop the pool and free its segments; returns the arena bytes still live, held by
        tensors that outlived it (0: the whole claim can go back)."""
        self.denied = False
        if self.pool is not None:
            self._retired[self._generation] = self.pool.id
            self.pool = None
        for generation, pool in list(self._retired.items()):
            self._ext.empty_pool(*pool)
            if not self._lib.br_arena_outstanding(generation):
                del self._retired[generation]
        live = self.live
        kept = div_ceil(max(0, live - self.size), self.extension.blocks.granularity)
        if kept < self.extension.held:
            self.extension.release(np.arange(kept, self.extension.held))
        return live
