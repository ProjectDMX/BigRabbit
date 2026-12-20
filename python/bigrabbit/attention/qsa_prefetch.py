"""Stage the union of a prefill wave's immutable host pages one QSA layer at a time."""

from contextlib import contextmanager
from itertools import groupby

import torch

from bigrabbit.kernel.triton.qsa.gather import gather_host_kv
from bigrabbit.kvcache.runtime_pool import upload


class LayerHistory:
    def __init__(self, pool, layer_ids, num_layers, select_width):
        self.pool = pool
        self.select_width = select_width
        self.layers = len(layer_ids)
        # Draft layers have addresses but only write history during prefill.
        self.targets = tuple(lid for lid in layer_ids if lid < num_layers)
        self.buffers = None
        self.stream = None
        self.device_only = False

    @property
    def bytes_per_token(self):
        kv = self.pool.k_cache(self.targets[0])
        heads, dim = kv.shape[-2:]
        return 2 * heads * (dim * kv.element_size() + (2 if kv.dtype == torch.int8 else 0))

    def _order(self, layer_ends, tiles):
        # All tiles traverse the same resident group before the next group opens.
        # Consecutive uses of one layer need only one wait and one lookahead.
        start = 0
        for end in layer_ends:
            slots = [i for i, lid in enumerate(self.targets) if start <= lid < end]
            yield from slots * (tiles if len(slots) > 1 else 1)
            start = end

    def _views(self, raw, pages, ps):
        kv = self.pool.k_cache(self.targets[0])
        heads, dim = kv.shape[-2:]
        main = 2 * pages * ps * heads * dim * kv.element_size()
        k, v = raw[:main].view(kv.dtype).view(2, pages, ps, heads, dim)
        ks = vs = None
        if kv.dtype == torch.int8:
            ks, vs = raw[main:].view(torch.bfloat16).view(2, pages, ps, heads)
        return k, v, ks, vs

    @contextmanager
    def stage(self, reqs, cache, layer_ends, tiles):
        tier = self.pool.residency
        ps = cache.page_size
        # Only whole prefix pages at wave entry are immutable. New rows and
        # partial tails keep their regular GPU locations across all tiles.
        # A riding decode row or short follow-up must not bring its whole
        # history along. It can still use the wave's copy of a shared prefix.
        full, short = [], {}
        for r in reqs:
            ids = cache.rows[r.table_idx, :r.cached_len // ps * ps:ps] // ps
            ids = ids[torch.from_numpy(~tier.on_gpu[ids.numpy()])]
            if r.extend_len * self.select_width < r.cached_len:
                short[r.table_idx] = ids
            elif len(ids):
                full.append(ids)
        physical = torch.unique(torch.cat(full)) if full else torch.empty(0, dtype=torch.int32)
        pages = len(physical)

        # Even a rank without host history joins the depth decision.
        size = pages * ps * self.bytes_per_token
        count = cache.prefill_capacity(size, min(2, len(self.targets)))
        if not pages:
            # Idle prefixes can have host pages unrelated to any reader in this wave.
            self.device_only = not any(len(ids) for ids in short.values())
            try:
                yield
            finally:
                self.device_only = False
            return
        stats = cache.runtime_stats
        mode = ("prefill_sparse_fallback", "prefill_single_buffer", "prefill_double_buffer")[count]
        stats[mode] = stats.get(mode, 0) + 1
        if not count:
            yield
            return

        device = tier.runtime.device
        owner = torch.cuda.current_stream(device)
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=device)
        with cache.prefill_storage("prefill_kv", count * size) as raw:
            try:
                self.buffers = [self._views(buf, pages, ps) for buf in raw.chunk(count)]
                self.loaded = [None] * count
                self.current = None
                self.order = self._order(layer_ends, tiles)
                page_map = torch.full((len(tier.on_gpu),), -1, dtype=torch.int32)
                page_map[physical.long()] = torch.arange(pages, dtype=torch.int32)
                self.sparse_rows = {row for row, ids in short.items() if (page_map[ids.long()] < 0).any()}
                self.page_map = upload(page_map, device)
                self.table = upload(physical.int()[None], device)
                self.indices = torch.arange(pages * ps, device=device, dtype=torch.int32).view(pages, ps)
                self.requests = torch.zeros(pages, device=device, dtype=torch.int32)
                self.copies = 0
                self._load(next(self.order), 0)
                yield
                stats["prefetch_layers"] = stats.get("prefetch_layers", 0) + self.copies
                stats["prefetch_bytes"] = stats.get("prefetch_bytes", 0) + self.copies * size
            finally:
                current = torch.cuda.current_stream(device)
                current.wait_stream(self.stream)
                owner.wait_stream(current)
                self.buffers = self.indices = self.requests = self.table = self.page_map = None

    def ranges(self, reqs):
        start = 0
        for sparse, group in groupby(reqs, lambda r: r.table_idx in self.sparse_rows):
            stop = start + sum(r.extend_len for r in group)
            yield start, stop, sparse
            start = stop

    def _load(self, slot, index):
        tier = self.pool.residency
        # Reuse a buffer only after its last attention reader has finished.
        self.stream.wait_stream(torch.cuda.current_stream(self.pool.device))
        with torch.cuda.stream(self.stream):
            gather_host_kv(self.indices, self.table, self.requests, tier.addresses,
                           self.buffers[index], layer=slot, layers=self.layers,
                           page_size=self.indices.shape[1], counter=tier.read_bytes)
        self.loaded[index] = slot
        self.copies += 1

    def read(self, slot):
        if self.buffers is None or slot >= len(self.targets):
            return None
        if slot != self.current:
            if slot not in self.loaded:
                self._load(slot, 0)
            torch.cuda.current_stream(self.pool.device).wait_stream(self.stream)
            self.current = slot
            self.index = self.loaded.index(slot)
            following = next(self.order, None)
            if len(self.buffers) == 2 and following is not None and following not in self.loaded:
                self._load(following, 1 - self.index)
        return self.buffers[self.index], self.page_map
