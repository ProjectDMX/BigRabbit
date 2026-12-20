"""QSA history staging with shared host pages and a bounded GPU workspace."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
PAGE, HEADS, DIM = 64, 2, 128
LAYERS = (1, 3, 6, 8, 10, 12, 13)
MIXED = (1, 3, 8, 13)  # Groups with zero, one, two and three QSA layers.
SINGLES = (3, 5, 8, 10, 12, 13)
PAIRS = (5, 9, 13)


@pytest.fixture(params=[torch.int8, torch.bfloat16])
def history_data(request):
    from bigrabbit.attention.qsa_prefetch import LayerHistory
    from bigrabbit.kernel.pinned import device_ptr

    device = torch.device("cuda", torch.cuda.current_device())
    gpu = np.zeros(9, dtype=bool)
    gpu[[1, 2]] = True
    sources, pointers = [], []
    fields = [(request.param, (DIM,))]
    if request.param == torch.int8:
        fields.append((torch.bfloat16, ()))
    for dtype, tail in fields:
        shape = (len(LAYERS), len(gpu), 2, PAGE, HEADS, *tail)
        values = torch.arange(np.prod(shape), dtype=torch.int32).reshape(shape)
        pinned = (values % 251 + (-125 if tail else 1)).to(dtype).pin_memory()
        sources.append(pinned)
        pointers.extend([device_ptr(page) for page in layer] for layer in pinned)
    pointers.append(gpu.astype(np.int64).tolist())
    with torch.cuda.stream(torch.cuda.Stream()):
        residency = SimpleNamespace(
            runtime=SimpleNamespace(device=device), on_gpu=gpu,
            addresses=torch.tensor(pointers, dtype=torch.int64, device=device).T.contiguous().T,
            read_bytes=torch.zeros(1, device=device, dtype=torch.int64),
        )
        k = torch.empty(len(gpu), PAGE, HEADS, DIM, device=device, dtype=request.param)
        pool = SimpleNamespace(device=device, k_cache=lambda layer_id: k, residency=residency)
        yield LayerHistory(pool, LAYERS, 13, 64), residency.read_bytes, sources


class Cache:
    page_size = PAGE

    def __init__(self, page_bytes):
        pages = torch.tensor([[6, 2, 4, 7, 5], [1, 2, 3, 4, 5], [6, 2, 8, 1, 3]], dtype=torch.int32)
        self.rows = (pages[:, :, None] * PAGE + torch.arange(PAGE, dtype=torch.int32)).flatten(1)
        self.runtime_stats = {}
        self.arena = torch.empty(6 * page_bytes, device="cuda", dtype=torch.uint8)
        self.used = 0

    def prefill_capacity(self, layer_bytes, maximum):
        assert layer_bytes == self.layer_bytes >= 0
        if layer_bytes == 0:
            return 0
        return min(maximum, self.budget // layer_bytes)

    @contextmanager
    def prefill_storage(self, name, nbytes):
        assert self.layer_bytes > 0
        start = self.used
        self.used += nbytes
        self.peak = max(self.peak, self.used)
        assert self.used <= self.budget
        try:
            yield self.arena[start:self.used]
        finally:
            self.used -= nbytes


def check_ranges(history, reqs, sparse):
    assert history.sparse_rows == sparse
    tile = [SimpleNamespace(table_idx=r.table_idx, extend_len=1) for r in reqs[-2:]]
    for batch in (reqs, tile):
        expected = [r.table_idx in sparse for r in batch for _ in range(r.extend_len)]
        rows = [(i, flag) for start, stop, flag in history.ranges(batch) for i in range(start, stop)]
        assert rows == list(enumerate(expected))


def test_layer_history(history_data):
    history, read_bytes, sources = history_data
    page_bytes = sum(s[0, 0].nbytes for s in sources)
    cache = Cache(page_bytes)
    mixed = ((2, 4 * PAGE + 7, 5), (0, 3 * PAGE, 3))
    host_pages = (6, 8, 4)

    def exercise(requests, host, ends, tiles, slots, short=0, cancel=False, sparse=frozenset()):
        reqs = [SimpleNamespace(table_idx=i, cached_len=n, extend_len=m) for i, n, m in requests]
        groups = [[i for i, layer in enumerate(LAYERS) if start <= layer < end]
                  for start, end in zip((0, *ends), ends)]
        cache.layer_bytes = page_bytes * len(host)
        cache.budget = slots * (cache.layer_bytes or page_bytes) - short
        cache.peak = 0
        capacity = cache.budget // cache.layer_bytes if host else 0
        phys = torch.tensor(host, device="cuda", dtype=torch.long)
        read_bytes.zero_()
        snapshots = []
        assert history.read(0) is None
        guard = pytest.raises(RuntimeError, match="cancelled") if cancel else nullcontext()
        with guard, history.stage(reqs, cache, ends, tiles):
            assert history.read(len(LAYERS) - 1) is None
            for slot in (i for group in groups for i in group * tiles):
                result = history.read(slot)
                if not capacity:
                    assert result is None
                    continue
                tensors, mapping = result
                if not snapshots:
                    check_ranges(history, reqs, sparse)
                assert mapping.is_cuda and mapping.dtype == torch.int32 and mapping.ndim == 1
                assert len(tensors) == 4
                assert all(t is not None for t in tensors[:2 * len(sources)])
                assert all(t is None for t in tensors[2 * len(sources):])
                # Capture on the consumer stream before the buffer gets reused.
                snapshots.append((slot, mapping[phys], [t.clone() for t in tensors if t is not None]))
                if cancel:
                    raise RuntimeError("cancelled")
        assert cache.used == 0 and history.read(0) is None
        if cancel:
            return
        assert cache.peak == capacity * cache.layer_bytes
        for slot, indices, tensors in snapshots:
            order = indices.cpu().long()
            assert sorted(order.tolist()) == list(range(len(host)))
            for i, tensor in enumerate(tensors):
                expected = sources[i // 2][slot, list(host), i % 2]
                assert tensor.is_cuda and tensor.shape == expected.shape
                torch.testing.assert_close(tensor.cpu()[order], expected, rtol=0, atol=0)
        low = sum(map(len, groups)) if capacity else 0
        high = sum(len(g) * (1 if len(g) <= capacity else tiles) for g in groups) if capacity else 0
        moved = read_bytes.item()
        assert low * cache.layer_bytes <= moved <= high * cache.layer_bytes
        if capacity:
            assert moved % cache.layer_bytes == 0

    for slots, short in ((0, 0), (1, 1), (1, 0), (2, 1), (2, 0)):
        exercise(mixed, host_pages, MIXED, 3, slots, short)
    exercise(mixed, host_pages, SINGLES, 3, 1)
    exercise(mixed, host_pages, PAIRS, 3, 2)
    exercise(((1, 2 * PAGE, 2),), (), MIXED, 2, 2)
    exercise(((2, PAGE - 1, 1),), (), MIXED, 2, 2)
    # At equality row 0 stages pages 6 and 4. Row 2 also needs page 8.
    exercise(((2, 4 * PAGE + 7, 4), mixed[1]), (6, 4), MIXED, 2, 1, sparse={2})
    exercise((mixed[0], (0, 2 * PAGE, 1)), (6, 8), MIXED, 2, 2)
    exercise((mixed[0], (1, 3 * PAGE, 2), mixed[1]), host_pages, PAIRS, 2, 2, sparse={1})
    exercise(((2, 4 * PAGE, 3), (0, 3 * PAGE, 2)), (), MIXED, 2, 2)
    for slots in (1, 2):
        exercise(mixed, host_pages, PAIRS, 2, slots, cancel=True)
        exercise(((1, 3 * PAGE, 3),), (3,), MIXED, 1, slots)
