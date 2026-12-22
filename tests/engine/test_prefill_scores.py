from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICE = torch.device("cuda", 0)
TOPK = 2048


@pytest.fixture
def backend(monkeypatch):
    from bigrabbit.attention import grouped_index as gi

    ctx = SimpleNamespace(page_size=64, kv_cache=SimpleNamespace(index_ratio=4, device=DEVICE))
    monkeypatch.setattr(gi, "get_global_ctx", lambda: ctx)
    return SimpleNamespace(gi=gi, ctx=ctx, graph=None)


def check_batch(backend, lengths, *, use_graph=True):
    gi, ctx = backend.gi, backend.ctx
    reqs = [
        SimpleNamespace(device_len=n, extend_len=k, table_idx=i)
        for i, (n, k) in enumerate(lengths)
    ]
    batch = SimpleNamespace(padded_reqs=reqs, is_decode_only=False, query_indptr_device=None)
    positions = [p for n, k in lengths for p in range(n - k, n)]
    rows = torch.arange(len(positions))
    q = torch.zeros(len(rows), 16, 128, dtype=torch.bfloat16)
    # Opposite heads give ReLU(x) + ReLU(-x) = abs(x). Column 2 ties every group.
    q[rows, 0, rows % 3] = 1
    q[rows, -1, rows % 3] = -1
    expected = torch.full((len(rows), TOPK + 3), -1, dtype=torch.int32)
    pages = torch.zeros(len(reqs), 262144 // 64, dtype=torch.int32)
    count = sum((n + 63) // 64 for n, _ in lengths)
    cache = torch.zeros(count, 16, 1, 128, dtype=torch.bfloat16)
    row = 0
    for i, (n, k) in enumerate(lengths):
        size = (n + 63) // 64
        ids = torch.arange(count - 1, count - size - 1, -1)
        count -= size
        pages[i, :size] = ids
        g = torch.arange(size * 16) + 7 * i
        keys = torch.stack((g % 31 - 15, g * 17 % 97 - 48, g * 0), dim=1)
        cache[ids, :, 0, :3] = keys.view(size, 16, 3).bfloat16()
        for end in range(n - k + 1, n + 1):
            closed = end // 4
            scores = keys[:closed, row % 3].abs()
            groups = scores.argsort(descending=True, stable=True)[:TOPK // 4].sort().values
            tokens = (4 * groups[:, None] + torch.arange(4)).flatten()
            tail = torch.arange(4 * closed, end)
            expected[row, :len(tokens) + len(tail)] = torch.cat((tokens, tail))
            row += 1

    ctx.page_table = (64 * pages[:, :, None] + torch.arange(64, dtype=torch.int32)).view(
        len(reqs), 262144
    ).to(DEVICE)
    ctx.kv_cache.page_table = ctx.page_table
    kernel = gi.resolve_block_topk()
    if use_graph and backend.graph is None:
        backend.graph = gi.graph_buffers(28, TOPK, kernel)
    config = SimpleNamespace(device=DEVICE, ratio=4, page_size=64)
    gi.GroupedIndexBackend.prepare_metadata(config, batch)
    md = batch.attn_metadata
    md.positions = torch.tensor(positions, dtype=torch.int32, device=DEVICE)
    q, cache = q.to(DEVICE), cache.to(DEVICE)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    baseline = torch.cuda.memory_allocated(DEVICE)
    result = gi.select(q, cache, md, backend.graph if use_graph else {}, kernel, TOPK)
    peak_mib = (torch.cuda.max_memory_allocated(DEVICE) - baseline) / 1024**2
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    return peak_mib


def test_long_prefix_and_reused_buffers(backend):
    check_batch(backend, [(131071, 9), (2053, 7), (3, 3)])
    check_batch(backend, [(5, 5), (130001, 6), (2048, 1)])


def test_without_graph(backend):
    check_batch(backend, [(131071, 7), (64, 2), (1, 1)], use_graph=False)


def test_mixed_prefill_peak(backend):
    assert check_batch(backend, [(1024 + i, 1) for i in range(15)] + [(315, 315)]) < 64


def test_mixed_long_prefix_peak(backend):
    decode = [(513, 1)] * 15
    for prefix in (0, 65_536):
        assert check_batch(backend, decode + [(prefix + 315, 315)]) < 32


@pytest.mark.slow
def test_second_chunk_peak_without_graph(backend):
    first_mib = check_batch(backend, [(16_384, 16_384)], use_graph=False)
    second_mib = check_batch(backend, [(32_768, 16_384)], use_graph=False)
    assert second_mib <= first_mib + 2
