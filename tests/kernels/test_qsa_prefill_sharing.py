"""QSA prefill gather and attention on shared and private KV pages."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
PAGE, HEADS, DIM = 64, 2, 256
LAYOUTS = [(1, 0)] + [(n, shared) for n in (2, 4, 8) for shared in (0, 32, 64)]


@pytest.fixture(
    scope="module", params=[(t, m) for t in (torch.int8, torch.bfloat16) for m in (False, True)],
    ids=["int8-host", "int8-mixed", "bf16-host", "bf16-mixed"],
)
def pool(request):
    from bigrabbit.kernel.pinned import device_ptr

    dtype, mixed = request.param
    n = 8 * 65
    resident = np.zeros(n, dtype=bool)
    if mixed:
        resident[1::3] = True
    rng = torch.Generator().manual_seed(7)
    kv = torch.empty(n, 2, PAGE, HEADS, DIM, dtype=dtype, pin_memory=True)
    if dtype == torch.int8:
        scales = torch.empty(kv.shape[:-1], dtype=torch.bfloat16, pin_memory=True)
        fields = [kv.random_(-16, 17, generator=rng), scales.uniform_(0.04, 0.1, generator=rng)]
    else:
        fields = [kv.uniform_(-1, 1, generator=rng)]
    pointers = [[device_ptr(page) for page in field] for field in fields]
    pointers.append(resident.astype(np.int64).tolist())
    addresses = torch.tensor(pointers, dtype=torch.int64, device="cuda").T.contiguous().T
    cache = [t.contiguous().cuda() for field in fields for t in field.unbind(1)]
    if dtype == torch.bfloat16:
        cache.extend((None, None))

    def pack(ids):
        mapping = torch.full((n,), -1, dtype=torch.int32, device="cuda")
        mapping[ids] = torch.arange(len(ids), dtype=torch.int32, device="cuda")
        return tuple(None if t is None else t[ids] for t in cache), mapping

    host = torch.from_numpy(np.flatnonzero(~resident)).cuda().flip(0)
    partial = ~resident & (np.arange(n) % 2 == 0)
    ids = torch.from_numpy(np.flatnonzero(partial)).cuda()
    staged, subset = pack(host), pack(ids)
    for t in cache:
        if t is not None:
            t[host] = 0
    # Reading a staged page from the host must give the wrong result.
    redirected = addresses.clone()
    redirected[:-1, ids] = addresses[:-1, ids.roll(1)]
    yield SimpleNamespace(
        cache=cache, resident=resident, addresses=addresses, staged=staged, partial=partial,
        subset=subset, redirected=redirected, token_bytes=sum(t[0, :, 0].nbytes for t in fields),
    )


def selections(batch, pages, shift):
    # Select 512 four-token groups, then one to three tokens from the last page.
    groups = (np.arange(512) + 1) * ((pages - 1) // 32) - 1
    rows = np.full((3 * batch, 2051), -1, dtype=np.int32)
    for i in range(3):
        selected = groups.copy()
        if i:
            selected[i::4] -= 1
            selected[-1] = groups[-1]
        rows[i::3, :2048] = (selected[:, None] * 4 + np.arange(4) + shift).ravel()
        rows[i::3, 2048:2049 + i] = (pages - 1) * PAGE + np.arange(i + 1) + shift
    return rows


@pytest.mark.parametrize("batch,shared", LAYOUTS)
@pytest.mark.parametrize("shift,stride", [(0, 1), (1, 1), (0, 3), (1, 3)])
def test_prefill_sharing(pool, batch, shared, shift, stride):
    from bigrabbit.kernel.triton.qsa import qsa_sparse_paged_attention
    from bigrabbit.kernel.triton.qsa.gather import gather_batch_kv, gather_host_kv

    pages = 513 if batch == 1 else 65
    tables = np.arange(pages)[None, :] + np.arange(batch)[:, None] * (pages - shared)
    tables[:, :shared] = np.arange(shared)
    tables_gpu = torch.as_tensor(tables, device="cuda", dtype=torch.int32)
    rows = selections(batch, pages, shift)
    indices = torch.from_numpy(rows).cuda()[::stride]
    req = np.repeat(np.arange(batch, dtype=np.int32), 3)[::stride].copy()
    requests = torch.from_numpy(req).cuda()
    slots = torch.full_like(requests, -1)
    slots[3 // stride - 1::3 // stride] = torch.arange(batch, dtype=torch.int32, device="cuda")
    rng = torch.Generator().manual_seed(7)
    q = torch.randn(len(req), 24, DIM, dtype=torch.bfloat16, generator=rng).cuda()
    counter = torch.zeros(1, dtype=torch.int64, device="cuda")
    owners = torch.full((len(pool.resident) * PAGE,), -1, device="cuda", dtype=torch.int32)
    args = dict(layer=0, layers=1, page_size=PAGE, counter=counter)

    def counts(resident):
        row, col = np.nonzero(rows[::stride] >= 0)
        pos = rows[::stride][row, col]
        physical = tables[req[row], pos // PAGE]
        host = ~resident[physical]
        tokens = (physical * PAGE + pos % PAGE)[host]
        scoped = tokens + req[row[host]] * (len(resident) * PAGE)
        sizes = np.unique(scoped).size, np.unique(tokens).size, tokens.size
        return [n * pool.token_bytes for n in sizes]

    def attention(gathered, offsets=None, staged=None, token_to_req=requests, row_slots=slots):
        out = torch.full_like(q, torch.nan)
        mass = torch.zeros(batch, 513, device="cuda", dtype=torch.float32)
        k, v, ks, vs = pool.cache
        qsa_sparse_paged_attention(
            q, k, v, indices, tables_gpu, token_to_req, out, ks, vs, gathered=gathered,
            resident=pool.addresses[-1], gather_indices=offsets, staged_pages=staged,
            group_mass=mass, row_slots=row_slots,
        )
        return out, mass

    def buffers():
        return tuple(None if t is None else t.new_zeros((*indices.shape, *t.shape[2:])) for t in pool.cache)

    expected = counts(pool.resident)
    outputs = buffers()
    assert gather_host_kv(indices, tables_gpu, requests, pool.addresses, outputs, **args) is None
    reference = attention(outputs)
    assert counter.item() == expected[2]
    assert torch.isfinite(reference[0]).all() and (reference[1].sum(1) > 0).all()
    if len(req) == 1:
        assert requests.stride() == slots.stride() == (1,)
        r, s = (v.repeat(3)[::3] for v in (requests, slots))
        assert r.stride() == s.stride() == (3,) and r.is_contiguous() and s.is_contiguous()
        single = attention(outputs, token_to_req=r, row_slots=s)
        torch.testing.assert_close(single, reference, rtol=0, atol=0)
    del outputs
    packed, page_map = pool.staged
    torch.testing.assert_close(attention(packed, staged=page_map), reference, rtol=0, atol=0)
    remaining = counts(pool.resident | pool.partial)
    assert 0 < remaining[1] < expected[1]
    for addresses, staged, reads in [
        (pool.addresses, None, expected), (pool.redirected, pool.subset, remaining),
    ]:
        outputs = buffers()
        counter.zero_()
        overlap = torch.zeros(3, dtype=torch.int64, device="cuda")
        offsets = gather_batch_kv(
            indices, tables_gpu, requests, None, addresses, outputs,
            **args, overlap=overlap, owners=owners, staged=staged,
        )
        assert offsets.is_cuda and offsets.dtype == torch.int32 and offsets.shape == indices.shape
        assert counter.item() == reads[1]
        assert overlap.tolist() == reads
        assert (owners == -1).all()
        torch.testing.assert_close(attention(outputs, offsets), reference, rtol=0, atol=0)
