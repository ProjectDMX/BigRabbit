"""Fetch only selected host K/V cells into per-query device scratch, without host selection."""
import triton
import triton.language as tl


@triton.jit
def _locate(indices, tables, requests, addresses, row, columns, index_stride, table_stride,
            address_stride, table_width, n_requests, n_pages, families,
            WIDTH: tl.constexpr, PAGE_SIZE: tl.constexpr):
    token = tl.load(indices + row * index_stride + columns, columns < WIDTH, other=-1)
    req = tl.load(requests + row)
    live = (req >= 0) & (req < n_requests)
    safe_req = tl.minimum(tl.maximum(req, 0), n_requests - 1).to(tl.int64)
    page = tl.maximum(token, 0) // PAGE_SIZE
    valid = (columns < WIDTH) & (token >= 0) & (page < table_width) & live
    physical = tl.load(tables + safe_req * table_stride + page, valid, other=0).to(tl.int64)
    valid &= (physical >= 0) & (physical < n_pages)
    copy = valid & (tl.load(addresses + physical * address_stride + families, valid, other=1) == 0)
    return physical, tl.maximum(token, 0) % PAGE_SIZE, copy, safe_req


@triton.jit(do_not_specialize=["table_width", "n_requests", "n_pages", "families", "row_offset"])
def _batch_sources(indices, tables, requests, cu_seqlens, addresses, owners, sources, seen, overlap,
                   counter, packed,
                   index_stride, table_stride, address_stride, table_width, n_requests, n_pages,
                   families, row_offset, WIDTH: tl.constexpr, PAGE_SIZE: tl.constexpr,
                   CELL_BYTES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    own = row * WIDTH + columns
    physical, offset, host, req = _locate(
        indices, tables, requests, addresses, row, columns, index_stride, table_stride,
        address_stride, table_width, n_requests, n_pages, families, WIDTH, PAGE_SIZE)
    # Graph padding may point at the last request's first token.
    if cu_seqlens is not None:
        if (row_offset + row < tl.load(cu_seqlens + req)) | (row_offset + row >= tl.load(cu_seqlens + req + 1)):
            tl.store(sources + own, -1, columns < WIDTH)
            return
    if packed is not None:
        host &= tl.load(packed + physical, host, other=-1) < 0
    count = tl.sum(host.to(tl.int32))
    if count == 0:
        tl.store(sources + own, own, columns < WIDTH)
        return
    # Elect one scratch slot per physical token. Inactive lanes CAS -1 to -1.
    key = tl.where(host, physical * PAGE_SIZE + offset, columns % PAGE_SIZE)
    empty = tl.full((BLOCK,), -1, tl.int32)
    old = tl.atomic_cas(owners + key, empty, tl.where(host, own, -1), sem="relaxed")
    source = tl.where(host & (old >= 0), old, own)
    tl.store(sources + own, source, columns < WIDTH)

    # A verify window may request a cell repeatedly. Count it once per request
    # before comparing against the union, including only live host selections.
    unique = tl.sum((host & (old < 0)).to(tl.int32))
    if seen is not None:
        bit = 1 << (req.to(tl.int32) % 32)
        word = (req // 32) * tl.num_programs(0) * WIDTH + source
        previous = tl.atomic_or(seen + word, bit, mask=host, sem="relaxed")
        requested = tl.sum((host & ((previous & bit) == 0)).to(tl.int32))
    else:
        requested = unique
    if counter is not None:
        tl.atomic_add(counter, unique * CELL_BYTES, sem="relaxed")
    tl.atomic_add(overlap, requested * CELL_BYTES, sem="relaxed")
    tl.atomic_add(overlap + 1, unique * CELL_BYTES, sem="relaxed")
    if cu_seqlens is None:
        tl.atomic_add(overlap + 2, count * CELL_BYTES, sem="relaxed")


@triton.jit(do_not_specialize=["table_width", "n_requests", "n_pages", "layer", "layers", "families"])
def _gather(indices, sources, tables, requests, addresses, owners, out_k, out_v, out_ks, out_vs,
            packed, staged_k, staged_v, staged_ks, staged_vs,
            counter, index_stride, table_stride, address_stride, table_width, n_requests, n_pages,
            layer, layers, families,
            WIDTH: tl.constexpr, PAGE_SIZE: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
            INT8: tl.constexpr, SHARED: tl.constexpr, COLS: tl.constexpr,
            BLOCK_D: tl.constexpr, BLOCK_H: tl.constexpr,
            COUNT: tl.constexpr, ELEMENT_BYTES: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * COLS + tl.arange(0, COLS)
    own = row * WIDTH + columns
    physical, in_page, copy, _ = _locate(
        indices, tables, requests, addresses, row, columns, index_stride, table_stride,
        address_stride, table_width, n_requests, n_pages, families, WIDTH, PAGE_SIZE)
    if SHARED:
        source = tl.load(sources + own, columns < WIDTH, other=-1)
        copy &= source == own
    host = copy
    if packed is not None:
        page = tl.load(packed + physical, copy, other=-1).to(tl.int64)
        host = copy & (page < 0)
    if SHARED:
        # Only the winner clears its entry. All readers now use the immutable slot map.
        tl.store(owners + physical * PAGE_SIZE + in_page, -1, host)
    features = tl.arange(0, BLOCK_D)
    base = tl.load(addresses + physical * address_stride + layer, host,
                   other=0).to(tl.pointer_type(out_k.dtype.element_ty))
    value = base + PAGE_SIZE * HEADS * DIM
    if packed is not None:
        base = tl.where(host, base, staged_k + page * PAGE_SIZE * HEADS * DIM)
        value = tl.where(host, value, staged_v + page * PAGE_SIZE * HEADS * DIM)
    offset = in_page[:, None] * HEADS * DIM + features[None, :]
    mask = copy[:, None] & (features[None, :] < HEADS * DIM)
    dest = own[:, None] * HEADS * DIM + features[None, :]
    tl.store(out_k + dest, tl.load(base[:, None] + offset, mask, other=0), mask)
    tl.store(out_v + dest, tl.load(value[:, None] + offset, mask, other=0), mask)
    if INT8:
        heads = tl.arange(0, BLOCK_H)
        base_s = tl.load(addresses + physical * address_stride + layers + layer, host,
                         other=0).to(tl.pointer_type(out_ks.dtype.element_ty))
        value_s = base_s + PAGE_SIZE * HEADS
        if packed is not None:
            base_s = tl.where(host, base_s, staged_ks + page * PAGE_SIZE * HEADS)
            value_s = tl.where(host, value_s, staged_vs + page * PAGE_SIZE * HEADS)
        offset_s = in_page[:, None] * HEADS + heads[None, :]
        mask_s = copy[:, None] & (heads[None, :] < HEADS)
        dest_s = own[:, None] * HEADS + heads[None, :]
        tl.store(out_ks + dest_s, tl.load(base_s[:, None] + offset_s, mask_s, other=0), mask_s)
        tl.store(out_vs + dest_s, tl.load(value_s[:, None] + offset_s, mask_s, other=0), mask_s)
    if COUNT:
        cells = tl.sum(host.to(tl.int32))
        if cells > 0:
            tl.atomic_add(counter, cells * HEADS * (2 * DIM * ELEMENT_BYTES + (4 if INT8 else 0)),
                          sem="relaxed")


_COLS = 16  # selections per program


def _launch(indices, tables, requests, addresses, outputs, layer, layers, page_size, counter,
            sources=None, owners=None, staged=None):
    k, v, ks, vs = outputs
    heads, dim = k.shape[-2:]
    width = indices.shape[1]
    _gather[(indices.shape[0], triton.cdiv(width, _COLS))](
        indices, sources, tables, requests, addresses, owners, k, v, ks, vs,
        staged[1] if staged else None, *(staged[0] if staged else (None,) * 4), counter,
        indices.stride(0), tables.stride(0), addresses.stride(1),
        tables.shape[1], tables.shape[0], addresses.shape[1], layer, layers, addresses.shape[0] - 1,
        WIDTH=width, PAGE_SIZE=page_size, HEADS=heads, DIM=dim, INT8=ks is not None,
        SHARED=sources is not None, COLS=_COLS, BLOCK_D=triton.next_power_of_2(heads * dim),
        BLOCK_H=triton.next_power_of_2(heads),
        COUNT=counter is not None, ELEMENT_BYTES=k.element_size(), num_warps=4)


def gather_host_kv(indices, tables, requests, addresses, outputs, *, layer, layers, page_size,
                   counter=None):
    """Each row's selected host cells into its own slots of ``outputs=(k, v, ks, vs)`` (slot =
    row * width + column); resident cells are read in place. ``addresses[family, page]`` holds
    each layer's host K|V block, then the scale blocks, then the resident flag."""
    _launch(indices, tables, requests, addresses, outputs, layer, layers, page_size, counter)


def gather_batch_kv(indices, tables, requests, cu_seqlens, addresses, outputs, *, layer, layers,
                    page_size, counter, overlap, owners, row_offset=0, staged=None, sources=None):
    """Read each selected host cell once per layer and query chunk. Prefill has no
    graph padding (cu_seqlens=None) and also counts unshared row demand. A short
    reader can share a staged prefix while gathering only its private suffix."""
    import torch

    rows, width = indices.shape
    k, _, ks, _ = outputs
    heads, dim = k.shape[-2:]
    cell_bytes = heads * (2 * dim * k.element_size() + (4 if ks is not None else 0))
    if sources is None:
        sources = torch.empty((rows, width), dtype=torch.int32, device=indices.device)
    seen = None
    if tables.shape[0] > 1:
        seen = torch.zeros((triton.cdiv(tables.shape[0], 32), rows, width),
                           dtype=torch.int32, device=indices.device)
    _batch_sources[(rows, triton.cdiv(width, 256))](
        indices, tables, requests, cu_seqlens, addresses, owners, sources, seen, overlap,
        counter, staged[1] if staged else None,
        indices.stride(0), tables.stride(0), addresses.stride(1), tables.shape[1], tables.shape[0],
        addresses.shape[1], addresses.shape[0] - 1, row_offset, WIDTH=width, PAGE_SIZE=page_size,
        CELL_BYTES=cell_bytes, BLOCK=256)
    _launch(indices, tables, requests, addresses, outputs, layer, layers, page_size, None,
            sources, owners, staged)
    return sources
