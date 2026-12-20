"""Stage compact FlashInfer query/KV addressing without reading device lengths on the host."""

import triton
import triton.language as tl


@triton.jit
def _offsets(firsts, lengths, query_indptr, qo, kv, last, output_indptr,
             owners, tiles, request_indices, query_tiles,
             B: tl.constexpr, NT: tl.constexpr, GROUP: tl.constexpr,
             TILE_Q: tl.constexpr, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    first = tl.load(firsts + i, i < B, other=0)
    count = tl.load(lengths + i, i < B, other=0)
    begin = tl.maximum(first - LIMIT, 0) if LIMIT >= 0 else tl.full((BLOCK,), 0, tl.int32)
    history = tl.where(count > 0, first + count - begin, 0)
    prefix = tl.cumsum(history)
    tl.store(kv + i, prefix - history, i < B)
    tl.store(kv + B, tl.sum(history))
    tl.store(kv + B + 1, tl.sum(history))
    qstart = tl.load(query_indptr + i, i <= B, other=0)
    tl.store(qo + i, qstart, i <= B)
    tl.store(output_indptr + i, qstart, i <= B)
    total = tl.load(query_indptr + B)
    tl.store(qo + B + 1, total)
    tl.store(output_indptr + B + 1, total)
    tl.store(last + i, (history > 0).to(tl.int32), i <= B)
    owner = tl.load(owners + i, i < NT, other=0)
    tile = tl.load(tiles + i, i < NT, other=0)
    n = tl.load(lengths + owner, i < NT, other=0)
    active = tile * TILE_Q < n * GROUP
    tl.store(request_indices + i, tl.where(active, owner, B), i < NT)
    tl.store(query_tiles + i, tl.where(active, tile, 0), i < NT)


@triton.jit
def _indices(table, rows, firsts, lengths, indptr, mapping, indices, table_stride,
             LIMIT: tl.constexpr, MAP: tl.constexpr, BLOCK: tl.constexpr):
    request = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    first = tl.load(firsts + request)
    count = tl.load(lengths + request)
    begin = tl.maximum(first - LIMIT, 0) if LIMIT >= 0 else 0
    size = tl.where(count > 0, first + count - begin, 0)
    row = tl.load(rows + request).to(tl.int64)
    offset = tl.load(indptr + request).to(tl.int64)
    valid = offsets < size
    page = tl.load(table + row * table_stride + begin + offsets, valid, other=0)
    if MAP:
        page = tl.load(mapping + page, valid, other=0)
    tl.store(indices + offset + offsets, page, valid)


def stage_fi_metadata(plan, table, rows, firsts, lengths, query_indptr, *, kv_bound,
                      history_limit=None, index_mapping=None):
    """Fill a DevicePrefillPlan's compact CSR and native output offsets on the current stream."""
    wrapper = plan.wrapper
    limit = -1 if history_limit is None else history_limit
    block = triton.next_power_of_2(max(plan.batch_size + 1, plan.owners.numel()))
    _offsets[(1,)](
        firsts, lengths, query_indptr, wrapper._qo_indptr_buf, wrapper._paged_kv_indptr_buf,
        wrapper._paged_kv_last_page_len_buf, plan.output_indptr, plan.owners, plan.tiles,
        plan.request_indices, plan.query_tiles, B=plan.batch_size, NT=plan.owners.numel(),
        GROUP=plan.group_size, TILE_Q=plan.tile_q, LIMIT=limit, BLOCK=block, num_warps=4)
    _indices[(plan.batch_size, triton.cdiv(kv_bound, 256))](
        table, rows, firsts, lengths, wrapper._paged_kv_indptr_buf, index_mapping,
        wrapper._paged_kv_indices_buf, table.stride(0), LIMIT=limit,
        MAP=index_mapping is not None, BLOCK=256, num_warps=4)
