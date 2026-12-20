# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM (vllm/models/qwen4_exp/nvidia/ops/qsa.py and ops/qsa_pre_indexer.py)
"""Grouped index-key compression (QSA's mean, GLM-5.3's learned pooling), QSA indexer
norm+rope, and fixed-width row stores.

The pending ring is one row per (request slot, ring position) keyed by ``Req.table_idx``,
the caches are row-flat, and the fused (1+w) RMSNorm + partial NeoX rope takes the rotary
width as a parameter. Both compressions find a closing group's members the same way
(``_open_group``/``_group_member``); GLM's ring and raw rows hold ``[key | gate]``. The GLM
pooling is written for this project from the Transformers ``Glm5NextTextIndexer`` math.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _open_group(
    row,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    ring_slots_ptr,
    num_rows,
    num_ring_slots,
    num_requests,
    GROUP_SIZE: tl.constexpr,
):
    """Addressing of the group that closes at ``row``, the members at ``end_position -
    GROUP_SIZE + 1 .. end_position``; ``_group_member`` reads them through it."""
    request = tl.load(token_to_req_ptr + row)
    end_position = tl.load(logical_positions_ptr + row)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_row_start = tl.load(
        query_start_loc_ptr + safe_request, mask=valid_request, other=0
    )
    query_row_end = tl.load(
        query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0
    )
    chunk_start_position = end_position - (row - query_row_start)
    ring_slot = tl.load(ring_slots_ptr + safe_request, mask=valid_request, other=-1)
    valid_ring_slot = (ring_slot >= 0) & (ring_slot < num_ring_slots)
    valid_row = (
        (row < num_rows)
        & valid_request
        & (row >= query_row_start)
        & (row < query_row_end)
        & (end_position >= GROUP_SIZE - 1)
    )
    return (end_position, valid_row, chunk_start_position, query_row_start, query_row_end,
            ring_slot, valid_ring_slot, num_rows)


@triton.jit
def _group_member(group, position, columns, column_mask, sources, RING_CAPACITY: tl.constexpr):
    """fp32 ``columns`` of the member at ``position``. A group can span the pending ring (older
    members) and this step's raw rows (members at positions >= chunk_start_position)."""
    (_, valid_row, chunk_start_position, query_row_start, query_row_end, ring_slot,
     valid_ring_slot, num_rows) = group
    raw_ptr, stride_raw_row, ring_ptr, stride_ring_slot, stride_ring_row = sources
    use_raw = position >= chunk_start_position
    raw_row = query_row_start + position - chunk_start_position
    raw_values = tl.load(
        raw_ptr + raw_row * stride_raw_row + columns,
        mask=valid_row
        & use_raw
        & (raw_row >= query_row_start)
        & (raw_row < query_row_end)
        & (raw_row < num_rows)
        & column_mask,
        other=0.0,
    ).to(tl.float32)
    ring_values = tl.load(
        ring_ptr
        + tl.maximum(ring_slot, 0).to(tl.int64) * stride_ring_slot
        + (position % RING_CAPACITY) * stride_ring_row
        + columns,
        mask=valid_row
        & ~use_raw
        & valid_ring_slot
        & column_mask,
        other=0.0,
    ).to(tl.float32)
    return tl.where(use_raw, raw_values, ring_values)


@triton.jit(
    do_not_specialize=["num_rows", "num_requests"],
    do_not_specialize_on_alignment=["ring_slots_ptr", "query_start_loc_ptr", "logical_positions_ptr"],
)
def _compress_qsa_groups_kernel(
    raw_keys_ptr,
    ring_ptr,
    ring_slots_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    pooled_ptr,
    first_positions_ptr,
    stride_raw_row,
    stride_ring_slot,
    stride_ring_row,
    stride_pooled_row,
    num_rows,
    num_ring_slots,
    num_requests,
    RING_CAPACITY: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    group = _open_group(
        row, token_to_req_ptr, query_start_loc_ptr, logical_positions_ptr, ring_slots_ptr,
        num_rows, num_ring_slots, num_requests, COMPRESS_RATIO,
    )
    end_position, valid_row = group[0], group[1]
    sources = (raw_keys_ptr, stride_raw_row, ring_ptr, stride_ring_slot, stride_ring_row)
    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for group_offset in tl.range(0, COMPRESS_RATIO):
        position = end_position - (COMPRESS_RATIO - 1 - group_offset)
        accumulator += _group_member(group, position, dims, dims < HEAD_DIM, sources, RING_CAPACITY)

    tl.store(
        pooled_ptr + row * stride_pooled_row + dims,
        accumulator / COMPRESS_RATIO,
        mask=(row < num_rows) & (dims < HEAD_DIM),
    )
    first_position = end_position - COMPRESS_RATIO + 1
    tl.store(
        first_positions_ptr + row,
        tl.where(valid_row, first_position, 0),
        mask=row < num_rows,
    )


@triton.jit
def _compress_glm_groups_kernel(
    raw_ptr,
    ring_ptr,
    ring_slots_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    ape_ptr,
    out_ptr,
    dest_rows_ptr,
    stride_raw_row,
    stride_ring_slot,
    stride_ring_row,
    stride_ape_row,
    stride_out_row,
    num_rows,
    num_ring_slots,
    num_requests,
    RING_CAPACITY: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    in_dim = dims < HEAD_DIM
    group = _open_group(
        row, token_to_req_ptr, query_start_loc_ptr, logical_positions_ptr, ring_slots_ptr,
        num_rows, num_ring_slots, num_requests, GROUP_SIZE,
    )
    sources = (raw_ptr, stride_raw_row, ring_ptr, stride_ring_slot, stride_ring_row)
    # The reference's rounding: torch's fp32 softmax over the members (expf, a sum in member
    # order, an IEEE divide; tl.exp and '/' are approximate), the probability cast to bf16,
    # each bf16 product rounded, the sum accumulated in fp32 and rounded once.
    logits = ()
    keys = ()
    peak = tl.full((BLOCK_D,), -float("inf"), tl.float32)
    for member in tl.static_range(GROUP_SIZE):
        position = group[0] - (GROUP_SIZE - 1 - member)
        ape = tl.load(ape_ptr + member * stride_ape_row + dims, mask=in_dim, other=0.0)
        gate = _group_member(group, position, HEAD_DIM + dims, in_dim, sources, RING_CAPACITY)
        logits = logits + (gate + ape.to(tl.float32),)
        keys = keys + (_group_member(group, position, dims, in_dim, sources, RING_CAPACITY),)
        peak = tl.maximum(peak, logits[member])
    exps = ()
    total = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for member in tl.static_range(GROUP_SIZE):
        exps = exps + (libdevice.exp(logits[member] - peak),)
        total += exps[member]
    pooled = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for member in tl.static_range(GROUP_SIZE):
        weight = tl.math.div_rn(exps[member], total).to(tl.bfloat16).to(tl.float32)
        pooled += (weight * keys[member]).to(tl.bfloat16).to(tl.float32)

    dest = tl.load(dest_rows_ptr + row)
    tl.store(
        out_ptr + tl.maximum(dest, 0).to(tl.int64) * stride_out_row + dims,
        pooled.to(out_ptr.dtype.element_ty),
        mask=(dest >= 0) & in_dim,
    )


@triton.jit
def _index_norm_rope_kernel(
    x_ptr,
    positions_ptr,
    axes_ptr,
    stride_position,
    stride_axis,
    cos_sin_ptr,
    weight_ptr,
    out_ptr,
    dest_rows_ptr,
    stride_x_row,
    stride_out_row,
    stride_cos_sin_row,
    num_rows,
    eps,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_HALF: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_DEST_ROWS: tl.constexpr,
) -> None:
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    live = rows < num_rows
    dims = tl.arange(0, BLOCK_D)
    in_dim = dims < HEAD_DIM
    in_rotary = dims < 2 * ROTARY_HALF
    # NeoX pairs dim d with d + rotary_dim/2; both halves are read so the rotation needs
    # no cross-lane shuffle.
    pair = dims % ROTARY_HALF
    partner = tl.where(dims < ROTARY_HALF, dims + ROTARY_HALF, dims - ROTARY_HALF)
    partner = tl.where(in_rotary, partner, dims)

    base = x_ptr + rows[:, None].to(tl.int64) * stride_x_row
    mask = live[:, None] & in_dim[None, :]
    x = tl.load(base + dims[None, :], mask=mask, other=0.0).to(tl.float32)
    x_partner = tl.load(base + partner[None, :], mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + dims, mask=in_dim, other=0.0).to(tl.float32) + 1.0
    weight_partner = (
        tl.load(weight_ptr + partner, mask=in_dim, other=0.0).to(tl.float32) + 1.0
    )
    rrms = tl.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + eps)
    y = x * rrms[:, None] * weight[None, :]
    y_partner = x_partner * rrms[:, None] * weight_partner[None, :]

    token = rows // HEADS
    if axes_ptr is None:
        position = tl.load(positions_ptr + token * stride_position, mask=live, other=0)[:, None]
    else:
        axis = tl.load(axes_ptr + pair, mask=in_rotary, other=0)
        position = tl.load(positions_ptr + token[:, None] * stride_position + axis[None, :] * stride_axis,
                           mask=live[:, None] & in_rotary[None, :], other=0)
    cos_base = cos_sin_ptr + position.to(tl.int64) * stride_cos_sin_row
    rotary_mask = live[:, None] & in_rotary[None, :]
    cos = tl.load(cos_base + pair[None, :], mask=rotary_mask, other=1.0)
    sin = tl.load(cos_base + ROTARY_HALF + pair[None, :], mask=rotary_mask, other=0.0)
    sign = tl.where(dims < ROTARY_HALF, -1.0, 1.0)
    result = tl.where(in_rotary[None, :], y * cos + sign[None, :] * y_partner * sin, y)

    if HAS_DEST_ROWS:
        dest = tl.load(dest_rows_ptr + rows, mask=live, other=-1)
        live = live & (dest >= 0)
        dest_row = tl.maximum(dest, 0).to(tl.int64)
    else:
        dest_row = rows.to(tl.int64)
    tl.store(
        out_ptr + dest_row[:, None] * stride_out_row + dims[None, :],
        result.to(out_ptr.dtype.element_ty),
        mask=live[:, None] & in_dim[None, :],
    )


@triton.jit
def _store_qsa_rows_kernel(
    cache_ptr,
    slots_ptr,
    rows_ptr,
    stride_cache_block,
    stride_cache_token,
    stride_rows_row,
    num_rows,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    valid = (row < num_rows) & (slot >= 0) & (slot < num_blocks * PAGE_SIZE)
    block = tl.maximum(slot, 0) // PAGE_SIZE
    token = tl.maximum(slot, 0) % PAGE_SIZE
    values = tl.load(
        rows_ptr + row * stride_rows_row + dims,
        mask=valid & (dims < WIDTH),
        other=0,
    )
    tl.store(
        cache_ptr
        + block.to(tl.int64) * stride_cache_block
        + token * stride_cache_token
        + dims,
        values,
        mask=valid & (dims < WIDTH),
    )


def qsa_compress_groups(
    raw_keys: torch.Tensor,
    ring: torch.Tensor,
    ring_slots: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compress_ratio: int,
    pooled: torch.Tensor,
    first_positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool each row's closing group from the pending ring and this step's raw rows."""

    rows = raw_keys.shape[0]
    head_dim = raw_keys.shape[1]
    if ring.ndim != 3 or ring.shape[2] != head_dim:
        raise ValueError("QSA pending ring must be [slots, capacity, head_dim]")
    if ring.shape[1] < compress_ratio:
        raise ValueError("QSA ring capacity must cover a whole group")
    if raw_keys.stride(1) != 1 or ring.stride(2) != 1 or pooled.stride(1) != 1:
        raise ValueError("QSA compression needs unit-stride key rows")
    if not rows:
        return pooled, first_positions
    _compress_qsa_groups_kernel[(rows,)](
        raw_keys,
        ring,
        ring_slots,
        token_to_req,
        query_start_loc,
        logical_positions,
        pooled,
        first_positions,
        raw_keys.stride(0),
        ring.stride(0),
        ring.stride(1),
        pooled.stride(0),
        rows,
        ring.shape[0],
        query_start_loc.shape[0] - 1,
        RING_CAPACITY=ring.shape[1],
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=4,
    )
    return pooled, first_positions


def glm_compress_groups(
    raw: torch.Tensor,
    ring: torch.Tensor,
    ring_slots: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    ape: torch.Tensor,
    out: torch.Tensor,
    dest_rows: torch.Tensor,
) -> torch.Tensor:
    """GLM-5.3 learned pooling of each row's closing group into ``out[dest_rows]`` (negative
    rows are dropped): per channel, the members' keys weighted by the softmax over the
    members of gate + ``ape``. ``raw`` ``[rows, 2 * dim]`` and ``ring`` ``[slots, capacity,
    2 * dim]`` hold ``[key | gate]`` rows; the group size is ``ape.shape[0]``."""

    rows = raw.shape[0]
    group_size, head_dim = ape.shape
    if raw.ndim != 2 or raw.shape[1] != 2 * head_dim:
        raise ValueError("GLM compression needs [key | gate] rows of twice the ape width")
    if ring.ndim != 3 or ring.shape[2] != 2 * head_dim:
        raise ValueError("GLM pending ring must be [slots, capacity, 2 * head_dim]")
    if ring.shape[1] < group_size:
        raise ValueError("GLM ring capacity must cover a whole group")
    if out.ndim != 2 or out.shape[1] != head_dim or dest_rows.shape != (rows,):
        raise ValueError("GLM compression needs [slab rows, head_dim] out and [rows] dest_rows")
    if raw.stride(1) != 1 or ring.stride(2) != 1 or ape.stride(1) != 1 or out.stride(1) != 1:
        raise ValueError("GLM compression needs unit-stride rows")
    if not rows:
        return out
    _compress_glm_groups_kernel[(rows,)](
        raw,
        ring,
        ring_slots,
        token_to_req,
        query_start_loc,
        logical_positions,
        ape,
        out,
        dest_rows,
        raw.stride(0),
        ring.stride(0),
        ring.stride(1),
        ape.stride(0),
        out.stride(0),
        rows,
        ring.shape[0],
        query_start_loc.shape[0] - 1,
        RING_CAPACITY=ring.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=4,
    )
    return out


def qsa_index_norm_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    out: torch.Tensor,
    heads: int = 1,
    dest_rows: torch.Tensor | None = None,
    axes: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-centered RMSNorm then partial NeoX rope on [rows, head_dim] indexer rows."""

    rows, head_dim = x.shape
    rotary_dim = cos_sin_cache.shape[1]
    if rotary_dim % 2 or rotary_dim > head_dim:
        raise ValueError("QSA indexer rope needs an even rotary_dim <= head_dim")
    if x.stride(1) != 1 or out.stride(1) != 1 or not cos_sin_cache.is_contiguous():
        raise ValueError("QSA indexer norm+rope needs unit-stride rows")
    if rows % heads:
        raise ValueError("QSA indexer rows must be a whole number of head groups")
    if not rows:
        return out
    block_r = 8 if head_dim >= 128 else 16
    _index_norm_rope_kernel[(triton.cdiv(rows, block_r),)](
        x,
        positions,
        axes,
        positions.stride(-1), positions.stride(0) if axes is not None else 0,
        cos_sin_cache,
        norm_weight,
        out,
        dest_rows,
        x.stride(0),
        out.stride(0),
        cos_sin_cache.stride(0),
        rows,
        eps,
        HEADS=heads,
        HEAD_DIM=head_dim,
        ROTARY_HALF=rotary_dim // 2,
        BLOCK_R=block_r,
        BLOCK_D=triton.next_power_of_2(head_dim),
        HAS_DEST_ROWS=dest_rows is not None,
        num_warps=4,
    )
    return out


def qsa_store_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Scatter rows into a ``[blocks, block_size, width]`` cache at ``block * block_size +
    offset``; negative slots are dropped. The cache may be a strided per-layer view."""

    if cache.ndim != 3 or rows.ndim != 2 or rows.shape[1] != cache.shape[2]:
        raise ValueError("QSA row store needs a [blocks, block_size, width] cache")
    if cache.stride(2) != 1 or rows.stride(1) != 1:
        raise ValueError("QSA row store needs unit-stride rows")
    if rows.shape[0] != slot_mapping.numel():
        raise ValueError("QSA row store slots and rows disagree")
    if not rows.shape[0]:
        return
    _store_qsa_rows_kernel[(rows.shape[0],)](
        cache,
        slot_mapping,
        rows,
        cache.stride(0),
        cache.stride(1),
        rows.stride(0),
        rows.shape[0],
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        WIDTH=cache.shape[2],
        BLOCK_D=triton.next_power_of_2(cache.shape[2]),
        num_warps=4,
    )


@triton.jit
def _verify_rings_kernel(raw, ring, token_to_req, cu_seqlens, positions, slots, record_rows,
                         record_inputs, target, stride_raw, stride_ring, stride_rows, stride_inputs,
                         RATIO: tl.constexpr, DIM: tl.constexpr, BLOCK_R: tl.constexpr,
                         BLOCK_D: tl.constexpr, INPUTS: tl.constexpr):
    row = tl.program_id(0)
    request = tl.load(token_to_req + row)
    first = tl.load(cu_seqlens + request)
    slot = tl.load(slots + request).to(tl.int64)
    columns = tl.arange(0, BLOCK_R)
    dims = tl.arange(0, BLOCK_D)
    mask = (columns[:, None] < RATIO) & (dims[None, :] < DIM)
    group = tl.load(ring + slot * stride_ring + columns[:, None] * DIM + dims[None, :], mask, other=0.0)
    # The request's rows of this forward up to this one, each at its position's column.
    for back in tl.static_range(RATIO):
        source = tl.maximum(row - back, 0)
        kept = row - back >= first
        column = tl.load(positions + source) % RATIO
        values = tl.load(raw + source.to(tl.int64) * stride_raw + dims, kept & (dims < DIM), other=0.0)
        group = tl.where(kept & (columns[:, None] == column), values[None, :], group)
    offset = tl.load(record_rows + row) * stride_rows
    if INPUTS:
        offset += tl.load(record_inputs + row) * stride_inputs
    tl.store(target + offset + columns[:, None] * DIM + dims[None, :],
             group.to(target.dtype.element_ty), mask)


def qsa_verify_rings(raw: torch.Tensor, ring: torch.Tensor, token_to_req: torch.Tensor,
                     cu_seqlens: torch.Tensor, positions: torch.Tensor, slots: torch.Tensor,
                     records: tuple, target: torch.Tensor) -> None:
    """Speculative verify: each row's open group once it is stored -- its request's live
    ``ring [slots, ratio, dim]`` row with this forward's rows of the request up to it written
    in at their positions' columns -- into ``target[records]`` (``LinearStatePool.write_verify``
    addressing: a slot, or a record row and input)."""
    ratio, dim = ring.shape[1:]
    assert raw.stride(1) == 1 and ring.stride(2) == 1 and ring.stride(1) == dim
    assert target.stride(-1) == 1 and target.stride(-2) == dim
    inputs = len(records) > 1
    _verify_rings_kernel[(raw.shape[0],)](
        raw, ring, token_to_req, cu_seqlens, positions, slots, records[0], records[-1], target,
        raw.stride(0), ring.stride(0), target.stride(0), target.stride(1) if inputs else 0,
        RATIO=ratio, DIM=dim, BLOCK_R=triton.next_power_of_2(ratio),
        BLOCK_D=triton.next_power_of_2(dim), INPUTS=inputs, num_warps=4)


@triton.jit(do_not_specialize=["n"], do_not_specialize_on_alignment=["Logical", "Tables", "Cu"])
def _lookup_rotary_positions(Logical, Requests, Tables, Cu, Blocks, Pages, Coordinates, Out,
                             n, table_stride, BLOCKS: tl.constexpr, PAGE: tl.constexpr,
                             BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = row < n
    req = tl.load(Requests + row, live, other=0)
    lo = tl.load(Cu + req, live, other=0)
    hi = tl.load(Cu + req + 1, live, other=0)
    live &= (lo <= row) & (row < hi)
    pos = tl.load(Logical + row, live, other=0)
    if BLOCKS:
        page = tl.load(Blocks + req.to(tl.int64) * table_stride + pos // PAGE, live, other=0)
        slot = page * PAGE + pos % PAGE
    else:
        table = tl.load(Tables + req, live, other=0)
        slot = tl.load(Pages + table.to(tl.int64) * table_stride + pos, live, other=0)
    for axis in tl.static_range(3):
        # Capture and padding read the dedicated dummy page before it has any image history.
        value = tl.load(Coordinates + slot.to(tl.int64) * 3 + axis, live & (slot >= PAGE), other=0)
        tl.store(Out + axis * n + row, value, row < n)


def lookup_rotary_positions(logical, md, pages, coordinates, page_size):
    """Rotary coordinates of historical logical rows, including earlier prefill chunks."""
    rows = logical.numel()
    out = logical.new_empty((3, rows))
    blocks = md.block_table
    _lookup_rotary_positions[(triton.cdiv(rows, 128),)](
        logical, md.token_to_req, md.table_idx, md.cu_seqlens, blocks, pages, coordinates, out,
        rows, (blocks if blocks is not None else pages).stride(0), blocks is not None, page_size, 128)
    return out


__all__ = ["glm_compress_groups", "lookup_rotary_positions", "qsa_compress_groups",
           "qsa_index_norm_rope", "qsa_store_rows", "qsa_verify_rings"]
