# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM (vllm/models/qwen4_exp/nvidia/ops/qsa.py)
"""QSA block scoring over the paged compressed-key slab."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=["row_offset", "num_rows", "num_requests", "tiles_per_program"],
    do_not_specialize_on_alignment=["token_to_req_ptr", "query_positions_ptr", "sequence_lengths_ptr",
                                    "cu_seqlens_ptr"],
)
def _qsa_mqa_paged_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    head_weights_ptr,
    cu_seqlens_ptr,
    row_offset,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_logits_row,
    stride_weights_row,
    stride_weights_head,
    num_rows,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    tiles_per_program,
    STAGES: tl.constexpr,
    MAX_N: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_SHIFT: tl.constexpr,
    HAS_WEIGHTS: tl.constexpr,
    ROWS: tl.constexpr,
    HAS_BOUNDARIES: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    heads = tl.arange(0, ROWS * MAX_N)
    query_rows = row + heads // MAX_N
    heads = heads % MAX_N
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    end_row = row + 1
    if HAS_BOUNDARIES:
        first = tl.maximum(tl.load(cu_seqlens_ptr + safe_request) - row_offset, 0)
        end_row = tl.minimum(tl.load(cu_seqlens_ptr + safe_request + 1) - row_offset, num_rows)
        if row >= end_row:
            if tl.program_id(1) == 0:
                tl.store(visible_blocks_ptr + row, 0)
            return
        if (row - first) % ROWS != 0:
            return
    rows = row + tl.arange(0, ROWS)
    live_rows = (rows < end_row) & (request >= 0) & (request < num_requests)
    query_position = tl.load(query_positions_ptr + rows, live_rows, other=-1)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    if tl.program_id(1) == 0:
        tl.store(visible_blocks_ptr + rows, visible, rows < tl.minimum(row + ROWS, end_row))
    tile_start = tl.program_id(1) * tiles_per_program
    # Top-k is bounded by visible_blocks, so columns beyond it need no value.
    max_visible = tl.max(visible, 0)
    if tile_start * BLOCK_N >= max_visible:
        return
    tile_end = tl.minimum(tile_start + tiles_per_program, tl.cdiv(max_visible, BLOCK_N))
    tile_end = tl.minimum(tile_end, tl.cdiv(num_columns, BLOCK_N))

    # Pad the small head axis to a tensor-core-compatible N dimension.
    query = tl.load(
        q_ptr
        + query_rows[None, :] * stride_q_row
        + heads[None, :] * stride_q_head
        + dims[:, None] * stride_q_dim,
        mask=(heads[None, :] < NUM_HEADS) & (dims[:, None] < HEAD_DIM)
             & (query_rows[None, :] < end_row),
        other=0.0,
    )
    if HAS_WEIGHTS:
        # Zero past NUM_HEADS, which drops the padded heads from the sum.
        weights = tl.load(
            head_weights_ptr + query_rows * stride_weights_row + heads * stride_weights_head,
            mask=(heads < NUM_HEADS) & (query_rows < end_row),
            other=0.0,
        )
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(tile_start, tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = (columns < max_visible) & (columns < num_columns)
        stored = columns + BLOCK_SHIFT
        logical_page = tl.minimum(stored // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
        page_offset = stored % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr
            + safe_request * stride_table_req
            + logical_page * stride_table_page,
            mask=live,
            other=-1,
        )
        page_valid = live & (physical_page >= 0) & (physical_page < num_pages)
        # physical_page * block stride can overflow int32 for large caches.
        safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_physical_page[:, None] * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :] * stride_cache_dim,
            mask=page_valid[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        if HAS_WEIGHTS:
            scores = tl.maximum(scores, 0.0) * weights[None, :]
        else:
            scores = tl.where(heads[None, :] < NUM_HEADS, tl.maximum(scores, 0.0), 0.0)
        score = tl.sum(tl.reshape(scores, (BLOCK_N, ROWS, MAX_N)), axis=2) / score_divisor
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            tl.where(page_valid[:, None], score, -float("inf")),
            mask=live[:, None] & live_rows[None, :] & (columns[:, None] < visible[None, :]),
        )


def qsa_mqa_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    score_scale: float | None = None,
    block_shift: int = 0,
    head_weights: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    row_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute QSA scores directly from a paged compressed-key cache: ``logits[t, b] =
    sum_h w[t, h] * relu(q[t, h] . k[b]) / score_scale`` (default ``sqrt(head_dim)``), with
    ``w`` the fp32 ``head_weights [rows, heads]`` or 1 without them. Block ``b``'s key is
    stored at slab block ``b + block_shift``. Optional request row boundaries
    ``cu_seqlens`` share reads across up to four consecutive query rows;
    ``row_offset`` locates this query chunk within those boundaries."""

    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError("QSA query must be [rows, heads, head_dim]")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, head_dim]")
    if k_cache.shape[3] != q.shape[2]:
        raise ValueError("QSA query and cache dimensions must match")
    if token_to_req.shape != (q.shape[0],) or query_positions.shape != (q.shape[0],):
        raise ValueError("QSA request mapping and positions must match query rows")
    if sequence_lengths.shape != (page_table.shape[0],):
        raise ValueError("QSA sequence lengths must match page-table requests")
    if head_weights is not None and (
        head_weights.shape != q.shape[:2] or head_weights.dtype != torch.float32
    ):
        raise ValueError("QSA head weights must be fp32 [rows, heads]")
    score_divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
    weights = q if head_weights is None else head_weights
    columns = logits.shape[1]
    if not q.shape[0] or not columns:
        return logits, visible_blocks
    BLOCK_N = 64
    BLOCK_D = max(16, triton.next_power_of_2(q.shape[2]))
    MAX_N = max(16, triton.next_power_of_2(q.shape[1]))
    # Tuned on GB300: larger row batches provide enough parallelism to reuse Q.
    tiles_per_program = 1 if q.shape[0] <= 32 else 8
    _qsa_mqa_paged_kernel[
        (q.shape[0], triton.cdiv(columns, BLOCK_N * tiles_per_program))
    ](
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        visible_blocks,
        logits,
        weights,
        cu_seqlens,
        row_offset,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(3),
        page_table.stride(0),
        page_table.stride(1),
        logits.stride(0),
        weights.stride(0),
        weights.stride(1),
        q.shape[0],
        columns,
        k_cache.shape[0],
        page_table.shape[0],
        float(score_divisor),
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        tiles_per_program=tiles_per_program,
        STAGES=2,
        MAX_N=MAX_N,
        COMPRESS_RATIO=compress_ratio,
        BLOCK_SHIFT=block_shift,
        HAS_WEIGHTS=head_weights is not None,
        HAS_BOUNDARIES=cu_seqlens is not None,
        ROWS=4 if cu_seqlens is not None and q.shape[0] > sequence_lengths.numel() else 1,
        num_warps=2,
    )
    return logits, visible_blocks


__all__ = ["qsa_mqa_paged"]
