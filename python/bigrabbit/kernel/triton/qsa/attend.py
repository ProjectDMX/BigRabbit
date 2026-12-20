# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM (vllm/models/qwen4_exp/nvidia/ops/qsa.py)
"""Sparse paged GQA over the QSA selection."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# Scale and index offsets vary by layer and gather chunk, independently of the split algorithm.
@triton.jit(
    do_not_specialize=["num_rows", "num_requests", "num_splits"],
    do_not_specialize_on_alignment=["k_scale_ptr", "v_scale_ptr", "indices_ptr", "token_to_req_ptr"],
)
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    resident_ptr,
    gathered_k,
    gathered_v,
    gathered_ks,
    gathered_vs,
    gather_indices,
    staged_pages,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    group_stats_ptr,
    row_slots_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_ks_block,
    stride_ks_token,
    stride_vs_block,
    stride_vs_token,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    resident_stride,
    num_splits,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    SPLIT: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INT8: tl.constexpr,
    TIERED: tl.constexpr,
    SHARED: tl.constexpr,
    KV_HEADS: tl.constexpr,
    OBSERVE: tl.constexpr,
) -> None:
    # row * stride can overflow int32 for large row counts.
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    if OBSERVE:
        dest = row if row_slots_ptr is None else tl.load(row_slots_ptr + row).to(tl.int64)
        observed_head = dest * NUM_QUERY_HEADS + first_head + head_offsets
        observed = (dest >= 0) & (head_offsets < GROUP_SIZE)
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634

    # Dynamic bounds avoid padded main-loop iterations for uneven splits.
    split_tile_start = split_id * NUM_TILES // num_splits
    split_tile_end = (split_id + 1) * NUM_TILES // num_splits
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request.to(tl.int64) * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        key_rows = (k_cache_ptr + safe_page * stride_k_block + page_offset * stride_k_token
                    + kv_head * stride_k_head)
        value_rows = (v_cache_ptr + safe_page * stride_v_block + page_offset * stride_v_token
                      + kv_head * stride_v_head)
        if TIERED:
            # Choose each token's row start, not every element: a full-tile pointer select
            # doubles the tile's registers and, for 2-byte K/V, overflows shared memory.
            slot = row * TOPK + columns
            if SHARED:
                slot = tl.load(gather_indices + slot, columns < TOPK, other=0).to(tl.int64)
                valid &= slot >= 0  # a padded verify row has no gather slot
            resident = tl.load(resident_ptr + safe_page * resident_stride, valid, other=1) != 0
            if staged_pages is not None:
                packed = tl.load(staged_pages + safe_page, valid & ~resident, other=0)
                slot = packed.to(tl.int64) * PAGE_SIZE + page_offset
            scratch = (slot * KV_HEADS + kv_head) * HEAD_DIM
            key_rows = tl.where(resident, key_rows, gathered_k + scratch)
            value_rows = tl.where(resident, value_rows, gathered_v + scratch)
        keys = tl.load(key_rows[None, :] + dim_offsets[:, None], valid[None, :], other=0.0)
        values = tl.load(value_rows[:, None] + dim_offsets[None, :], valid[:, None], other=0.0)
        if INT8:
            # q * s per token and KV head, decoded to the query dtype before the dot
            ks_ptrs = k_scale_ptr + safe_page * stride_ks_block + page_offset * stride_ks_token + kv_head
            vs_ptrs = v_scale_ptr + safe_page * stride_vs_block + page_offset * stride_vs_token + kv_head
            if TIERED:
                offset = slot * KV_HEADS + kv_head
                ks_ptrs = tl.where(resident, ks_ptrs, gathered_ks + offset)
                vs_ptrs = tl.where(resident, vs_ptrs, gathered_vs + offset)
            k_scale = tl.load(ks_ptrs, valid, other=0.0).to(tl.float32)
            v_scale = tl.load(vs_ptrs, valid, other=0.0).to(tl.float32)
            keys = (keys.to(tl.float32) * k_scale[None, :]).to(query.dtype)
            values = (values.to(tl.float32) * v_scale[:, None]).to(query.dtype)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16.
        scores *= softmax_scale_log2
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        if OBSERVE:
            # SafeServe groups four consecutive selection columns. Each tile's
            # unnormalized sums share the running maximum at this iteration.
            groups = tl.sum(tl.reshape(probabilities, (BLOCK_M, 4, 4)), axis=2)
            base = (observed_head * NUM_TILES + tile) * 5
            tl.store(group_stats_ptr + base[:, None] + tl.arange(0, 4)[None, :],
                     groups, mask=observed[:, None])
            tl.store(group_stats_ptr + base + 4, next_max, mask=observed)
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if not SPLIT:
        if OBSERVE:
            lse = tl.where(has_values, max_value + tl.log2(normalizer), -float("inf"))
            tl.store(partial_lse_ptr + row * NUM_QUERY_HEADS + first_head + head_offsets,
                     lse, mask=head_offsets < GROUP_SIZE)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        tl.store(
            partial_output_ptr
            + (
                (split_id.to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS
                + first_head
                + head_offsets[:, None]
            )
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr
            + (split_id.to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit(do_not_specialize=["num_rows"])
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    lse_ptr,
    stride_output_row,
    stride_output_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    lse = tl.load(
        partial_lse_ptr + (split_offsets.to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    if lse_ptr is not None:
        tl.store(lse_ptr + row * NUM_QUERY_HEADS + head,
                 tl.where(has_values, lse_max + tl.log2(denominator), -float("inf")))
    partial_output = tl.load(
        partial_output_ptr
        + ((split_offsets[:, None].to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS + head)
        * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )


@triton.jit
def _group_mass(stats, lse, slots, out, HEADS: tl.constexpr, BLOCK_H: tl.constexpr,
                TILES: tl.constexpr, GROUPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    dest = row if slots is None else tl.load(slots + row).to(tl.int64)
    if dest < 0:
        return
    head = tl.arange(0, BLOCK_H)
    tile = tl.program_id(1)
    col = tl.arange(0, 4)
    base = ((dest * HEADS + head) * TILES + tile) * 5
    total = tl.load(lse + row * HEADS + head, head < HEADS, other=-float("inf"))
    high = tl.load(stats + base + 4, head < HEADS, other=0.)
    raw = tl.load(stats + base[:, None] + col[None, :], head[:, None] < HEADS, other=0.)
    scale = tl.where(total > -float("inf"), tl.exp2(high - total), 0.)
    mass = tl.sum(raw * scale[:, None], axis=0) / HEADS
    group = tile * 4 + col
    tl.store(out + dest * GROUPS + group, mass, group < GROUPS)


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    gathered: tuple | None = None,
    resident: torch.Tensor | None = None,
    gather_indices: torch.Tensor | None = None,
    group_mass: torch.Tensor | None = None,
    row_slots: torch.Tensor | None = None,
    staged_pages: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run sparse GQA directly over paged K/V caches: the query dtype, or int8 with per
    (token, head) ``k_scale``/``v_scale`` ``[pages, page_size, heads]`` (``quant.kv``).
    With ``gathered`` (scratch ``(k, v, ks, vs)`` holding the selected host cells) a page
    whose ``resident`` flag is 0 is read from the scratch slot of the selection, or of the
    slot ``gather_indices`` names for it. A staged layer uses ``staged_pages`` to translate
    physical page ids into packed host history. Optional FP32 ``group_mass`` receives the head
    mean for each four selection columns. ``row_slots`` maps query rows to output rows
    (negative for skipped rows)."""

    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if logical_indices.shape[1] <= 0:
        raise ValueError("QSA sparse attention requires a positive selection width")
    if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    int8 = k_cache.dtype == torch.int8
    if int8:
        assert k_scale is not None and v_scale is not None
        assert k_scale.shape == v_scale.shape == k_cache.shape[:3]
        assert k_scale.stride(2) == v_scale.stride(2) == 1
    else:
        assert q.dtype == k_cache.dtype == v_cache.dtype and k_scale is None
        k_scale = v_scale = q
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.is_contiguous()
    if out is None:
        out = torch.empty_like(q)
    assert out.shape == q.shape and out.dtype == q.dtype and out.stride(2) == 1
    assert gathered is None or resident is not None
    if not q.shape[0]:
        return out

    group_size = q.shape[1] // k_cache.shape[2]
    block_m = triton.next_power_of_2(group_size)
    # 16-token tiles, 4 warps, and the power-of-two split count that puts about 192
    # programs on the GPU: within a few percent of the best measured profile on an A6000
    # from 1 to 96 rows and for 512- and 4096-row prefills (Qwen3.8-Flash-Next TP1 shapes;
    # the 64-token 2-warp profiles ran 2.5-3.6x slower there). A verify window's rows split
    # by the same rule as decode rows.
    block_n, partial_warps = 16, 4
    target_splits = 1 << (max(1, 192 // (q.shape[0] * k_cache.shape[2])).bit_length() - 1)
    num_tiles = triton.cdiv(logical_indices.shape[1], block_n)
    # Avoid empty splits when the selection width is smaller than the profile.
    max_useful_splits = 1 << (num_tiles.bit_length() - 1)
    num_splits = min(max_useful_splits, target_splits)

    stats = lse = None
    if group_mass is not None:
        groups = triton.cdiv(logical_indices.shape[1], 4)
        assert group_mass.is_contiguous() and group_mass.dtype == torch.float32
        assert group_mass.shape[1] == groups and group_mass.device == q.device
        assert row_slots is not None or group_mass.shape[0] == len(q)
        stats = group_mass.new_empty((group_mass.shape[0], q.shape[1], num_tiles, 5))
        lse = group_mass.new_empty(q.shape[:2])

    if num_splits == 1:
        partial_output = out
        partial_lse = lse
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        resident,
        *(gathered if gathered is not None else (None, None, None, None)),
        gather_indices,
        staged_pages,
        logical_indices,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        stats,
        row_slots,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        k_scale.stride(0) if int8 else 0,
        k_scale.stride(1) if int8 else 0,
        v_scale.stride(0) if int8 else 0,
        v_scale.stride(1) if int8 else 0,
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        resident.stride(0) if resident is not None else 0,
        num_splits,
        TOPK=logical_indices.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        SPLIT=num_splits > 1,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        INT8=int8,
        TIERED=gathered is not None,
        SHARED=gather_indices is not None,
        KV_HEADS=k_cache.shape[2],
        OBSERVE=group_mass is not None,
        num_warps=partial_warps,
        num_stages=2,
    )
    if num_splits > 1:
        _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
            partial_output, partial_lse, out, lse, out.stride(0), out.stride(1), q.shape[0],
            HEAD_DIM=q.shape[2], NUM_QUERY_HEADS=q.shape[1], NUM_SPLITS=num_splits,
            BLOCK_SPLITS=triton.next_power_of_2(num_splits), num_warps=2, num_stages=1,
        )
    if group_mass is not None:
        _group_mass[(q.shape[0], num_tiles)](
            stats, lse, row_slots, group_mass, q.shape[1], triton.next_power_of_2(q.shape[1]),
            num_tiles, groups, num_warps=1,
        )
    return out


__all__ = ["qsa_sparse_paged_attention"]
