"""Inline-dequant NVFP4 fused-MoE Triton kernels.

These kernels read the NVFP4 expert cache (packed FP4 codes + fp8 block scales +
fp16 per-row global scale) *directly* and dequantize inside the GEMM K-loop, so the
grouped MoE GEMM never materializes a BF16 copy of the experts (no separate dequant
pass, no HBM round-trip of the 4x larger BF16 weights).

Layout, for an expert weight ``W[N, K]``:
  - ``packed[slot, n, k//2]`` uint8: two FP4 codes per byte, low nibble = even k.
  - ``scale[slot, n, k//16]`` fp8-e4m3: per 16-wide block scale.
  - ``global[slot, n]`` fp16: per-output-row scale (``weight_scale_2``).
  - ``W[n, k] = E2M1[code] * scale[n, k//16] * global[n]``.

The global scale is constant along K, so it is applied once after the K-loop.

Decode: :func:`_decode_nvfp4_expert_once_kernel` is the production GEMV -- the marlin
kernel's int32 wide loads and deferred K reduction, with the routes grouped by expert
(:func:`_route_blocks_kernel`) so an expert's tile is dequantized once for every row routed
to it, and the next K chunk prefetched. :func:`_decode_nvfp4_marlin_kernel` (one program per
route) and :func:`_decode_nvfp4_moe_kernel` (the original LUT-gather variant) are kept for
A/B comparison. The marlin-style wide load lifts MiniMax-M2 decode toward the RTX 5090
read-bandwidth ceiling (~87%); the residual gap is FP4 dequant ALU, which a swizzled-layout
tensor-core path (marlin / flashinfer b12x) closes but those need sm_80-99 / CUDA>=13
respectively.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from bigrabbit.kernel.triton.e4m3_compat import e4m3_native_cx, e4m3_u8_to_f32

_E2M1_VALUES = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


@functools.lru_cache(maxsize=None)
def _e2m1_lut(device_index: int) -> torch.Tensor:
    return torch.tensor(
        _E2M1_VALUES, dtype=torch.float32, device=torch.device("cuda", device_index)
    )


@triton.jit
def _decode_nvfp4_moe_kernel(
    a_ptr,             # [M, K] activations (compute dtype)
    packed_ptr,        # [S, N, K // 2] uint8
    scale_ptr,         # [S, N, K // 16] fp8-e4m3
    global_ptr,        # [S, N] fp16
    c_ptr,             # [M, TOP_K, N] output (compute dtype)
    topk_weights_ptr,  # [M, TOP_K] fp32
    topk_ids_ptr,      # [M, TOP_K] int32 -> cache slot
    lut_ptr,           # [16] fp32
    total_routes,
    N,
    K,
    stride_am, stride_ak,
    stride_pe, stride_pn, stride_pkb,
    stride_se, stride_sn, stride_sblk,
    stride_ge, stride_gn,
    stride_cm, stride_ck, stride_cn,
    stride_tw_m, stride_tw_k,
    stride_tid_m, stride_tid_k,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_KB: tl.constexpr,  # bytes processed per K-iter (covers 2*KB k-values)
    TOP_K: tl.constexpr,
    A_ROW_IS_ROUTE: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    compute_type: tl.constexpr,
):
    """Original LUT-gather serial-K decode GEMV. Kept as the A/B baseline; the production
    decode path is :func:`_decode_nvfp4_expert_once_kernel`."""
    route_id = tl.program_id(0)
    n_block_id = tl.program_id(1)
    token_id = route_id // TOP_K
    route_k = route_id - token_id * TOP_K

    offs_n = n_block_id * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    n_mask = offs_n < N

    slot = tl.load(topk_ids_ptr + token_id * stride_tid_m + route_k * stride_tid_k).to(tl.int64)
    c_ptrs = c_ptr + token_id * stride_cm + route_k * stride_ck + offs_n * stride_cn
    if slot < 0:
        tl.store(c_ptrs, 0.0, mask=(route_id < total_routes) & n_mask)
        return
    a_row = route_id if A_ROW_IS_ROUTE else token_id
    a_base = a_ptr + a_row * stride_am

    offs_kb = tl.arange(0, BLOCK_SIZE_KB)
    K_BYTES = K // 2
    accumulator = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)

    packed_slot = packed_ptr + slot * stride_pe
    scale_slot = scale_ptr + slot * stride_se
    for kb_start in range(0, tl.cdiv(K_BYTES, BLOCK_SIZE_KB)):
        byte_idx = kb_start * BLOCK_SIZE_KB + offs_kb
        byte_mask = byte_idx < K_BYTES

        p_ptrs = packed_slot + offs_n[None, :] * stride_pn + byte_idx[:, None] * stride_pkb
        bytes_ = tl.load(
            p_ptrs, mask=byte_mask[:, None] & n_mask[None, :], other=0
        ).to(tl.int32)
        lo = bytes_ & 0xF
        hi = (bytes_ >> 4) & 0xF
        b_lo = tl.load(lut_ptr + lo)
        b_hi = tl.load(lut_ptr + hi)

        sblk = byte_idx // 8
        s_ptrs = scale_slot + offs_n[None, :] * stride_sn + sblk[:, None] * stride_sblk
        s_mask = byte_mask[:, None] & n_mask[None, :]
        if e4m3_native_cx():
            scale = tl.load(s_ptrs, mask=s_mask, other=0.0).to(tl.float32)
        else:
            scale = e4m3_u8_to_f32(tl.load(s_ptrs, mask=s_mask, other=0))
        b_lo = b_lo * scale
        b_hi = b_hi * scale

        a_lo = tl.load(a_base + (2 * byte_idx) * stride_ak, mask=byte_mask, other=0.0).to(tl.float32)
        a_hi = tl.load(a_base + (2 * byte_idx + 1) * stride_ak, mask=byte_mask, other=0.0).to(tl.float32)
        accumulator += tl.sum(a_lo[:, None] * b_lo, axis=0)
        accumulator += tl.sum(a_hi[:, None] * b_hi, axis=0)

    g = tl.load(global_ptr + slot * stride_ge + offs_n * stride_gn, mask=n_mask, other=0.0).to(tl.float32)
    accumulator = accumulator * g

    if MUL_ROUTED_WEIGHT:
        weight = tl.load(topk_weights_ptr + token_id * stride_tw_m + route_k * stride_tw_k)
        accumulator = accumulator * weight

    tl.store(c_ptrs, accumulator.to(compute_type), mask=(route_id < total_routes) & n_mask)


@triton.jit
def _decode_nvfp4_marlin_kernel(
    a_ptr,             # [M, K] activations (compute dtype)
    packed_ptr,        # [S, N, K // 8] int32 (8 fp4 codes per word, nibble j -> k=8*w+j)
    scale_ptr,         # [S, N, K // 16] fp8-e4m3
    global_ptr,        # [S, N] fp16
    c_ptr,             # [M, TOP_K, N] output (compute dtype)
    topk_weights_ptr,  # [M, TOP_K] fp32
    topk_ids_ptr,      # [M, TOP_K] int32 -> cache slot
    lut_ptr,           # [16] fp32
    total_routes,
    N,
    K,
    stride_am, stride_ak,
    stride_pe, stride_pn, stride_pkw,
    stride_se, stride_sn, stride_sblk,
    stride_ge, stride_gn,
    stride_cm, stride_ck, stride_cn,
    stride_tw_m, stride_tw_k,
    stride_tid_m, stride_tid_k,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_KW: tl.constexpr,  # int32 words per K-iter (covers 8*KW k-values)
    TOP_K: tl.constexpr,
    A_ROW_IS_ROUTE: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    compute_type: tl.constexpr,
):
    """Marlin-style NVFP4 decode GEMV: wide int32 weight loads + deferred reduction.

    Versus :func:`_decode_nvfp4_moe_kernel` (which loads the packed codes one byte at a
    time and runs a cross-lane reduction *every* K-iter) this:

      * Loads the FP4 codes as **int32 words** (8 codes / 4 bytes per element) so the HBM
        read issues wide coalesced transactions -- the single biggest lever for the
        gate/up GEMM, whose mem-only ceiling jumps from ~65% to ~85% of peak read BW.
      * **Defers** the K reduction: the ``[BLOCK_KW, BLOCK_N]`` partial accumulates across
        *all* K-iters and is reduced once at the end, removing the per-iter ``tl.sum``
        barrier so the weight loads of successive iters pipeline.

    The e2m1 codes share one fp8 block scale per 16 k-values (== 2 words), applied per
    word. Mirrors the fast kernel's route/tile mapping and epilogue so it is a drop-in
    decode GEMV (CUDA-graph safe: fixed shapes, no host sync)."""
    route_id = tl.program_id(0)
    n_block_id = tl.program_id(1)
    token_id = route_id // TOP_K
    route_k = route_id - token_id * TOP_K

    offs_n = n_block_id * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    n_mask = offs_n < N

    slot = tl.load(topk_ids_ptr + token_id * stride_tid_m + route_k * stride_tid_k).to(tl.int64)
    c_ptrs = c_ptr + token_id * stride_cm + route_k * stride_ck + offs_n * stride_cn
    if slot < 0:
        tl.store(c_ptrs, 0.0, mask=(route_id < total_routes) & n_mask)
        return
    a_row = route_id if A_ROW_IS_ROUTE else token_id
    a_base = a_ptr + a_row * stride_am

    offs_kw = tl.arange(0, BLOCK_SIZE_KW)
    K_WORDS = K // 8
    partial = tl.zeros((BLOCK_SIZE_KW, BLOCK_SIZE_N), dtype=tl.float32)

    packed_slot = packed_ptr + slot * stride_pe
    scale_slot = scale_ptr + slot * stride_se
    for kw_start in range(0, tl.cdiv(K_WORDS, BLOCK_SIZE_KW)):
        widx = kw_start * BLOCK_SIZE_KW + offs_kw
        w_mask = widx < K_WORDS

        word = tl.load(
            packed_slot + offs_n[None, :] * stride_pn + widx[:, None] * stride_pkw,
            mask=w_mask[:, None] & n_mask[None, :], other=0,
        )
        # 8 codes/word fall in the same or adjacent 16-wide block -> one scale per word.
        s_ptrs = scale_slot + offs_n[None, :] * stride_sn + (widx[:, None] // 2) * stride_sblk
        s_mask = w_mask[:, None] & n_mask[None, :]
        if e4m3_native_cx():
            scale = tl.load(s_ptrs, mask=s_mask, other=0.0).to(tl.float32)
        else:
            scale = e4m3_u8_to_f32(tl.load(s_ptrs, mask=s_mask, other=0))

        kbase = 8 * widx
        acc_w = tl.zeros((BLOCK_SIZE_KW, BLOCK_SIZE_N), dtype=tl.float32)
        for j in tl.static_range(8):
            code = (word >> (4 * j)) & 0xF
            b = tl.load(lut_ptr + code)
            a_j = tl.load(a_base + (kbase + j) * stride_ak, mask=w_mask, other=0.0).to(tl.float32)
            acc_w += a_j[:, None] * b
        partial += acc_w * scale

    accumulator = tl.sum(partial, axis=0)
    g = tl.load(global_ptr + slot * stride_ge + offs_n * stride_gn, mask=n_mask, other=0.0).to(tl.float32)
    accumulator = accumulator * g

    if MUL_ROUTED_WEIGHT:
        weight = tl.load(topk_weights_ptr + token_id * stride_tw_m + route_k * stride_tw_k)
        accumulator = accumulator * weight

    tl.store(c_ptrs, accumulator.to(compute_type), mask=(route_id < total_routes) & n_mask)


@triton.jit
def _imax(a, b):
    return tl.maximum(a, b)


@triton.jit
def _route_blocks_kernel(
    topk_ids_ptr,      # [T] int32 cache slot per route, -1 padded
    block_slot_ptr,    # [T] int32 out: slot computed by each block, -1 none
    block_rows_ptr,    # [T, R] int32 out: route index (token * top_k + k) or -1
    T,
    R: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """One program groups a layer call's routes by slot for the expert-once kernel: block b
    computes slot ``block_slot[b]`` for the routes ``block_rows[b, :]``; a slot with more than
    R routes spans consecutive blocks. Padded (-1) routes sort last into blocks with slot -1,
    which the GEMV zeroes. Fixed shapes and no host sync, so the decode graph captures it."""
    offs = tl.arange(0, BLOCK_T)
    valid = offs < T
    slot = tl.load(topk_ids_ptr + offs, mask=valid, other=-1)
    tl.store(block_slot_ptr + offs, tl.full((BLOCK_T,), -1, tl.int32), mask=valid)
    tl.store(block_rows_ptr + offs[:, None] * R + tl.arange(0, R)[None, :],
             tl.full((BLOCK_T, R), -1, tl.int32), mask=valid[:, None])
    # key = (slot, route): the padded routes and the lanes past T take the top keys.
    key = tl.sort(tl.where(slot < 0, 0x7FFF0000, slot * BLOCK_T) + offs, 0)
    s = key // BLOCK_T
    prev = tl.gather(s, tl.maximum(offs - 1, 0), 0)
    pos = offs - tl.associative_scan(tl.where((offs == 0) | (s != prev), offs, 0), 0, _imax)
    block = tl.cumsum((pos % R == 0).to(tl.int32), 0) - 1
    tl.debug_barrier()
    tl.store(block_slot_ptr + block, tl.where(key >= 0x7FFF0000, -1, s), mask=valid)
    tl.store(block_rows_ptr + block * R + pos % R, key % BLOCK_T, mask=valid)


@triton.jit
def _nibble_columns(a_ptrs, mask):
    """The [KW, 8] activations of a K chunk (the 8 k-values of each word) as 8 fp32 [KW]
    columns, column j for nibble j."""
    a = tl.load(a_ptrs, mask=mask, other=0.0).to(tl.float32)
    a_even, a_odd = tl.split(tl.reshape(a, [a.shape[0], 4, 2]))
    a04, a26 = tl.split(tl.reshape(a_even, [a.shape[0], 2, 2]))
    a15, a37 = tl.split(tl.reshape(a_odd, [a.shape[0], 2, 2]))
    a0, a4 = tl.split(a04)
    a2, a6 = tl.split(a26)
    a1, a5 = tl.split(a15)
    a3, a7 = tl.split(a37)
    return a0, a1, a2, a3, a4, a5, a6, a7


@triton.jit
def _row_partial(partial, route, a_ptrs, mask, b, scale):
    """One row's marlin K-iter over the dequantized nibbles ``b`` of the chunk; a padded row
    (route < 0) is skipped."""
    if route >= 0:
        a = _nibble_columns(a_ptrs, mask)
        acc_w = tl.zeros_like(scale)
        for j in tl.static_range(8):
            acc_w += a[j][:, None] * b[j]
        partial += acc_w * scale
    return partial


@triton.jit
def _store_row(partial, g, route, c_ptr, topk_weights_ptr, offs_n, n_mask,
               stride_cm, stride_ck, stride_cn, stride_tw_m, stride_tw_k,
               TOP_K: tl.constexpr, MUL_ROUTED_WEIGHT: tl.constexpr, compute_type: tl.constexpr):
    """The marlin epilogue for one row: reduce the [KW, N] partial, apply the global scale and
    the routed weight, store ``c[token, k, :]``; a padded row (route < 0) is skipped."""
    if route >= 0:
        token = route // TOP_K
        route_k = route - token * TOP_K
        acc = tl.sum(partial, axis=0) * g
        if MUL_ROUTED_WEIGHT:
            acc = acc * tl.load(topk_weights_ptr + token * stride_tw_m + route_k * stride_tw_k)
        c_ptrs = c_ptr + token * stride_cm + route_k * stride_ck + offs_n * stride_cn
        tl.store(c_ptrs, acc.to(compute_type), mask=n_mask)


@triton.jit
def _load_chunk(packed_slot, scale_slot, offs_n, n_mask, widx, K_WORDS,
                stride_pn, stride_pkw, stride_sn, stride_sblk):
    """One K chunk of an expert's tile: the int32 words [KW, N] and their fp32 block scales
    (one per word: 8 codes fall in the same 16-wide block)."""
    mask = (widx < K_WORDS)[:, None] & n_mask[None, :]
    word = tl.load(packed_slot + offs_n[None, :] * stride_pn + widx[:, None] * stride_pkw,
                   mask=mask, other=0)
    s_ptrs = scale_slot + offs_n[None, :] * stride_sn + (widx[:, None] // 2) * stride_sblk
    if e4m3_native_cx():
        scale = tl.load(s_ptrs, mask=mask, other=0.0).to(tl.float32)
    else:
        scale = e4m3_u8_to_f32(tl.load(s_ptrs, mask=mask, other=0))
    return word, scale


@triton.jit
def _decode_nvfp4_expert_once_kernel(
    a_ptr,             # [M, K] activations (compute dtype)
    packed_ptr,        # [S, N, K // 8] int32 (8 fp4 codes per word, nibble j -> k=8*w+j)
    scale_ptr,         # [S, N, K // 16] fp8-e4m3
    global_ptr,        # [S, N] fp16
    c_ptr,             # [M, TOP_K, N] output (compute dtype)
    topk_weights_ptr,  # [M, TOP_K] fp32
    block_slot_ptr,    # [B] int32 cache slot per block, -1 none
    block_rows_ptr,    # [B, R] int32 route index (token * TOP_K + k) per block row, -1 none
    lut_ptr,           # [16] fp32
    N,
    K,
    stride_am, stride_ak,
    stride_pe, stride_pn, stride_pkw,
    stride_se, stride_sn, stride_sblk,
    stride_ge, stride_gn,
    stride_cm, stride_ck, stride_cn,
    stride_tw_m, stride_tw_k,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_KW: tl.constexpr,
    R: tl.constexpr,
    TOP_K: tl.constexpr,
    A_ROW_IS_ROUTE: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    compute_type: tl.constexpr,
):
    """Expert-once NVFP4 decode GEMV: a program dequantizes its expert's [KW, N] tile once per
    K-iter (the marlin kernel's word / scale / LUT loop) and applies it to the up to R routes
    of its block (:func:`_route_blocks_kernel`), one [KW, N] partial per row. The expert
    weights are read once per layer call however many rows route to it, and each row's
    arithmetic and reduction are the marlin kernel's."""
    block_id = tl.program_id(0)
    n_block_id = tl.program_id(1)

    offs_n = n_block_id * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    n_mask = offs_n < N
    routes = ()
    for r in tl.static_range(R):
        routes = routes + (tl.load(block_rows_ptr + block_id * R + r),)
    slot = tl.load(block_slot_ptr + block_id).to(tl.int64)
    partial = ()
    for r in tl.static_range(R):
        partial = partial + (tl.zeros((BLOCK_SIZE_KW, BLOCK_SIZE_N), dtype=tl.float32),)
    g = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    if slot >= 0:
        offs_j = tl.arange(0, 8)
        K_WORDS = K // 8
        packed_slot = packed_ptr + slot * stride_pe
        scale_slot = scale_ptr + slot * stride_se
        # The next chunk's words and scales are loaded one K-iter ahead so their DRAM latency
        # overlaps this chunk's dequant and FMAs (Triton does not pipeline a loop without a dot).
        widx = tl.arange(0, BLOCK_SIZE_KW)
        word, scale = _load_chunk(packed_slot, scale_slot, offs_n, n_mask, widx, K_WORDS,
                                  stride_pn, stride_pkw, stride_sn, stride_sblk)
        for kw_start in range(0, tl.cdiv(K_WORDS, BLOCK_SIZE_KW)):
            widx_next = widx + BLOCK_SIZE_KW
            word_next, scale_next = _load_chunk(packed_slot, scale_slot, offs_n, n_mask, widx_next,
                                                K_WORDS, stride_pn, stride_pkw, stride_sn, stride_sblk)
            b = ()
            for j in tl.static_range(8):
                b = b + (tl.load(lut_ptr + ((word >> (4 * j)) & 0xF)),)

            a_ptrs = a_ptr + (8 * widx[:, None] + offs_j[None, :]) * stride_ak
            a_mask = (widx < K_WORDS)[:, None]
            updated = ()
            for r in tl.static_range(R):
                a_row = routes[r] if A_ROW_IS_ROUTE else routes[r] // TOP_K
                updated = updated + (_row_partial(
                    partial[r], routes[r], a_ptrs + a_row * stride_am, a_mask, b, scale),)
            partial = updated
            widx, word, scale = widx_next, word_next, scale_next
        g = tl.load(global_ptr + slot * stride_ge + offs_n * stride_gn, mask=n_mask, other=0.0).to(tl.float32)

    # A block without an expert holds padded routes, which get zeros (partial and g stay 0).
    for r in tl.static_range(R):
        _store_row(partial[r], g, routes[r], c_ptr, topk_weights_ptr, offs_n, n_mask,
                   stride_cm, stride_ck, stride_cn, stride_tw_m, stride_tw_k,
                   TOP_K, MUL_ROUTED_WEIGHT, compute_type)


@triton.jit
def _e2m1_to_bf16(code):
    """e2m1 code (int32 nibble, bits s e1 e0 m) to bf16 by placing the fields: a
    normal e2m1 value is 1.m x 2^(e-1), the subnormal 1 is 0.5, 0 is 0."""
    s = (code >> 3) & 1
    e = (code >> 1) & 3
    m = code & 1
    exp = tl.where(e > 0, 126 + e, tl.where(m > 0, 126, 0))
    man = tl.where(e > 0, m, 0)
    bits = (s << 15) | (exp << 7) | (man << 6)
    return bits.to(tl.int16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _prefill_nvfp4_moe_kernel(
    a_ptr,             # [M, K] activations
    packed_ptr,        # [S, N, K // 2] uint8
    scale_ptr,         # [S, N, K // 16] fp8-e4m3
    global_ptr,        # [S, N] fp16
    c_ptr,             # [num_valid_tokens, N] output (flat over M*top_k)
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,    # cache slot per M-block
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am, stride_ak,
    stride_pe, stride_pn, stride_pkb,
    stride_se, stride_sn, stride_sblk,
    stride_ge, stride_gn,
    stride_cm, stride_cn,
    stride_tw,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_KB: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_kb = tl.arange(0, BLOCK_SIZE_KB)
    offs_k = tl.arange(0, 2 * BLOCK_SIZE_KB)
    a_ptrs = a_ptr + (offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak)

    slot = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    packed_base = packed_ptr + slot * stride_pe + offs_bn[None, :] * stride_pn
    scale_base = scale_ptr + slot * stride_se + offs_bn[None, :] * stride_sn

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    K_BYTES = K // 2
    for kb in range(0, tl.cdiv(K_BYTES, BLOCK_SIZE_KB)):
        byte_idx = kb * BLOCK_SIZE_KB + offs_kb
        byte_mask = byte_idx < K_BYTES

        p_ptrs = packed_base + byte_idx[:, None] * stride_pkb
        bytes_ = tl.load(p_ptrs, mask=byte_mask[:, None], other=0).to(tl.int32)
        lo = bytes_ & 0xF
        hi = (bytes_ >> 4) & 0xF
        sblk = byte_idx // 8
        s_ptrs = scale_base + sblk[:, None] * stride_sblk
        if e4m3_native_cx():
            scale = tl.load(s_ptrs, mask=byte_mask[:, None], other=0.0).to(tl.bfloat16)
        else:
            scale = e4m3_u8_to_f32(tl.load(s_ptrs, mask=byte_mask[:, None], other=0)).to(tl.bfloat16)
        # e2m1 x e4m3 carries at most 6 significant bits, so the bf16 product is exact.
        b_lo = _e2m1_to_bf16(lo) * scale  # [BLOCK_KB, BLOCK_N]
        b_hi = _e2m1_to_bf16(hi) * scale

        # One contiguous A tile; its (even, odd) column pairs match the (lo, hi) nibbles.
        k_mask = (kb * 2 * BLOCK_SIZE_KB + offs_k) < K
        a = tl.load(a_ptrs, mask=token_mask[:, None] & k_mask[None, :], other=0.0)
        a_lo, a_hi = tl.split(tl.reshape(a, [BLOCK_SIZE_M, BLOCK_SIZE_KB, 2]))
        accumulator += tl.dot(a_lo, b_lo.to(a_lo.dtype))
        accumulator += tl.dot(a_hi, b_hi.to(a_hi.dtype))

        a_ptrs += BLOCK_SIZE_KB * 2 * stride_ak

    g = tl.load(global_ptr + slot * stride_ge + offs_bn * stride_gn).to(tl.float32)
    accumulator = accumulator * g[None, :]

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token * stride_tw, mask=token_mask, other=0)
        accumulator = accumulator * moe_weight[:, None]

    accumulator = accumulator.to(compute_type)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


__all__ = [
    "_decode_nvfp4_moe_kernel",
    "_decode_nvfp4_marlin_kernel",
    "_prefill_nvfp4_moe_kernel",
    "_route_blocks_kernel",
    "_decode_nvfp4_expert_once_kernel",
    "_e2m1_lut",
]
