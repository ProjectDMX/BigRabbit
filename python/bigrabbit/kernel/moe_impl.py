from typing import Any, Dict

import torch


def fused_moe_kernel_triton(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: Dict[str, Any],
    compute_type: torch.dtype,
) -> None:
    import triton
    import triton.language as tl

    from .triton.fused_moe import fused_moe_kernel

    assert topk_weights.stride(1) == 1
    assert sorted_token_ids.stride(0) == 1
    padded_size = 0
    grid = lambda META: (
        triton.cdiv(sorted_token_ids.shape[0], META["BLOCK_SIZE_M"])
        * triton.cdiv(B.shape[1], META["BLOCK_SIZE_N"]),
    )
    K = B.shape[2] - padded_size
    if K % config["BLOCK_SIZE_K"] == 0:
        even_Ks = True
    else:
        even_Ks = False
    dtype = tl.bfloat16 if compute_type == torch.bfloat16 else tl.float16
    fused_moe_kernel[grid](
        A,
        B,
        C,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        B.shape[1],
        B.shape[2] - padded_size,
        sorted_token_ids.shape[0],
        topk_ids.numel(),
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(1),
        C.stride(2),
        MUL_ROUTED_WEIGHT=mul_routed_weight,  # type: ignore
        top_k=top_k,  # type: ignore
        compute_type=dtype,  # type: ignore
        even_Ks=even_Ks,  # type: ignore
        **config,
    )


def moe_align_block_size_triton(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import triton

    from .triton.fused_moe import (
        moe_align_block_size_init_kernel,
        moe_align_block_size_stage1_kernel,
        moe_align_block_size_stage2_kernel,
        moe_align_block_size_stage3_kernel,
        moe_align_block_size_stage4_kernel,
    )

    assert topk_ids.is_contiguous()
    assert topk_ids.dtype == torch.int32
    assert topk_ids.dim() == 2

    # Keep the same extra sentinel expert slot expected by the existing
    # sgl_kernel wrapper call site.
    effective_num_experts = num_experts + 1
    numel = topk_ids.numel()
    if numel < effective_num_experts:
        max_num_tokens_padded = numel * block_size
    else:
        max_num_tokens_padded = numel + effective_num_experts * (block_size - 1)

    sorted_token_ids = torch.empty(
        (max_num_tokens_padded,),
        dtype=torch.int32,
        device=topk_ids.device,
    )
    expert_ids = torch.empty(
        (triton.cdiv(max_num_tokens_padded, block_size),),
        dtype=torch.int32,
        device=topk_ids.device,
    )
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=topk_ids.device)
    tokens_cnts = torch.empty(
        (effective_num_experts + 1, effective_num_experts),
        dtype=torch.int32,
        device=topk_ids.device,
    )
    cumsum = torch.empty(
        (effective_num_experts + 1,),
        dtype=torch.int32,
        device=topk_ids.device,
    )

    init_block = 1024
    init_numel = max(
        sorted_token_ids.numel(),
        expert_ids.numel(),
        tokens_cnts.numel(),
        cumsum.numel(),
    )
    moe_align_block_size_init_kernel[(triton.cdiv(init_numel, init_block),)](
        sorted_token_ids,
        expert_ids,
        tokens_cnts,
        cumsum,
        sorted_token_ids.numel(),
        expert_ids.numel(),
        tokens_cnts.numel(),
        cumsum.numel(),
        numel,
        BLOCK_SIZE=init_block,
    )

    grid = (effective_num_experts,)
    tokens_per_thread = triton.cdiv(numel, effective_num_experts)
    moe_align_block_size_stage1_kernel[grid](
        topk_ids,
        tokens_cnts,
        effective_num_experts,
        numel,
        tokens_per_thread,
    )
    moe_align_block_size_stage2_kernel[grid](
        tokens_cnts,
        effective_num_experts,
    )
    moe_align_block_size_stage3_kernel[(1,)](
        num_tokens_post_pad,
        tokens_cnts,
        cumsum,
        effective_num_experts,
        block_size,
    )
    moe_align_block_size_stage4_kernel[grid](
        topk_ids,
        sorted_token_ids,
        expert_ids,
        tokens_cnts,
        cumsum,
        effective_num_experts,
        block_size,
        numel,
        tokens_per_thread,
    )
    return sorted_token_ids, expert_ids, num_tokens_post_pad


def moe_sum_reduce_triton(input: torch.Tensor, output: torch.Tensor) -> None:
    import triton

    from .triton.fused_moe import moe_sum_reduce_kernel

    assert input.is_contiguous()
    assert output.is_contiguous()

    token_num, topk_num, hidden_dim = input.shape
    assert output.shape[0] == token_num and output.shape[1] == hidden_dim

    block_m = 1 if token_num <= 16 else 2
    block_dim = min(triton.next_power_of_2(hidden_dim), 1024)
    grid = (triton.cdiv(token_num, block_m), triton.cdiv(hidden_dim, block_dim))
    moe_sum_reduce_kernel[grid](
        input,
        input.stride(0),
        input.stride(1),
        input.stride(2),
        output,
        output.stride(0),
        output.stride(1),
        token_num,
        topk_num,
        hidden_dim,
        BLOCK_M=block_m,
        BLOCK_DIM=block_dim,
        NUM_STAGE=4,
    )




def fused_moe_decode_kernel_triton(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    mul_routed_weight: bool,
    a_row_is_route: bool,
    config: Dict[str, Any],
    compute_type: torch.dtype,
) -> None:
    import triton
    import triton.language as tl

    from .triton.decode_moe import fused_moe_decode_kernel

    assert A.is_contiguous()
    assert B.is_contiguous()
    assert C.is_contiguous()
    assert topk_weights.stride(1) == 1
    assert topk_ids.stride(1) == 1
    assert topk_weights.shape == topk_ids.shape

    M, top_k = topk_ids.shape
    total_routes = M * top_k
    assert C.shape[0] == M and C.shape[1] == top_k
    if a_row_is_route:
        assert A.shape[0] == total_routes
    else:
        assert A.shape[0] == M

    K = B.shape[2]
    if compute_type == torch.float32:
        dtype = tl.float32
    elif compute_type == torch.bfloat16:
        dtype = tl.bfloat16
    else:
        dtype = tl.float16
    even_Ks = K % config["BLOCK_SIZE_K"] == 0
    grid = (total_routes, triton.cdiv(B.shape[1], config["BLOCK_SIZE_N"]))

    fused_moe_decode_kernel[grid](
        A,
        B,
        C,
        topk_weights,
        topk_ids,
        total_routes,
        B.shape[1],
        K,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        C.stride(0),
        C.stride(1),
        C.stride(2),
        topk_weights.stride(0),
        topk_weights.stride(1),
        topk_ids.stride(0),
        topk_ids.stride(1),
        BLOCK_SIZE_N=config["BLOCK_SIZE_N"],  # type: ignore
        BLOCK_SIZE_K=config["BLOCK_SIZE_K"],  # type: ignore
        TOP_K=top_k,  # type: ignore
        A_ROW_IS_ROUTE=a_row_is_route,  # type: ignore
        MUL_ROUTED_WEIGHT=mul_routed_weight,  # type: ignore
        compute_type=dtype,  # type: ignore
        even_Ks=even_Ks,  # type: ignore
        num_warps=config.get("num_warps", 4),  # type: ignore
    )
