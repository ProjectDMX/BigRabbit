"""Select experts without building the unused, row-count-dependent sparse bitmatrix."""

import torch
import triton
import triton.language as tl

try:
    from triton_kernels.topk_details._topk_forward import streaming_topk
except ImportError:
    streaming_topk = None


@triton.jit(do_not_specialize=["rows"])
def _route_kernel(logits, weights, ids, rows, stride, experts,
                  PADDED: tl.constexpr, K: tl.constexpr, RENORM: tl.constexpr):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    live = row[:, None] < rows
    # The selector bundled with sglang-kernel breaks ties by lower id and returns picks in id order.
    values, indices = streaming_topk(logits, stride, experts, row, live, PADDED, K, 32)
    if RENORM:
        values = tl.softmax(values, dim=1, keep_dims=True)
    offset = row[:, None] * K + tl.arange(0, K)[None, :]
    tl.store(weights + offset, values, mask=live)
    tl.store(ids + offset, indices, mask=live)


def streaming_router(logits: torch.Tensor, topk: int, renormalize: bool):
    logits = logits.float()
    if not renormalize:
        logits = torch.softmax(logits, dim=-1)
    if streaming_topk is None:
        from triton_kernels.topk import topk as select

        result = select(logits, topk, apply_softmax=renormalize)
        weights, ids = (result.vals, result.indx) if hasattr(result, "vals") else result[:2]
        return weights, ids.int()
    rows, experts = logits.shape
    assert experts < 32768
    weights = logits.new_empty((rows, topk))
    ids = logits.new_empty((rows, topk), dtype=torch.int32)
    _route_kernel[(triton.cdiv(rows, 32),)](
        logits, weights, ids, rows, logits.stride(0), experts,
        triton.cdiv(experts, 32) * 32, topk, renormalize,
    )
    return weights, ids
