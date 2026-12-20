#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cstdint>
#include <limits>
#include <vector>

#include "sparse_route_align.cuh"

namespace {

__global__ void sparse_route_align_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_tickets,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tickets_post_padded,
    int num_routes,
    int block_size,
    int num_experts) {
  __shared__ nowag::sparse_align::Shared shared;
  nowag::sparse_align::align_block(
      shared, topk_ids, sorted_tickets, expert_ids, num_tickets_post_padded,
      num_routes, block_size, num_experts, blockDim.x);
}

}  // namespace

std::vector<torch::Tensor> nowag_moe_sparse_route_align_cuda(
    torch::Tensor topk_ids,
    int64_t block_size,
    int64_t num_experts) {
  TORCH_CHECK(topk_ids.is_cuda(), "topk_ids must be a CUDA tensor");
  TORCH_CHECK(topk_ids.is_contiguous(), "topk_ids must be contiguous");
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt,
              "topk_ids must have dtype int32");
  TORCH_CHECK(topk_ids.dim() == 2, "topk_ids must be [M,T]");
  const int64_t num_routes = topk_ids.numel();
  TORCH_CHECK(num_routes <= nowag::sparse_align::kMaxRoutes,
              "topk_ids must contain at most 256 routes");
  TORCH_CHECK(block_size == 4 || block_size == 16 || block_size == 32 || block_size == 64 ||
                  block_size == 128,
              "block_size must be 4, 16, 32, 64, or 128");
  TORCH_CHECK(num_experts > 0 &&
                  num_experts <= std::numeric_limits<int32_t>::max(),
              "num_experts must fit a positive int32");

  c10::cuda::CUDAGuard device_guard(topk_ids.device());
  auto sorted_tickets = torch::empty(
      {num_routes * block_size}, topk_ids.options());
  auto expert_ids = torch::empty({num_routes}, topk_ids.options());
  auto num_tickets_post_padded = torch::empty({1}, topk_ids.options());

  const int threads = nowag::sparse_align::sort_threads(num_routes);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  sparse_route_align_kernel<<<1, threads, 0, stream>>>(
      topk_ids.data_ptr<int32_t>(),
      sorted_tickets.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(),
      num_tickets_post_padded.data_ptr<int32_t>(),
      static_cast<int>(num_routes),
      static_cast<int>(block_size),
      static_cast<int>(num_experts));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return {sorted_tickets, expert_ids, num_tickets_post_padded};
}
