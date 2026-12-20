#pragma once

#include <cstdint>

// Single-CTA route alignment for at most 256 routes: routes sorted by
// (expert, ticket), each expert's run padded to a multiple of block_size, and
// one expert id per padded block.  Shared by the standalone aligner and the
// small-batch MoE prologue.
namespace nowag::sparse_align {

constexpr int kMaxRoutes = 256;
constexpr uint64_t kInvalidKey = ~uint64_t{0};

struct Shared {
  uint64_t keys[kMaxRoutes];
  int32_t scatter_positions[kMaxRoutes];
  int32_t block_experts[kMaxRoutes];
  int32_t padded_routes;
  int32_t active_blocks;
};

// Must be called by every thread of the CTA; sort_width is a power of two of
// at least num_routes and at most blockDim.x (the keys the network orders).
__device__ __forceinline__ void align_block(
    Shared& shared,
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_tickets,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tickets_post_padded,
    int num_routes,
    int block_size,
    int num_experts,
    int sort_width) {
  const int thread = threadIdx.x;

  uint64_t key = kInvalidKey;
  if (thread < num_routes) {
    const int expert = topk_ids[thread];
    if (expert >= 0 && expert < num_experts) {
      key = (static_cast<uint64_t>(static_cast<uint32_t>(expert)) << 32) |
          static_cast<uint32_t>(thread);
    }
  }
  shared.keys[thread] = key;

  const int sorted_capacity = num_routes * block_size;
  for (int index = thread; index < sorted_capacity; index += blockDim.x) {
    sorted_tickets[index] = num_routes;
  }
  for (int index = thread; index < num_routes; index += blockDim.x) {
    expert_ids[index] = num_experts;
  }
  __syncthreads();

  // A route's flattened ticket is the low half of the key, so this network
  // orders routes by (expert, ticket).  Invalid routes sort to the end.
  for (int sequence = 2; sequence <= sort_width; sequence <<= 1) {
    for (int stride = sequence >> 1; stride > 0; stride >>= 1) {
      const int partner = thread ^ stride;
      if (thread < sort_width && partner > thread) {
        const uint64_t left = shared.keys[thread];
        const uint64_t right = shared.keys[partner];
        const bool ascending = (thread & sequence) == 0;
        if ((ascending && left > right) || (!ascending && left < right)) {
          shared.keys[thread] = right;
          shared.keys[partner] = left;
        }
      }
      __syncthreads();
    }
  }

  if (thread == 0) {
    int route = 0;
    int padded_cursor = 0;
    int block_cursor = 0;
    while (route < num_routes && shared.keys[route] != kInvalidKey) {
      const int expert = static_cast<int>(shared.keys[route] >> 32);
      int run_end = route + 1;
      while (run_end < num_routes &&
             shared.keys[run_end] != kInvalidKey &&
             static_cast<int>(shared.keys[run_end] >> 32) == expert) {
        ++run_end;
      }

      const int run_size = run_end - route;
      const int padded_run_size =
          ((run_size + block_size - 1) / block_size) * block_size;
      for (int index = route; index < run_end; ++index) {
        shared.scatter_positions[index] = padded_cursor + index - route;
      }
      const int run_blocks = padded_run_size / block_size;
      for (int index = 0; index < run_blocks; ++index) {
        shared.block_experts[block_cursor + index] = expert;
      }
      padded_cursor += padded_run_size;
      block_cursor += run_blocks;
      route = run_end;
    }
    shared.padded_routes = padded_cursor;
    shared.active_blocks = block_cursor;
  }
  __syncthreads();

  if (thread < num_routes && shared.keys[thread] != kInvalidKey) {
    sorted_tickets[shared.scatter_positions[thread]] =
        static_cast<int32_t>(shared.keys[thread]);
  }
  if (thread < shared.active_blocks) {
    expert_ids[thread] = shared.block_experts[thread];
  }
  if (thread == 0) {
    num_tickets_post_padded[0] = shared.padded_routes;
  }
}

inline int sort_threads(int64_t num_routes) {
  int threads = 32;
  while (threads < num_routes) {
    threads <<= 1;
  }
  return threads;
}

}  // namespace nowag::sparse_align
