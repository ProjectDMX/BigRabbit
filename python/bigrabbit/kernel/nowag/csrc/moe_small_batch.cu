// NoWag D6/B12 expert MoE for decode and speculative verify route sets.
// Scratch capacity is supplied by the caller through its allocation size.
//
// A CTA computes units: one expert with one or four routes, one projection and a run of
// 128 output columns. Each warp owns a K slice of packets (each packet is
// eight codewords, 48 K lanes); every lane owns four
// columns at stride 32, so each assignment word the warp reads is one
// contiguous 512-byte span.  Codewords come from a shared-memory copy of the
// codebook and are multiplied with FP32 FMAs; the slices are summed in shared
// memory in slice order, so the result does not depend on scheduling.  Gate
// and up are separate units: the second of the pair to finish a (route,
// columns) span applies the activation epilogue. Aligned four-row units share
// assignment reads and decoded codewords while retaining per-route accumulation.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <optional>

#include "nowag_k48_core.cuh"

namespace {

namespace core = nowag::k48_core;

constexpr int kCodebookEntries = 4096;
constexpr int kCodebookBytes = kCodebookEntries * core::kGroupSize * 2;
constexpr int kColsPerLane = 4;
constexpr int kCols = 32 * kColsPerLane;
// Staged activations store every D6 codeword group as eight floats (two zero
// lanes) so a group is two aligned 128-bit loads.
constexpr int kGroupStride = 8;
constexpr int kPacketFloats = core::kGroupsPerPacket * kGroupStride;

// Fewer K slices let medium decode run more CTAs with less shared memory.
// Both stages retain the same CTA resources and cover the original K range.
template <bool GateUp, int Warps = 14, int Rows = 1>
struct Shape {
  static constexpr int kSlices = GateUp ? Warps : Warps / 2;
  static constexpr int kPacketsPerSlice = ((GateUp ? 56 : 14) + kSlices - 1) / kSlices;
  static constexpr int kUnitsPerCta = GateUp ? 1 : 2;
  static constexpr int kProjections = GateUp ? 2 : 1;
  static constexpr int kWarps = kSlices * kUnitsPerCta;
  static constexpr int kThreads = kWarps * 32;
  static constexpr int kStageFloats = Rows * 2 * kPacketFloats;  // two-slot ring
  static constexpr int kStageOffset = kCodebookBytes;
  static constexpr int kReduceOffset = kStageOffset + kWarps * kStageFloats * 4;
  static constexpr int kSharedBytes = kReduceOffset + kUnitsPerCta * Rows * kSlices * kCols * 4;
};

struct Stage {
  const __nv_bfloat16* x;           // [tokens][k] (gate/up)
  const __nv_bfloat16* input_norm[2];  // [P][k] (gate/up)
  const float* middle_in;           // [num_routes][k_pad], 8 floats per group (down)
  const __nv_bfloat16* codebook;    // [4096][6]
  const int32_t* assignments[2];    // [P][words][n], word-major
  const __nv_bfloat16* output_norm[2];  // [P][n]
  const __nv_bfloat16* down_input_norm;  // [P][n] (gate/up epilogue)
  const float* route_weights;       // [num_routes] (down epilogue)
  const int32_t* topk_ids;          // [num_routes] bank rows
  float* sums;                      // [num_routes][2][n]; gate/up reduced sums
  int32_t* counters;                // [num_routes][groups]; gate/up pair arrivals
  float* middle_out;                // [num_routes][n_pad], 8 floats per group (gate/up)
  __nv_bfloat16* out;               // [num_routes][n] (down)
  const int32_t* tickets;           // optional expert-aligned route groups
  int num_routes;
  int top_k;
  int k;
  int k_pad;
  int n;
  int n_pad;
  int words;
  int packets;
  int groups;
};

// One launch runs the gate/up units and then the down units: CTAs claim items in order
// from ``queue``, so a down item only ever waits for gate/up units already claimed by
// running or finished CTAs.
struct Work {
  int32_t* queue;       // next item to claim
  int32_t* route_done;  // [route_capacity] completed gate/up column groups
  int32_t* finished;    // CTAs that ran out of items; the last one resets the queue
  const int32_t* padded_routes;  // optional device count for aligned groups
  int total_items;
  int middle_groups;    // gate/up column groups per route
  const int32_t* enabled;  // optional device flag; zero skips the call
};

__device__ __forceinline__ int32_t ld_acquire(const int32_t* address) {
  int32_t value;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
  return value;
}

__device__ __forceinline__ float bf16_round(float value) {
  return __bfloat162float(__float2bfloat16(value));
}

__device__ __forceinline__ float bf16_low(uint32_t pair) {
  return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float bf16_high(uint32_t pair) {
  return __uint_as_float(pair & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t lds_u32(uint32_t address) {
  uint32_t value;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(value) : "r"(address));
  return value;
}

// Streaming assignment words: cache in L2 only.
__device__ __forceinline__ uint32_t ldg_cg(const uint32_t* address) {
  uint32_t value;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(address));
  return value;
}

template <int Threads>
__device__ __forceinline__ void stage_codebook(
    unsigned char* smem, const __nv_bfloat16* codebook) {
  const uint4* src = reinterpret_cast<const uint4*>(codebook);
  uint4* dst = reinterpret_cast<uint4*>(smem);
  for (int i = threadIdx.x; i < kCodebookBytes / 16; i += Threads) {
    dst[i] = src[i];
  }
}

// One packet's words: the lane's four columns.
__device__ __forceinline__ void load_packet_words(
    uint32_t (&words)[kColsPerLane][3], const uint32_t* column, int packet, int num_words, int n, int first_col) {
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int word = packet * 3 + j;
    const uint32_t* row = column + static_cast<int64_t>(word) * n;
#pragma unroll
    for (int c = 0; c < kColsPerLane; ++c) {
      words[c][j] = word < num_words && first_col + 32 * c < n ? ldg_cg(row + 32 * c) : 0u;
    }
  }
}

// Compiler barrier that also waits for ``value``: later loads stay behind it.
__device__ __forceinline__ void after_arrival(uint32_t value) {
  asm volatile("" ::"r"(value) : "memory");
}

// One packet's activations travel through registers: loaded early, written
// to a stage slot ([group][8] floats, padding lanes zero) after the previous
// packet's lookups.  Gate/up lane i covers values i and i + 32 (normalized
// here); down lanes 0..15 copy 16-byte chunks of the normalized middle row.
template <bool GateUp>
struct Staged {
  __nv_bfloat16 x[2];
  __nv_bfloat16 norm[2];
  float4 chunk;
};

template <bool GateUp>
__device__ __forceinline__ void load_staged(
    Staged<GateUp>& st, const Stage& s, int route, int expert, int projection, int packet,
    int lane) {
  if constexpr (GateUp) {
    const __nv_bfloat16* x_row = s.x + static_cast<int64_t>(route / s.top_k) * s.k;
    const __nv_bfloat16* norm_row = s.input_norm[projection] + static_cast<int64_t>(expert) * s.k;
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int i = lane + 32 * v;
      const int kk = packet * core::kExactPacketK + i;
      const bool valid = i < core::kExactPacketK && kk < s.k;
      st.x[v] = valid ? x_row[kk] : __float2bfloat16(0.0f);
      st.norm[v] = valid ? norm_row[kk] : __float2bfloat16(0.0f);
    }
  } else if (lane < 16) {
    st.chunk = __ldcg(reinterpret_cast<const float4*>(
        s.middle_in + static_cast<int64_t>(route) * s.k_pad +
        static_cast<int64_t>(packet) * kPacketFloats + lane * 4));
  }
}

template <bool GateUp>
__device__ __forceinline__ void store_staged(float* slot, const Staged<GateUp>& st, int lane) {
  if constexpr (GateUp) {
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int i = lane + 32 * v;
      if (i < core::kExactPacketK) {
        slot[(i / core::kGroupSize) * kGroupStride + i % core::kGroupSize] =
            bf16_round(__bfloat162float(st.x[v]) * __bfloat162float(st.norm[v]));
      }
    }
  } else if (lane < 16) {
    *reinterpret_cast<float4*>(slot + lane * 4) = st.chunk;
  }
}

// One packet of the lane's four columns: eight codeword lookups per column,
// accumulated over three independent chains.
template <int Rows>
__device__ __forceinline__ void accumulate_packet(
    float (&acc)[Rows][kColsPerLane][3], const uint32_t (&words)[kColsPerLane][3],
    const float* stage, uint32_t codebook_smem) {
#pragma unroll
  for (int group = 0; group < core::kGroupsPerPacket; ++group) {
#pragma unroll
    for (int c = 0; c < kColsPerLane; ++c) {
      const uint32_t id = core::decode_packet_id(words[c][0], words[c][1], words[c][2], group);
      const uint32_t base = codebook_smem + id * 12u;
      const uint32_t p0 = lds_u32(base);
      const uint32_t p1 = lds_u32(base + 4u);
      const uint32_t p2 = lds_u32(base + 8u);
#pragma unroll
      for (int row = 0; row < Rows; ++row) {
        const float* values = stage + row * 2 * kPacketFloats + group * kGroupStride;
        const float4 a0 = *reinterpret_cast<const float4*>(values);
        const float2 a1 = *reinterpret_cast<const float2*>(values + 4);
        acc[row][c][0] = fmaf(bf16_low(p0), a0.x, acc[row][c][0]);
        acc[row][c][1] = fmaf(bf16_high(p0), a0.y, acc[row][c][1]);
        acc[row][c][2] = fmaf(bf16_low(p1), a0.z, acc[row][c][2]);
        acc[row][c][0] = fmaf(bf16_high(p1), a0.w, acc[row][c][0]);
        acc[row][c][1] = fmaf(bf16_low(p2), a1.x, acc[row][c][1]);
        acc[row][c][2] = fmaf(bf16_high(p2), a1.y, acc[row][c][2]);
      }
    }
  }
}

template <int Rows>
__device__ __forceinline__ int route_at(const Stage& s, int group, int row) {
  return Rows == 1 ? group : s.tickets[group * Rows + row];
}

// Each unit shares the decoded weights across its aligned routes.
template <bool GateUp, int Warps, int Rows>
__device__ __forceinline__ void process_item(
    const Stage& s, int base, int route_groups, unsigned char* smem_raw, uint32_t codebook_smem,
    int* arrivals, int32_t* route_done) {
  using S = Shape<GateUp, Warps, Rows>;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int unit_in_cta = warp / S::kSlices;
  const int slice = warp % S::kSlices;
  float* stage = reinterpret_cast<float*>(smem_raw + S::kStageOffset) + warp * S::kStageFloats;
  float* reduce = reinterpret_cast<float*>(smem_raw + S::kReduceOffset);
  const int packets_per_slice = max(S::kPacketsPerSlice, (s.packets + S::kSlices - 1) / S::kSlices);
  const int packet_begin = slice * packets_per_slice;
  const int packets = min(packets_per_slice, s.packets - packet_begin);
  const int units_per_group = s.groups * S::kProjections;
  const int total_units = route_groups * units_per_group;
  const int unit = base + unit_in_cta;
  const int route_group = unit / units_per_group;
  const int projection = unit % S::kProjections;
  const int group = (unit / S::kProjections) % s.groups;
  int routes[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    routes[r] = unit < total_units ? route_at<Rows>(s, route_group, r) : s.num_routes;
  }
  const int expert = routes[0] < s.num_routes ? s.topk_ids[routes[0]] : -1;
  const bool active = expert >= 0;
  float acc[Rows][kColsPerLane][3] = {};
  if (active && packets > 0) {
    const uint32_t* column = reinterpret_cast<const uint32_t*>(s.assignments[projection]) +
        static_cast<int64_t>(expert) * s.words * s.n + group * kCols + lane;
    uint32_t words[kColsPerLane][3];
    load_packet_words(words, column, packet_begin, s.words, s.n, group * kCols + lane);
    Staged<GateUp> staged[Rows] = {};
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      if (routes[r] < s.num_routes) {
        load_staged<GateUp>(staged[r], s, routes[r], expert, projection, packet_begin, lane);
      }
      store_staged<GateUp>(stage + r * 2 * kPacketFloats, staged[r], lane);
    }
#pragma unroll 1
    for (int j = 0; j < packets; ++j) {
      after_arrival(words[0][0]);
      uint32_t next[kColsPerLane][3];
      if (j + 1 < packets) {
        load_packet_words(next, column, packet_begin + j + 1, s.words, s.n, group * kCols + lane);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          if (routes[r] < s.num_routes) {
            load_staged<GateUp>(staged[r], s, routes[r], expert, projection, packet_begin + j + 1, lane);
          }
        }
      }
      __syncwarp();
      accumulate_packet<Rows>(acc, words, stage + (j & 1) * kPacketFloats, codebook_smem);
      if (j + 1 < packets) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          store_staged<GateUp>(stage + r * 2 * kPacketFloats + ((j + 1) & 1) * kPacketFloats,
                              staged[r], lane);
        }
#pragma unroll
        for (int c = 0; c < kColsPerLane; ++c) {
          words[c][0] = next[c][0];
          words[c][1] = next[c][1];
          words[c][2] = next[c][2];
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
#pragma unroll
    for (int c = 0; c < kColsPerLane; ++c) {
      reduce[((unit_in_cta * Rows + r) * S::kSlices + slice) * kCols + lane + 32 * c] =
          (acc[r][c][0] + acc[r][c][1]) + acc[r][c][2];
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < S::kUnitsPerCta * Rows * kCols; i += S::kThreads) {
    const int u = i / (Rows * kCols);
    const int r = (i / kCols) % Rows;
    const int col_in = i % kCols;
    const int unit_i = base + u;
    if (unit_i >= total_units) continue;
    const int route = route_at<Rows>(s, unit_i / units_per_group, r);
    if (route >= s.num_routes) continue;
    const int col = ((unit_i / S::kProjections) % s.groups) * kCols + col_in;
    if (col >= s.n) continue;
    const int expert_i = s.topk_ids[route];
    const int proj = unit_i % S::kProjections;
    const float* red = reduce + (u * Rows + r) * S::kSlices * kCols;
    float total = 0.0f;
#pragma unroll
    for (int sl = 0; sl < S::kSlices; ++sl) total += red[sl * kCols + col_in];
    if constexpr (GateUp) {
      if (expert_i >= 0) s.sums[(static_cast<int64_t>(route) * 2 + proj) * s.n + col] = total;
    } else {
      const float value = expert_i < 0 ? 0.0f : total *
          __bfloat162float(s.output_norm[0][static_cast<int64_t>(expert_i) * s.n + col]) *
          s.route_weights[route];
      s.out[static_cast<int64_t>(route) * s.n + col] = __float2bfloat16(value);
    }
  }
  if constexpr (GateUp) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x < Rows) {
      const int r = threadIdx.x;
      const int route = unit < total_units ? route_at<Rows>(s, route_group, r) : s.num_routes;
      arrivals[r] = active && route < s.num_routes ?
          atomicAdd(s.counters + route * s.groups + group, 1) : 0;
    }
    __syncthreads();
    __threadfence();
    for (int i = threadIdx.x; i < Rows * kCols; i += S::kThreads) {
      const int r = i / kCols;
      const int col = group * kCols + i % kCols;
      if (arrivals[r] != 1 || col >= s.n) continue;
      const int route = route_at<Rows>(s, route_group, r);
      float* row = s.middle_out + static_cast<int64_t>(route) * s.n_pad;
      const int64_t norm_index = static_cast<int64_t>(expert) * s.n + col;
      const float* sums = s.sums + static_cast<int64_t>(route) * 2 * s.n + col;
      const float gate = bf16_round(__ldcg(sums) * __bfloat162float(s.output_norm[0][norm_index]));
      const float up = bf16_round(__ldcg(sums + s.n) * __bfloat162float(s.output_norm[1][norm_index]));
      const float middle = bf16_round(gate * (1.0f / (1.0f + __expf(-gate))) * up);
      row[(col / core::kGroupSize) * kGroupStride + col % core::kGroupSize] =
          bf16_round(middle * __bfloat162float(s.down_input_norm[norm_index]));
      if (col % core::kGroupSize == core::kGroupSize - 1 || col == s.n - 1) {
        for (int pad = col % core::kGroupSize + 1; pad < kGroupStride; ++pad)
          row[(col / core::kGroupSize) * kGroupStride + pad] = 0.0f;
      }
      if (col == s.n - 1) {
        for (int tail = (col / core::kGroupSize + 1) * kGroupStride; tail < s.n_pad; ++tail)
          row[tail] = 0.0f;
      }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x < Rows && arrivals[threadIdx.x] == 1) {
      const int route = route_at<Rows>(s, route_group, threadIdx.x);
      s.counters[route * s.groups + group] = 0;
      atomicAdd(route_done + route, 1);
    }
  }
  __syncthreads();
}

template <int Rows>
__device__ __forceinline__ void wait_middle(const Stage& dn, int base, int route_groups, const Work& w) {
  if (threadIdx.x == 0) {
    for (int u = 0; u < Shape<false>::kUnitsPerCta; ++u) {
      const int unit = base + u;
      if (unit >= route_groups * dn.groups) break;
      for (int r = 0; r < Rows; ++r) {
        const int route = route_at<Rows>(dn, unit / dn.groups, r);
        if (route >= dn.num_routes || dn.topk_ids[route] < 0) continue;
        while (ld_acquire(w.route_done + route) < w.middle_groups) __nanosleep(100);
      }
    }
  }
  __syncthreads();
}

template <int Warps, int Rows>
__global__ void __launch_bounds__(Shape<true, Warps, Rows>::kThreads, 1)
small_batch_expert_kernel(const Stage gu, const Stage dn, const Work w) {
  if (w.enabled != nullptr && !*w.enabled) return;
  // Keep Stage immutable: taking the address of a modified kernel parameter
  // makes NVCC copy its pointers and dimensions to every thread's local stack.
  const int route_groups = Rows == 1 ? gu.num_routes : *w.padded_routes / Rows;
  const int gate_up_items = route_groups * gu.groups * 2;
  const int total_items = gate_up_items + (route_groups * dn.groups + 1) / 2;
  static_assert(Shape<true, Warps, Rows>::kThreads == Shape<false, Warps, Rows>::kThreads &&
                Shape<true, Warps, Rows>::kSharedBytes == Shape<false, Warps, Rows>::kSharedBytes,
                "one CTA shape serves both stages");
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __shared__ int arrivals[Rows];
  __shared__ int item;
  const uint32_t codebook_smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  float* stage = reinterpret_cast<float*>(smem_raw + Shape<true, Warps, Rows>::kStageOffset) +
      (threadIdx.x >> 5) * Shape<true, Warps, Rows>::kStageFloats;
  for (int i = threadIdx.x & 31; i < Shape<true, Warps, Rows>::kStageFloats; i += 32) {
    if (i % kGroupStride >= core::kGroupSize) stage[i] = 0.0f;
  }
  stage_codebook<Shape<true, Warps, Rows>::kThreads>(smem_raw, gu.codebook);
  __syncthreads();
  for (;;) {
    if (threadIdx.x == 0) item = atomicAdd(w.queue, 1);
    __syncthreads();
    const int claimed = item;
    if (claimed >= total_items) break;
    if (claimed < gate_up_items) {
      process_item<true, Warps, Rows>(gu, claimed, route_groups, smem_raw, codebook_smem, arrivals, w.route_done);
    } else {
      const int base = (claimed - gate_up_items) * Shape<false, Warps, Rows>::kUnitsPerCta;
      wait_middle<Rows>(dn, base, route_groups, w);
      process_item<false, Warps, Rows>(dn, base, route_groups, smem_raw, codebook_smem, arrivals, w.route_done);
    }
  }
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(w.finished, 1) == static_cast<int>(gridDim.x) - 1) {
      for (int r = 0; r < dn.num_routes; ++r) w.route_done[r] = 0;
      *w.queue = 0;
      __threadfence();
      *w.finished = 0;
    }
  }
}

int packets_of(int k) {
  const int groups = (k + core::kGroupSize - 1) / core::kGroupSize;
  return (groups + core::kGroupsPerPacket - 1) / core::kGroupsPerPacket;
}

int words_of(int k) {
  const int groups = (k + core::kGroupSize - 1) / core::kGroupSize;
  return (groups * 12 + 31) / 32;
}

// Floats per staged middle row: eight per codeword group, whole packets.
int padded_of(int k) {
  return packets_of(k) * kPacketFloats;
}

template <int Warps, int Rows = 1>
void launch_fused(const Stage& gu, const Stage& dn, const Work& w, int device_index,
                  int ctas_per_sm, cudaStream_t stream) {
  constexpr int kSharedBytes = Shape<true, Warps, Rows>::kSharedBytes;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        small_batch_expert_kernel<Warps, Rows>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    configured = true;
  }
  const int sms = at::cuda::getDeviceProperties(device_index)->multiProcessorCount;
  const int grid = std::min(w.total_items, sms * ctas_per_sm);
  small_batch_expert_kernel<Warps, Rows><<<grid, Shape<true, Warps>::kThreads, kSharedBytes, stream>>>(gu, dn, w);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void check_warps(int64_t num_warps) {
  TORCH_CHECK(num_warps == 4 || num_warps == 8 || num_warps == 14,
              "num_warps must be 4, 8, or 14");
}

void check_tensor(const torch::Tensor& t, const char* name, at::ScalarType type) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == type,
              name, " must be a contiguous CUDA tensor of the expected dtype");
}

}  // namespace

// The arrival counters sit first, at full route capacity, so calls with fewer
// routes sharing one scratch never land their other regions on top of them.
int64_t counter_bytes(int64_t intermediate_size, int64_t route_capacity) {
  // Pair arrivals, route_done, queue and finished; the middle rows after them stay 16-byte aligned.
  const int64_t ints = route_capacity * ((intermediate_size + kCols - 1) / kCols) + route_capacity + 2;
  return (ints * 4 + 15) / 16 * 16;
}

int64_t nowag_moe_small_batch_scratch_bytes(
    int64_t num_routes, int64_t hidden_size, int64_t intermediate_size, int64_t num_warps) {
  check_warps(num_warps);
  TORCH_CHECK(num_routes > 0 && hidden_size > 0 && intermediate_size > 0,
              "route count and dimensions must be positive");
  const int64_t middle = num_routes * padded_of(intermediate_size) * 4;
  const int64_t sums = num_routes * 2 * intermediate_size * 4;
  return counter_bytes(intermediate_size, num_routes) + middle + sums;
}

// x [M,H], topk_ids [M,top_k] int32 (0..P-1, or -1 for a padding route), topk_weights
// [M,top_k] fp32,
// banks word-major D6/B12, scratch as sized above and zero before its first
// use; writes the down-projected route outputs [M*top_k, H] into route_output.
bool nowag_moe_small_batch_supports(int64_t hidden_size, int64_t intermediate_size) {
  return hidden_size > 0 && intermediate_size > 0;
}

void nowag_moe_small_batch_cuda(
    torch::Tensor x,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor codebook,
    torch::Tensor gate_assignments,
    torch::Tensor gate_input_norm,
    torch::Tensor gate_output_norm,
    torch::Tensor up_assignments,
    torch::Tensor up_input_norm,
    torch::Tensor up_output_norm,
    torch::Tensor down_assignments,
    torch::Tensor down_input_norm,
    torch::Tensor down_output_norm,
    torch::Tensor scratch,
    torch::Tensor route_output,
    int64_t num_warps,
    int64_t ctas_per_sm,
    std::optional<torch::Tensor> enabled,
    std::optional<torch::Tensor> sorted_tickets,
    std::optional<torch::Tensor> num_tickets_post_padded) {
  check_warps(num_warps);
  TORCH_CHECK(ctas_per_sm >= 1 && ctas_per_sm <= 3, "ctas_per_sm must be 1, 2, or 3");
  TORCH_CHECK(num_warps != 14 || ctas_per_sm == 1, "legacy launch requires ctas_per_sm=1");
  check_tensor(x, "x", at::kBFloat16);
  check_tensor(topk_ids, "topk_ids", at::kInt);
  check_tensor(topk_weights, "topk_weights", at::kFloat);
  check_tensor(codebook, "codebook", at::kBFloat16);
  check_tensor(scratch, "scratch", at::kByte);
  check_tensor(route_output, "route_output", at::kBFloat16);
  for (const auto* t : {&gate_assignments, &up_assignments, &down_assignments}) {
    check_tensor(*t, "assignments", at::kInt);
  }
  for (const auto* t : {&gate_input_norm, &gate_output_norm, &up_input_norm,
                        &up_output_norm, &down_input_norm, &down_output_norm}) {
    check_tensor(*t, "norm", at::kBFloat16);
  }
  const int tokens = x.size(0);
  const int hidden = x.size(1);
  const int top_k = topk_ids.size(1);
  const int num_routes = tokens * top_k;
  const int intermediate = gate_output_norm.size(1);
  const int bank_rows = gate_assignments.size(0);
  TORCH_CHECK(topk_ids.size(0) == tokens && topk_weights.sizes() == topk_ids.sizes());
  TORCH_CHECK(num_routes > 0, "route count must be positive");
  TORCH_CHECK(nowag_moe_small_batch_supports(hidden, intermediate),
              "hidden and intermediate sizes must be positive");
  TORCH_CHECK(codebook.size(0) == kCodebookEntries && codebook.size(1) == core::kGroupSize);
  TORCH_CHECK(gate_assignments.size(1) == words_of(hidden) &&
              gate_assignments.size(2) == intermediate &&
              up_assignments.sizes() == gate_assignments.sizes());
  TORCH_CHECK(down_assignments.size(0) == bank_rows &&
              down_assignments.size(1) == words_of(intermediate) &&
              down_assignments.size(2) == hidden);
  TORCH_CHECK(route_output.size(0) == num_routes && route_output.size(1) == hidden);
  TORCH_CHECK(scratch.numel() >= nowag_moe_small_batch_scratch_bytes(num_routes, hidden, intermediate, num_warps),
              "small-batch scratch is too small");

  c10::cuda::CUDAGuard guard(x.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int device_index = x.device().index();

  // Recover the allocation capacity so smaller calls keep counters at the same offsets.
  const int groups = (intermediate + kCols - 1) / kCols;
  const int64_t bytes_per_route = 4LL * (groups + 1 + padded_of(intermediate) + 2 * intermediate);
  const int64_t route_capacity = (scratch.numel() - 8) / bytes_per_route;
  auto* base = scratch.data_ptr<uint8_t>();
  auto* counters = reinterpret_cast<int32_t*>(base);
  Work work{};
  if (enabled) {
    check_tensor(*enabled, "enabled", at::kInt);
    TORCH_CHECK(enabled->device() == x.device() && enabled->numel() == 1,
                "enabled must be one int32 on the input device");
    work.enabled = enabled->data_ptr<int32_t>();
  }
  TORCH_CHECK(sorted_tickets.has_value() == num_tickets_post_padded.has_value(),
              "aligned tickets and their count must be supplied together");
  if (sorted_tickets) {
    TORCH_CHECK(num_warps == 4 && ctas_per_sm == 1, "four-row groups use four warps and one CTA per SM");
    check_tensor(*sorted_tickets, "sorted_tickets", at::kInt);
    check_tensor(*num_tickets_post_padded, "num_tickets_post_padded", at::kInt);
    TORCH_CHECK(num_tickets_post_padded->numel() == 1);
    work.padded_routes = num_tickets_post_padded->data_ptr<int32_t>();
  }
  work.route_done = counters + route_capacity * groups;
  work.queue = work.route_done + route_capacity;
  work.finished = work.queue + 1;
  base += counter_bytes(intermediate, route_capacity);
  auto* middle_f32 = reinterpret_cast<float*>(base);
  base += static_cast<int64_t>(num_routes) * padded_of(intermediate) * 4;
  auto* sums = reinterpret_cast<float*>(base);

  Stage gate_up{};
  gate_up.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  gate_up.input_norm[0] = reinterpret_cast<const __nv_bfloat16*>(gate_input_norm.data_ptr());
  gate_up.input_norm[1] = reinterpret_cast<const __nv_bfloat16*>(up_input_norm.data_ptr());
  gate_up.codebook = reinterpret_cast<const __nv_bfloat16*>(codebook.data_ptr());
  gate_up.assignments[0] = gate_assignments.data_ptr<int32_t>();
  gate_up.assignments[1] = up_assignments.data_ptr<int32_t>();
  gate_up.output_norm[0] = reinterpret_cast<const __nv_bfloat16*>(gate_output_norm.data_ptr());
  gate_up.output_norm[1] = reinterpret_cast<const __nv_bfloat16*>(up_output_norm.data_ptr());
  gate_up.down_input_norm = reinterpret_cast<const __nv_bfloat16*>(down_input_norm.data_ptr());
  gate_up.topk_ids = topk_ids.data_ptr<int32_t>();
  gate_up.sums = sums;
  gate_up.counters = counters;
  gate_up.middle_out = middle_f32;
  gate_up.tickets = sorted_tickets ? sorted_tickets->data_ptr<int32_t>() : nullptr;
  gate_up.num_routes = num_routes;
  gate_up.top_k = top_k;
  gate_up.k = hidden;
  gate_up.n = intermediate;
  gate_up.n_pad = padded_of(intermediate);
  gate_up.words = words_of(hidden);
  gate_up.packets = packets_of(hidden);
  gate_up.groups = groups;

  Stage down{};
  down.middle_in = middle_f32;
  down.codebook = gate_up.codebook;
  down.assignments[0] = down_assignments.data_ptr<int32_t>();
  down.output_norm[0] = reinterpret_cast<const __nv_bfloat16*>(down_output_norm.data_ptr());
  down.route_weights = topk_weights.data_ptr<float>();
  down.topk_ids = topk_ids.data_ptr<int32_t>();
  down.out = reinterpret_cast<__nv_bfloat16*>(route_output.data_ptr());
  down.tickets = gate_up.tickets;
  down.num_routes = num_routes;
  down.top_k = top_k;
  down.k = intermediate;
  down.k_pad = padded_of(intermediate);
  down.n = hidden;
  down.words = words_of(intermediate);
  down.packets = packets_of(intermediate);
  down.groups = (hidden + kCols - 1) / kCols;
  work.total_items = num_routes * gate_up.groups * 2 + (num_routes * down.groups + 1) / 2;
  work.middle_groups = gate_up.groups;
  if (sorted_tickets) {
    launch_fused<4, 4>(gate_up, down, work, device_index, ctas_per_sm, stream);
  } else if (num_warps == 4) {
    launch_fused<4>(gate_up, down, work, device_index, ctas_per_sm, stream);
  } else if (num_warps == 8) {
    launch_fused<8>(gate_up, down, work, device_index, ctas_per_sm, stream);
  } else {
    launch_fused<14>(gate_up, down, work, device_index, ctas_per_sm, stream);
  }
}
