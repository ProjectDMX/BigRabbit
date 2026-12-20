// One-launch W8A16 decode GEMV: out[m][n] = scale[n] * sum_k a[m][k] * w[n][k], M <= 8.
//
// A CTA owns kRows output rows; its 8 warps split each row's K range into kSplits slices.
// A lane streams 16-byte weight packets (16 e4m3 values) with four in flight, converts them
// with the e4m3 -> half2 instruction and accumulates in fp32 against the bf16 activations.
// Lane sums, the warp tree and the slice order are fixed by (N, K) alone, so a row's result
// does not depend on M or on the other rows of the call.
#include <bigrabbit/tensor.h>
#include <bigrabbit/utils.cuh>
#include <bigrabbit/utils.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace fp8_gemv {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxM = 8;
constexpr int kPacket = 16;  // weights per 16-byte packet
constexpr int kDepth = 4;    // packets a lane keeps in flight
constexpr int kMinBlocks = 3;  // CTAs per SM the register budget must allow

// Activation folded into the read of ``a``: none, silu(a * act_scale), or
// silu(a[:, :K]) * a[:, K:] over a [M, 2K] input, rounded to bf16 as the stand-alone
// activation kernels store it, so every batch size sees the same intermediate math.
enum Act : int { kActNone = 0, kActSilu = 1, kActSiluMul = 2 };

struct Params {
    const __nv_bfloat16* __restrict__ a;  // [M, lda]
    const uint8_t* __restrict__ w;        // [N, K] e4m3
    const float* __restrict__ scale;      // [N]
    __nv_bfloat16* __restrict__ out;      // [M, N]
    int M, N, K, lda, act;
    float act_scale;
};

__device__ __forceinline__ float silu(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

// The activation keeps the rounding point of its stand-alone kernel: a bf16 value feeds the GEMV.
__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

__device__ __forceinline__ void load_bf16x16(const __nv_bfloat16* __restrict__ ptr, float* f) {
    const uint4* v = reinterpret_cast<const uint4*>(ptr);
    const uint4 v0 = __ldg(v), v1 = __ldg(v + 1);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 x0 = __bfloat1622float2(p0[j]);
        const float2 x1 = __bfloat1622float2(p1[j]);
        f[2 * j] = x0.x; f[2 * j + 1] = x0.y;
        f[8 + 2 * j] = x1.x; f[8 + 2 * j + 1] = x1.y;
    }
}

__device__ __forceinline__ void unpack_e4m3(uint32_t v, float* f) {
    const __half2 lo(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v & 0xffffu), __NV_E4M3));
    const __half2 hi(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v >> 16), __NV_E4M3));
    const float2 f0 = __half22float2(lo), f1 = __half22float2(hi);
    f[0] = f0.x; f[1] = f0.y; f[2] = f1.x; f[3] = f1.y;
}

template <int kM, int kAct>
__device__ __forceinline__ void accumulate(
    const uint4& packet, const __nv_bfloat16* __restrict__ a, const Params& p, float* acc
) {
    float wf[kPacket];
    unpack_e4m3(packet.x, wf);
    unpack_e4m3(packet.y, wf + 4);
    unpack_e4m3(packet.z, wf + 8);
    unpack_e4m3(packet.w, wf + 12);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
        const int row = m < p.M ? m : p.M - 1;  // padded rows re-read the last real row; dropped at the store
        const __nv_bfloat16* arow = a + static_cast<size_t>(row) * p.lda;
        float x[kPacket];
        load_bf16x16(arow, x);
        if constexpr (kAct == kActSilu) {
#pragma unroll
            for (int j = 0; j < kPacket; ++j) x[j] = bf16_round(silu(x[j] * p.act_scale));
        } else if constexpr (kAct == kActSiluMul) {
            float u[kPacket];
            load_bf16x16(arow + p.K, u);
#pragma unroll
            for (int j = 0; j < kPacket; ++j) x[j] = bf16_round(silu(x[j]) * u[j]);
        }
        float sum = acc[m];
#pragma unroll
        for (int j = 0; j < kPacket; ++j) sum = fmaf(wf[j], x[j], sum);
        acc[m] = sum;
    }
}

template <int kRows, int kM, int kAct>
__global__ __launch_bounds__(kThreads, kMinBlocks) void gemv_kernel(const __grid_constant__ Params p) {
    constexpr int kSplits = kWarps / kRows;
    __shared__ float partial[kWarps][kM];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * kRows + warp / kSplits;
    const int packets = p.K / kPacket;
    const int per_split = (packets + kSplits - 1) / kSplits;
    const int begin = (warp % kSplits) * per_split;
    const int end = min(packets, begin + per_split);
    float acc[kM] = {};
    if (n < p.N) {
        const uint4* wrow = reinterpret_cast<const uint4*>(p.w + static_cast<size_t>(n) * p.K);
        for (int base = begin + lane; base < end; base += kDepth * 32) {
            uint4 packet[kDepth];
#pragma unroll
            for (int i = 0; i < kDepth; ++i) {
                const int pi = base + 32 * i;
                packet[i] = pi < end ? __ldg(wrow + pi) : make_uint4(0, 0, 0, 0);
            }
#pragma unroll
            for (int i = 0; i < kDepth; ++i) {
                const int pi = base + 32 * i;
                if (pi < end) {
                    accumulate<kM, kAct>(packet[i], p.a + static_cast<size_t>(pi) * kPacket, p, acc);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < kM; ++m) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], offset);
        }
        if (lane == 0) {
            partial[warp][m] = acc[m];
        }
    }
    __syncthreads();
    if (threadIdx.x < kRows * kM) {
        const int r = threadIdx.x / kM, m = threadIdx.x % kM;
        const int row = blockIdx.x * kRows + r;
        if (row < p.N && m < p.M) {
            float total = 0.f;
#pragma unroll
            for (int s = 0; s < kSplits; ++s) {
                total += partial[r * kSplits + s][m];
            }
            p.out[static_cast<size_t>(m) * p.N + row] = __float2bfloat16(total * __ldg(p.scale + row));
        }
    }
}

template <int kRows, int kM, int kAct>
void launch(const Params& p, DLDevice device) {
    const int grid = (p.N + kRows - 1) / kRows;
    host::LaunchKernel(grid, kThreads, device)(gemv_kernel<kRows, kM, kAct>, p);
}

template <int kRows, int kM>
void launch_act(const Params& p, DLDevice device) {
    if (p.act == kActSilu) {
        launch<kRows, kM, kActSilu>(p, device);
    } else if (p.act == kActSiluMul) {
        launch<kRows, kM, kActSiluMul>(p, device);
    } else {
        launch<kRows, kM, kActNone>(p, device);
    }
}

template <int kRows>
void launch_rows(const Params& p, DLDevice device) {
    if (p.M <= 1) {
        launch_act<kRows, 1>(p, device);
    } else if (p.M <= 2) {
        launch_act<kRows, 2>(p, device);
    } else if (p.M <= 4) {
        launch_act<kRows, 4>(p, device);
    } else {
        launch_act<kRows, 8>(p, device);
    }
}

inline void run(
    tvm::ffi::TensorView a, tvm::ffi::TensorView w, tvm::ffi::TensorView scale, tvm::ffi::TensorView out,
    int64_t act, double act_scale
) {
    using namespace host;
    constexpr auto kBF16 = DLDataType{DLDataTypeCode::kDLBfloat, 16, 1};
    auto device = SymbolicDevice{};
    auto M = SymbolicSize{"M"}, N = SymbolicSize{"N"}, K = SymbolicSize{"K"}, A = SymbolicSize{"A"};
    TensorMatcher({M, A}).with_strides({A, 1}).with_dtype(kBF16).with_device<kDLCUDA>(device).verify(a);
    TensorMatcher({N, K}).with_strides({K, 1}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(w);
    TensorMatcher({N}).with_dtype<float>().with_device<kDLCUDA>(device).verify(scale);
    TensorMatcher({M, N}).with_strides({N, 1}).with_dtype(kBF16).with_device<kDLCUDA>(device).verify(out);
    const auto p = Params{
        static_cast<const __nv_bfloat16*>(a.data_ptr()),
        static_cast<const uint8_t*>(w.data_ptr()),
        static_cast<const float*>(scale.data_ptr()),
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<int>(M.unwrap()), static_cast<int>(N.unwrap()), static_cast<int>(K.unwrap()),
        static_cast<int>(A.unwrap()), static_cast<int>(act), static_cast<float>(act_scale),
    };
    RuntimeCheck(p.M >= 1 && p.M <= kMaxM, "fp8_gemv: M must be in [1, 8]");
    RuntimeCheck(act >= kActNone && act <= kActSiluMul, "fp8_gemv: unknown activation");
    RuntimeCheck(p.lda == (act == kActSiluMul ? 2 * p.K : p.K), "fp8_gemv: activation width must be K (2K for silu_mul)");
    RuntimeCheck(p.K % kPacket == 0, "fp8_gemv: K must be a multiple of 16");
    // Per warp: K slices of at least one full lane round (32 packets), up to 8; the other
    // warps take further rows. Then at least 128 CTAs so every SM gets work.
    const int packets = p.K / kPacket;
    int splits = 1;
    while (splits < kWarps && packets / (2 * splits) >= 32) {
        splits *= 2;
    }
    int rows = kWarps / splits;
    while (rows > 1 && (p.N + rows - 1) / rows < 128) {
        rows /= 2;
    }
    const auto dev = device.unwrap();
    switch (rows) {
        case 8: launch_rows<8>(p, dev); break;
        case 4: launch_rows<4>(p, dev); break;
        case 2: launch_rows<2>(p, dev); break;
        default: launch_rows<1>(p, dev); break;
    }
}

}  // namespace fp8_gemv
