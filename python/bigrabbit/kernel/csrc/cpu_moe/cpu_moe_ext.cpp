// CPU-compute MoE executor for the "cpu" offload backend.
//
// Decode ships activations to the CPU, computes the routed experts here (reading
// the pinned host expert banks at full RAM bandwidth), and ships the results
// back. To keep the whole decode path inside a single CUDA graph we expose
// submit/sync as host nodes via cudaLaunchHostFunc -- the callbacks only touch a
// CPU worker pool + pinned host buffers and never call any CUDA API.
//
// One task is in flight at a time (per MoE layer): submit() wakes the pool,
// sync() blocks the host-func thread until the pool drains. The heavy GEMV runs
// on the persistent worker threads, not the host-func thread.
//
// Weight formats: bf16, NVFP4, MXFP4, ds_fp4 and GGUF expert banks (see WFmt and
// the per-format bank schemas). Compute is FP32-accumulate; the intermediate is
// stored bf16 to match the GPU decode path. ISA is chosen once at construction
// (AVX-512-BF16 dpbf16 -> AVX-512F widening -> AVX2+FMA -> scalar).

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime_api.h>
#include "cpu_kernels.h"
#include <torch/extension.h>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#define CPU_MOE_HAS_AFFINITY 1
#else
#define CPU_MOE_HAS_AFFINITY 0
#endif

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define CPU_MOE_X86 1
#else
#define CPU_MOE_X86 0
#endif

namespace {

inline void cpu_relax() {
#if CPU_MOE_X86
  _mm_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

using bf16_t = uint16_t;

inline float bf16_to_f32(bf16_t v) {
  uint32_t u = static_cast<uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline bf16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  // round-to-nearest-even
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<bf16_t>(u >> 16);
}

// ACT_SWIGLUOAI is the clamped (up + 1) swiglu (gpt-oss "swigluoai" /
// MiniMax-M3): gate/up are combined jointly with the runtime alpha/limit
// scalars, so it is handled in the do_pass1 epilogue (act_apply never sees it;
// the mxfp4 kernel additionally fuses its own copy of the same math).
enum ActKind { ACT_SILU = 0, ACT_GELU = 1, ACT_GELU_TANH = 2, ACT_SWIGLUOAI = 3 };

inline float act_apply(int act, float x) {
  if (act == ACT_SILU) return x / (1.0f + std::exp(-x));
  if (act == ACT_GELU)
    return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f));
  // gelu_tanh
  const float k0 = 0.79788456080286535588f;  // sqrt(2/pi)
  const float inner = k0 * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(inner));
}

// ------------------------------- dot products -------------------------------
// dot(weight[bf16], act[bf16], n) -> fp32. The selected impl is a function
// pointer chosen at runtime; the per-row call overhead is negligible vs n.

using dot_fn = float (*)(const bf16_t*, const bf16_t*, int);

float dot_scalar(const bf16_t* w, const bf16_t* x, int n) {
  float acc = 0.0f;
  for (int i = 0; i < n; ++i) acc += bf16_to_f32(w[i]) * bf16_to_f32(x[i]);
  return acc;
}

// Software prefetch distance (bytes) ahead of the current weight row stream. The
// weight stream is the bandwidth bottleneck (read once, never reused); nudging the
// HW prefetcher with a few cache lines of lookahead raises sustained throughput.
constexpr int PF_AHEAD = 512;

#if CPU_MOE_X86
__attribute__((target("avx512f")))
float dot_avx512f(const bf16_t* w, const bf16_t* x, int n) {
  // 4 independent accumulators -> more in-flight loads (memory-level parallelism),
  // which is what lifts a bandwidth-bound GEMV toward peak.
  __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
  __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
  int i = 0;
  for (; i + 64 <= n; i += 64) {
    _mm_prefetch(reinterpret_cast<const char*>(w + i) + PF_AHEAD, _MM_HINT_T0);
    for (int j = 0; j < 64; j += 16) {
      __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i + j));
      __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + j));
      __m512 wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(wi), 16));
      __m512 xf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(xi), 16));
      __m512& acc = (j == 0) ? a0 : (j == 16) ? a1 : (j == 32) ? a2 : a3;
      acc = _mm512_fmadd_ps(wf, xf, acc);
    }
  }
  for (; i + 16 <= n; i += 16) {
    __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
    __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
    __m512 wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(wi), 16));
    __m512 xf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(xi), 16));
    a0 = _mm512_fmadd_ps(wf, xf, a0);
  }
  float s = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
  for (; i < n; ++i) s += bf16_to_f32(w[i]) * bf16_to_f32(x[i]);
  return s;
}

#if (defined(__GNUC__) && __GNUC__ >= 10) || defined(__clang__)
#define CPU_MOE_HAS_AVX512BF16 1
__attribute__((target("avx512bf16,avx512f")))
static inline __m512bh load_bh(const bf16_t* p) {
  __m512i raw = _mm512_loadu_si512(reinterpret_cast<const void*>(p));
  __m512bh out;
  std::memcpy(&out, &raw, sizeof(out));
  return out;
}

__attribute__((target("avx512bf16,avx512f")))
float dot_avx512bf16(const bf16_t* w, const bf16_t* x, int n) {
  // 4 accumulators (128 bf16/iter) for memory-level parallelism + a prefetch nudge.
  __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
  __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
  int i = 0;
  for (; i + 128 <= n; i += 128) {
    _mm_prefetch(reinterpret_cast<const char*>(w + i) + PF_AHEAD, _MM_HINT_T0);
    a0 = _mm512_dpbf16_ps(a0, load_bh(w + i), load_bh(x + i));
    a1 = _mm512_dpbf16_ps(a1, load_bh(w + i + 32), load_bh(x + i + 32));
    a2 = _mm512_dpbf16_ps(a2, load_bh(w + i + 64), load_bh(x + i + 64));
    a3 = _mm512_dpbf16_ps(a3, load_bh(w + i + 96), load_bh(x + i + 96));
  }
  for (; i + 32 <= n; i += 32) {
    a0 = _mm512_dpbf16_ps(a0, load_bh(w + i), load_bh(x + i));
  }
  float s = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
  for (; i < n; ++i) s += bf16_to_f32(w[i]) * bf16_to_f32(x[i]);
  return s;
}
#endif  // avx512bf16 available

// --------- AVX2 + FMA (256-bit fallback for CPUs without AVX-512) ----------
// Covers Intel 12-14th gen / Arrow Lake (AVX-512 fused off) and AMD Zen<4. The
// bf16->fp32 widen is a zero-extend + <<16; with 4 independent accumulators the
// GEMV is memory-bandwidth bound, same as the AVX-512 path (just half the width).
__attribute__((target("avx2,fma")))
inline float hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  lo = _mm_add_ps(lo, _mm256_extractf128_ps(v, 1));
  lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
  lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55));
  return _mm_cvtss_f32(lo);
}

template <int M>
__attribute__((target("avx2,fma")))
void dot_avx2_multi(const bf16_t* w, const bf16_t* const* x, int n, float* out) {
  __m256 acc[M][4];
  for (int m = 0; m < M; ++m)
    for (int j = 0; j < 4; ++j) acc[m][j] = _mm256_setzero_ps();
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    _mm_prefetch(reinterpret_cast<const char*>(w + i) + PF_AHEAD, _MM_HINT_T0);
    for (int j = 0; j < 32; j += 8) {
      __m128i wi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + j));
      __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(wi), 16));
      for (int m = 0; m < M; ++m) {
        __m128i xi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[m] + i + j));
        __m256 xf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(xi), 16));
        acc[m][j / 8] = _mm256_fmadd_ps(wf, xf, acc[m][j / 8]);
      }
    }
  }
  for (; i + 8 <= n; i += 8) {
    __m128i wi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
    __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(wi), 16));
    for (int m = 0; m < M; ++m) {
      __m128i xi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[m] + i));
      __m256 xf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(xi), 16));
      acc[m][0] = _mm256_fmadd_ps(wf, xf, acc[m][0]);
    }
  }
  for (int m = 0; m < M; ++m) {
    float s = hsum256(_mm256_add_ps(_mm256_add_ps(acc[m][0], acc[m][1]),
                                   _mm256_add_ps(acc[m][2], acc[m][3])));
    for (int k = i; k < n; ++k) s += bf16_to_f32(w[k]) * bf16_to_f32(x[m][k]);
    out[m] = s;
  }
}

__attribute__((target("avx2,fma")))
float dot_avx2(const bf16_t* w, const bf16_t* x, int n) {
  float out;
  dot_avx2_multi<1>(w, &x, n, &out);
  return out;
}
#endif  // CPU_MOE_X86

// --------------------------- NVFP4 (W4A16) dequant ---------------------------
// Weights: e2m1 4-bit codes (2/byte, low nibble first), per-16 block scale in
// fp8-e4m3, per-output-row global scale in fp16. Dequant matches the GPU kernels
// (bigrabbit/kernel/triton/nvfp4_dequant.py): w = E2M1[code] * e4m3(scale) * global.
// Activations stay bf16 (W4A16); the GEMV dequantizes weights inside the K-loop.

const float kE2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                         -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// e2m1 * 2 as exact int8 (all e2m1 values are multiples of 0.5). Used by the AVX-VNNI
// W4A8 path: nibble -> int8 weight via PSHUFB LUT, then VPDPBUSD against int8 activations;
// the *2 is undone by a 0.5 folded into the final scale. Mirrors ggml's kvalues_mxfp4.
alignas(16) const int8_t kE2M1x2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

inline float fp16_to_f32(uint16_t h) {
  const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t man = h & 0x3FFu;
  uint32_t f;
  if (exp == 0) {
    if (man == 0) {
      f = sign;
    } else {
      exp = 127 - 15 + 1;
      while ((man & 0x400u) == 0) {
        man <<= 1;
        --exp;
      }
      man &= 0x3FFu;
      f = sign | (exp << 23) | (man << 13);
    }
  } else if (exp == 0x1Fu) {
    f = sign | 0x7F800000u | (man << 13);
  } else {
    f = sign | ((exp + (127 - 15)) << 23) | (man << 13);
  }
  float out;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

// e4m3 (OCP "fn": finite, max-normal 448, exp bias 7). Decoded into a 256-entry LUT.
inline float e4m3_decode(uint8_t v) {
  const float sign = (v & 0x80u) ? -1.0f : 1.0f;
  const uint32_t exp = (v >> 3) & 0xFu;
  const uint32_t man = v & 0x7u;
  if (exp == 0) return sign * (man / 8.0f) * 0.015625f;  // 2^(1-7) = 2^-6
  return sign * (1.0f + man / 8.0f) * std::ldexp(1.0f, (int)exp - 7);
}

// Activations pre-deinterleaved to fp32 (xe[m]=x[2m], xo[m]=x[2m+1]); see the
// ds_fp4 dot below for why (drops the hot loop to ~1.5 shuffle ops / 16 weights).
using nvdot_fn = float (*)(const uint8_t*, const uint8_t*, float, const float*, const float*,
                           int, const float*, const float*);

float dot_nvfp4_scalar(const uint8_t* packed, const uint8_t* scale, float global,
                       const float* xe, const float* xo, int K, const float* e2m1,
                       const float* e4m3) {
  float acc = 0.0f;
  const int nb = K / 16;
  for (int b = 0; b < nb; ++b) {
    const float bs = e4m3[scale[b]];
    const uint8_t* pk = packed + (size_t)b * 8;
    const float* xeb = xe + (size_t)b * 8;  // 16 K -> 8 even + 8 odd
    const float* xob = xo + (size_t)b * 8;
    float bsum = 0.0f;
    for (int j = 0; j < 8; ++j) {
      const uint8_t byte = pk[j];
      bsum += e2m1[byte & 0xF] * xeb[j];
      bsum += e2m1[byte >> 4] * xob[j];
    }
    acc += bs * bsum;
  }
  return acc * global;
}

// ---- NVFP4 W4A8 (int8 activations) dot: nibble->int8 via LUT, per-16 act scale ----
// asi8: int8 activations laid out per-16 block as [even(8), odd(8)]; asb[b] = per-block
// activation scale (absmax/127). Result folds the e2m1*2 -> *0.5 into the scale.
using nvi8dot_fn = float (*)(const uint8_t*, const uint8_t*, float, const int8_t*, int,
                             const float*, const float*);

[[maybe_unused]] float dot_nvfp4_i8_scalar(const uint8_t* packed, const uint8_t* scale,
                          float global, const int8_t* asi8, int K, const float* e4m3,
                          const float* asb) {
  float acc = 0.0f;
  const int nb = K / 16;
  for (int b = 0; b < nb; ++b) {
    const uint8_t* pk = packed + (size_t)b * 8;
    const int8_t* ae = asi8 + (size_t)b * 16;       // even(8)
    const int8_t* ao = ae + 8;                      // odd(8)
    int isum = 0;
    for (int j = 0; j < 8; ++j) {
      isum += (int)kE2M1x2[pk[j] & 0xF] * (int)ae[j];
      isum += (int)kE2M1x2[pk[j] >> 4] * (int)ao[j];
    }
    acc += (e4m3[scale[b]] * asb[b]) * (float)isum;
  }
  return acc * (0.5f * global);
}

#if CPU_MOE_X86
// AVX2 e2m1 nibble decode: codes (0..15) in 8 int32 lanes -> fp32. AVX2 vpermps is
// only 8-wide, so instead of a 16-entry LUT we use the e2m1 sign/magnitude symmetry:
// value = (code&8 ? - : +) * mag8[code&7], mag8 = e2m1[0..7]. The sign is bit 3 of
// the code shifted into the fp32 sign bit (bit 31). Bit-identical to the e2m1 LUT.
__attribute__((target("avx2,fma")))
inline __m256 e2m1_decode8(__m256i codes, __m256 mag8) {
  __m256 mag = _mm256_permutevar8x32_ps(mag8, _mm256_and_si256(codes, _mm256_set1_epi32(7)));
  __m256i sgn = _mm256_slli_epi32(_mm256_and_si256(codes, _mm256_set1_epi32(8)), 28);
  return _mm256_xor_ps(mag, _mm256_castsi256_ps(sgn));
}

// Two 16-K blocks (16 packed bytes) per iter: lo nibbles -> even-K, hi -> odd-K,
// gathered via two vpermps. The per-16 e4m3 scale differs across the two blocks, so
// it is applied per lane (low 8 lanes = block b, high 8 = block b+1).
__attribute__((target("avx512f")))
inline __m512 nvfp4_blk2(const uint8_t* pk, const float* xeb, const float* xob, __m512 lut,
                         __m512i loma, float s0, float s1) {
  __m512i wi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pk)));
  __m512 vlo = _mm512_permutexvar_ps(_mm512_and_si512(wi, loma), lut);
  __m512 vhi = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi, 4), loma), lut);
  __m512 prod = _mm512_fmadd_ps(vlo, _mm512_loadu_ps(xeb), _mm512_mul_ps(vhi, _mm512_loadu_ps(xob)));
  // lanes 0-7 (block b) -> s0, lanes 8-15 (block b+1) -> s1  (pure AVX512F mask move)
  __m512 scv = _mm512_mask_mov_ps(_mm512_set1_ps(s0), 0xFF00, _mm512_set1_ps(s1));
  return _mm512_mul_ps(prod, scv);
}

__attribute__((target("avx512f")))
float dot_nvfp4_avx512(const uint8_t* packed, const uint8_t* scale, float global,
                       const float* xe, const float* xo, int K, const float* e2m1,
                       const float* e4m3) {
  const __m512 lut = _mm512_loadu_ps(e2m1);  // 16 e2m1 values
  const __m512i loma = _mm512_set1_epi32(0xF);
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
  const int nb = K / 16;  // 8 packed bytes + one e4m3 scale per block
  int b = 0;
  for (; b + 4 <= nb; b += 4) {  // two blk2 calls -> 4 blocks, 2 accumulators
    acc0 = _mm512_add_ps(acc0, nvfp4_blk2(packed + (size_t)b * 8, xe + (size_t)b * 8,
                                          xo + (size_t)b * 8, lut, loma, e4m3[scale[b]], e4m3[scale[b + 1]]));
    acc1 = _mm512_add_ps(acc1, nvfp4_blk2(packed + (size_t)(b + 2) * 8, xe + (size_t)(b + 2) * 8,
                                          xo + (size_t)(b + 2) * 8, lut, loma, e4m3[scale[b + 2]], e4m3[scale[b + 3]]));
  }
  for (; b + 2 <= nb; b += 2)
    acc0 = _mm512_add_ps(acc0, nvfp4_blk2(packed + (size_t)b * 8, xe + (size_t)b * 8,
                                          xo + (size_t)b * 8, lut, loma, e4m3[scale[b]], e4m3[scale[b + 1]]));
  float s = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
  for (; b < nb; ++b) {  // odd final 16-K block
    const uint8_t* pk = packed + (size_t)b * 8;
    const float* xeb = xe + (size_t)b * 8;
    const float* xob = xo + (size_t)b * 8;
    float bsum = 0.0f;
    for (int j = 0; j < 8; ++j) {
      bsum += e2m1[pk[j] & 0xF] * xeb[j] + e2m1[pk[j] >> 4] * xob[j];
    }
    s += e4m3[scale[b]] * bsum;
  }
  return s * global;
}

// Expert-grouped variant of dot_nvfp4_avx2: one packed weight row dotted against M
// activation rows. Each 16-K block is loaded + e2m1-decoded ONCE and reused for all
// M rows; per row the op sequence (fmadd/mul/scale/add into the same two accumulator
// chains, same hsum, same * global) is exactly dot_nvfp4_avx2's, so every out[m] is
// bit-identical to dot_nvfp4_avx2(packed, ..., xe[m], xo[m], ...).
// The decode is one PSHUFB per 16 codes into 2*e2m1 (exact int8); the doubling is exact
// through every product and sum and is undone by 0.5*global, so results match the fp32
// e2m1 table bit for bit (barring float over/underflow).
__attribute__((target("avx2,fma")))
inline __m256 i8_to_ps(__m128i v) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)); }

template <int M>
__attribute__((target("avx2,fma")))
void dot_nvfp4_avx2_multi(const uint8_t* packed, const uint8_t* scale, float global,
                          const float* const* xe, const float* const* xo, int K,
                          const float*, const float* e4m3, float* out) {
  const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2M1x2));
  const __m128i m0f = _mm_set1_epi8(0x0F);
  __m256 acc0[M], acc1[M];
  for (int m = 0; m < M; ++m) {
    acc0[m] = _mm256_setzero_ps();
    acc1[m] = _mm256_setzero_ps();
  }
  const int nb = K / 16;
  int b = 0;
  for (; b + 2 <= nb; b += 2) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + (size_t)b * 8));
    const __m128i l8 = _mm_shuffle_epi8(lut, _mm_and_si128(v, m0f));
    const __m128i h8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(v, 4), m0f));
    const __m256 lo0 = i8_to_ps(l8), hi0 = i8_to_ps(h8);
    const __m256 lo1 = i8_to_ps(_mm_unpackhi_epi64(l8, l8)), hi1 = i8_to_ps(_mm_unpackhi_epi64(h8, h8));
    const __m256 sc0 = _mm256_set1_ps(e4m3[scale[b]]);
    const __m256 sc1 = _mm256_set1_ps(e4m3[scale[b + 1]]);
    for (int m = 0; m < M; ++m) {
      const __m256 p0 = _mm256_fmadd_ps(lo0, _mm256_loadu_ps(xe[m] + (size_t)b * 8),
                                        _mm256_mul_ps(hi0, _mm256_loadu_ps(xo[m] + (size_t)b * 8)));
      acc0[m] = _mm256_add_ps(acc0[m], _mm256_mul_ps(p0, sc0));
      const __m256 p1 =
          _mm256_fmadd_ps(lo1, _mm256_loadu_ps(xe[m] + (size_t)(b + 1) * 8),
                          _mm256_mul_ps(hi1, _mm256_loadu_ps(xo[m] + (size_t)(b + 1) * 8)));
      acc1[m] = _mm256_add_ps(acc1[m], _mm256_mul_ps(p1, sc1));
    }
  }
  for (; b < nb; ++b) {
    const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(packed + (size_t)b * 8));
    const __m256 lo0 = i8_to_ps(_mm_shuffle_epi8(lut, _mm_and_si128(v, m0f)));
    const __m256 hi0 = i8_to_ps(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(v, 4), m0f)));
    const __m256 sc0 = _mm256_set1_ps(e4m3[scale[b]]);
    for (int m = 0; m < M; ++m) {
      const __m256 p0 = _mm256_fmadd_ps(lo0, _mm256_loadu_ps(xe[m] + (size_t)b * 8),
                                        _mm256_mul_ps(hi0, _mm256_loadu_ps(xo[m] + (size_t)b * 8)));
      acc0[m] = _mm256_add_ps(acc0[m], _mm256_mul_ps(p0, sc0));
    }
  }
  for (int m = 0; m < M; ++m) out[m] = hsum256(_mm256_add_ps(acc0[m], acc1[m])) * (0.5f * global);
}

__attribute__((target("avx2,fma")))
float dot_nvfp4_avx2(const uint8_t* packed, const uint8_t* scale, float global,
                     const float* xe, const float* xo, int K, const float* e2m1,
                     const float* e4m3) {
  float out;
  dot_nvfp4_avx2_multi<1>(packed, scale, global, &xe, &xo, K, e2m1, e4m3, &out);
  return out;
}

// AVX-VNNI W4A8: decode 8 packed bytes (16 nibbles) of one 16-block to int8 [lo(8),hi(8)]
// via PSHUFB against the e2m1*2 LUT (replaces the 2 vpermps fp32 expands -- ~4x less
// port-5 traffic). lo=even-K weights, hi=odd-K, matching the [even(8),odd(8)] act layout.
__attribute__((target("avx2,avxvnni,fma")))
inline __m128i nvfp4_decode_block_i8(const uint8_t* pk, __m128i lut) {
  __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pk));   // 8 bytes
  __m128i lo = _mm_and_si128(b, _mm_set1_epi8(0x0F));
  __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), _mm_set1_epi8(0x0F));
  return _mm_shuffle_epi8(lut, _mm_unpacklo_epi64(lo, hi));            // [lo(8),hi(8)] -> int8
}

// Two 16-blocks per VPDPBUSD (32 int8). Sign trick (ggml mul_add_epi8): |w|*(sign(w)*a)=w*a,
// so u8*s8 needs no offset/correction term. Per-block scale (e4m3 * act-scale) folded in fp32
// (lanes 0-3 -> block b, 4-7 -> block b+1). Bit-faithful weight; only the int8 activation quant
// (W4A8) differs from the bf16 reference.
__attribute__((target("avx2,avxvnni,fma")))
float dot_nvfp4_i8_vnni(const uint8_t* packed, const uint8_t* scale, float global,
                        const int8_t* asi8, int K, const float* e4m3, const float* asb) {
  const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2M1x2));
  __m256 accF = _mm256_setzero_ps();
  const int nb = K / 16;
  int b = 0;
  for (; b + 2 <= nb; b += 2) {
    __m128i wb = nvfp4_decode_block_i8(packed + (size_t)b * 8, lut);
    __m128i wb1 = nvfp4_decode_block_i8(packed + (size_t)(b + 1) * 8, lut);
    __m256i w = _mm256_set_m128i(wb1, wb);                              // [blk b | blk b+1]
    __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(asi8 + (size_t)b * 16));
    __m256i aw = _mm256_sign_epi8(w, w);                               // |w| (u8 operand)
    __m256i sa = _mm256_sign_epi8(a, w);                               // sign(w)*a (s8 operand)
    __m256i di = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), aw, sa);
    __m256 scv = _mm256_blend_ps(_mm256_set1_ps(e4m3[scale[b]] * asb[b]),
                                 _mm256_set1_ps(e4m3[scale[b + 1]] * asb[b + 1]), 0xF0);
    accF = _mm256_fmadd_ps(_mm256_cvtepi32_ps(di), scv, accF);
  }
  float s = hsum256(accF);
  for (; b < nb; ++b) {  // tail (odd block count)
    const uint8_t* pk = packed + (size_t)b * 8;
    const int8_t* ae = asi8 + (size_t)b * 16; const int8_t* ao = ae + 8;
    int isum = 0;
    for (int j = 0; j < 8; ++j)
      isum += (int)kE2M1x2[pk[j] & 0xF] * (int)ae[j] + (int)kE2M1x2[pk[j] >> 4] * (int)ao[j];
    s += (e4m3[scale[b]] * asb[b]) * (float)isum;
  }
  return s * (0.5f * global);
}

#if (defined(__GNUC__) && __GNUC__ >= 10) || defined(__clang__)
#define CPU_MOE_HAS_AVX512VNNI 1

// Software-prefetch distance for the W4A8 weight stream, in 16-K blocks (8 packed
// bytes each). Returns -1 when BIGRABBIT_CPU_MOE_PF_BLOCKS is unset: the kernel then
// uses the built-in default min(512 blocks = 4 KB, 2 rows) -- 4 KB is the empirical
// optimum on large-row machines (Emerald Rapids sweep), while the 2-row cap keeps a small-row
// model's overshoot bounded (the executor works in 32-row tiles, so a fixed byte
// distance otherwise prefetches another worker's tile: duplicated DRAM traffic that
// regresses at the bandwidth ceiling). An EXPLICIT env value is honored verbatim
// (no clamp; 0 disables): the per-machine optimum can sit past the safe default (+20%
// at 4 KB on a 24-thread Ice Lake with 256B rows), so the escape hatch must reach it.
// Prefetch never faults, so overshooting a row/bank tail is safe.
static int nvfp4_pf_blocks() {
  static const int v = [] {
    const char* s = getenv("BIGRABBIT_CPU_MOE_PF_BLOCKS");
    return (s && s[0]) ? atoi(s) : -1;
  }();
  return v;
}

// AVX-512 VNNI W4A8: FOUR 16-K blocks per VPDPBUSD (64 int8) -- 2x the AVX-VNNI
// (256-bit) path. Decode 32 packed bytes -> 64 int8 with a single _mm512_shuffle_epi8
// (e2m1*2 LUT replicated to all 4 128-bit lanes). AVX-512 has no _mm512_sign_epi8, so
// the u8*s8 sign trick (|w| as u8, sign(w)*a as s8) uses abs_epi8 + a masked negate.
// Bit-faithful weight; only the int8 activation quant (W4A8) differs from bf16.
// One 4-block group (64 int8) -> scaled fp32 partial (16 lanes). Isolated as a helper so
// the caller can run several independent chains into separate accumulators (the decode ->
// dpbusd -> scale chain is long, so a single accumulator leaves the core latency-bound).
__attribute__((target("avx512f,avx512bw,avx512vnni,avx2")))
static inline __m512 nvfp4_i8_grp4(const uint8_t* packed, const uint8_t* scale,
                                   const int8_t* asi8, const float* e4m3, const float* asb,
                                   int b, __m512i lut, __m512i idx, __m512i mask0F,
                                   __m512i idxsc) {
  const __mmask64 hi_half = 0xFF00FF00FF00FF00ULL;  // bytes 8-15 of each 128b lane -> hi nibbles
  __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + (size_t)b * 8));
  __m512i src = _mm512_permutexvar_epi64(idx, _mm512_castsi256_si512(raw));
  __m512i lo = _mm512_and_si512(src, mask0F);
  __m512i hi = _mm512_and_si512(_mm512_srli_epi16(src, 4), mask0F);
  __m512i comb = _mm512_mask_blend_epi8(hi_half, lo, hi);
  __m512i w = _mm512_shuffle_epi8(lut, comb);  // 64 int8 weights (e2m1*2)
  // u8*s8 sign trick without _mm512_sign_epi8: aw=|w|, sa = (w<0 ? -a : a) (a moot at w==0)
  __m512i a = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(asi8 + (size_t)b * 16));
  __m512i aw = _mm512_abs_epi8(w);
  __mmask64 neg = _mm512_movepi8_mask(w);
  __m512i sa = _mm512_mask_sub_epi8(a, neg, _mm512_setzero_si512(), a);
  __m512i di = _mm512_dpbusd_epi32(_mm512_setzero_si512(), aw, sa);  // 16 int32 (groups of 4)
  // int32[0..3]->blk b, [4..7]->b+1, [8..11]->b+2, [12..15]->b+3. The 4 block scales
  // (e4m3 LUT x per-block act scale) are computed vectorized: a 4-byte load + epu8->epi32
  // widen + one 4-lane LUT gather + one mul replaces 8 scalar loads + 4 scalar muls +
  // a set_ps assembly, which otherwise dominates the per-group op count.
  int sc_raw;
  memcpy(&sc_raw, scale + b, 4);
  __m128i sc4 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(sc_raw));
  __m128 s4 = _mm_mul_ps(_mm_i32gather_ps(e4m3, sc4, 4), _mm_loadu_ps(asb + b));
  __m512 scv = _mm512_permutexvar_ps(idxsc, _mm512_castps128_ps512(s4));
  return _mm512_mul_ps(_mm512_cvtepi32_ps(di), scv);
}

__attribute__((target("avx512f,avx512bw,avx512vnni,avx2")))
float dot_nvfp4_i8_avx512vnni(const uint8_t* packed, const uint8_t* scale, float global,
                              const int8_t* asi8, int K, const float* e4m3, const float* asb) {
  const __m512i lut = _mm512_broadcast_i32x4(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2M1x2)));
  const __m512i idx = _mm512_set_epi64(3, 3, 2, 2, 1, 1, 0, 0);  // block i -> 128b lane i
  const __m512i mask0F = _mm512_set1_epi8(0x0F);
  const __m512i idxsc = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
  const int nb = K / 16;
  // Built-in default: min(4 KB, 2 rows) -- see nvfp4_pf_blocks(). An explicitly set
  // env value is used verbatim so a per-machine sweep can reach operating points past
  // the conservative default.
  const int pfb = nvfp4_pf_blocks();
  const int pf = (pfb < 0) ? std::min(512, 2 * nb) : pfb;
  int b = 0;
  // Four independent 4-block groups per iter -> four accumulator chains hide the ~10-op
  // decode->dpbusd->scale latency (1-2 chains leave the loop latency-bound: the per-core
  // rate sat at ~60% of the core's achievable DRAM stream rate).
  for (; b + 16 <= nb; b += 16) {
    // Prefetch the weight stream ahead: the interleaved decode lowers the L1-miss
    // concurrency the HW prefetcher sustains on its own (134 -> 167 GB/s on Emerald Rapids).
    if (pf > 0) {
      _mm_prefetch(reinterpret_cast<const char*>(packed + ((size_t)b + (size_t)pf) * 8),
                   _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(packed + ((size_t)b + (size_t)pf) * 8 + 64),
                   _MM_HINT_T0);
    }
    acc0 = _mm512_add_ps(acc0, nvfp4_i8_grp4(packed, scale, asi8, e4m3, asb, b, lut, idx,
                                             mask0F, idxsc));
    acc1 = _mm512_add_ps(acc1, nvfp4_i8_grp4(packed, scale, asi8, e4m3, asb, b + 4, lut, idx,
                                             mask0F, idxsc));
    acc2 = _mm512_add_ps(acc2, nvfp4_i8_grp4(packed, scale, asi8, e4m3, asb, b + 8, lut, idx,
                                             mask0F, idxsc));
    acc3 = _mm512_add_ps(acc3, nvfp4_i8_grp4(packed, scale, asi8, e4m3, asb, b + 12, lut, idx,
                                             mask0F, idxsc));
  }
  for (; b + 4 <= nb; b += 4)
    acc0 = _mm512_add_ps(acc0, nvfp4_i8_grp4(packed, scale, asi8, e4m3, asb, b, lut, idx,
                                             mask0F, idxsc));
  float s = _mm512_reduce_add_ps(
      _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)));
  for (; b < nb; ++b) {  // tail (<4 remaining 16-K blocks)
    const uint8_t* pk = packed + (size_t)b * 8;
    const int8_t* ae = asi8 + (size_t)b * 16; const int8_t* ao = ae + 8;
    int isum = 0;
    for (int j = 0; j < 8; ++j)
      isum += (int)kE2M1x2[pk[j] & 0xF] * (int)ae[j] + (int)kE2M1x2[pk[j] >> 4] * (int)ao[j];
    s += (e4m3[scale[b]] * asb[b]) * (float)isum;
  }
  return s * (0.5f * global);
}
#endif  // avx512vnni available
#endif

// =====================================================================================
// CUDA stream memory operations (driver API, resolved via dlopen -- no link-time or
// toolchain dependence). The GPU side of the flag handshake: submit = WRITE_VALUE
// (done[slot]=0 then ready[slot]=1), sync = WAIT_VALUE(done[slot] >= 1). The wait is
// executed by the GPU front-end (no SM-resident kernel), so GPU "utilization" stays
// truthful during CPU compute windows -- a resident spin kernel pinned it at 99%,
// which laptop CPU/GPU dynamic power schedulers answered by clamping the CPU's max
// frequency (GEMV workers -1.5x: the reported edge regression). Availability is
// probed functionally at startup (memops_probe); anything unsupported (Windows WDDM,
// vGPU, old drivers) falls back to the cudaLaunchHostFunc path.
#if defined(_WIN32)
#include <windows.h>
static void* cumemop_dlopen() { return (void*)::LoadLibraryA("nvcuda.dll"); }
static void* cumemop_dlsym(void* h, const char* n) {
  return (void*)::GetProcAddress((HMODULE)h, n);
}
#else
#include <dlfcn.h>
static void* cumemop_dlopen() {
  void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (h == nullptr) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
  return h;
}
static void* cumemop_dlsym(void* h, const char* n) { return dlsym(h, n); }
#endif

using cuMemOp64_fn = int (*)(void* stream, unsigned long long addr, unsigned long long value,
                             unsigned int flags);
static cuMemOp64_fn g_cu_write64 = nullptr;
static cuMemOp64_fn g_cu_wait64 = nullptr;
static constexpr unsigned int kCuWaitValueGeq = 0x0;   // CU_STREAM_WAIT_VALUE_GEQ
static constexpr unsigned int kCuWriteDefault = 0x0;   // CU_STREAM_WRITE_VALUE_DEFAULT

static bool cumemop_resolve() {
  static bool resolved = [] {
    void* h = cumemop_dlopen();
    if (h == nullptr) return false;
    // 11.7+ made the v2 entry points the default; older drivers export only the v1
    // names with the same signature.
    g_cu_write64 = reinterpret_cast<cuMemOp64_fn>(cumemop_dlsym(h, "cuStreamWriteValue64_v2"));
    if (g_cu_write64 == nullptr)
      g_cu_write64 = reinterpret_cast<cuMemOp64_fn>(cumemop_dlsym(h, "cuStreamWriteValue64"));
    g_cu_wait64 = reinterpret_cast<cuMemOp64_fn>(cumemop_dlsym(h, "cuStreamWaitValue64_v2"));
    if (g_cu_wait64 == nullptr)
      g_cu_wait64 = reinterpret_cast<cuMemOp64_fn>(cumemop_dlsym(h, "cuStreamWaitValue64"));
    return g_cu_write64 != nullptr && g_cu_wait64 != nullptr;
  }();
  return resolved;
}

// Functional probe on a scratch pinned int64: enqueue WRITE(7) + WAIT(>=7) + sync.
// Returns true only if the whole memop path works on THIS stream/device/driver.
static bool cumemops_probe(uintptr_t stream, uintptr_t scratch_addr) {
  if (!cumemop_resolve()) return false;
  auto* s = reinterpret_cast<void*>(stream);
  if (g_cu_write64(s, (unsigned long long)scratch_addr, 7ULL, kCuWriteDefault) != 0) return false;
  if (g_cu_wait64(s, (unsigned long long)scratch_addr, 7ULL, kCuWaitValueGeq) != 0) return false;
  return cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess;
}

// GPU side of the flag handshake (see the block comment above): enqueued on the
// caller's (possibly capturing) stream; the WAIT immediate is the constant 1,
// replay-safe under CUDA graphs.
// The startup probe validates EAGER memops; a driver could still reject them at graph
// capture time. Those enqueue errors would otherwise be swallowed here and surface only
// as a later EndCapture failure -- log the first CUresult so triage is one step.
static void cumemop_check(int rc, const char* what) {
  static std::atomic<bool> warned{false};
  if (rc != 0 && !warned.exchange(true)) {
    std::fprintf(stderr,
                 "[bigrabbit/cpu_moe] %s failed with CUresult=%d (first occurrence; "
                 "subsequent errors are not repeated). If this happened during CUDA "
                 "graph capture, the driver lacks capture support for stream memops -- "
                 "set BIGRABBIT_CPU_MOE_FLAG_SYNC=0.\n",
                 what, rc);
  }
}

static void cumemop_submit(uintptr_t stream, uintptr_t done_addr, uintptr_t ready_addr,
                           int64_t slot) {
  auto* s = reinterpret_cast<void*>(stream);
  // Order matters and is preserved by the front end: reset done BEFORE raising ready,
  // so the coordinator's completion write for THIS step can never be wiped.
  cumemop_check(g_cu_write64(s, (unsigned long long)(done_addr + (size_t)slot * 8), 0ULL,
                             kCuWriteDefault),
                "cuStreamWriteValue64(done)");
  cumemop_check(g_cu_write64(s, (unsigned long long)(ready_addr + (size_t)slot * 8), 1ULL,
                             kCuWriteDefault),
                "cuStreamWriteValue64(ready)");
}

static void cumemop_sync(uintptr_t stream, uintptr_t done_addr, int64_t slot) {
  cumemop_check(g_cu_wait64(reinterpret_cast<void*>(stream),
                            (unsigned long long)(done_addr + (size_t)slot * 8), 1ULL,
                            kCuWaitValueGeq),
                "cuStreamWaitValue64(done)");
}

struct DotChoice {
  dot_fn fn;
  const char* name;
};

// SIMD tiers, ascending. Each format picks the highest tier <= the one chosen by
// pick_isa() that it implements (fp4 formats have no bf16-specific tier, so the
// avx512bf16 tier maps to their avx512 kernel).
enum IsaTier { ISA_SCALAR = 0, ISA_AVX2 = 1, ISA_AVX512 = 2, ISA_AVX512BF16 = 3 };

// Best tier the CPU+build supports, optionally capped DOWN by
// BIGRABBIT_CPU_MOE_ISA={scalar,avx2,avx512,avx512bf16} (A/B testing on a machine
// that supports more). BIGRABBIT_CPU_MOE_SCALAR=1 forces scalar (legacy alias).
inline IsaTier pick_isa() {
#if CPU_MOE_X86
  if (getenv("BIGRABBIT_CPU_MOE_SCALAR")) return ISA_SCALAR;
  IsaTier best = ISA_SCALAR;
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) best = ISA_AVX2;
  if (best >= ISA_AVX2 && __builtin_cpu_supports("avx512f")) best = ISA_AVX512;
#ifdef CPU_MOE_HAS_AVX512BF16
  if (best >= ISA_AVX512 && __builtin_cpu_supports("avx512bf16")) best = ISA_AVX512BF16;
#endif
  if (const char* f = getenv("BIGRABBIT_CPU_MOE_ISA")) {
    IsaTier want = best;
    if (!std::strcmp(f, "scalar")) want = ISA_SCALAR;
    else if (!std::strcmp(f, "avx2")) want = ISA_AVX2;
    else if (!std::strcmp(f, "avx512")) want = ISA_AVX512;
    else if (!std::strcmp(f, "avx512bf16")) want = ISA_AVX512BF16;
    if (want < best) best = want;  // cap downward; never force above hw/build support
  }
  return best;
#else
  return ISA_SCALAR;
#endif
}

DotChoice select_dot() {
  const IsaTier t = pick_isa();
#if CPU_MOE_X86
#ifdef CPU_MOE_HAS_AVX512BF16
  if (t >= ISA_AVX512BF16) return {dot_avx512bf16, "avx512bf16"};
#endif
  if (t >= ISA_AVX512) return {dot_avx512f, "avx512f"};
  if (t >= ISA_AVX2) return {dot_avx2, "avx2"};
#endif
  (void)t;
  return {dot_scalar, "scalar"};
}

nvdot_fn select_nvdot() {
  const IsaTier t = pick_isa();
#if CPU_MOE_X86
  if (t >= ISA_AVX512) return dot_nvfp4_avx512;
  if (t >= ISA_AVX2) return dot_nvfp4_avx2;
#endif
  (void)t;
  return dot_nvfp4_scalar;
}

// AVX-VNNI (VEX-256 VPDPBUSD) availability: Alder/Raptor Lake, Sapphire Rapids+, Zen5.
// Distinct from AVX-512 VNNI. Opt out with BIGRABBIT_CPU_MOE_NO_VNNI=1 (A/B the W4A8 path).
inline bool cpu_has_avxvnni() {
#if CPU_MOE_X86
  const char* no = getenv("BIGRABBIT_CPU_MOE_NO_VNNI");
  if (no && no[0] && no[0] != '0') return false;  // ignore unset/empty/"0"
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("avxvnni");
#else
  return false;
#endif
}

// AVX-512 VNNI (512-bit VPDPBUSD): Cascade Lake+, Ice Lake, Sapphire/Emerald Rapids,
// Zen4+. 2x the 256-bit AVX-VNNI width. BIGRABBIT_CPU_MOE_NO_AVX512VNNI=1 forces the
// 256-bit path (A/B the two W4A8 kernels on the same box); BIGRABBIT_CPU_MOE_NO_VNNI=1
// still disables the whole W4A8 family (back to the faithful fp32 nvdot), so it is
// honored here too.
inline bool cpu_has_avx512vnni() {
#if CPU_MOE_X86 && defined(CPU_MOE_HAS_AVX512VNNI)
  const char* no = getenv("BIGRABBIT_CPU_MOE_NO_AVX512VNNI");
  if (no && no[0] && no[0] != '0') return false;
  const char* no_vnni = getenv("BIGRABBIT_CPU_MOE_NO_VNNI");
  if (no_vnni && no_vnni[0] && no_vnni[0] != '0') return false;
  return __builtin_cpu_supports("avx512vnni");
#else
  return false;
#endif
}

// Best W4A8 (int8-activation) nvfp4 dot, or nullptr if no SIMD VNNI (caller keeps the
// faithful fp32 nvdot path). The scalar i8 dot exists only as a correctness reference.
nvi8dot_fn select_nvi8dot() {
#if CPU_MOE_X86
#if defined(CPU_MOE_HAS_AVX512VNNI)
  if (cpu_has_avx512vnni()) return dot_nvfp4_i8_avx512vnni;
#endif
  if (cpu_has_avxvnni()) return dot_nvfp4_i8_vnni;
#endif
  return nullptr;
}

// ----------------------- DeepSeek-V4 ds_fp4 (W4A8) ---------------------------
// Row-major e2m1 (2/byte, low nibble first) + e8m0 per-32 block scale, no global
// (w = E2M1[code] * 2^(e8m0-127)); activations are FP8-e4m3 round-tripped (per-128
// block, ue8m0 scale) before each GEMM. Matches kernel/triton/dsv4 (fused_moe +
// fp8_linear): silu(clamp(gate,max=lim)) * clamp(up,-lim,lim), router weight on the
// down output.

// Activations are pre-deinterleaved to fp32 (xe[m]=x[2m], xo[m]=x[2m+1]) once per
// token/route and reused across all output rows. This drops the hot dot to one
// vpmovzxbd + two vpermps per 32 weights (1.5 shuffle ops / 16 vs 4 for a bf16,
// dup-permute, per-element gather), so the row-major fp4 GEMV stops being port-5
// bound and approaches the bf16 memory-bandwidth ceiling.
using dsdot_fn = float (*)(const uint8_t*, const uint8_t*, const float*, const float*, int,
                           const float*, const float*);

float dot_dsfp4_scalar(const uint8_t* packed, const uint8_t* scale, const float* xe,
                       const float* xo, int K, const float* e2m1, const float* e8m0) {
  float acc = 0.0f;
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    const float sc = e8m0[scale[b]];
    const uint8_t* pk = packed + (size_t)b * 16;  // 16 bytes = 32 codes
    const float* xeb = xe + (size_t)b * 16;
    const float* xob = xo + (size_t)b * 16;
    float bsum = 0.0f;
    for (int j = 0; j < 16; ++j) {
      const uint8_t byte = pk[j];
      bsum += e2m1[byte & 0xF] * xeb[j];   // low nibble  -> even-K activation
      bsum += e2m1[byte >> 4] * xob[j];    // high nibble -> odd-K activation
    }
    acc += sc * bsum;
  }
  return acc;
}

#if CPU_MOE_X86
// One 32-block: 16 bytes -> 16 low + 16 high nibble values via two vpermps, times
// the pre-split even/odd fp32 activations, folded by the per-32 e8m0 scale.
__attribute__((target("avx512f")))
inline __m512 dsfp4_blk(const uint8_t* pk, const float* xeb, const float* xob, __m512 lut,
                        __m512i loma, float sc) {
  __m512i wi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pk)));
  __m512 vlo = _mm512_permutexvar_ps(_mm512_and_si512(wi, loma), lut);
  __m512 vhi = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi, 4), loma), lut);
  __m512 prod = _mm512_fmadd_ps(vlo, _mm512_loadu_ps(xeb), _mm512_mul_ps(vhi, _mm512_loadu_ps(xob)));
  return _mm512_mul_ps(prod, _mm512_set1_ps(sc));
}

__attribute__((target("avx512f")))
float dot_dsfp4_avx512(const uint8_t* packed, const uint8_t* scale, const float* xe,
                       const float* xo, int K, const float* e2m1, const float* e8m0) {
  const __m512 lut = _mm512_loadu_ps(e2m1);
  const __m512i loma = _mm512_set1_epi32(0xF);
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
  const int nb = K / 32;  // 16 packed bytes + one e8m0 scale per block
  int b = 0;
  for (; b + 2 <= nb; b += 2) {  // two independent accumulators hide FMA latency
    acc0 = _mm512_add_ps(acc0, dsfp4_blk(packed + (size_t)b * 16, xe + (size_t)b * 16,
                                         xo + (size_t)b * 16, lut, loma, e8m0[scale[b]]));
    acc1 = _mm512_add_ps(acc1, dsfp4_blk(packed + (size_t)(b + 1) * 16, xe + (size_t)(b + 1) * 16,
                                         xo + (size_t)(b + 1) * 16, lut, loma, e8m0[scale[b + 1]]));
  }
  for (; b < nb; ++b)
    acc0 = _mm512_add_ps(acc0, dsfp4_blk(packed + (size_t)b * 16, xe + (size_t)b * 16,
                                         xo + (size_t)b * 16, lut, loma, e8m0[scale[b]]));
  return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

template <int M>
__attribute__((target("avx2,fma")))
void dot_dsfp4_avx2_multi(const uint8_t* packed, const uint8_t* scale,
                           const float* const* xe, const float* const* xo, int K,
                           const float* e2m1, const float* e8m0, float* out) {
  const __m256 mag8 = _mm256_loadu_ps(e2m1);
  __m256 acc[M][2];
  for (int m = 0; m < M; ++m)
    acc[m][0] = acc[m][1] = _mm256_setzero_ps();
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    const __m256 sc = _mm256_set1_ps(e8m0[scale[b]]);
    for (int half = 0; half < 2; ++half) {
      const size_t k = (size_t)b * 16 + half * 8;
      const __m256i wi = _mm256_cvtepu8_epi32(
          _mm_loadl_epi64(reinterpret_cast<const __m128i*>(packed + k)));
      const __m256 lo = e2m1_decode8(_mm256_and_si256(wi, _mm256_set1_epi32(0xF)), mag8);
      const __m256 hi = e2m1_decode8(_mm256_srli_epi32(wi, 4), mag8);
      for (int m = 0; m < M; ++m) {
        const __m256 prod = _mm256_fmadd_ps(lo, _mm256_loadu_ps(xe[m] + k),
                                            _mm256_mul_ps(hi, _mm256_loadu_ps(xo[m] + k)));
        acc[m][half] = _mm256_fmadd_ps(prod, sc, acc[m][half]);
      }
    }
  }
  for (int m = 0; m < M; ++m) out[m] = hsum256(_mm256_add_ps(acc[m][0], acc[m][1]));
}

__attribute__((target("avx2,fma")))
float dot_dsfp4_avx2(const uint8_t* packed, const uint8_t* scale, const float* xe,
                     const float* xo, int K, const float* e2m1, const float* e8m0) {
  float out;
  dot_dsfp4_avx2_multi<1>(packed, scale, &xe, &xo, K, e2m1, e8m0, &out);
  return out;
}
#endif

dsdot_fn select_dsdot() {
  const IsaTier t = pick_isa();
#if CPU_MOE_X86
  if (t >= ISA_AVX512) return dot_dsfp4_avx512;
  if (t >= ISA_AVX2) return dot_dsfp4_avx2;
#endif
  (void)t;
  return dot_dsfp4_scalar;
}

// ------------------------- mxfp4 (gpt-oss) GEMV -----------------------------
// Transposed split-K layout: blk[Kpairs, N2] (N innermost), scl[Kpairs/16, N2]
// e8m0 per 32-K. Computes out[c] = sum_kb (E2M1[lo]*x[2kb] + E2M1[hi]*x[2kb+1])
// * 2^(e8m0-127) for a contiguous column tile (blk/scl already offset to col 0 of
// the tile). Vectorized over N (16 columns / __m512), K stays the outer (cache-
// sequential) loop. Used by both gate_up (K=H) and down (K=I).
using mxgemv_fn = void (*)(float*, const uint8_t*, const uint8_t*, const bf16_t*, int, int,
                           int, const float*, const float*);

void mxfp4_gemv_scalar(float* out, const uint8_t* blk, const uint8_t* scl, const bf16_t* x,
                       int Kpairs, int N2, int ncol, const float* e2m1, const float* e8m0) {
  for (int c = 0; c < ncol; ++c) out[c] = 0.0f;
  for (int kb = 0; kb < Kpairs; ++kb) {
    const uint8_t* w = blk + (size_t)kb * N2;
    const uint8_t* s = scl + (size_t)(kb >> 4) * N2;
    const float xl = bf16_to_f32(x[2 * kb]);
    const float xh = bf16_to_f32(x[2 * kb + 1]);
    for (int c = 0; c < ncol; ++c) {
      const uint8_t byte = w[c];
      out[c] += (e2m1[byte & 0xF] * xl + e2m1[byte >> 4] * xh) * e8m0[s[c]];
    }
  }
}

#if CPU_MOE_X86
__attribute__((target("avx512f")))
void mxfp4_gemv_avx512(float* out, const uint8_t* blk, const uint8_t* scl, const bf16_t* x,
                       int Kpairs, int N2, int ncol, const float* e2m1, const float* e8m0) {
  (void)e8m0;  // e8m0[c]=2^(c-127) computed via bit construction (no gather)
  const __m512 lut = _mm512_loadu_ps(e2m1);
  const __m512i loma = _mm512_set1_epi32(0xF);
  // K-outer / N-inner: each kb cache line is read once and all live column chunks
  // (up to 4 -> 64 cols) accumulate from registers, so DRAM/L2 stream the tile once.
  int c0 = 0;
  for (; c0 + 16 <= ncol; c0 += 64) {
    const int nchunk = std::min(4, (ncol - c0) / 16);
    __m512 acc[4];
    for (int ci = 0; ci < nchunk; ++ci) acc[ci] = _mm512_setzero_ps();
    for (int kblk = 0; kblk < Kpairs; kblk += 16) {  // 16 K-pairs = 32 K = one scale row
      __m512 sc[4];
      for (int ci = 0; ci < nchunk; ++ci) {
        __m128i sraw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
            scl + (size_t)(kblk >> 4) * N2 + c0 + ci * 16));
        sc[ci] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(sraw), 23));
      }
      __m512 blk_acc[4];
      for (int ci = 0; ci < nchunk; ++ci) blk_acc[ci] = _mm512_setzero_ps();
      for (int kk = 0; kk < 16; ++kk) {
        const int kb = kblk + kk;
        const uint8_t* wbase = blk + (size_t)kb * N2 + c0;
        // The transposed layout strides K by N2 bytes; prefetch ahead so the strided
        // reads are not exposed to DRAM latency (the HW streamer misses big strides).
        constexpr int PFD = 8;
        if (kb + PFD < Kpairs)
          _mm_prefetch(reinterpret_cast<const char*>(blk + (size_t)(kb + PFD) * N2 + c0),
                       _MM_HINT_T0);
        const __m512 xl = _mm512_set1_ps(bf16_to_f32(x[2 * kb]));
        const __m512 xh = _mm512_set1_ps(bf16_to_f32(x[2 * kb + 1]));
        for (int ci = 0; ci < nchunk; ++ci) {
          __m512i wi = _mm512_cvtepu8_epi32(
              _mm_loadu_si128(reinterpret_cast<const __m128i*>(wbase + ci * 16)));
          __m512 vlo = _mm512_permutexvar_ps(_mm512_and_si512(wi, loma), lut);
          __m512 vhi = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi, 4), loma), lut);
          blk_acc[ci] = _mm512_fmadd_ps(vlo, xl, blk_acc[ci]);
          blk_acc[ci] = _mm512_fmadd_ps(vhi, xh, blk_acc[ci]);
        }
      }
      for (int ci = 0; ci < nchunk; ++ci) acc[ci] = _mm512_fmadd_ps(blk_acc[ci], sc[ci], acc[ci]);
    }
    for (int ci = 0; ci < nchunk; ++ci) _mm512_storeu_ps(out + c0 + ci * 16, acc[ci]);
  }
  for (int c = c0; c < ncol; ++c) {  // tail columns (< 16)
    float o = 0.0f;
    for (int kb = 0; kb < Kpairs; ++kb) {
      const uint8_t byte = blk[(size_t)kb * N2 + c];
      uint32_t bits = (uint32_t)scl[(size_t)(kb >> 4) * N2 + c] << 23;
      float sc;
      std::memcpy(&sc, &bits, 4);
      o += (e2m1[byte & 0xF] * bf16_to_f32(x[2 * kb]) +
            e2m1[byte >> 4] * bf16_to_f32(x[2 * kb + 1])) * sc;
    }
    out[c] = o;
  }
}

template <int M>
__attribute__((target("avx2,fma")))
void mxfp4_gemv_avx2_multi(float* out, int stride, const uint8_t* blk, const uint8_t* scl,
                            const bf16_t* const* x, int Kpairs, int N2, int ncol,
                            const float* e2m1, const float* e8m0) {
  (void)e8m0;  // e8m0[s]=2^(s-127) built via s<<23 (no gather)
  const __m256 mag8 = _mm256_loadu_ps(e2m1);
  int c0 = 0;
  constexpr int chunks = M == 1 ? 4 : 2;
  for (; c0 + 8 <= ncol; c0 += chunks * 8) {
    const int nchunk = std::min(chunks, (ncol - c0) / 8);
    __m256 acc[M][chunks];
    for (int m = 0; m < M; ++m)
      for (int ci = 0; ci < nchunk; ++ci) acc[m][ci] = _mm256_setzero_ps();
    for (int kblk = 0; kblk < Kpairs; kblk += 16) {  // 16 K-pairs = one scale row
      __m256 sc[4];
      for (int ci = 0; ci < nchunk; ++ci) {
        __m128i sraw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(
            scl + (size_t)(kblk >> 4) * N2 + c0 + ci * 8));
        sc[ci] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sraw), 23));
      }
      __m256 blk_acc[M][chunks];
      for (int m = 0; m < M; ++m)
        for (int ci = 0; ci < nchunk; ++ci) blk_acc[m][ci] = _mm256_setzero_ps();
      for (int kk = 0; kk < 16; ++kk) {
        const int kb = kblk + kk;
        const uint8_t* wbase = blk + (size_t)kb * N2 + c0;
        constexpr int PFD = 8;
        if (kb + PFD < Kpairs)
          _mm_prefetch(reinterpret_cast<const char*>(blk + (size_t)(kb + PFD) * N2 + c0),
                       _MM_HINT_T0);
        for (int ci = 0; ci < nchunk; ++ci) {
          __m256i wi = _mm256_cvtepu8_epi32(
              _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wbase + ci * 8)));
          __m256 vlo = e2m1_decode8(_mm256_and_si256(wi, _mm256_set1_epi32(0xF)), mag8);
          __m256 vhi = e2m1_decode8(_mm256_srli_epi32(wi, 4), mag8);
          for (int m = 0; m < M; ++m) {
            const __m256 xl = _mm256_set1_ps(bf16_to_f32(x[m][2 * kb]));
            const __m256 xh = _mm256_set1_ps(bf16_to_f32(x[m][2 * kb + 1]));
            blk_acc[m][ci] = _mm256_fmadd_ps(vlo, xl, blk_acc[m][ci]);
            blk_acc[m][ci] = _mm256_fmadd_ps(vhi, xh, blk_acc[m][ci]);
          }
        }
      }
      for (int m = 0; m < M; ++m)
        for (int ci = 0; ci < nchunk; ++ci)
          acc[m][ci] = _mm256_fmadd_ps(blk_acc[m][ci], sc[ci], acc[m][ci]);
    }
    for (int m = 0; m < M; ++m)
      for (int ci = 0; ci < nchunk; ++ci)
        _mm256_storeu_ps(out + m * stride + c0 + ci * 8, acc[m][ci]);
  }
  for (int c = c0; c < ncol; ++c) {  // tail columns (< 8); none when ncol%8==0
    float o[M] = {};
    for (int kb = 0; kb < Kpairs; ++kb) {
      const uint8_t byte = blk[(size_t)kb * N2 + c];
      uint32_t bits = (uint32_t)scl[(size_t)(kb >> 4) * N2 + c] << 23;
      float sc;
      std::memcpy(&sc, &bits, 4);
      for (int m = 0; m < M; ++m)
        o[m] += (e2m1[byte & 0xF] * bf16_to_f32(x[m][2 * kb]) +
                  e2m1[byte >> 4] * bf16_to_f32(x[m][2 * kb + 1])) * sc;
    }
    for (int m = 0; m < M; ++m) out[m * stride + c] = o[m];
  }
}

__attribute__((target("avx2,fma"), flatten))
void mxfp4_gemv_avx2(float* out, const uint8_t* blk, const uint8_t* scl, const bf16_t* x,
                     int Kpairs, int N2, int ncol, const float* e2m1, const float* e8m0) {
  mxfp4_gemv_avx2_multi<1>(out, ncol, blk, scl, &x, Kpairs, N2, ncol, e2m1, e8m0);
}
#endif

mxgemv_fn select_mxgemv() {
  const IsaTier t = pick_isa();
#if CPU_MOE_X86
  if (t >= ISA_AVX512) return mxfp4_gemv_avx512;
  if (t >= ISA_AVX2) return mxfp4_gemv_avx2;
#endif
  (void)t;
  return mxfp4_gemv_scalar;
}

// Round a clamped |x|<=448 to nearest float8-e4m3 (RNE), back to fp32. Matches
// torch.float8_e4m3fn / triton .to(float8e4nv).
inline float e4m3_round(float x) {
  const float sign = x < 0.0f ? -1.0f : 1.0f;
  const float a = std::fabs(x);
  if (a == 0.0f) return 0.0f;
  if (a >= 448.0f) return sign * 448.0f;
  int e;
  std::frexp(a, &e);  // a in [2^(e-1), 2^e)
  float step = std::ldexp(1.0f, e - 4);
  const float min_step = std::ldexp(1.0f, -9);  // e4m3 subnormal step (2^-9)
  if (step < min_step) step = min_step;
  float r = std::nearbyint(a / step) * step;
  if (r > 448.0f) r = 448.0f;
  return sign * r;
}

// IEEE ceil(log2(v)) for v>0 (matches dsv4 _log2_ceil / fast_round_scale).
inline int ceil_log2_pos(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  const int exp = (int)((bits >> 23) & 0xFF);
  const int man = (int)(bits & 0x7FFFFF);
  return exp - 127 + (man != 0 ? 1 : 0);
}

// Split an interleaved bf16 row into fp32 even/odd halves (even[m]=src[2m]).
// bf16->fp32 is exact, so this only reorders -- done once per token/route and
// reused across every output row of the GEMV.
inline void deinterleave_bf16_f32(const bf16_t* src, float* even, float* odd, int K) {
  for (int m = 0; m < K / 2; ++m) {
    even[m] = bf16_to_f32(src[2 * m]);
    odd[m] = bf16_to_f32(src[2 * m + 1]);
  }
}

// DeepSeek activation FP8 round-trip (bf16 in/out): per `group` lanes (V4 128, V4.1 32),
// s = 2^ceil(log2(max(|x|,1e-4)/448)); y = round_e4m3(clamp(x/s,+-448)) * s.
void fp8_roundtrip_bf16(const bf16_t* src, bf16_t* dst, int K, int group) {
  for (int b0 = 0; b0 < K; b0 += group) {
    const int b1 = std::min(K, b0 + group);
    float amax = 1e-4f;
    for (int i = b0; i < b1; ++i) amax = std::max(amax, std::fabs(bf16_to_f32(src[i])));
    const float s = std::ldexp(1.0f, ceil_log2_pos(amax * (1.0f / 448.0f)));
    const float inv_s = 1.0f / s;
    for (int i = b0; i < b1; ++i) {
      float q = bf16_to_f32(src[i]) * inv_s;
      q = std::min(448.0f, std::max(-448.0f, q));
      dst[i] = f32_to_bf16(e4m3_round(q) * s);
    }
  }
}

#include "../../nowag/csrc/cpu_gemv.h"

// --------------------------------- executor ---------------------------------

struct CpuMoeExecutor;

struct MoeTask {
  CpuMoeExecutor* exec;
  int layer_id;
  int num_tokens;
  const bf16_t* x;     // [num_tokens, H]
  const int32_t* ids;  // [num_tokens, top_k]  (raw expert ids; <0 = skip)
  const float* w;      // [num_tokens, top_k]
  void* y;             // [num_tokens, H]: fp32 for ds_fp4 (the route sum before the shared
                       // expert is added), else bf16
};

// Output-row tiling. Small enough to give every worker independent work even at
// batch size 1; large enough to amortize the atomic work-grab.
//
// Bandwidth notes (Sapphire Rapids 8480+, 13 cores): the two passes already read
// every expert weight byte exactly once per token (each output row block is owned
// by one worker), and x stays hot in L1 across a (token,expert)'s rows -- so the
// kernel is single-read bandwidth-optimal at bs=1 (~205 GB/s vs ~55 GB/s PCIe).
// One worker per *physical* core, pinned, is the sweet spot; SMT oversubscription
// thrashes the spin-barrier. Deferred (not worth it here / for this workload):
//   - AMX-bf16: a GEMM tile engine; decode is M=1 GEMV so tiles sit idle. It would
//     only pay off in a grouped/batched (dedup) path.
//   - NUMA: a single node is assumed. Multi-socket machines would split each
//     expert's K dimension per node (banks are already per-row contiguous).
constexpr int IBLK = 32;
constexpr int HBLK = 32;

// The ggml-cpu variant (bigrabbit.kernel.ggml_cpu) whose row kernels compute gguf experts; one
// per process, set before the first gguf executor.
std::atomic<const br_ggml_cpu_api*> g_ggml_cpu{nullptr};

const br_ggml_cpu_api* ggml_cpu() {
  const br_ggml_cpu_api* api = g_ggml_cpu.load();
  if (api == nullptr) throw std::logic_error("gguf CPU MoE needs a ggml-cpu variant; call _cpu_moe.set_ggml_cpu first");
  static std::once_flag tables;
  std::call_once(tables, api->init);
  return api;
}

void set_ggml_cpu(uintptr_t addr) {
  const auto* api = reinterpret_cast<const br_ggml_cpu_api*>(addr);
  if (api == nullptr || api->abi != BR_GGML_CPU_ABI) throw std::invalid_argument("set_ggml_cpu: not a ggml-cpu kernel table of this build");
  const br_ggml_cpu_api* prev = nullptr;
  if (!g_ggml_cpu.compare_exchange_strong(prev, api) && prev != api)
    throw std::invalid_argument(std::string("set_ggml_cpu: this process already uses the ") + prev->name + " ggml-cpu variant");
}

enum WFmt {
  WF_BF16 = 0,
  WF_NVFP4 = 1,
  WF_MXFP4 = 2,
  WF_DSFP4 = 3,
  WF_GGUF = 4,
  WF_NOWAG = 5,
};

enum NowagBank {
  NW_GATE_ASSIGN = 0,
  NW_GATE_INPUT_NORM = 1,
  NW_GATE_OUTPUT_NORM = 2,
  NW_UP_ASSIGN = 3,
  NW_UP_INPUT_NORM = 4,
  NW_UP_OUTPUT_NORM = 5,
  NW_DOWN_ASSIGN = 6,
  NW_DOWN_INPUT_NORM = 7,
  NW_DOWN_OUTPUT_NORM = 8,
  // Optional [E, N] BF16 biases; a zero pointer means the model has none.
  NW_GATE_BIAS = 9,
  NW_UP_BIAS = 10,
  NW_DOWN_BIAS = 11,
  NW_NUM_BANKS = 12,
};

struct NowagMath {
  bool round_input;
  bool round_middle;
  bool preapply_down_norm;
  bool router_weight_on_input;
  // Router weight scales the down input before its rounding (DSV4), not the output.
  bool weight_middle;
};

struct NowagLayerBanks {
  const uint32_t* gate_assignments;
  const bf16_t* gate_input_norm;
  const bf16_t* gate_output_norm;
  const uint32_t* up_assignments;
  const bf16_t* up_input_norm;
  const bf16_t* up_output_norm;
  const uint32_t* down_assignments;
  const bf16_t* down_input_norm;
  const bf16_t* down_output_norm;
  const bf16_t* gate_bias;
  const bf16_t* up_bias;
  const bf16_t* down_bias;
};

// Each ctor pointer arg is the address of a CPU int64 array of length
// num_layers (one base address per layer, built by cpu_executor.py's
// _make_table), not a single flat bank. tbl_at resolves
// tbl[layer_id] once per task/pass; a null table (bank unused by this fmt, ptr
// arg 0) resolves to nullptr without dereferencing.
inline const void* tbl_at(const uint64_t* tbl, int layer_id) {
  return tbl ? reinterpret_cast<const void*>(tbl[layer_id]) : nullptr;
}

struct CpuMoeExecutor {
  int num_threads;
  int num_layers, num_experts, top_k;
  int H, I;
  int act, apply_on_input;
  int fmt;                // WFmt
  bool needs_di = false;  // pre-deinterleave activations to fp32 (nvfp4/ds_fp4)
  // Per-layer pointer tables (one base address per layer, see tbl_at). gate_up_tbl
  // doubles as the bf16 gate_up table and the nvfp4/mxfp4/gguf/ds_fp4 packed-gate_up
  // table (down_tbl likewise for down); which reinterpretation applies is picked by
  // fmt at each resolve site (see gemm1_dot/gemm2_dot/do_pass1_mxfp4/do_pass1_dsfp4).
  const uint64_t* gate_up_tbl;   // bf16: [E,2I,H] rows; else: packed e2m1/mxfp4-blocks
  const uint64_t* down_tbl;      // bf16: [E,H,I] rows; else: packed e2m1/mxfp4-blocks
  const uint64_t* gu_scale_tbl;  // nvfp4/mxfp4/ds_fp4: [E,2I,*] block scales
  const uint64_t* gu_global_tbl; // nvfp4: [E,2I] fp16 row globals
  const uint64_t* dn_scale_tbl;  // nvfp4/mxfp4/ds_fp4: [E,H,*] block scales
  const uint64_t* dn_global_tbl; // nvfp4: [E,H] fp16 row globals
  const uint64_t* gu_bias_tbl;   // mxfp4: [E,2I] bf16 biases
  const uint64_t* dn_bias_tbl;   // mxfp4: [E,H] bf16 biases
  // [num_layers, NW_NUM_BANKS] raw pointers plus one model-wide codebook.
  const uint64_t* nowag_bank_table;
  const bf16_t* nowag_codebook;
  std::vector<bf16_t> nowag_codebook_padded;
  NowagMath nowag_math;
  int nowag_gu_words = 0, nowag_dn_words = 0;
  int nowag_down_start_lane = 0;
  nowag_gemv_fn nowag_gemv = nullptr;
  nowag_scale_fn nowag_scale;
  float swiglu_alpha;
  float swiglu_limit;          // +inf == no clamp
  dot_fn dot;
  nvdot_fn nvdot;
  nvi8dot_fn nvi8dot = nullptr;  // AVX-VNNI W4A8 nvfp4 dot (nullptr -> use fp32 nvdot)
  bool use_vnni = false;         // nvfp4 + AVX-VNNI: decode via int8 VPDPBUSD (W4A8)
  // Expert-grouped decode: routes that
  // share an expert are computed together so each weight row is streamed from DRAM once
  // per call instead of once per row. CSR groups built single-threaded in submit():
  // group g = expert grp_expert[g], members (route r = tok*top_k+k, routing order)
  // grp_member[grp_start[g] .. grp_start[g+1]).
  static constexpr int kGroupTile = 8;
  bool nv_multi_avx2 = false;  // grouped path uses the shared-decode AVX2 multi-row dot
  bool grouped = false;        // current task runs the grouped pass1/pass2
  std::vector<int> grp_expert, grp_start, grp_member, grp_cursor, expert_slot;
  // Keep original route indices for scratch addressing and route-order reductions.
  struct ActiveToken { int index, first, end; };
  std::vector<ActiveToken> active_tokens;
  std::vector<int> active_routes;
  dsdot_fn dsdot;
  mxgemv_fn mxgemv;
  // ds_fp4: the caller already FP8-round-tripped the input activations on the GPU
  // (same reference grid), so submit() must not repeat it on the host-callback
  // thread. That scalar per-element pass is single-threaded ON THE DECODE CRITICAL
  // PATH (~0.3ms/layer at H=4096, every worker and the GPU waiting on it); moving
  // it to a captured GPU elementwise kernel removes it while keeping the official
  // W4A8 numerics bit-exact. Set via set_input_prequant (see cpu_executor.py).
  bool input_prequant = false;
  // ds_fp4: lanes per FP8 round-trip group of the gate_up input and of the down input, and
  // whether the route weight scales the down input (before its rounding) instead of the
  // down output.
  int ds_input_group = 128, ds_middle_group = 128;
  bool ds_weight_middle = false;
  // gguf: each layer's ggml-cpu row kernels for its gate_up and down experts, and the bytes of
  // one expert's slot (its packed rows back to back, then zero padding). The activations are
  // converted to each kernel's input type once: x per token, the intermediate per route.
  std::vector<br_ggml_row_kernel> gg_gu, gg_dn;
  std::vector<int64_t> gg_gu_slot, gg_dn_slot;
  size_t gg_x_bytes = 0, gg_g_bytes = 0;
  std::vector<uint8_t> gg_x, gg_g;
  float e2m1_lut[16];
  float e4m3_lut[256];
  float e8m0_lut[256];         // mxfp4 block scale: 2^(s-127), s clamped to [0,254]
  const char* isa;

  std::vector<bf16_t> g_scratch;   // [max_tokens * top_k * I] intermediate
  std::vector<bf16_t> xq_scratch;  // [max_tokens * H] ds_fp4 fp8-roundtripped input
  // NoWAG Gate and Up have distinct per-expert input normalizers. Normalize
  // once per route, then reuse across all output tiles.
  std::vector<bf16_t> nowag_gate_x_scratch, nowag_up_x_scratch;
  // ds_fp4 activations pre-deinterleaved to fp32 (even/odd K) for the row-major dot.
  std::vector<float> xe_scratch, xo_scratch;  // [max_tokens * H/2]   (input)
  std::vector<float> ge_scratch, go_scratch;  // [max_tokens*top_k*I/2] (intermediate)
  // AVX-VNNI W4A8: per-16-block int8 activations [even(8),odd(8)] + per-block scale.
  std::vector<int8_t> xi8_scratch, gi8_scratch;  // [max_tokens*H], [max_tokens*top_k*I]
  std::vector<float> xas_scratch, gas_scratch;   // [max_tokens*H/16], [..*top_k*I/16]
  std::string isa_str;

  std::vector<std::thread> workers;
  std::mutex task_mtx;
  std::condition_variable task_cv;
  std::mutex sync_mtx;
  std::condition_variable sync_cv;

  std::atomic<bool> stop{false};  // spinning workers read it without the lock
  uint64_t cur_gen = 0;
  MoeTask* cur_task = nullptr;
  // Separate cache lines: idle workers poll `submitted` while busy workers hit the work counters.
  alignas(64) std::atomic<uint64_t> submitted{0};
  alignas(64) std::atomic<uint64_t> completed{0};

  // Spin-then-park waits. Off unless the Python wrapper finds spare CPUs for the spinners.
  static constexpr auto kSpinWindow = std::chrono::milliseconds(50);
  std::atomic<bool> spin_wait{false};
  bool coord_pinned = false;

  alignas(64) std::atomic<int64_t> input_prep_next{0};
  std::atomic<int64_t> p1_next{0};
  std::atomic<int64_t> p2_next{0};
  std::atomic<int64_t> prt_next{0};  // ds_fp4 intermediate fp8 round-trip phase
  int64_t input_prep_total = 0, p1_total = 0, p2_total = 0, prt_total = 0;
  int n_iblk = 0, n_hblk = 0;
  std::atomic<int> done_count{0};
  std::atomic<int> bar_count{0};
  std::atomic<int> bar_sense{0};

  std::vector<MoeTask*> owned_tasks;  // persistent task descriptors (graph-stable)
  std::vector<int> core_ids;          // worker tid -> logical CPU to pin to (may be empty)

  // ---- Flag-based GPU<->CPU handshake (replaces the per-layer cudaLaunchHostFunc pair) ----
  // A tiny GPU kernel bumps ready_flags[slot] at submit; this coordinator thread busy-polls
  // it, runs the slot's task on the worker pool, and sets done_flags[slot], which a GPU
  // spin-wait kernel polls at sync. This removes the ~2x30-50us host-func dispatch round
  // trips per MoE layer per decode step that otherwise idle the GPU (~6 ms/step on a
  // 75-layer model). One slot per (layer, decode batch size) pair -- the Python side
  // allocates slots as tasks are created. Flags live in mapped-pinned host memory (UVA:
  // the same pointers are used by the GPU kernels and by this thread).
  std::thread coord_thread;
  std::atomic<bool> coord_stop{false};
  volatile int64_t* ready_flags = nullptr;  // GPU increments, this thread polls
  volatile int64_t* done_flags = nullptr;   // this thread sets, GPU spin-waits
  int coord_num_slots = 0;
  std::vector<MoeTask*> flag_task;           // slot -> task (registered lazily)
  std::vector<int64_t> flag_served;          // slot -> completed dispatch count (tests/debug)
  std::mutex flag_task_mtx;

  // Portable ordering for the flag handshake: "ready observed => the DMA'd inputs that
  // preceded the bump are visible" and "y stores are visible before done". Plain
  // volatile loads lean on x86 TSO; acquire/release makes it hold on aarch64 too
  // (GH200/Jetson) at zero x86 cost. (MSVC branch is x86-only today: compiler barrier
  // + TSO.)
  static int64_t flag_load_acquire(const volatile int64_t* p) {
#if defined(_MSC_VER)
    const int64_t v = *p;
    _ReadWriteBarrier();
    return v;
#else
    return __atomic_load_n(const_cast<const int64_t*>(p), __ATOMIC_ACQUIRE);
#endif
  }

  static void flag_store_release(volatile int64_t* p, int64_t v) {
#if defined(_MSC_VER)
    _ReadWriteBarrier();
    *p = v;
#else
    __atomic_store_n(const_cast<int64_t*>(p), v, __ATOMIC_RELEASE);
#endif
  }

  CpuMoeExecutor(int num_threads_, int num_layers_, int num_experts_, int top_k_,
                 int hidden_size, int inter_size, int max_tokens, int activation_id,
                 int apply_router_weight_on_input, int weight_format,
                 uintptr_t gate_up_ptr, uintptr_t down_ptr, uintptr_t gate_up_scale_ptr,
                 uintptr_t gate_up_global_ptr, uintptr_t down_scale_ptr,
                 uintptr_t down_global_ptr, uintptr_t gate_up_bias_ptr,
                 uintptr_t down_bias_ptr, uintptr_t nowag_bank_table_ptr,
                 uintptr_t nowag_codebook_ptr, double swiglu_alpha_,
                 double swiglu_limit_, bool nowag_round_input_,
                 bool nowag_round_middle_, bool nowag_preapply_down_norm_,
                 bool nowag_weight_middle_, int nowag_group_size, int nowag_down_start_lane_,
                 int ds_input_group_, int ds_middle_group_, bool ds_weight_middle_,
                 std::vector<int> core_ids_, std::vector<int> gguf_types,
                 std::vector<int64_t> gguf_slots)
      : num_threads(num_threads_ > 0 ? num_threads_ : 1),
        num_layers(num_layers_),
        num_experts(num_experts_),
        top_k(top_k_),
        H(hidden_size),
        I(inter_size),
        act(activation_id),
        apply_on_input(apply_router_weight_on_input),
        fmt(weight_format),
        gate_up_tbl(reinterpret_cast<const uint64_t*>(gate_up_ptr)),
        down_tbl(reinterpret_cast<const uint64_t*>(down_ptr)),
        gu_scale_tbl(reinterpret_cast<const uint64_t*>(gate_up_scale_ptr)),
        gu_global_tbl(reinterpret_cast<const uint64_t*>(gate_up_global_ptr)),
        dn_scale_tbl(reinterpret_cast<const uint64_t*>(down_scale_ptr)),
        dn_global_tbl(reinterpret_cast<const uint64_t*>(down_global_ptr)),
        gu_bias_tbl(reinterpret_cast<const uint64_t*>(gate_up_bias_ptr)),
        dn_bias_tbl(reinterpret_cast<const uint64_t*>(down_bias_ptr)),
        nowag_bank_table(reinterpret_cast<const uint64_t*>(nowag_bank_table_ptr)),
        nowag_codebook(reinterpret_cast<const bf16_t*>(nowag_codebook_ptr)),
        nowag_math{nowag_round_input_, nowag_round_middle_,
                   nowag_preapply_down_norm_,
                   apply_router_weight_on_input != 0, nowag_weight_middle_},
        nowag_down_start_lane(nowag_down_start_lane_),
        swiglu_alpha(static_cast<float>(swiglu_alpha_)),
        swiglu_limit(static_cast<float>(swiglu_limit_)),
        core_ids(std::move(core_ids_)) {
    ds_input_group = ds_input_group_;
    ds_middle_group = ds_middle_group_;
    ds_weight_middle = ds_weight_middle_;
    DotChoice c = select_dot();
    dot = c.fn;
    nvdot = select_nvdot();
    dsdot = select_dsdot();
    mxgemv = select_mxgemv();
    nowag_scale = select_nowag_scale();
    if (weight_format == WF_GGUF) {
      if (gguf_types.size() != 2 * (size_t)num_layers || gguf_slots.size() != 2 * (size_t)num_layers)
        throw std::invalid_argument("gguf CPU MoE needs a (gate_up, down) type and slot size per layer");
      for (int l = 0; l < num_layers; ++l) {
        gg_gu.push_back(ggml_kernel(gguf_types[2 * l], H, "gate_up"));
        gg_dn.push_back(ggml_kernel(gguf_types[2 * l + 1], I, "down"));
        gg_gu_slot.push_back(gguf_slots[2 * l]);
        gg_dn_slot.push_back(gguf_slots[2 * l + 1]);
        gg_x_bytes = std::max(gg_x_bytes, gg_gu.back().act_row_bytes);
        gg_g_bytes = std::max(gg_g_bytes, gg_dn.back().act_row_bytes);
      }
      gg_x.assign(static_cast<size_t>(max_tokens) * gg_x_bytes, 0);
      gg_g.assign(static_cast<size_t>(max_tokens) * top_k * gg_g_bytes, 0);
    }
    if (weight_format == WF_NOWAG) {
      if (!nowag_bank_table || !nowag_codebook)
        throw std::runtime_error("NoWAG CPU MoE requires bank pointers and a codebook");
      nowag_gemv = select_nowag_gemv(nowag_group_size);
      // The AVX2 kernel's 16-byte codeword load reads past the last entry.
      nowag_codebook_padded.assign(
          nowag_codebook, nowag_codebook + ((size_t)1 << NOWAG_ASSIGNMENT_BITS) * nowag_group_size);
      nowag_codebook_padded.resize(nowag_codebook_padded.size() + NOWAG_CODEBOOK_SLACK);
      nowag_codebook = nowag_codebook_padded.data();
      nowag_gu_words = nowag_assignment_words(H, nowag_group_size);
      nowag_dn_words = nowag_assignment_words(I + nowag_down_start_lane, nowag_group_size);
    }
    isa = c.name;
    // nvfp4 (AVX-VNNI only): W4A8 int8 decode when the CPU supports it.
    nvi8dot = select_nvi8dot();
    use_vnni = (weight_format == WF_NVFP4) && (nvi8dot != nullptr);
#if CPU_MOE_X86
    nv_multi_avx2 = (weight_format == WF_NVFP4) && !use_vnni && nvdot == dot_nvfp4_avx2;
#endif
    expert_slot.assign(static_cast<size_t>(num_experts > 0 ? num_experts : 0), -1);
    const size_t routes = static_cast<size_t>(max_tokens) * top_k;
    grp_expert.reserve(routes);
    grp_start.reserve(routes + 1);
    grp_member.reserve(routes);
    active_routes.reserve(routes);
    active_tokens.reserve(max_tokens);
    grp_cursor.reserve(routes);
    const char* vnni_tag =
        cpu_has_avx512vnni() ? "+avx512vnni(nvfp4-w4a8)" : "+vnni(nvfp4-w4a8)";
    isa_str = weight_format == WF_GGUF ? std::string(ggml_cpu()->name) + "(ggml-cpu)"
                                       : std::string(c.name) + (use_vnni ? vnni_tag : "");
    isa = isa_str.c_str();
    for (int i = 0; i < 16; ++i) e2m1_lut[i] = kE2M1[i];
    for (int i = 0; i < 256; ++i) e4m3_lut[i] = e4m3_decode((uint8_t)i);
    // e8m0 (mxfp4 block scale) = 2^(s-127); the GPU GEMV clamps s to [0,254].
    for (int i = 0; i < 256; ++i) e8m0_lut[i] = std::ldexp(1.0f, std::min(i, 254) - 127);
    g_scratch.assign(static_cast<size_t>(max_tokens) * top_k * I, 0);
    if (fmt == WF_NOWAG) {
      const size_t nr = static_cast<size_t>(max_tokens) * top_k * H;
      nowag_gate_x_scratch.assign(nr, 0);
      nowag_up_x_scratch.assign(nr, 0);
      if (nowag_math.round_input)
        xq_scratch.assign(static_cast<size_t>(max_tokens) * H, 0);
    }
    // Row-major fp4 (nvfp4/ds_fp4) pre-deinterleaves activations to fp32 even/odd.
    needs_di = (fmt == WF_NVFP4 || fmt == WF_DSFP4);
    if (needs_di) {
      if (fmt == WF_DSFP4) xq_scratch.assign(static_cast<size_t>(max_tokens) * H, 0);
      xe_scratch.assign(static_cast<size_t>(max_tokens) * (H / 2), 0);
      xo_scratch.assign(static_cast<size_t>(max_tokens) * (H / 2), 0);
      ge_scratch.assign(static_cast<size_t>(max_tokens) * top_k * (I / 2), 0);
      go_scratch.assign(static_cast<size_t>(max_tokens) * top_k * (I / 2), 0);
      if (use_vnni) {
        xi8_scratch.assign(static_cast<size_t>(max_tokens) * H, 0);
        xas_scratch.assign(static_cast<size_t>(max_tokens) * (H / 16), 0);
        gi8_scratch.assign(static_cast<size_t>(max_tokens) * top_k * I, 0);
        gas_scratch.assign(static_cast<size_t>(max_tokens) * top_k * (I / 16), 0);
      }
    }
    for (int t = 0; t < num_threads; ++t)
      workers.emplace_back([this, t] { worker_loop(t); });
  }

  br_ggml_row_kernel ggml_kernel(int type, int k, const char* role) {
    br_ggml_row_kernel out{};
    const int rc = ggml_cpu()->row_kernel(type, k, &out);
    const std::string name = ggml_cpu()->type_name(type);
    if (rc == BR_GGML_NO_KERNEL) throw std::invalid_argument("ggml-cpu has no dot product for " + name + " experts");
    if (rc != BR_GGML_OK)
      throw std::invalid_argument("CPU MoE " + name + " " + role + " rows of " + std::to_string(k) +
                                  " values are not whole blocks");
    return out;
  }

  // gguf: one bf16 activation row converted to a row kernel's input type
  static void ggml_from_bf16(const br_ggml_row_kernel& k, const bf16_t* x, int n, uint8_t* out) {
    thread_local std::vector<float> f;
    f.resize(n);
    for (int i = 0; i < n; ++i) f[i] = bf16_to_f32(x[i]);
    k.from_float(f.data(), out, n);
  }

  // Quantize the pre-deinterleaved fp32 even/odd activations to per-16-block int8 in the
  // [even(8),odd(8)] layout the VNNI dot expects. Done once per token/route (amortized over
  // every output row), so a scalar pass is fine relative to the GEMV.
  void quant_i8_pg16(const float* xe, const float* xo, int K, int8_t* asi8, float* asb) {
    const int nb = K / 16;
    for (int b = 0; b < nb; ++b) {
      const float* xeb = xe + (size_t)b * 8;
      const float* xob = xo + (size_t)b * 8;
      float amax = 0.0f;
      for (int j = 0; j < 8; ++j)
        amax = std::max(amax, std::max(std::fabs(xeb[j]), std::fabs(xob[j])));
      const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
      asb[b] = s;
      const float inv = 1.0f / s;
      int8_t* ae = asi8 + (size_t)b * 16;
      for (int j = 0; j < 8; ++j) {
        int qe = (int)std::lround(xeb[j] * inv), qo = (int)std::lround(xob[j] * inv);
        ae[j] = (int8_t)std::max(-127, std::min(127, qe));
        ae[8 + j] = (int8_t)std::max(-127, std::min(127, qo));
      }
    }
  }

  // gate_up output row `row` (in [0, 2I)) dotted with activation over K = H. ``e`` is
  // the layer-local expert row (0..num_experts); the layer bases (already resolved
  // once per task/pass by the caller via tbl_at) pick the layer's own tensors.
  // bf16 uses the interleaved bf16 row; nvfp4 uses the pre-split fp32 even/odd halves
  // (or, with AVX-VNNI, the per-16-block int8 activations).
  inline float gemm1_dot(const bf16_t* gate_up_l, const uint8_t* gu_packed_l,
                         const uint8_t* gu_scale_l, const uint16_t* gu_global_l, int e, int row,
                         const bf16_t* x, const float* xe, const float* xo, const int8_t* xi8,
                         const float* xas) {
    if (fmt == WF_BF16) {
      const bf16_t* w = gate_up_l + ((size_t)e * (2 * I) + row) * H;
      return dot(w, x, H);
    }
    const size_t r = (size_t)e * (2 * I) + row;
    if (use_vnni)
      return nvi8dot(gu_packed_l + r * (size_t)(H / 2), gu_scale_l + r * (size_t)(H / 16),
                     fp16_to_f32(gu_global_l[r]), xi8, H, e4m3_lut, xas);
    return nvdot(gu_packed_l + r * (size_t)(H / 2), gu_scale_l + r * (size_t)(H / 16),
                 fp16_to_f32(gu_global_l[r]), xe, xo, H, e2m1_lut, e4m3_lut);
  }

  // down output row `row` (in [0, H)) dotted with the intermediate over K = I. Same
  // layer-local-base convention as gemm1_dot.
  inline float gemm2_dot(const bf16_t* down_l, const uint8_t* dn_packed_l,
                         const uint8_t* dn_scale_l, const uint16_t* dn_global_l, int e, int row,
                         const bf16_t* g, const float* ge, const float* go, const int8_t* gi8,
                         const float* gas) {
    if (fmt == WF_BF16) {
      const bf16_t* w = down_l + ((size_t)e * H + row) * I;
      return dot(w, g, I);
    }
    const size_t r = (size_t)e * H + row;
    if (use_vnni)
      return nvi8dot(dn_packed_l + r * (size_t)(I / 2), dn_scale_l + r * (size_t)(I / 16),
                     fp16_to_f32(dn_global_l[r]), gi8, I, e4m3_lut, gas);
    return nvdot(dn_packed_l + r * (size_t)(I / 2), dn_scale_l + r * (size_t)(I / 16),
                 fp16_to_f32(dn_global_l[r]), ge, go, I, e2m1_lut, e4m3_lut);
  }

  void pin_self(int tid) {
#if CPU_MOE_HAS_AFFINITY
    if (core_ids.empty()) return;
    const int cpu = core_ids[tid % static_cast<int>(core_ids.size())];
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void)tid;
#endif
  }

  ~CpuMoeExecutor() {
    coord_stop.store(true);
    if (coord_thread.joinable()) coord_thread.join();
    {
      std::lock_guard<std::mutex> lk(task_mtx);
      stop = true;
    }
    task_cv.notify_all();
    for (auto& th : workers)
      if (th.joinable()) th.join();
    for (MoeTask* t : owned_tasks) delete t;
  }

  uintptr_t create_task(int layer_id, int num_tokens, uintptr_t x_ptr,
                        uintptr_t ids_ptr, uintptr_t w_ptr, uintptr_t y_ptr) {
    MoeTask* t = new MoeTask{this,
                             layer_id,
                             num_tokens,
                             reinterpret_cast<const bf16_t*>(x_ptr),
                             reinterpret_cast<const int32_t*>(ids_ptr),
                             reinterpret_cast<const float*>(w_ptr),
                             reinterpret_cast<bf16_t*>(y_ptr)};
    owned_tasks.push_back(t);
    return reinterpret_cast<uintptr_t>(t);
  }

  const char* isa_name() const { return isa; }
  // Host data copied beside the model's shared banks: the padded NoWAG codebook.
  size_t host_shared_bytes() const { return nowag_codebook_padded.size() * sizeof(bf16_t); }

  inline NowagLayerBanks nowag_layer_banks(int layer_id) const {
    const uint64_t* row = nowag_bank_table + (size_t)layer_id * NW_NUM_BANKS;
    return {
        reinterpret_cast<const uint32_t*>(row[NW_GATE_ASSIGN]),
        reinterpret_cast<const bf16_t*>(row[NW_GATE_INPUT_NORM]),
        reinterpret_cast<const bf16_t*>(row[NW_GATE_OUTPUT_NORM]),
        reinterpret_cast<const uint32_t*>(row[NW_UP_ASSIGN]),
        reinterpret_cast<const bf16_t*>(row[NW_UP_INPUT_NORM]),
        reinterpret_cast<const bf16_t*>(row[NW_UP_OUTPUT_NORM]),
        reinterpret_cast<const uint32_t*>(row[NW_DOWN_ASSIGN]),
        reinterpret_cast<const bf16_t*>(row[NW_DOWN_INPUT_NORM]),
        reinterpret_cast<const bf16_t*>(row[NW_DOWN_OUTPUT_NORM]),
        reinterpret_cast<const bf16_t*>(row[NW_GATE_BIAS]),
        reinterpret_cast<const bf16_t*>(row[NW_UP_BIAS]),
        reinterpret_cast<const bf16_t*>(row[NW_DOWN_BIAS]),
    };
  }

  void barrier(int& local_sense) {
    local_sense ^= 1;
    if (bar_count.fetch_add(1) + 1 == num_threads) {
      bar_count.store(0);
      bar_sense.store(local_sense);
    } else {
      while (bar_sense.load() != local_sense) {
#if CPU_MOE_X86
        _mm_pause();
#endif
      }
    }
  }

  void do_pass1(const MoeTask* t, int64_t p) {
    if (grouped) {
      switch (fmt) {
        case WF_NOWAG: do_pass1_grouped<WF_NOWAG>(t, p); break;
        case WF_MXFP4: do_pass1_grouped<WF_MXFP4>(t, p); break;
        case WF_DSFP4: do_pass1_grouped<WF_DSFP4>(t, p); break;
        case WF_GGUF: do_pass1_grouped<WF_GGUF>(t, p); break;
        default: do_pass1_grouped<WF_NVFP4>(t, p); break;
      }
      return;
    }
    if (fmt == WF_NOWAG) {
      do_pass1_nowag(t, p);
      return;
    }
    if (fmt == WF_MXFP4) {
      do_pass1_mxfp4(t, p);
      return;
    }
    if (fmt == WF_DSFP4) {
      do_pass1_dsfp4(t, p);
      return;
    }
    if (fmt == WF_GGUF) {
      do_pass1_gguf(t, p);
      return;
    }
    const int64_t ib = p % n_iblk;
    const int r = active_routes[p / n_iblk];
    const int tok = r / top_k;
    const int e = t->ids[r];
    // Resolve this task's layer base once; row indexing below is layer-local (e).
    const bf16_t* gate_up_l = reinterpret_cast<const bf16_t*>(tbl_at(gate_up_tbl, t->layer_id));
    const uint8_t* gu_packed_l = reinterpret_cast<const uint8_t*>(tbl_at(gate_up_tbl, t->layer_id));
    const uint8_t* gu_scale_l = reinterpret_cast<const uint8_t*>(tbl_at(gu_scale_tbl, t->layer_id));
    const uint16_t* gu_global_l =
        reinterpret_cast<const uint16_t*>(tbl_at(gu_global_tbl, t->layer_id));
    const bf16_t* x_row = t->x + (size_t)tok * H;
    const float* xe = needs_di ? xe_scratch.data() + (size_t)tok * (H / 2) : nullptr;
    const float* xo = needs_di ? xo_scratch.data() + (size_t)tok * (H / 2) : nullptr;
    const int8_t* xi8 = use_vnni ? xi8_scratch.data() + (size_t)tok * H : nullptr;
    const float* xas = use_vnni ? xas_scratch.data() + (size_t)tok * (H / 16) : nullptr;
    bf16_t* g_row = g_scratch.data() + (size_t)r * I;
    const int i0 = static_cast<int>(ib) * IBLK;
    const int i1 = std::min(I, i0 + IBLK);
    for (int i = i0; i < i1; ++i)
      g_row[i] = finish_gate_up<WF_NVFP4>(t, r, i,
          gemm1_dot(gate_up_l, gu_packed_l, gu_scale_l, gu_global_l, e, i,
                    x_row, xe, xo, xi8, xas),
          gemm1_dot(gate_up_l, gu_packed_l, gu_scale_l, gu_global_l, e, I + i,
                    x_row, xe, xo, xi8, xas));
  }

  void do_pass2(const MoeTask* t, int64_t p) {
    if (grouped) {
      switch (fmt) {
        case WF_NOWAG: do_pass2_grouped<WF_NOWAG>(t, p); break;
        case WF_MXFP4: do_pass2_grouped<WF_MXFP4>(t, p); break;
        case WF_DSFP4: do_pass2_grouped<WF_DSFP4>(t, p); break;
        case WF_GGUF: do_pass2_grouped<WF_GGUF>(t, p); break;
        default: do_pass2_grouped<WF_NVFP4>(t, p); break;
      }
      return;
    }
    if (fmt == WF_NOWAG) {
      do_pass2_nowag(t, p);
      return;
    }
    if (fmt == WF_MXFP4) {
      do_pass2_mxfp4(t, p);
      return;
    }
    if (fmt == WF_DSFP4) {
      do_pass2_dsfp4(t, p);
      return;
    }
    if (fmt == WF_GGUF) {
      do_pass2_gguf(t, p);
      return;
    }
    const int64_t hb = p % n_hblk;
    const auto [tok, first, end] = active_tokens[p / n_hblk];
    const int h0 = static_cast<int>(hb) * HBLK;
    const int h1 = std::min(H, h0 + HBLK);
    // Resolve this task's layer base once; row indexing below is layer-local (e).
    const bf16_t* down_l = reinterpret_cast<const bf16_t*>(tbl_at(down_tbl, t->layer_id));
    const uint8_t* dn_packed_l = reinterpret_cast<const uint8_t*>(tbl_at(down_tbl, t->layer_id));
    const uint8_t* dn_scale_l = reinterpret_cast<const uint8_t*>(tbl_at(dn_scale_tbl, t->layer_id));
    const uint16_t* dn_global_l =
        reinterpret_cast<const uint16_t*>(tbl_at(dn_global_tbl, t->layer_id));
    bf16_t* y_row = static_cast<bf16_t*>(t->y) + (size_t)tok * H;
    for (int h = h0; h < h1; ++h) {
      float acc = 0.0f;
      for (int j = first; j < end; ++j) {
        const size_t gr = active_routes[j];
        const int e = t->ids[gr];
        const bf16_t* g_row = g_scratch.data() + gr * I;
        const float* ge = needs_di ? ge_scratch.data() + gr * (I / 2) : nullptr;
        const float* go = needs_di ? go_scratch.data() + gr * (I / 2) : nullptr;
        const int8_t* gi8 = use_vnni ? gi8_scratch.data() + gr * I : nullptr;
        const float* gas = use_vnni ? gas_scratch.data() + gr * (I / 16) : nullptr;
        acc += finish_down<WF_NVFP4>(t, gr, h, gemm2_dot(
            down_l, dn_packed_l, dn_scale_l, dn_global_l, e, h, g_row, ge, go, gi8, gas));
      }
      y_row[h] = f32_to_bf16(acc);
    }
  }

  // gguf: one (token, route, iblk) of gate_up rows, each a ggml-cpu vec_dot of this layer's type.
  void do_pass1_gguf(const MoeTask* t, int64_t p) {
    const int64_t ib = p % n_iblk;
    const int r = active_routes[p / n_iblk];
    const int tok = r / top_k;
    const int e = t->ids[r];
    const br_ggml_row_kernel& k = gg_gu[t->layer_id];
    const uint8_t* w = reinterpret_cast<const uint8_t*>(tbl_at(gate_up_tbl, t->layer_id))
        + (size_t)e * gg_gu_slot[t->layer_id];
    const uint8_t* xq = gg_x.data() + (size_t)tok * gg_x_bytes;
    bf16_t* g_row = g_scratch.data() + (size_t)r * I;
    const int i0 = static_cast<int>(ib) * IBLK;
    const int i1 = std::min(I, i0 + IBLK);
    for (int i = i0; i < i1; ++i) {
      float gate, up;
      k.vec_dot(H, &gate, 0, w + (size_t)i * k.row_bytes, 0, xq, 0, 1);
      k.vec_dot(H, &up, 0, w + (size_t)(I + i) * k.row_bytes, 0, xq, 0, 1);
      g_row[i] = finish_gate_up<WF_GGUF>(t, r, i, gate, up);
    }
  }

  // gguf: one (token, hblk) of down rows summed over the token's routes.
  void do_pass2_gguf(const MoeTask* t, int64_t p) {
    const int64_t hb = p % n_hblk;
    const auto [tok, first, end] = active_tokens[p / n_hblk];
    const int h0 = static_cast<int>(hb) * HBLK;
    const int h1 = std::min(H, h0 + HBLK);
    const br_ggml_row_kernel& k = gg_dn[t->layer_id];
    const uint8_t* down_l = reinterpret_cast<const uint8_t*>(tbl_at(down_tbl, t->layer_id));
    bf16_t* y_row = static_cast<bf16_t*>(t->y) + (size_t)tok * H;
    for (int h = h0; h < h1; ++h) {
      float acc = 0.0f;
      for (int j = first; j < end; ++j) {
        const int r = active_routes[j];
        const int e = t->ids[r];
        float v;
        k.vec_dot(I, &v, 0, down_l + (size_t)e * gg_dn_slot[t->layer_id] + (size_t)h * k.row_bytes, 0,
                  gg_g.data() + r * gg_g_bytes, 0, 1);
        acc += finish_down<WF_GGUF>(t, r, h, v);
      }
      y_row[h] = f32_to_bf16(acc);
    }
  }

  // --------------------------- expert groups ------------------------------
  void select_routes(const MoeTask* t) {
    active_routes.clear();
    active_tokens.clear();
    const size_t row_bytes = H * (fmt == WF_DSFP4 ? sizeof(float) : sizeof(bf16_t));
    for (int tok = 0; tok < t->num_tokens; ++tok) {
      const int first = active_routes.size();
      for (int k = 0; k < top_k; ++k) {
        const int r = tok * top_k + k;
        if (t->ids[r] >= 0 && t->ids[r] < num_experts) active_routes.push_back(r);
      }
      const int end = active_routes.size();
      if (first != end)
        active_tokens.push_back({tok, first, end});
      else
        std::memset(static_cast<char*>(t->y) + tok * row_bytes, 0, row_bytes);
    }
  }

  void build_groups(const MoeTask* t) {
    grouped = false;
    if (active_tokens.size() < 2) return;
    grp_expert.clear();
    grp_start.assign(1, 0);
    for (int r : active_routes) {
      const int e = t->ids[r];
      int& slot = expert_slot[e];
      if (slot < 0) {
        slot = grp_expert.size();
        grp_expert.push_back(e);
        grp_start.push_back(0);
      }
      ++grp_start[slot + 1];
    }
    grouped = grp_expert.size() < active_routes.size();
    if (grouped) {
      for (size_t g = 0; g < grp_expert.size(); ++g) grp_start[g + 1] += grp_start[g];
      grp_member.resize(active_routes.size());
      grp_cursor.assign(grp_start.begin(), grp_start.end() - 1);
      for (int r : active_routes) grp_member[grp_cursor[expert_slot[t->ids[r]]]++] = r;
    }
    for (int e : grp_expert) expert_slot[e] = -1;
  }

  template <WFmt Format>
  inline bf16_t finish_gate_up(const MoeTask* t, int r, int i, float gate, float up) {
    const int e = t->ids[r];
    if (Format == WF_NOWAG) {
      const auto banks = nowag_layer_banks(t->layer_id);
      const size_t ei = (size_t)e * I + i;
      const float weight = apply_on_input ? t->w[r] : 1.0f;
      gate = gate * bf16_to_f32(banks.gate_output_norm[ei]) * weight;
      up = up * bf16_to_f32(banks.up_output_norm[ei]) * weight;
      if (banks.gate_bias) {
        gate += bf16_to_f32(banks.gate_bias[ei]);
        up += bf16_to_f32(banks.up_bias[ei]);
      }
    } else if (Format == WF_MXFP4) {
      const auto bias = reinterpret_cast<const bf16_t*>(tbl_at(gu_bias_tbl, t->layer_id));
      gate += bf16_to_f32(bias[(size_t)e * 2 * I + 2 * i]);
      up += bf16_to_f32(bias[(size_t)e * 2 * I + 2 * i + 1]);
    } else if (Format != WF_DSFP4) {
      const float weight = apply_on_input ? t->w[r] : 1.0f;
      gate *= weight;
      up *= weight;
    }
    if (Format == WF_NOWAG || Format == WF_DSFP4) {
      gate = bf16_to_f32(f32_to_bf16(gate));
      up = bf16_to_f32(f32_to_bf16(up));
    }
    const bool oai = act == ACT_SWIGLUOAI || Format == WF_MXFP4;
    // Every activation clips before it is applied (GLM's clipped SiLU too); +inf is no
    // clip, and ds_fp4 also reads a limit <= 0 as none.
    if (Format != WF_DSFP4 || swiglu_limit > 0.0f) {
      if (gate > swiglu_limit) gate = swiglu_limit;
      if (up > swiglu_limit) up = swiglu_limit;
      else if (up < -swiglu_limit) up = -swiglu_limit;
    }
    const float value = oai ? gate / (1.0f + std::exp(-gate * swiglu_alpha)) * (up + 1.0f)
                            : act_apply(act, gate) * up;
    const bf16_t middle = f32_to_bf16(
        ((Format == WF_NOWAG && nowag_math.weight_middle) || (Format == WF_DSFP4 && ds_weight_middle)
             ? t->w[r] : 1.0f) * value);
    if (Format != WF_NOWAG || !nowag_math.preapply_down_norm) return middle;
    const auto banks = nowag_layer_banks(t->layer_id);
    return f32_to_bf16(bf16_to_f32(middle) *
                        bf16_to_f32(banks.down_input_norm[(size_t)e * I + i]));
  }

  template <WFmt Format>
  __attribute__((always_inline)) inline float finish_down(const MoeTask* t, int r, int h, float value) {
    const int e = t->ids[r];
    if (Format == WF_NOWAG) {
      const auto banks = nowag_layer_banks(t->layer_id);
      const size_t eh = (size_t)e * H + h;
      value = bf16_to_f32(f32_to_bf16(value * bf16_to_f32(banks.down_output_norm[eh]) +
                                     (banks.down_bias ? bf16_to_f32(banks.down_bias[eh]) : 0.0f)));
    } else if (Format == WF_MXFP4) {
      const auto bias = reinterpret_cast<const bf16_t*>(tbl_at(dn_bias_tbl, t->layer_id));
      value += bf16_to_f32(bias[(size_t)e * H + h]);
    }
    const bool input_weighted = (Format == WF_BF16 || Format == WF_NVFP4 || Format == WF_GGUF || Format == WF_NOWAG)
        && apply_on_input;
    const float weight = input_weighted || (Format == WF_NOWAG && nowag_math.weight_middle)
        || (Format == WF_DSFP4 && ds_weight_middle) ? 1.0f : t->w[r];
    return Format == WF_DSFP4 ? bf16_to_f32(f32_to_bf16(value * weight)) : value * weight;
  }

  void packed_rows(const MoeTask* t, bool down, size_t row, int n,
                    const bf16_t* const* x, const float* const* xe, const float* const* xo,
                    const int8_t* const* xi8, const float* const* xas, float* out) {
    const int K = down ? I : H;
    const auto packed = reinterpret_cast<const uint8_t*>(tbl_at(down ? down_tbl : gate_up_tbl, t->layer_id));
    const uint8_t* pk = packed + row * (size_t)(fmt == WF_BF16 ? K * 2 : K / 2);
    const uint8_t* sc = needs_di ? reinterpret_cast<const uint8_t*>(
        tbl_at(down ? dn_scale_tbl : gu_scale_tbl, t->layer_id)) + row * (K / (fmt == WF_NVFP4 ? 16 : 32)) : nullptr;
    const float glob = fmt == WF_NVFP4 ? fp16_to_f32(reinterpret_cast<const uint16_t*>(
        tbl_at(down ? dn_global_tbl : gu_global_tbl, t->layer_id))[row]) : 1.0f;
    int m = 0;
#if CPU_MOE_X86
    if (fmt == WF_NVFP4 && nv_multi_avx2) {
      // Decode each weight block once for the whole tile; each out[m] is unchanged.
      static void (*const multi[])(const uint8_t*, const uint8_t*, float, const float* const*,
                                   const float* const*, int, const float*, const float*, float*) = {
          nullptr, dot_nvfp4_avx2_multi<1>, dot_nvfp4_avx2_multi<2>, dot_nvfp4_avx2_multi<3>,
          dot_nvfp4_avx2_multi<4>, dot_nvfp4_avx2_multi<5>, dot_nvfp4_avx2_multi<6>,
          dot_nvfp4_avx2_multi<7>, dot_nvfp4_avx2_multi<8>};
      static_assert(sizeof(multi) / sizeof(multi[0]) == kGroupTile + 1);
      multi[n](pk, sc, glob, xe, xo, K, e2m1_lut, e4m3_lut, out);
      return;
    }
    for (; m + 2 <= n; m += 2) {
      if (fmt == WF_BF16 && dot == dot_avx2)
        dot_avx2_multi<2>(reinterpret_cast<const bf16_t*>(pk), x + m, K, out + m);
      else if (fmt == WF_DSFP4 && dsdot == dot_dsfp4_avx2)
        dot_dsfp4_avx2_multi<2>(pk, sc, xe + m, xo + m, K, e2m1_lut, e8m0_lut, out + m);
      else break;
    }
#endif
    for (; m < n; ++m) {
      if (fmt == WF_BF16) out[m] = dot(reinterpret_cast<const bf16_t*>(pk), x[m], K);
      else if (fmt == WF_DSFP4) out[m] = dsdot(pk, sc, xe[m], xo[m], K, e2m1_lut, e8m0_lut);
      else out[m] = use_vnni ? nvi8dot(pk, sc, glob, xi8[m], K, e4m3_lut, xas[m])
                             : nvdot(pk, sc, glob, xe[m], xo[m], K, e2m1_lut, e4m3_lut);
    }
  }

  template <WFmt Format>
  void transposed_rows(float* out, int stride, int n, const uint8_t* packed,
                         const uint8_t* scale, const bf16_t* const* x, int K, int N,
                         int n0, int n1, int words = 0, int lane = 0) {
    int m = 0;
#if CPU_MOE_X86
    for (; m + 2 <= n; m += 2) {
      if (Format == WF_MXFP4 && mxgemv == mxfp4_gemv_avx2)
        mxfp4_gemv_avx2_multi<2>(out + m * stride, stride, packed + n0, scale + n0,
                                  x + m, K / 2, N, n1 - n0, e2m1_lut, e8m0_lut);
      else if (Format == WF_NOWAG && nowag_gemv == nowag_gemv_avx2<4>)
        nowag_gemv_avx2_multi<4, 2>(out + m * stride, stride, reinterpret_cast<const uint32_t*>(packed),
                                     x + m, nowag_codebook, K, N, words, n0, n1, lane);
      else if (Format == WF_NOWAG && nowag_gemv == nowag_gemv_avx2<6>)
        nowag_gemv_avx2_multi<6, 2>(out + m * stride, stride, reinterpret_cast<const uint32_t*>(packed),
                                     x + m, nowag_codebook, K, N, words, n0, n1, lane);
      else break;
    }
#endif
    for (; m < n; ++m) {
      if (Format == WF_MXFP4)
        mxgemv(out + m * stride, packed + n0, scale + n0, x[m], K / 2, N,
                 n1 - n0, e2m1_lut, e8m0_lut);
      else nowag_gemv(out + m * stride, reinterpret_cast<const uint32_t*>(packed), x[m],
                        nowag_codebook, K, N, words, n0, n1, lane);
    }
  }

  template <WFmt Format, bool Down>
  void group_projection(const MoeTask* t, int group, int first, int n, int n0, int n1,
                          float* out, float* up = nullptr) {
    const int e = grp_expert[group], K = Down ? I : H, stride = Down ? HBLK : IBLK;
    const bf16_t* x[kGroupTile];
    const float* xe[kGroupTile];
    const float* xo[kGroupTile];
    const int8_t* xi8[kGroupTile];
    const float* xas[kGroupTile];
    for (int m = 0; m < n; ++m) {
      const size_t r = grp_member[first + m], tok = r / top_k, source = Down ? r : tok;
      x[m] = Down ? g_scratch.data() + r * I : t->x + tok * H;
      xe[m] = needs_di ? (Down ? ge_scratch.data() : xe_scratch.data()) + source * (K / 2) : nullptr;
      xo[m] = needs_di ? (Down ? go_scratch.data() : xo_scratch.data()) + source * (K / 2) : nullptr;
      xi8[m] = use_vnni ? (Down ? gi8_scratch.data() : xi8_scratch.data()) + source * K : nullptr;
      xas[m] = use_vnni ? (Down ? gas_scratch.data() : xas_scratch.data()) + source * (K / 16) : nullptr;
    }
    if (Format == WF_MXFP4) {
      const int N = Down ? H : 2 * I;
      const auto packed = reinterpret_cast<const uint8_t*>(tbl_at(Down ? down_tbl : gate_up_tbl, t->layer_id))
          + (size_t)e * (K / 2) * N;
      const auto scale = reinterpret_cast<const uint8_t*>(tbl_at(Down ? dn_scale_tbl : gu_scale_tbl, t->layer_id))
          + (size_t)e * (K / 32) * N;
      if (Down) transposed_rows<Format>(out, stride, n, packed, scale, x, K, N, n0, n1);
      else {
        float gu[kGroupTile][2 * IBLK];
        transposed_rows<Format>(&gu[0][0], 2 * IBLK, n, packed, scale, x, K, N, 2 * n0, 2 * n1);
        for (int m = 0; m < n; ++m)
          for (int i = 0; i < n1 - n0; ++i) {
            out[m * stride + i] = gu[m][2 * i];
            up[m * stride + i] = gu[m][2 * i + 1];
          }
      }
      return;
    }
    if (Format == WF_GGUF) {
      // each packed row is read once and dotted against every member's quantized input
      const br_ggml_row_kernel& k = Down ? gg_dn[t->layer_id] : gg_gu[t->layer_id];
      const uint8_t* w = reinterpret_cast<const uint8_t*>(tbl_at(Down ? down_tbl : gate_up_tbl, t->layer_id))
          + (size_t)e * (Down ? gg_dn_slot : gg_gu_slot)[t->layer_id];
      const uint8_t* xq[kGroupTile];
      for (int m = 0; m < n; ++m) {
        const size_t r = grp_member[first + m];
        xq[m] = Down ? gg_g.data() + r * gg_g_bytes : gg_x.data() + (r / top_k) * gg_x_bytes;
      }
      for (int i = n0; i < n1; ++i) {
        const uint8_t* row = w + (size_t)i * k.row_bytes;
        for (int m = 0; m < n; ++m) k.vec_dot(K, out + m * stride + i - n0, 0, row, 0, xq[m], 0, 1);
        if (!Down) {
          row = w + (size_t)(I + i) * k.row_bytes;
          for (int m = 0; m < n; ++m) k.vec_dot(K, up + m * stride + i - n0, 0, row, 0, xq[m], 0, 1);
        }
      }
      return;
    }
    if (Format == WF_NOWAG) {
      const auto banks = nowag_layer_banks(t->layer_id);
      const int N = Down ? H : I, words = Down ? nowag_dn_words : nowag_gu_words;
      const auto packed = (Down ? banks.down_assignments : banks.gate_assignments) + (size_t)e * words * N;
      if (!Down)
        for (int m = 0; m < n; ++m) x[m] = nowag_gate_x_scratch.data() + (size_t)grp_member[first + m] * H;
      transposed_rows<Format>(out, stride, n, reinterpret_cast<const uint8_t*>(packed), nullptr, x,
                         K, N, n0, n1, words, Down ? nowag_down_start_lane : 0);
      if (!Down) {
        for (int m = 0; m < n; ++m) x[m] = nowag_up_x_scratch.data() + (size_t)grp_member[first + m] * H;
        transposed_rows<Format>(up, stride, n, reinterpret_cast<const uint8_t*>(banks.up_assignments + (size_t)e * words * N),
                           nullptr, x, K, N, n0, n1, words);
      }
      return;
    }
    float values[kGroupTile];
    for (int i = n0; i < n1; ++i) {
      const size_t row = (size_t)e * (Down ? H : 2 * I) + i;
      packed_rows(t, Down, row, n, x, xe, xo, xi8, xas, values);
      for (int m = 0; m < n; ++m) out[m * stride + i - n0] = values[m];
      if (!Down) {
        packed_rows(t, false, row + I, n, x, xe, xo, xi8, xas, values);
        for (int m = 0; m < n; ++m) up[m * stride + i - n0] = values[m];
      }
    }
  }

  template <WFmt Format>
  void do_pass1_grouped(const MoeTask* t, int64_t p) {
    const int group = p / n_iblk, i0 = (p % n_iblk) * IBLK, i1 = std::min(I, i0 + IBLK);
    float gate[kGroupTile][IBLK], up[kGroupTile][IBLK];
    for (int first = grp_start[group]; first < grp_start[group + 1]; first += kGroupTile) {
      const int n = std::min(kGroupTile, grp_start[group + 1] - first);
      group_projection<Format, false>(t, group, first, n, i0, i1, &gate[0][0], &up[0][0]);
      for (int m = 0; m < n; ++m) {
        const int r = grp_member[first + m];
        for (int i = i0; i < i1; ++i)
          g_scratch[(size_t)r * I + i] = finish_gate_up<Format>(t, r, i, gate[m][i - i0], up[m][i - i0]);
      }
    }
  }

  template <WFmt Format>
  void do_pass2_grouped(const MoeTask* t, int64_t p) {
    const int h0 = p * HBLK, h1 = std::min(H, h0 + HBLK);
    // Keep the route-order reduction without a batch-sized stack allocation.
    thread_local std::vector<float> vals;
    vals.resize(static_cast<size_t>(t->num_tokens) * top_k * HBLK);
    float part[kGroupTile][HBLK];
    for (int g = 0; g < static_cast<int>(grp_expert.size()); ++g) {
      for (int first = grp_start[g]; first < grp_start[g + 1]; first += kGroupTile) {
        const int n = std::min(kGroupTile, grp_start[g + 1] - first);
        group_projection<Format, true>(t, g, first, n, h0, h1, &part[0][0]);
        for (int m = 0; m < n; ++m)
          std::copy_n(part[m], h1 - h0, vals.data() + static_cast<size_t>(grp_member[first + m]) * HBLK);
      }
    }
    for (auto [tok, first, end] : active_tokens)
      for (int h = h0; h < h1; ++h) {
        float sum = 0.0f;
        for (int j = first; j < end; ++j) {
          const int r = active_routes[j];
          sum += finish_down<Format>(t, r, h, vals[static_cast<size_t>(r) * HBLK + h - h0]);
        }
        if (Format == WF_DSFP4)  // the fp32 route sum, as do_pass2_dsfp4
          static_cast<float*>(t->y)[(size_t)tok * H + h] = sum;
        else
          static_cast<bf16_t*>(t->y)[(size_t)tok * H + h] = f32_to_bf16(sum);
      }
  }

  // ------------------------------- NoWAG -----------------------------------
  // The caller resolves model rules into this compact math strategy. The hot
  // path depends only on tensor shapes, D6/B12 data, and those strategy fields.

  void prep_nowag_input(const MoeTask* t, int64_t r) {
    const int tok = static_cast<int>(r / top_k);
    const int e = t->ids[r];
    const NowagLayerBanks banks = nowag_layer_banks(t->layer_id);
    const bf16_t* x = t->x + (size_t)tok * H;
    if (nowag_math.round_input && !input_prequant)
      x = xq_scratch.data() + (size_t)tok * H;
    nowag_scale(
        x, banks.gate_input_norm + (size_t)e * H,
        nowag_gate_x_scratch.data() + (size_t)r * H, H);
    nowag_scale(
        x, banks.up_input_norm + (size_t)e * H,
        nowag_up_x_scratch.data() + (size_t)r * H, H);
  }

  void do_pass1_nowag(const MoeTask* t, int64_t p) {
    const int64_t ib = p % n_iblk;
    const int r = active_routes[p / n_iblk];
    const int e = t->ids[r];
    const NowagLayerBanks banks = nowag_layer_banks(t->layer_id);
    const int i0 = static_cast<int>(ib) * IBLK;
    const int i1 = std::min(I, i0 + IBLK);
    const uint32_t* gate_assign = banks.gate_assignments +
        (size_t)e * nowag_gu_words * I;
    const uint32_t* up_assign = banks.up_assignments +
        (size_t)e * nowag_gu_words * I;
    const bf16_t* gx = nowag_gate_x_scratch.data() + (size_t)r * H;
    const bf16_t* ux = nowag_up_x_scratch.data() + (size_t)r * H;
    float gate[IBLK], up[IBLK];
    nowag_gemv(gate, gate_assign, gx, nowag_codebook,
               H, I, nowag_gu_words, i0, i1, 0);
    nowag_gemv(up, up_assign, ux, nowag_codebook,
               H, I, nowag_gu_words, i0, i1, 0);
    bf16_t* g_row = g_scratch.data() + (size_t)r * I;
    for (int i = i0; i < i1; ++i)
      g_row[i] = finish_gate_up<WF_NOWAG>(t, r, i, gate[i - i0], up[i - i0]);
  }

  void prep_nowag_middle(const MoeTask* t, int64_t r) {
    const int e = t->ids[r];
    const NowagLayerBanks banks = nowag_layer_banks(t->layer_id);
    bf16_t* g = g_scratch.data() + (size_t)r * I;
    if (nowag_math.round_middle)
      fp8_roundtrip_bf16(g, g, I, 128);
    nowag_scale(g, banks.down_input_norm + (size_t)e * I, g, I);
  }

  void do_pass2_nowag(const MoeTask* t, int64_t p) {
    const int64_t hb = p % n_hblk;
    const auto [tok, first, end] = active_tokens[p / n_hblk];
    const int h0 = static_cast<int>(hb) * HBLK;
    const int h1 = std::min(H, h0 + HBLK);
    const NowagLayerBanks banks = nowag_layer_banks(t->layer_id);
    float sum[HBLK];
    for (int h = h0; h < h1; ++h) sum[h - h0] = 0.0f;
    for (int j = first; j < end; ++j) {
      const int r = active_routes[j];
      const int e = t->ids[r];
      const uint32_t* down_assign = banks.down_assignments +
          (size_t)e * nowag_dn_words * H;
      const bf16_t* g = g_scratch.data() + r * I;
      float part[HBLK];
      nowag_gemv(part, down_assign, g, nowag_codebook,
                 I, H, nowag_dn_words, h0, h1, nowag_down_start_lane);
      for (int h = h0; h < h1; ++h)
        sum[h - h0] += finish_down<WF_NOWAG>(t, r, h, part[h - h0]);
    }
    bf16_t* y = static_cast<bf16_t*>(t->y) + (size_t)tok * H;
    for (int h = h0; h < h1; ++h)
      y[h] = f32_to_bf16(sum[h - h0]);
  }

  // ----------------------------- mxfp4 (gpt-oss) -----------------------------
  // Transposed split-K layout (N innermost), so the GEMV streams K and accumulates
  // a contiguous block of N output columns -> cache-line-efficient, no repack, no
  // extra host memory. Pass 1 fuses gate_up + clamped-swiglu(+bias); pass 2 fuses
  // down(+bias) * router-weight, summed over the token's routes.
  //
  // Dequant: w = E2M1[code] * 2^(e8m0_scale - 127); two codes per byte (low nibble
  // first), one e8m0 scale per 32 contiguous K. Matches kernel/triton/mxfp4_moe.py.

  void do_pass1_mxfp4(const MoeTask* t, int64_t p) {
    const int64_t ib = p % n_iblk;
    const int r = active_routes[p / n_iblk];
    const int tok = r / top_k;
    const int e = t->ids[r];
    // Resolve this task's layer base once; row indexing below is layer-local (e).
    const uint8_t* gu_packed_l = reinterpret_cast<const uint8_t*>(tbl_at(gate_up_tbl, t->layer_id));
    const uint8_t* gu_scale_l = reinterpret_cast<const uint8_t*>(tbl_at(gu_scale_tbl, t->layer_id));
    const int N2 = 2 * I;            // gate_up output width (gate/up interleaved)
    const int Hh = H / 2;            // packed-K rows
    const int i0 = static_cast<int>(ib) * IBLK;
    const int i1 = std::min(I, i0 + IBLK);
    const int nunit = i1 - i0;       // intermediate units owned by this tile
    const int col0 = 2 * i0;         // first gate_up column
    const int ncol = 2 * nunit;      // gate_up columns owned by this tile
    const bf16_t* x_row = t->x + (size_t)tok * H;
    const uint8_t* blk_e = gu_packed_l + (size_t)e * Hh * N2;
    const uint8_t* scl_e = gu_scale_l + (size_t)e * (size_t)(H / 32) * N2;
    float gu[2 * IBLK];
    mxgemv(gu, blk_e + col0, scl_e + col0, x_row, Hh, N2, ncol, e2m1_lut, e8m0_lut);
    bf16_t* g_row = g_scratch.data() + (size_t)r * I;
    for (int j = 0; j < nunit; ++j)
      g_row[i0 + j] = finish_gate_up<WF_MXFP4>(t, r, i0 + j, gu[2 * j], gu[2 * j + 1]);
  }

  void do_pass2_mxfp4(const MoeTask* t, int64_t p) {
    const int64_t hb = p % n_hblk;
    const auto [tok, first, end] = active_tokens[p / n_hblk];
    const int Ih = I / 2;            // packed-K rows
    const int h0 = static_cast<int>(hb) * HBLK;
    const int h1 = std::min(H, h0 + HBLK);
    const int nh = h1 - h0;
    // Resolve this task's layer base once; row indexing below is layer-local (e).
    const uint8_t* dn_packed_l = reinterpret_cast<const uint8_t*>(tbl_at(down_tbl, t->layer_id));
    const uint8_t* dn_scale_l = reinterpret_cast<const uint8_t*>(tbl_at(dn_scale_tbl, t->layer_id));
    float acc[HBLK];
    for (int c = 0; c < nh; ++c) acc[c] = 0.0f;
    for (int j = first; j < end; ++j) {
      const int r = active_routes[j];
      const int e = t->ids[r];
      const bf16_t* g_row = g_scratch.data() + (size_t)r * I;
      const uint8_t* blk_e = dn_packed_l + (size_t)e * Ih * H;
      const uint8_t* scl_e = dn_scale_l + (size_t)e * (size_t)(I / 32) * H;
      float part[HBLK];
      mxgemv(part, blk_e + h0, scl_e + h0, g_row, Ih, H, nh, e2m1_lut, e8m0_lut);
      for (int c = 0; c < nh; ++c)
        acc[c] += finish_down<WF_MXFP4>(t, r, h0 + c, part[c]);
    }
    bf16_t* y_row = static_cast<bf16_t*>(t->y) + (size_t)tok * H;
    for (int c = 0; c < nh; ++c) y_row[h0 + c] = f32_to_bf16(acc[c]);
  }

  // ----------------------------- ds_fp4 (DSV4) -------------------------------
  // Row-major e2m1 + e8m0/32 (no global); silu-swiglu with clamp; FP8-roundtripped
  // activations (x once in submit -> xq_scratch; the intermediate g in a dedicated
  // round-trip phase between the two passes). The router weight scales the down input
  // (ds_weight_middle, folded into the SwiGLU output before its bf16 cast) or the output.

  void do_pass1_dsfp4(const MoeTask* t, int64_t p) {
    const int64_t ib = p % n_iblk;
    const int r = active_routes[p / n_iblk];
    const int tok = r / top_k;
    const int e = t->ids[r];
    // Resolve this task's layer base once; row indexing below is layer-local (e).
    const uint8_t* gu_packed_l = reinterpret_cast<const uint8_t*>(tbl_at(gate_up_tbl, t->layer_id));
    const uint8_t* gu_scale_l = reinterpret_cast<const uint8_t*>(tbl_at(gu_scale_tbl, t->layer_id));
    const int N2 = 2 * I, Hh = H / 2, Hs = H / 32;
    // fp8-roundtripped input, pre-deinterleaved to fp32 even/odd halves.
    const float* xe = xe_scratch.data() + (size_t)tok * (H / 2);
    const float* xo = xo_scratch.data() + (size_t)tok * (H / 2);
    const uint8_t* gp = gu_packed_l + (size_t)e * N2 * Hh;
    const uint8_t* gs = gu_scale_l + (size_t)e * N2 * Hs;
    bf16_t* g_row = g_scratch.data() + (size_t)r * I;
    const int i0 = static_cast<int>(ib) * IBLK;
    const int i1 = std::min(I, i0 + IBLK);
    for (int i = i0; i < i1; ++i)
      g_row[i] = finish_gate_up<WF_DSFP4>(t, r, i,
          dsdot(gp + (size_t)i * Hh, gs + (size_t)i * Hs, xe, xo, H, e2m1_lut, e8m0_lut),
          dsdot(gp + (size_t)(I + i) * Hh, gs + (size_t)(I + i) * Hs,
                  xe, xo, H, e2m1_lut, e8m0_lut));
  }

  // Prepare one intermediate row (token,route) for the down GEMV: ds_fp4 first FP8
  // round-trips it (DSV4 act_quant), then both formats deinterleave to fp32 even/odd
  // (reused across every down output row).
  void prep_g_row(const MoeTask* t, int64_t r) {
    bf16_t* g = g_scratch.data() + (size_t)r * I;
    if (fmt == WF_NOWAG) {
      prep_nowag_middle(t, r);
      return;
    }
    if (fmt == WF_GGUF) {
      ggml_from_bf16(gg_dn[t->layer_id], g, I, gg_g.data() + (size_t)r * gg_g_bytes);
      return;
    }
    if (fmt == WF_DSFP4) fp8_roundtrip_bf16(g, g, I, ds_middle_group);
    float* ge = ge_scratch.data() + (size_t)r * (I / 2);
    float* go = go_scratch.data() + (size_t)r * (I / 2);
    deinterleave_bf16_f32(g, ge, go, I);
    if (use_vnni)
      quant_i8_pg16(ge, go, I, gi8_scratch.data() + (size_t)r * I,
                    gas_scratch.data() + (size_t)r * (I / 16));
  }

  void do_pass2_dsfp4(const MoeTask* t, int64_t p) {
    const int64_t hb = p % n_hblk;
    const auto [tok, first, end] = active_tokens[p / n_hblk];
    const int Ih = I / 2, Is = I / 32;
    const int h0 = static_cast<int>(hb) * HBLK;
    const int h1 = std::min(H, h0 + HBLK);
    // Resolve this task's layer base once; row indexing below is layer-local (e).
    const uint8_t* dn_packed_l = reinterpret_cast<const uint8_t*>(tbl_at(down_tbl, t->layer_id));
    const uint8_t* dn_scale_l = reinterpret_cast<const uint8_t*>(tbl_at(dn_scale_tbl, t->layer_id));
    float* y_row = static_cast<float*>(t->y) + (size_t)tok * H;
    for (int h = h0; h < h1; ++h) {
      float acc = 0.0f;
      for (int j = first; j < end; ++j) {
        const int r = active_routes[j];
        const int e = t->ids[r];
        const float* ge = ge_scratch.data() + (size_t)r * (I / 2);
        const float* go = go_scratch.data() + (size_t)r * (I / 2);
        const uint8_t* dp = dn_packed_l + (size_t)e * (size_t)H * Ih + (size_t)h * Ih;
        const uint8_t* ds = dn_scale_l + (size_t)e * (size_t)H * Is + (size_t)h * Is;
        // The reference rounds each route's weighted down output to bf16 before the
        // fp32 sum over routes (down [T, top_k, H] bf16 -> .sum(dim=1)).
        acc += finish_down<WF_DSFP4>(t, r, h, dsdot(dp, ds, ge, go, I, e2m1_lut, e8m0_lut));
      }
      y_row[h] = acc;
    }
  }

  void run_task_body(const MoeTask* t) {
    int local_sense = 0;
    if (input_prep_total) {
      for (;;) {
        int64_t r = input_prep_next.fetch_add(1, std::memory_order_relaxed);
        if (r >= input_prep_total) break;
        prep_nowag_input(t, active_routes[r]);
      }
      barrier(local_sense);
    }
    for (;;) {
      int64_t p = p1_next.fetch_add(1, std::memory_order_relaxed);
      if (p >= p1_total) break;
      do_pass1(t, p);
    }
    barrier(local_sense);
    // Row-major fp4: prepare the intermediate rows (per token,route) before the down
    // GEMV -- ds_fp4 FP8 round-trips (DSV4 act_quant), both deinterleave to fp32; gguf
    // converts to the down kernel's input type. Needs all of pass1 done (a full row spans
    // every iblk).
    if (needs_di || fmt == WF_GGUF ||
        (fmt == WF_NOWAG && !nowag_math.preapply_down_norm)) {
      for (;;) {
        int64_t r = prt_next.fetch_add(1, std::memory_order_relaxed);
        if (r >= prt_total) break;
        prep_g_row(t, active_routes[r]);
      }
      barrier(local_sense);
    }
    for (;;) {
      int64_t p = p2_next.fetch_add(1, std::memory_order_relaxed);
      if (p >= p2_total) break;
      do_pass2(t, p);
    }
  }

  // Polls done() until it holds or kSpinWindow has passed since `since`; returns done().
  template <class Done>
  static bool spin_until(Done done, std::chrono::steady_clock::time_point since) {
    for (unsigned polls = 1; !done(); ++polls) {
      cpu_relax();
      if ((polls & 1023u) == 0 && std::chrono::steady_clock::now() - since > kSpinWindow)
        return false;
    }
    return true;
  }

  // Tasks arrive once per MoE layer, sub-ms apart. Spinning skips a futex wakeup per worker per
  // layer; parking after kSpinWindow keeps an idle server off the CPU.
  void worker_loop(int tid) {
    pin_self(tid);
    uint64_t my_gen = 0;
    auto last_active = std::chrono::steady_clock::now();
    for (;;) {
      uint64_t gen = submitted.load(std::memory_order_acquire);
      if (gen == my_gen && spin_wait.load(std::memory_order_relaxed)) {
        spin_until([&] {
          gen = submitted.load(std::memory_order_acquire);
          return gen != my_gen || stop.load(std::memory_order_relaxed);
        }, last_active);
        if (stop.load(std::memory_order_relaxed)) return;
      }
      if (gen == my_gen) {
        std::unique_lock<std::mutex> lk(task_mtx);
        task_cv.wait(lk, [&] { return stop.load() || cur_gen != my_gen; });
        if (stop.load()) return;
        gen = cur_gen;
      }
      // submit() writes cur_task before the release store to `submitted`.
      my_gen = gen;
      MoeTask* t = cur_task;
      run_task_body(t);
      last_active = std::chrono::steady_clock::now();
      if (done_count.fetch_add(1) + 1 == num_threads) {
        completed.store(my_gen, std::memory_order_release);
        {
          std::lock_guard<std::mutex> lk(sync_mtx);
        }
        sync_cv.notify_all();
      }
    }
  }

  void submit(MoeTask* t) {
    select_routes(t);
    if (active_routes.empty()) return;
    build_groups(t);
    n_iblk = (I + IBLK - 1) / IBLK;
    n_hblk = (H + HBLK - 1) / HBLK;
    // Grow the per-token intermediate scratch if a larger batch shows up than the
    // construction-time hint (CUDA-graph capture warms the largest bs first, so
    // this happens at most once, before any capture, while the pool is idle).
    const size_t need = static_cast<size_t>(t->num_tokens) * top_k * I;
    if (need > g_scratch.size()) g_scratch.resize(need);
    if (fmt == WF_NOWAG) {
      const size_t nx = static_cast<size_t>(t->num_tokens) * top_k * H;
      if (nx > nowag_gate_x_scratch.size()) {
        nowag_gate_x_scratch.resize(nx);
        nowag_up_x_scratch.resize(nx);
      }
    }
    input_prep_total = fmt == WF_NOWAG ? active_routes.size() : 0;
    p1_total = (grouped ? grp_expert.size() : active_routes.size()) * n_iblk;
    p2_total = (grouped ? 1 : active_tokens.size()) * n_hblk;
    prt_total = (needs_di || fmt == WF_GGUF ||
                 (fmt == WF_NOWAG && !nowag_math.preapply_down_norm))
        ? active_routes.size() : 0;
    input_prep_next.store(0, std::memory_order_relaxed);
    p1_next.store(0, std::memory_order_relaxed);
    p2_next.store(0, std::memory_order_relaxed);
    prt_next.store(0, std::memory_order_relaxed);
    done_count.store(0, std::memory_order_relaxed);
    bar_count.store(0, std::memory_order_relaxed);
    bar_sense.store(0, std::memory_order_relaxed);
    // ds_fp4: FP8 round-trip the per-token input once, up front (single-threaded;
    // tiny for decode, and done before the workers are woken below).
    if (needs_di) {
      const size_t xn = static_cast<size_t>(t->num_tokens) * H;
      if (xn / 2 > xe_scratch.size()) {
        xe_scratch.resize(xn / 2);
        xo_scratch.resize(xn / 2);
        ge_scratch.resize(static_cast<size_t>(t->num_tokens) * top_k * (I / 2));
        go_scratch.resize(static_cast<size_t>(t->num_tokens) * top_k * (I / 2));
        if (use_vnni) {
          xi8_scratch.resize(xn);
          xas_scratch.resize(xn / 16);
          gi8_scratch.resize(static_cast<size_t>(t->num_tokens) * top_k * I);
          gas_scratch.resize(static_cast<size_t>(t->num_tokens) * top_k * (I / 16));
        }
      }
      const bool ds = (fmt == WF_DSFP4) && !input_prequant;
      if (ds && xn > xq_scratch.size()) xq_scratch.resize(xn);
      for (auto [tok, first, end] : active_tokens) {
        const bf16_t* src = t->x + (size_t)tok * H;
        if (ds) {  // DSV4 FP8-round-trips the input before the gate_up GEMV
          bf16_t* xq = xq_scratch.data() + (size_t)tok * H;
          fp8_roundtrip_bf16(src, xq, H, ds_input_group);
          src = xq;
        }
        float* xe = xe_scratch.data() + (size_t)tok * (H / 2);
        float* xo = xo_scratch.data() + (size_t)tok * (H / 2);
        deinterleave_bf16_f32(src, xe, xo, H);
        if (use_vnni)
          quant_i8_pg16(xe, xo, H, xi8_scratch.data() + (size_t)tok * H,
                        xas_scratch.data() + (size_t)tok * (H / 16));
      }
    }
    // gguf: convert each token's input to this layer's gate_up kernel input type once.
    if (fmt == WF_GGUF) {
      if (static_cast<size_t>(t->num_tokens) * gg_x_bytes > gg_x.size()) {
        gg_x.resize(static_cast<size_t>(t->num_tokens) * gg_x_bytes);
        gg_g.resize(static_cast<size_t>(t->num_tokens) * top_k * gg_g_bytes);
      }
      for (auto [tok, first, end] : active_tokens)
        ggml_from_bf16(gg_gu[t->layer_id], t->x + (size_t)tok * H, H, gg_x.data() + (size_t)tok * gg_x_bytes);
    }
    // Apply the rule-selected input round-trip on CPU when the caller did not
    // already perform it before D2H.
    if (fmt == WF_NOWAG && nowag_math.round_input && !input_prequant) {
      const size_t xn = static_cast<size_t>(t->num_tokens) * H;
      if (xn > xq_scratch.size()) xq_scratch.resize(xn);
      for (auto [tok, first, end] : active_tokens)
        fp8_roundtrip_bf16(t->x + (size_t)tok * H,
                           xq_scratch.data() + (size_t)tok * H, H, 128);
    }
    {
      std::lock_guard<std::mutex> lk(task_mtx);
      cur_task = t;
      ++cur_gen;
      submitted.store(cur_gen, std::memory_order_release);
    }
    task_cv.notify_all();
  }

  // Only a coordinator on its own core may spin: host-func callbacks and eager calls share
  // cores with the workers.
  void sync(bool spin = false) {
    const uint64_t target = submitted.load(std::memory_order_acquire);
    if (spin && spin_until([&] { return completed.load(std::memory_order_acquire) >= target; },
                           std::chrono::steady_clock::now()))
      return;
    std::unique_lock<std::mutex> lk(sync_mtx);
    sync_cv.wait(lk, [&] { return completed.load(std::memory_order_acquire) >= target; });
  }

  void submit_with_cuda_stream(uintptr_t stream, uintptr_t task) {
    cudaLaunchHostFunc(reinterpret_cast<cudaStream_t>(stream), &CpuMoeExecutor::submit_cb,
                       reinterpret_cast<void*>(task));
  }

  void sync_with_cuda_stream(uintptr_t stream, uintptr_t task) {
    cudaLaunchHostFunc(reinterpret_cast<cudaStream_t>(stream), &CpuMoeExecutor::sync_cb,
                       reinterpret_cast<void*>(task));
  }

  // Register a (layer, batch-size) slot's task so the coordinator can dispatch it on a
  // flag bump.
  void register_flag_task(int slot, uintptr_t task) {
    std::lock_guard<std::mutex> lk(flag_task_mtx);
    if (static_cast<int>(flag_task.size()) <= slot) flag_task.resize(slot + 1, nullptr);
    flag_task[slot] = reinterpret_cast<MoeTask*>(task);
  }

  int64_t flag_served_count(int slot) const {
    return (slot >= 0 && slot < static_cast<int>(flag_served.size())) ? flag_served[slot] : 0;
  }

  // Start the busy-poll coordinator over the mapped-pinned flag arrays. ``pin_core`` >= 0
  // pins the coordinator to that logical CPU (the worker auto-sizing reserves it), so its
  // polling never migrates onto / contends with a GEMV worker's core.
  void start_flag_coordinator(uintptr_t ready_ptr, uintptr_t done_ptr, int num_slots,
                              int pin_core) {
    ready_flags = reinterpret_cast<volatile int64_t*>(ready_ptr);
    done_flags = reinterpret_cast<volatile int64_t*>(done_ptr);
    coord_num_slots = num_slots;
    {
      std::lock_guard<std::mutex> lk(flag_task_mtx);
      if (static_cast<int>(flag_task.size()) < num_slots) flag_task.resize(num_slots, nullptr);
    }
    flag_served.assign(num_slots, 0);
    coord_stop.store(false);
    coord_pinned = CPU_MOE_HAS_AFFINITY && pin_core >= 0;
    coord_thread = std::thread([this, pin_core] {
#if CPU_MOE_HAS_AFFINITY
      if (pin_core >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(pin_core, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
      }
#endif
      coordinator_loop();
    });
  }

  void coordinator_loop() {
    // Idle backoff (edge-device friendliness): spin hot only while decode traffic is
    // flowing, with a TIME-based hot window (an iteration count varies 2-6x with slot
    // count and pause cost, so some configs dozed every token). 50 ms since the last
    // flag comfortably covers intra- and inter-token gaps -- including host-func-only
    // stretches (prefill bursts, --moe-cpu-layers subsets) -- so steady decode never
    // sleeps and keeps the ~us-level wakeup. Past it, i.e. the engine is actually idle,
    // escalate to timed sleeps capped at 2 ms: a dozing coordinator costs <0.1% of a
    // core instead of 100%, and the only price is a <=2 ms discovery delay on the FIRST
    // MoE layer after an idle period (irrelevant next to prefill). The clock is sampled
    // every 1024 empty polls (~0.1-1 ms) to keep the hot loop cheap.
    using coord_clock = std::chrono::steady_clock;
    constexpr auto kHotWindow = std::chrono::milliseconds(50);
    constexpr int64_t kSleepCapUs = 2000;
    auto last_active = coord_clock::now();
    unsigned empty_polls = 0;  // unsigned: the hot-phase ++ must not overflow into UB
    int64_t sleep_us = 100;
    bool dozing = false;
    while (!coord_stop.load(std::memory_order_relaxed)) {
      bool any = false;
      for (int L = 0; L < coord_num_slots; ++L) {
        // Binary handshake (memop-compatible: the GPU-side WAIT compares against an
        // immediate baked at graph capture, so the protocol resets per step instead of
        // counting). Acquire: everything the GPU made visible before setting ready --
        // the D2H input copies -- is visible to the worker pool after this read.
        if (flag_load_acquire(&ready_flags[L]) != 0) {
          flag_store_release(&ready_flags[L], 0);  // consume this step's doorbell
          MoeTask* t;
          {
            std::lock_guard<std::mutex> lk(flag_task_mtx);
            t = (L < static_cast<int>(flag_task.size())) ? flag_task[L] : nullptr;
          }
          if (t != nullptr) {
            submit(t);
            sync(coord_pinned && spin_wait.load(std::memory_order_relaxed));
          }
          // Release: the workers' y stores are visible before the GPU sees done.
          flag_store_release(&done_flags[L], 1);
          if (L < static_cast<int>(flag_served.size())) ++flag_served[L];
          any = true;
        }
      }
      if (any) {
        last_active = coord_clock::now();
        empty_polls = 0;
        sleep_us = 100;
        dozing = false;
        continue;
      }
      // Hot phase: pause-spin, consulting the clock only every 1024 empty polls (the
      // amortization must gate the CLOCK, not the sleep -- gating the sleep decision
      // let 1023/1024 idle iterations hot-scan all slots, ~20% of a core at 992 slots).
      // Doze phase: sleep on EVERY iteration until traffic returns; one wake-up scan
      // (~0.5 us) per 2 ms sleep is ~0.03% duty.
      if (!dozing) {
        if ((++empty_polls & 1023u) != 0 ||
            coord_clock::now() - last_active < kHotWindow) {
#if CPU_MOE_X86
          _mm_pause();
#endif
          continue;
        }
        dozing = true;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
      sleep_us = std::min<int64_t>(sleep_us * 2, kSleepCapUs);
    }
    // Teardown: release any in-flight (or future) spin-wait immediately so a replay
    // caught mid-shutdown exits its sync kernel now instead of owning the watchdog
    // stall. Runs before the destructor's join() returns, while the flag arrays are
    // still alive on the Python side.
    for (int L = 0; L < coord_num_slots; ++L) {
      flag_store_release(&done_flags[L], INT64_MAX);
    }
  }

  // Eager (non-graph) path: run one task to completion on the pool.
  void run_task(uintptr_t task) {
    MoeTask* t = reinterpret_cast<MoeTask*>(task);
    submit(t);
    sync();
  }

  static void CUDART_CB submit_cb(void* ud) {
    MoeTask* t = reinterpret_cast<MoeTask*>(ud);
    t->exec->submit(t);
  }
  static void CUDART_CB sync_cb(void* ud) {
    MoeTask* t = reinterpret_cast<MoeTask*>(ud);
    t->exec->sync();
  }
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace py = pybind11;
  // 4 = 3 (fp32 routed+shared sum for ds_fp4) + set_spin_wait, which CpuMoeExecutor calls at startup.
  // 5 = 4 + host_shared_bytes, likewise called at startup.
  // 6 = 5 + typed GGUF banks, slot strides and set_ggml_cpu.
  m.attr("executor_interface_version") = 6;
  py::class_<CpuMoeExecutor>(m, "CpuMoeExecutor")
      .def(py::init<int, int, int, int, int, int, int, int, int, int, uintptr_t, uintptr_t,
                    uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t,
                    uintptr_t, uintptr_t, double, double, bool, bool, bool, bool, int, int,
                    int, int, bool, std::vector<int>, std::vector<int>, std::vector<int64_t>>(),
           py::arg("num_threads"), py::arg("num_layers"), py::arg("num_experts"),
           py::arg("top_k"), py::arg("hidden_size"), py::arg("inter_size"),
           py::arg("max_tokens"), py::arg("activation_id"),
           py::arg("apply_router_weight_on_input"), py::arg("weight_format"),
           py::arg("gate_up_ptr"), py::arg("down_ptr"), py::arg("gate_up_scale_ptr"),
           py::arg("gate_up_global_ptr"), py::arg("down_scale_ptr"),
           py::arg("down_global_ptr"), py::arg("gate_up_bias_ptr"),
           py::arg("down_bias_ptr"), py::arg("nowag_bank_table_ptr") = 0,
           py::arg("nowag_codebook_ptr") = 0, py::arg("swiglu_alpha") = 1.702,
           py::arg("swiglu_limit") = std::numeric_limits<double>::infinity(),
           py::arg("nowag_round_input") = false, py::arg("nowag_round_middle") = false,
           py::arg("nowag_preapply_down_norm") = false, py::arg("nowag_weight_middle") = false,
           py::arg("nowag_group_size") = 0, py::arg("nowag_down_start_lane") = 0,
           py::arg("ds_input_group") = 128, py::arg("ds_middle_group") = 128,
           py::arg("ds_weight_middle") = false,
           py::arg("core_ids") = std::vector<int>{},
           py::arg("gguf_types") = std::vector<int>{}, py::arg("gguf_slots") = std::vector<int64_t>{})
      .def("create_task", &CpuMoeExecutor::create_task, py::arg("layer_id"),
           py::arg("num_tokens"), py::arg("x_ptr"), py::arg("ids_ptr"), py::arg("w_ptr"),
           py::arg("y_ptr"))
      .def("submit_with_cuda_stream", &CpuMoeExecutor::submit_with_cuda_stream,
           py::arg("stream"), py::arg("task"), py::call_guard<py::gil_scoped_release>())
      .def("sync_with_cuda_stream", &CpuMoeExecutor::sync_with_cuda_stream,
           py::arg("stream"), py::arg("task"), py::call_guard<py::gil_scoped_release>())
      .def("run_task", &CpuMoeExecutor::run_task, py::arg("task"),
           py::call_guard<py::gil_scoped_release>())
      .def("register_flag_task", &CpuMoeExecutor::register_flag_task,
           py::arg("slot"), py::arg("task"))
      .def("flag_served_count", &CpuMoeExecutor::flag_served_count, py::arg("slot"))
      .def("start_flag_coordinator", &CpuMoeExecutor::start_flag_coordinator,
           py::arg("ready_ptr"), py::arg("done_ptr"), py::arg("num_slots"),
           py::arg("pin_core"))
      .def("set_input_prequant",
           [](CpuMoeExecutor& e, bool v) { e.input_prequant = v; },
           py::arg("value"))
      .def("isa_name", &CpuMoeExecutor::isa_name)
      .def("host_shared_bytes", &CpuMoeExecutor::host_shared_bytes)
      .def("set_spin_wait",
           [](CpuMoeExecutor& e, bool v) { e.spin_wait.store(v, std::memory_order_relaxed); },
           py::arg("enabled"));
  m.def("set_ggml_cpu", &set_ggml_cpu, py::arg("api"));
  m.def("memops_probe", &cumemops_probe, py::arg("stream"), py::arg("scratch_addr"));
  m.def("memop_submit", &cumemop_submit, py::arg("stream"), py::arg("done_addr"),
        py::arg("ready_addr"), py::arg("slot"));
  m.def("memop_sync", &cumemop_sync, py::arg("stream"), py::arg("done_addr"),
        py::arg("slot"));
  // ABI capability marker: the highest ActKind this build implements in the
  // GENERIC epilogue. CpuMoeExecutor.__init__ probes it before requesting an act
  // id the epilogue must handle -- a prebuilt .so from before ACT_SWIGLUOAI
  // accepts id 3 without error and silently computes the wrong activation
  // (act_apply falls through to gelu_tanh); the probe turns a stale extension
  // into a loud rebuild instruction instead of wrong model outputs.
  m.def("max_generic_act_id", []() { return static_cast<int>(ACT_SWIGLUOAI); });
  // ABI capability marker used before model/bank load. A stale extension has no
  // marker and Python treats it as the pre-NoWAG maximum (WF_GGUF).
  m.def("max_weight_format_id", []() { return static_cast<int>(WF_NOWAG); });
  // ABI capability marker: the generic epilogue applies swiglu_limit to every
  // activation. Older builds accept the limit but apply it there only to
  // ACT_SWIGLUOAI, so Python requires this marker for any other clipped act.
  m.attr("generic_act_limit") = true;
}
