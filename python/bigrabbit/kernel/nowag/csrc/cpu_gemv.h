#pragma once

// ---------------------------------- NoWAG ----------------------------------
// D4/B12 and D6/B12 assignments stay in runtime [word, output] order. Eight
// 12-bit ids span three words, so AVX2 decodes eight output rows at once. Each
// input row is widened per call to fp32 groups of 8 lanes, zero past D and
// outside [0, K), so every row needs one 16-byte codeword load and one FMA per
// group; Zen3 gathers were the bottleneck. That load reads up to
// NOWAG_CODEBOOK_SLACK bf16 past the last codeword, so AVX2 callers pass a
// codebook with that much readable slack.
constexpr int NOWAG_ASSIGNMENT_BITS = 12;
constexpr int NOWAG_IDS_PER_BLOCK = 8;
constexpr int NOWAG_WORDS_PER_BLOCK = 3;
constexpr int NOWAG_ACCUMULATORS = 4;
constexpr int NOWAG_CODEBOOK_SLACK = 8;
constexpr uint32_t NOWAG_ID_MASK = (1u << NOWAG_ASSIGNMENT_BITS) - 1;

inline int nowag_num_groups(int K, int D) {
  return (K + D - 1) / D;
}

inline int nowag_assignment_words(int K, int D) {
  return (nowag_num_groups(K, D) * NOWAG_ASSIGNMENT_BITS + 31) / 32;
}

using nowag_gemv_fn = void (*)(float*, const uint32_t*, const bf16_t*,
                               const bf16_t*, int, int, int, int, int, int);
using nowag_scale_fn = void (*)(const bf16_t*, const bf16_t*, bf16_t*, int);

inline uint32_t nowag_decode_id(const uint32_t* assignments, int W, int N,
                                int group, int output) {
  const int bit = group * NOWAG_ASSIGNMENT_BITS;
  const int word = bit >> 5;
  const int shift = bit & 31;
  uint64_t packed = assignments[(size_t)word * N + output];
  if (shift + NOWAG_ASSIGNMENT_BITS > 32 && word + 1 < W)
    packed |= (uint64_t)assignments[(size_t)(word + 1) * N + output] << 32;
  return static_cast<uint32_t>((packed >> shift) & NOWAG_ID_MASK);
}

template <int D>
void nowag_gemv_scalar(float* out, const uint32_t* assignments,
                       const bf16_t* x, const bf16_t* codebook, int K,
                       int N, int W, int n0, int n1, int start_lane) {
  const int groups = nowag_num_groups(K + start_lane, D);
  for (int n = n0; n < n1; ++n) {
    float acc[NOWAG_ACCUMULATORS] = {};
    for (int g = 0; g < groups; ++g) {
      const bf16_t* cb = codebook + (size_t)nowag_decode_id(
          assignments, W, N, g, n) * D;
      const int k0 = g * D - start_lane;
      const int lanes = std::min(D, K - k0);
      for (int d = std::max(0, -k0); d < lanes; ++d)
        acc[(k0 + d) & (NOWAG_ACCUMULATORS - 1)] +=
            bf16_to_f32(x[k0 + d]) * bf16_to_f32(cb[d]);
    }
    out[n - n0] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
  }
}

void nowag_scale_bf16_scalar(const bf16_t* x, const bf16_t* scale,
                             bf16_t* out, int K) {
  for (int k = 0; k < K; ++k)
    out[k] = f32_to_bf16(bf16_to_f32(x[k]) * bf16_to_f32(scale[k]));
}

#if CPU_MOE_X86
template <int D>
__attribute__((target("avx2,fma")))
static inline void nowag_widen_groups(float* wide, const bf16_t* x, int K,
                                      int groups, int start_lane) {
  const __m256i keep = _mm256_setr_epi32(-1, -1, -1, -1, D > 4 ? -1 : 0,
                                         D > 4 ? -1 : 0, 0, 0);
  for (int g = 0; g < groups; ++g) {
    const int k0 = g * D - start_lane;
    if (k0 >= 0 && k0 + 8 <= K) {
      const __m256i v = _mm256_slli_epi32(_mm256_cvtepu16_epi32(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + k0))), 16);
      _mm256_storeu_ps(wide + (size_t)g * 8,
                       _mm256_castsi256_ps(_mm256_and_si256(v, keep)));
    } else {
      for (int d = 0; d < 8; ++d) {
        const int k = k0 + d;
        wide[(size_t)g * 8 + d] = d < D && k >= 0 && k < K ? bf16_to_f32(x[k]) : 0.f;
      }
    }
  }
}

// ids[j][r] = id of group (group + j) for output row (output + r).
__attribute__((target("avx2,fma")))
static inline void nowag_decode_eight_groups(uint32_t (&ids)[8][8],
                                             const uint32_t* assignments,
                                             int N, int group, int output) {
  const int word = (group / NOWAG_IDS_PER_BLOCK) * NOWAG_WORDS_PER_BLOCK;
  const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
      assignments + (size_t)word * N + output));
  const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
      assignments + (size_t)(word + 1) * N + output));
  const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
      assignments + (size_t)(word + 2) * N + output));
  const __m256i mask = _mm256_set1_epi32(NOWAG_ID_MASK);
  const __m256i v[8] = {
      w0,
      _mm256_srli_epi32(w0, 12),
      _mm256_or_si256(_mm256_srli_epi32(w0, 24), _mm256_slli_epi32(w1, 8)),
      _mm256_srli_epi32(w1, 4),
      _mm256_srli_epi32(w1, 16),
      _mm256_or_si256(_mm256_srli_epi32(w1, 28), _mm256_slli_epi32(w2, 4)),
      _mm256_srli_epi32(w2, 8),
      _mm256_srli_epi32(w2, 20)};
  for (int j = 0; j < 8; ++j)
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ids[j]),
                        _mm256_and_si256(v[j], mask));
}

// Row r += its codeword times widened group xw of each input row m (at
// xw + m * x_stride). The 16-byte load covers D <= 8 lanes; the rest hit zeros.
template <int D, int M>
__attribute__((target("avx2,fma")))
static inline void nowag_accumulate_row(__m256 (&acc)[M][NOWAG_IDS_PER_BLOCK], int r,
                                        const bf16_t* codebook, uint32_t id,
                                        const float* xw, size_t x_stride) {
  const __m256 c = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(codebook + (size_t)id * D))), 16));
  for (int m = 0; m < M; ++m)
    acc[m][r] = _mm256_fmadd_ps(c, _mm256_loadu_ps(xw + m * x_stride), acc[m][r]);
}

template <int D, int M>
__attribute__((target("avx2,fma")))
void nowag_gemv_avx2_multi(float* out, int stride, const uint32_t* assignments,
                           const bf16_t* const* x, const bf16_t* codebook, int K,
                           int N, int W, int n0, int n1, int start_lane) {
  const int groups = nowag_num_groups(K + start_lane, D);
  thread_local std::vector<float> wide;
  const size_t x_stride = (size_t)groups * 8;
  if (wide.size() < M * x_stride) wide.resize(M * x_stride);
  for (int m = 0; m < M; ++m)
    nowag_widen_groups<D>(wide.data() + m * x_stride, x[m], K, groups, start_lane);
  const float* xw = wide.data();
  int n = n0;
  for (; n + NOWAG_IDS_PER_BLOCK <= n1; n += NOWAG_IDS_PER_BLOCK) {
    __m256 acc[M][NOWAG_IDS_PER_BLOCK];
    for (int m = 0; m < M; ++m)
      for (int r = 0; r < NOWAG_IDS_PER_BLOCK; ++r) acc[m][r] = _mm256_setzero_ps();
    alignas(32) uint32_t ids[8][8];
    int g = 0;
    for (; g + NOWAG_IDS_PER_BLOCK <= groups; g += NOWAG_IDS_PER_BLOCK) {
      nowag_decode_eight_groups(ids, assignments, N, g, n);
      for (int j = 0; j < NOWAG_IDS_PER_BLOCK; ++j)
        for (int r = 0; r < NOWAG_IDS_PER_BLOCK; ++r)
          nowag_accumulate_row<D, M>(acc, r, codebook, ids[j][r],
                                     xw + (size_t)(g + j) * 8, x_stride);
    }
    for (; g < groups; ++g)
      for (int r = 0; r < NOWAG_IDS_PER_BLOCK; ++r)
        nowag_accumulate_row<D, M>(acc, r, codebook,
                                   nowag_decode_id(assignments, W, N, g, n + r),
                                   xw + (size_t)g * 8, x_stride);
    for (int m = 0; m < M; ++m)
      for (int r = 0; r < NOWAG_IDS_PER_BLOCK; ++r)
        out[m * stride + (n - n0) + r] = hsum256(acc[m][r]);
  }
  if (n < n1)
    for (int m = 0; m < M; ++m)
      nowag_gemv_scalar<D>(
          out + m * stride + (n - n0), assignments, x[m], codebook, K, N, W, n, n1, start_lane);
}

template <int D>
__attribute__((target("avx2,fma"), flatten))
void nowag_gemv_avx2(float* out, const uint32_t* assignments,
                     const bf16_t* x, const bf16_t* codebook, int K,
                     int N, int W, int n0, int n1, int start_lane) {
  nowag_gemv_avx2_multi<D, 1>(out, n1 - n0, assignments, &x, codebook,
                              K, N, W, n0, n1, start_lane);
}

__attribute__((target("avx2,fma")))
void nowag_scale_bf16_avx2(const bf16_t* x, const bf16_t* scale,
                           bf16_t* out, int K) {
  int k = 0;
  const __m256i bias = _mm256_set1_epi32(0x7FFF);
  const __m256i one = _mm256_set1_epi32(1);
  for (; k + 8 <= K; k += 8) {
    const __m128i xi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + k));
    const __m128i ni = _mm_loadu_si128(reinterpret_cast<const __m128i*>(scale + k));
    const __m256 xf = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_cvtepu16_epi32(xi), 16));
    const __m256 nf = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_cvtepu16_epi32(ni), 16));
    __m256i bits = _mm256_castps_si256(_mm256_mul_ps(xf, nf));
    bits = _mm256_add_epi32(
        bits, _mm256_add_epi32(bias, _mm256_and_si256(
            _mm256_srli_epi32(bits, 16), one)));
    bits = _mm256_srli_epi32(bits, 16);
    const __m128i packed = _mm_packus_epi32(
        _mm256_castsi256_si128(bits), _mm256_extracti128_si256(bits, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + k), packed);
  }
  nowag_scale_bf16_scalar(x + k, scale + k, out + k, K - k);
}
#endif

template <int D>
nowag_gemv_fn select_nowag_gemv_d() {
  const IsaTier t = pick_isa();
#if CPU_MOE_X86
  if (t >= ISA_AVX2) return nowag_gemv_avx2<D>;
#endif
  (void)t;
  return nowag_gemv_scalar<D>;
}

nowag_gemv_fn select_nowag_gemv(int D) {
  if (D == 4) return select_nowag_gemv_d<4>();
  if (D == 6) return select_nowag_gemv_d<6>();
  throw std::runtime_error("NoWAG CPU MoE supports D4/B12 and D6/B12 codebooks");
}

nowag_scale_fn select_nowag_scale() {
  const IsaTier t = pick_isa();
#if CPU_MOE_X86
  if (t >= ISA_AVX2) return nowag_scale_bf16_avx2;
#endif
  (void)t;
  return nowag_scale_bf16_scalar;
}

