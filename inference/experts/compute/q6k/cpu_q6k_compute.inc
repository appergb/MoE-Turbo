// cpu_q6k_compute.inc - CPU cold-expert compute kernels for Q6_K (GGML type 14):
// 210-byte blocks of 256 values with Q8_K activations.
//
// Included once by cpu_iq_avx2_8row.cpp (MOE_TURBO_Q6K_VNNI=0, suffix _avx2) and once
// by cpu_iq_avxvnni_8row.cpp (MOE_TURBO_Q6K_VNNI=1, suffix _avxvnni).  The including
// file defines:
//   MOE_TURBO_Q6K_VNNI             0 (AVX2+FMA+F16C) or 1 (AVX2+FMA+F16C+AVX-VNNI)
//   MOE_TURBO_Q6K_NAME(name)       name_avx2 or name_avxvnni
//
// Numeric contract: every writer reproduces bit for bit the Q6_K arithmetic selected by
// strata::quant::dot_kernel() and cpu_iq8_dot_rows() on the same ISA tier for finite
// inputs:
//   * one-row dot_q6_K_q8_K_opt and the 8-row row_dot_q6k<NT> accumulate the same
//     8-lane int32 value per 256-value block (modulo-2^32 additions are associative):
//        sumi = -(madd_epi16(bsums, scales16) << 5)
//             + sum over the 8 32-value chunks of
//               madd_epi16(maddubs_epi16(q6_unsigned, q8_signed), scale16)
//     then one float FMA per block with d = y.d * h2f(x.d), followed by the baseline
//     hsum_float_8() reduction order.
//   * VPDPWSSD accumulates the identical int32 bits as VPMADDWD + VPADDD (no int16
//     saturation: |q6 * q8| <= 63 * 128 = 8064 per byte, pair sums <= 16128 < 32768).
//
// Kernel strategy for cold expert weights (Qwen4-35B-A3B: gate/up n=2048, down n=512):
//   * one token, nr rows: a single linear weight-block stream across contiguous rows,
//     four-line software prefetch per block including a head preload of the first
//     distance blocks, four int32 accumulators to hide VPDPWSSD/VPMADDWD latency, and
//     int16 scale shuffles (one convert per block instead of one per chunk).
//   * m > 1 tokens: up to 8 tokens share each decoded weight block; int32 sumi lives in
//     registers while the 8 float accumulators are staged in memory between blocks,
//     so per-block spills stay bounded.  Weight scale/int16 unpack and the 6-bit qh
//     extraction use two byte constants (0x0F, 0x30) instead of the baseline's five.
//   * every block prefetches four cache lines and the stream continues from the tail of
//     one row into the next row, with the prefetch pointer never past the allocation.

#if !defined(MOE_TURBO_Q6K_EMU)
#include <immintrin.h>
#endif
#include "cpu_q6k_compute.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(MOE_TURBO_Q6K_VNNI)
#error "MOE_TURBO_Q6K_VNNI must be defined before including cpu_q6k_compute.inc"
#endif
#if !defined(MOE_TURBO_Q6K_NAME)
#error "MOE_TURBO_Q6K_NAME must be defined before including cpu_q6k_compute.inc"
#endif

#if !defined(GGML_COMMON_DECL)
#if !defined(GGML_COMMON_DECL_C) && !defined(GGML_COMMON_DECL_CPP) && !defined(GGML_COMMON_DECL_METAL) && \
    !defined(GGML_COMMON_DECL_CUDA) && !defined(GGML_COMMON_DECL_HIP) && !defined(GGML_COMMON_DECL_SYCL)
#define GGML_COMMON_DECL_C
#endif
#endif
#if !defined(GGML_COMMON_IMPL)
#if !defined(GGML_COMMON_IMPL_C) && !defined(GGML_COMMON_IMPL_CPP) && !defined(GGML_COMMON_IMPL_METAL) && \
    !defined(GGML_COMMON_IMPL_CUDA) && !defined(GGML_COMMON_IMPL_HIP) && !defined(GGML_COMMON_IMPL_SYCL)
#define GGML_COMMON_IMPL_C
#endif
#endif
#include "strata/quant/strata-quant-common.h"

#if defined(MOE_TURBO_Q6K_EMU)
#define MOE_TURBO_Q6K_NOINLINE
#elif defined(_MSC_VER)
#define MOE_TURBO_Q6K_NOINLINE __declspec(noinline)
#else
#define MOE_TURBO_Q6K_NOINLINE __attribute__((noinline))
#endif

namespace strata::poly::moe_turbo_q6k {
namespace {

constexpr int kQ6kBlockElems = 256;
constexpr size_t kQ6kBlockBytes = 210;
constexpr size_t kQ6kQlOff = 0;
constexpr size_t kQ6kQhOff = 128;
constexpr size_t kQ6kScalesOff = 192;
constexpr size_t kQ6kDOff = 208;

inline float q6k_h2f(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline uint16_t q6k_rd16(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline float q6k_hsum8(__m256 v) noexcept {
    __m128 s = _mm256_extractf128_ps(v, 1);
    s = _mm_add_ps(s, _mm256_castps256_ps128(v));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

#if MOE_TURBO_Q6K_VNNI
static inline __m256i q6k_iq_acc(__m256i acc, __m256i prod16, __m256i scale16) noexcept {
#if !defined(MOE_TURBO_Q6K_EMU) && !defined(_MSC_VER) && (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
    // Force the real VEX VPDPWSSD; keeps LLVM from expanding it back to
    // VPMADDWD + VPADD (same bits, more uops).  dst += src1 * src2.
    __asm__("vpdpwssd %2, %1, %0" : "+x"(acc) : "x"(prod16), "x"(scale16));
    return acc;
#else
    return _mm256_dpwssd_avx_epi32(acc, prod16, scale16);
#endif
}
#else
static inline __m256i q6k_iq_acc(__m256i acc, __m256i prod16, __m256i scale16) noexcept {
    return _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, scale16));
}
#endif

// Four 32-byte masks over duplicated int16 scale halves: low lane picks scale
// 2*sub, high lane picks scale 2*sub+1, matching baseline get_scale_shuffle(is).
alignas(32) static const uint8_t kQ6kScaleShuf[4][32] = {
    {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3},
    {4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7},
    {8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11},
    {12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15},
};

template <int PF>
constexpr int q6k_pf_blocks() noexcept {
    return PF == 1 ? 2 : PF == 3 ? 8 : 4;
}

template <int PF>
static inline void q6k_prefetch_block(const uint8_t* p) noexcept {
    if constexpr (PF != 0) {
        constexpr int kHint = PF == 4 ? _MM_HINT_T1 : _MM_HINT_T0;
        _mm_prefetch(reinterpret_cast<const char*>(p), kHint);
        _mm_prefetch(reinterpret_cast<const char*>(p + 64), kHint);
        _mm_prefetch(reinterpret_cast<const char*>(p + 128), kHint);
        _mm_prefetch(reinterpret_cast<const char*>(p + 192), kHint);
    } else {
        (void)p;
    }
}

// Prefetches the first min(distance, total) blocks and returns the rolling pointer for
// the block `distance` positions ahead of the current one.  `end` is w + total * 210.
template <int PF>
static inline const uint8_t* q6k_prefetch_head(const uint8_t* w, const uint8_t* end) noexcept {
    const uint8_t* pf = w;
    if constexpr (PF != 0) {
        constexpr int kDist = q6k_pf_blocks<PF>();
        for (int k = 0; k < kDist && pf < end; ++k) {
            q6k_prefetch_block<PF>(pf);
            pf += kQ6kBlockBytes;
        }
    } else {
        pf = end;
    }
    return pf;
}

// Decode scales of one Q6_K block into duplicated int16 halves:
//   slo = [s0..s7 | s0..s7], shi = [s8..s15 | s8..s15] (int16 lanes).
static inline void q6k_scales_halves(const uint8_t* blk, __m256i& slo, __m256i& shi) noexcept {
    const __m128i sc8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + kQ6kScalesOff));
    const __m256i all = _mm256_cvtepi8_epi16(sc8);
    const __m128i lo = _mm256_castsi256_si128(all);
    const __m128i hi = _mm256_extracti128_si256(all, 1);
    slo = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), lo, 1);
    shi = _mm256_inserti128_si256(_mm256_castsi128_si256(hi), hi, 1);
}

// Same conversion, returning the 16 int16 lanes [s0..s7 | s8..s15] for the bsums term.
static inline __m256i q6k_scales16(const uint8_t* blk) noexcept {
    return _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + kQ6kScalesOff)));
}

// ---- multi-token kernel: NT in [1, 8] ---------------------------------------------

#define Q6K_MULTI_APPLY(SUB, Q, OFF)                                                                 \
    do {                                                                                             \
        const __m256i q6k_sc = _mm256_shuffle_epi8(                                                  \
            sj, _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ6kScaleShuf[SUB])));            \
        for (int t = 0; t < NT; ++t) {                                                               \
            const __m256i q6k_y =                                                                    \
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].qs + (OFF)));            \
            sumi[t] = q6k_iq_acc(sumi[t], _mm256_maddubs_epi16((Q), q6k_y), q6k_sc);                 \
        }                                                                                            \
    } while (0)

#define Q6K_MULTI_HALF(SJ, QL, QH, BASEOFF)                                                          \
    do {                                                                                             \
        const __m256i sj = (SJ);                                                                     \
        const __m256i q6k_qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QH));             \
        const __m256i q6k_ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QL));            \
        {                                                                                            \
            const __m256i q6k_q = _mm256_or_si256(                                                   \
                _mm256_and_si256(q6k_ql0, m15),                                                      \
                _mm256_and_si256(_mm256_slli_epi16(q6k_qh, 4), m16));                                \
            Q6K_MULTI_APPLY(0, q6k_q, (BASEOFF) + 0);                                               \
        }                                                                                            \
        {                                                                                            \
            const __m256i q6k_q = _mm256_or_si256(                                                   \
                _mm256_and_si256(_mm256_srli_epi16(q6k_ql0, 4), m15),                               \
                _mm256_and_si256(q6k_qh, m16));                                                      \
            Q6K_MULTI_APPLY(2, q6k_q, (BASEOFF) + 64);                                              \
        }                                                                                            \
        const __m256i q6k_ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((QL) + 32));     \
        {                                                                                            \
            const __m256i q6k_q = _mm256_or_si256(                                                   \
                _mm256_and_si256(q6k_ql1, m15),                                                      \
                _mm256_and_si256(_mm256_slli_epi16(q6k_qh, 2), m16));                                \
            Q6K_MULTI_APPLY(1, q6k_q, (BASEOFF) + 32);                                              \
        }                                                                                            \
        {                                                                                            \
            const __m256i q6k_q = _mm256_or_si256(                                                   \
                _mm256_and_si256(_mm256_srli_epi16(q6k_ql1, 4), m15),                               \
                _mm256_and_si256(_mm256_srli_epi16(q6k_qh, 2), m16));                               \
            Q6K_MULTI_APPLY(3, q6k_q, (BASEOFF) + 96);                                              \
        }                                                                                            \
    } while (0)

template <int NT, int PF>
MOE_TURBO_Q6K_NOINLINE void q6k_multi_tile(int nb, int nr, float* out, int out_stride, const uint8_t* w,
                                           size_t row_bytes, const block_q8_K* const* y) noexcept {
    const size_t total_blocks = static_cast<size_t>(nr) * static_cast<size_t>(nb);
    const uint8_t* const pf_end = w + total_blocks * kQ6kBlockBytes;
    const uint8_t* pf_ptr = q6k_prefetch_head<PF>(w, pf_end);
    const __m256i m15 = _mm256_set1_epi8(0x0F);
    const __m256i m16 = _mm256_set1_epi8(0x30);
    const __m256i zero = _mm256_setzero_si256();

    for (int r = 0; r < nr; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * row_bytes;
        alignas(32) __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();

        for (int i = 0; i < nb; ++i) {
            if constexpr (PF != 0) {
                if (pf_ptr < pf_end) {
                    q6k_prefetch_block<PF>(pf_ptr);
                    pf_ptr += kQ6kBlockBytes;
                }
            }
            const uint8_t* blk = row + static_cast<size_t>(i) * kQ6kBlockBytes;
            const float dx = q6k_h2f(q6k_rd16(blk + kQ6kDOff));
            const __m256i all_scales = q6k_scales16(blk);

            __m256i sumi[NT];
            for (int t = 0; t < NT; ++t) {
                const __m256i bsums =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].bsums));
                sumi[t] = _mm256_sub_epi32(
                    zero, _mm256_slli_epi32(_mm256_madd_epi16(all_scales, bsums), 5));
            }

            __m256i slo, shi;
            q6k_scales_halves(blk, slo, shi);
            Q6K_MULTI_HALF(slo, blk + kQ6kQlOff, blk + kQ6kQhOff, 0);
            Q6K_MULTI_HALF(shi, blk + kQ6kQlOff + 64, blk + kQ6kQhOff + 32, 128);

            for (int t = 0; t < NT; ++t) {
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(y[t][i].d * dx), _mm256_cvtepi32_ps(sumi[t]),
                                          accf[t]);
            }
        }

        float* dst = out + static_cast<size_t>(r) * static_cast<size_t>(out_stride);
        for (int t = 0; t < NT; ++t) dst[t] = q6k_hsum8(accf[t]);
    }
}

#undef Q6K_MULTI_APPLY
#undef Q6K_MULTI_HALF

// ---- one-token row-stream kernel: nr contiguous rows ------------------------------

#define Q6K_ACT1_APPLY(SUB, Q, CHAIN, OFF)                                                           \
    do {                                                                                             \
        const __m256i q6k_sc = _mm256_shuffle_epi8(                                                  \
            sj, _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ6kScaleShuf[SUB])));            \
        const __m256i q6k_y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb->qs + (OFF)));  \
        (CHAIN) = q6k_iq_acc((CHAIN), _mm256_maddubs_epi16((Q), q6k_y), q6k_sc);                     \
    } while (0)

#define Q6K_ACT1_HALF(SJ, QL, QH, BASEOFF)                                                           \
    do {                                                                                             \
        const __m256i sj = (SJ);                                                                     \
        const __m256i q6k_qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QH));             \
        const __m256i q6k_ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QL));            \
        {                                                                                            \
            const __m256i q6k_q = _mm256_or_si256(                                                   \
                _mm256_and_si256(q6k_ql0, m15),                                                      \
                _mm256_and_si256(_mm256_slli_epi16(q6k_qh, 4), m16));                                \
            Q6K_ACT1_APPLY(0, q6k_q, c0, (BASEOFF) + 0);                                            \
        }                                                                                            \
        {                                                                                            \
            const __m256i q6k_q = _mm256_or_si256(                                                   \
                _mm256_and_si256(_mm256_srli_epi16(q6k_ql0, 4), m15),                               \
                _mm256_and_si256(q6k_qh, m16));                                                      \
            Q6K_ACT1_APPLY(2, q6k_q, c2, (BASEOFF) + 64);                                           \
        }                                                                                            \
        const __m256i q6k_ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((QL) + 32));     \
        {                                                                                            \
            const __m256i q6k_q = _mm256_or_si256(                                                   \
                _mm256_and_si256(q6k_ql1, m15),                                                      \
                _mm256_and_si256(_mm256_slli_epi16(q6k_qh, 2), m16));                                \
            Q6K_ACT1_APPLY(1, q6k_q, c1, (BASEOFF) + 32);                                           \
        }                                                                                            \
        {                                                                                            \
            const __m256i q6k_q = _mm256_or_si256(                                                   \
                _mm256_and_si256(_mm256_srli_epi16(q6k_ql1, 4), m15),                               \
                _mm256_and_si256(_mm256_srli_epi16(q6k_qh, 2), m16));                               \
            Q6K_ACT1_APPLY(3, q6k_q, c3, (BASEOFF) + 96);                                           \
        }                                                                                            \
    } while (0)

template <int PF>
MOE_TURBO_Q6K_NOINLINE void q6k_act1_impl(int nb, int nr, float* out, int out_stride, const uint8_t* w,
                                          size_t row_bytes, const block_q8_K* y) noexcept {
    const size_t total_blocks = static_cast<size_t>(nr) * static_cast<size_t>(nb);
    const uint8_t* const pf_end = w + total_blocks * kQ6kBlockBytes;
    const uint8_t* pf_ptr = q6k_prefetch_head<PF>(w, pf_end);
    const __m256i m15 = _mm256_set1_epi8(0x0F);
    const __m256i m16 = _mm256_set1_epi8(0x30);
    const __m256i zero = _mm256_setzero_si256();

    for (int r = 0; r < nr; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * row_bytes;
        __m256 acc = _mm256_setzero_ps();

        for (int i = 0; i < nb; ++i) {
            if constexpr (PF != 0) {
                if (pf_ptr < pf_end) {
                    q6k_prefetch_block<PF>(pf_ptr);
                    pf_ptr += kQ6kBlockBytes;
                }
            }
            const uint8_t* blk = row + static_cast<size_t>(i) * kQ6kBlockBytes;
            const block_q8_K* yb = y + i;
            const float dx = q6k_h2f(q6k_rd16(blk + kQ6kDOff));
            const __m256i all_scales = q6k_scales16(blk);

            const __m256i bsums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb->bsums));
            __m256i c0 = _mm256_sub_epi32(
                zero, _mm256_slli_epi32(_mm256_madd_epi16(all_scales, bsums), 5));
            __m256i c1 = zero;
            __m256i c2 = zero;
            __m256i c3 = zero;

            __m256i slo, shi;
            q6k_scales_halves(blk, slo, shi);
            Q6K_ACT1_HALF(slo, blk + kQ6kQlOff, blk + kQ6kQhOff, 0);
            Q6K_ACT1_HALF(shi, blk + kQ6kQlOff + 64, blk + kQ6kQhOff + 32, 128);

            const __m256i sumi = _mm256_add_epi32(_mm256_add_epi32(c0, c1), _mm256_add_epi32(c2, c3));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(yb->d * dx), _mm256_cvtepi32_ps(sumi), acc);
        }

        out[static_cast<size_t>(r) * static_cast<size_t>(out_stride)] = q6k_hsum8(acc);
    }
}

#undef Q6K_ACT1_APPLY
#undef Q6K_ACT1_HALF

template <int PF>
static inline void q6k_dispatch_multi(int m, int nb, int nr, float* out, int out_stride, const uint8_t* w,
                                      size_t row_bytes, const block_q8_K* const* y) noexcept {
    for (int t0 = 0; t0 < m;) {
        const int rem = m - t0;
        const int nt = rem < 8 ? rem : 8;
        switch (nt) {
            case 1: q6k_multi_tile<1, PF>(nb, nr, out + t0, out_stride, w, row_bytes, y + t0); break;
            case 2: q6k_multi_tile<2, PF>(nb, nr, out + t0, out_stride, w, row_bytes, y + t0); break;
            case 3: q6k_multi_tile<3, PF>(nb, nr, out + t0, out_stride, w, row_bytes, y + t0); break;
            case 4: q6k_multi_tile<4, PF>(nb, nr, out + t0, out_stride, w, row_bytes, y + t0); break;
            case 5: q6k_multi_tile<5, PF>(nb, nr, out + t0, out_stride, w, row_bytes, y + t0); break;
            case 6: q6k_multi_tile<6, PF>(nb, nr, out + t0, out_stride, w, row_bytes, y + t0); break;
            case 7: q6k_multi_tile<7, PF>(nb, nr, out + t0, out_stride, w, row_bytes, y + t0); break;
            default: q6k_multi_tile<8, PF>(nb, nr, out + t0, out_stride, w, row_bytes, y + t0); break;
        }
        t0 += nt;
    }
}

template <int PF>
static inline void q6k_dispatch_act1(int nb, int nr, float* out, int out_stride, const uint8_t* w,
                                     size_t row_bytes, const block_q8_K* y) noexcept {
    q6k_act1_impl<PF>(nb, nr, out, out_stride, w, row_bytes, y);
}

}  // namespace

void MOE_TURBO_Q6K_NAME(q6k_products)(int type, int n, int nr, int m, float* out, int out_stride, const uint8_t* w,
                                      size_t row_bytes, const void* const* act_rows) noexcept {
    if (type != 14 || n <= 0 || nr <= 0 || m <= 0 || !out || !w || !act_rows || out_stride < m) return;
    if ((n % kQ6kBlockElems) != 0) return;
    const int nb = n / kQ6kBlockElems;
    if (row_bytes != static_cast<size_t>(nb) * kQ6kBlockBytes) return;
    const int pf = prefetch_mode();
    const block_q8_K* const* y = reinterpret_cast<const block_q8_K* const*>(act_rows);

    if (m == 1) {
        const block_q8_K* y0 = y[0];
        switch (pf) {
            case 0: q6k_dispatch_act1<0>(nb, nr, out, out_stride, w, row_bytes, y0); break;
            case 1: q6k_dispatch_act1<1>(nb, nr, out, out_stride, w, row_bytes, y0); break;
            case 3: q6k_dispatch_act1<3>(nb, nr, out, out_stride, w, row_bytes, y0); break;
            case 4: q6k_dispatch_act1<4>(nb, nr, out, out_stride, w, row_bytes, y0); break;
            default: q6k_dispatch_act1<2>(nb, nr, out, out_stride, w, row_bytes, y0); break;
        }
        return;
    }

    switch (pf) {
        case 0: q6k_dispatch_multi<0>(m, nb, nr, out, out_stride, w, row_bytes, y); break;
        case 1: q6k_dispatch_multi<1>(m, nb, nr, out, out_stride, w, row_bytes, y); break;
        case 3: q6k_dispatch_multi<3>(m, nb, nr, out, out_stride, w, row_bytes, y); break;
        case 4: q6k_dispatch_multi<4>(m, nb, nr, out, out_stride, w, row_bytes, y); break;
        default: q6k_dispatch_multi<2>(m, nb, nr, out, out_stride, w, row_bytes, y); break;
    }
}

}  // namespace strata::poly::moe_turbo_q6k
