// cpu_q4k_compute.inc - CPU cold-expert compute kernels for the UD-Q4_K_XL family:
//   Q4_K (12) gate/up, Q5_K (13) gate/up (Q8_K activations, 144/176-byte blocks)
//   Q5_1 (7) and Q8_0 (8) down projections (Q8_1/Q8_0 activations, 24/34-byte blocks)
//
// Included once by cpu_iq_avx2_8row.cpp (MOE_TURBO_Q4K_VNNI=0, suffix _avx2) and once
// by cpu_iq_avxvnni_8row.cpp (MOE_TURBO_Q4K_VNNI=1, suffix _avxvnni).  The including
// file defines:
//   MOE_TURBO_Q4K_VNNI            0 (AVX2+FMA+F16C) or 1 (AVX2+FMA+F16C+AVX-VNNI)
//   MOE_TURBO_Q4K_NAME(name)      name_avx2 or name_avxvnni
//
// Numeric contract: every writer reproduces bit for bit the arithmetic of the kernel
// selected by strata::quant::dot_kernel() on the same ISA tier:
//   * Q4_K: opt/8-row dot_q4_K_q8_K path (per-block 8-lane float FMA + 4-lane min FMA),
//   * Q5_K: m>1 follows row_dot_q5k (4-lane min FMA); m=1 follows dot_q5_K_q8_K_opt
//           (integer min sum -> one float multiply-add per block),
//   * Q5_1: dot_q5_1_q8_1 (8 lanes of 4-byte unsigned5 x signed8 products, d_x*d_y
//           float FMA per block, scalar min term summs += m_x * s_y),
//   * Q8_0: dot_q8_0_q8_0 / opt (sign-trick signed8 products, d_x*d_y FMA per block).
// VPDPWSSD / VPDPBUSD accumulate the identical modulo-2^32 integer sums as
// VPMADDWD/VPMADDUBSEQ + VPADDD, with no overflow/saturation for these bit widths.
//
// Register strategy: the 8-token Q4_K/Q5_K kernel keeps its 8 int32 partial sums in
// registers during the inner loop and stages the 8 floating accumulators in memory
// between blocks (16 YMM registers cannot hold accf[8] + accm[8] + sumi[8]), cutting
// per-block instructions vs the baseline 8-token kernel.  The 1-token path streams
// weight rows linearly (one contiguous prefetch stream) instead of interleaving four
// rows, and decodes Q4_K/Q5_K 12-byte scales with a vectorized unpack.
//
// Q5_K's decode path (m=1) uses the opt kernel's scalar min accumulation while m>1
// uses the 8-row kernel's 4-lane min accumulation: the baselines themselves differ
// in float rounding between those two paths, so the two modes must not be mixed.

#if !defined(MOE_TURBO_Q4K_EMU)
#include <immintrin.h>
#endif
#include "cpu_q4k_compute.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

// The strata_quant x86 tiers are compiled with -ffp-contract=fast on GCC, while the
// poly IQ8 units are not passed that flag.  GCC therefore needs an explicit FMA for
// the scalar Q5_K/Q5_1 min terms to match the baseline's contraction; MSVC and Clang
// already contract within the expression and use the same flags in both targets.
#if defined(__GNUC__) && !defined(__clang__) && !defined(_MSC_VER)
#define MOE_TURBO_Q4K_EXPLICIT_FMA 1
#else
#define MOE_TURBO_Q4K_EXPLICIT_FMA 0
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

#if defined(MOE_TURBO_Q4K_EMU)
#define MOE_TURBO_Q4K_NOINLINE
#elif defined(_MSC_VER)
#define MOE_TURBO_Q4K_NOINLINE __declspec(noinline)
#else
#define MOE_TURBO_Q4K_NOINLINE __attribute__((noinline))
#endif

namespace strata::poly::moe_turbo_q4k {
namespace {

inline float q4k_h2f(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline uint16_t q4k_rd16(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline float q4k_hsum8(__m256 v) noexcept {
    __m128 s = _mm256_extractf128_ps(v, 1);
    s = _mm_add_ps(s, _mm256_castps256_ps128(v));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

#if MOE_TURBO_Q4K_VNNI
static inline __m256i q4k_iq_acc(__m256i acc, __m256i prod16, __m256i scale16) noexcept {
#if !defined(MOE_TURBO_Q4K_EMU) && !defined(_MSC_VER) && (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
    // Force the real VEX VPDPWSSD; LLVM sometimes expands the intrinsic back into
    // VPMADDWD + VPADD (same bits, more uops).  VEX operand order: dst += src1*src2.
    __asm__("vpdpwssd %2, %1, %0" : "+x"(acc) : "x"(prod16), "x"(scale16));
    return acc;
#else
    return _mm256_dpwssd_avx_epi32(acc, prod16, scale16);
#endif
}
static inline __m256i q4k_dpbusd(__m256i acc, __m256i a, __m256i b) noexcept {
#if !defined(MOE_TURBO_Q4K_EMU) && !defined(_MSC_VER) && (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
    __asm__("vpdpbusd %2, %1, %0" : "+x"(acc) : "x"(a), "x"(b));
    return acc;
#else
    return _mm256_dpbusd_avx_epi32(acc, a, b);
#endif
}
#else
static inline __m256i q4k_iq_acc(__m256i acc, __m256i prod16, __m256i scale16) noexcept {
    return _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, scale16));
}
static inline __m256i q4k_dpbusd(__m256i acc, __m256i a, __m256i b) noexcept {
    (void)b; (void)a; (void)acc;
    return acc;  // unused by the AVX2 path
}
#endif

// 8 int32 lanes, each the exact sum of 4 unsigned-byte * signed-byte products.
// sq(signed) is fed to the unsigned slot of q4k_dpbusd via the sign trick; the pair
// sums stay inside int16 (no VPMADDUBSW saturation), so AVX2 and VNNI agree exactly.
static inline __m256i q32_pairs(__m256i unsigned_bytes, __m256i signed_bytes) noexcept {
#if MOE_TURBO_Q4K_VNNI
    return q4k_dpbusd(_mm256_setzero_si256(), unsigned_bytes, signed_bytes);
#else
    const __m256i p16 = _mm256_maddubs_epi16(unsigned_bytes, signed_bytes);
    return _mm256_madd_epi16(_mm256_set1_epi16(1), p16);
#endif
}

// Same byte-shuffle table as get_scale_shuffle_k4(): expands one int16 scale to all
// 16 int16 lanes of a 256-bit vector (low table row per 128-bit lane).
alignas(32) static const uint8_t kQ4kScaleShuf[8][32] = {
    {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1},
    {2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3},
    {4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5},
    {6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7},
    {8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9},
    {10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11,
     10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11},
    {12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
     12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13},
    {14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
     14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15},
};

// Vectorized unpack of the 12 packed scale/min bytes into the exact same 16 int16
// lanes as the scalar utmp transform: lanes 0..7 = scales[0..7], lanes 8..15 = mins.
alignas(16) static const uint8_t kScaleLow6Shuf[16] = {0, 1, 2, 3, 0x80, 0x80, 0x80, 0x80, 4, 5, 6, 7, 0x80, 0x80, 0x80, 0x80};
alignas(16) static const uint8_t kScaleHiShuf[16] = {0x80, 0x80, 0x80, 0x80, 0, 1, 2, 3, 0x80, 0x80, 0x80, 0x80, 4, 5, 6, 7};
alignas(16) static const uint8_t kScaleNibShuf[16] = {8, 9, 10, 11, 8, 9, 10, 11, 8, 9, 10, 11, 8, 9, 10, 11};
alignas(16) static const uint8_t kScaleLoNibMask[16] = {0, 0, 0, 0, 0x0f, 0x0f, 0x0f, 0x0f, 0, 0, 0, 0, 0, 0, 0, 0};
alignas(16) static const uint8_t kScaleHiNibMask[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x0f, 0x0f, 0x0f, 0x0f};

static inline __m256i q4k_unpack_scales(const uint8_t* scales) noexcept {
    const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(scales));
    const __m128i low6 = _mm_and_si128(x, _mm_set1_epi8(0x3f));
    __m128i v = _mm_shuffle_epi8(low6, _mm_load_si128(reinterpret_cast<const __m128i*>(kScaleLow6Shuf)));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 2), _mm_set1_epi8(0x30));
    v = _mm_or_si128(v, _mm_shuffle_epi8(hi, _mm_load_si128(reinterpret_cast<const __m128i*>(kScaleHiShuf))));
    const __m128i nib = _mm_shuffle_epi8(x, _mm_load_si128(reinterpret_cast<const __m128i*>(kScaleNibShuf)));
    v = _mm_or_si128(v, _mm_and_si128(nib, _mm_load_si128(reinterpret_cast<const __m128i*>(kScaleLoNibMask))));
    v = _mm_or_si128(
        v, _mm_and_si128(_mm_srli_epi16(nib, 4), _mm_load_si128(reinterpret_cast<const __m128i*>(kScaleHiNibMask))));
    return _mm256_cvtepu8_epi16(v);
}

// Q5_1 32-bit high-bit plane expansion: byte b bit k -> byte 8*b+k == 0xFF.
alignas(32) static const uint8_t kQ51Spread[32] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                                  2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
alignas(32) static const uint8_t kQ51BitSel[32] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
                                                   1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};

// Prefetch 0..4: 0 none, 1 near T0, 2 default T0 (4 blocks / 512B), 3 far T0, 4 T1.
// Mode 5 is handled by qk_prefetch_block5/head5 below for the multi-token kernel.
template <int PF, int QT>
static inline void qk_prefetch(const uint8_t* row, int i) noexcept {
    if constexpr (PF != 0) {
        constexpr size_t kB = QT == 12 ? 144u : 176u;
        constexpr int kDist = PF == 1 ? 2 : (PF == 3 ? 8 : 4);
        constexpr int kHint = PF == 4 ? _MM_HINT_T1 : _MM_HINT_T0;
        const uintptr_t p =
            reinterpret_cast<uintptr_t>(row) + static_cast<uintptr_t>(i + kDist) * static_cast<uintptr_t>(kB);
        _mm_prefetch(reinterpret_cast<const char*>(p), kHint);
        _mm_prefetch(reinterpret_cast<const char*>(p + 64), kHint);
        _mm_prefetch(reinterpret_cast<const char*>(p + 128), kHint);
        if constexpr (kB > 160u) _mm_prefetch(reinterpret_cast<const char*>(p + 160), kHint);
    } else {
        (void)row;
        (void)i;
    }
}

// Prefetch mode 5 (multi-token Q4_K/Q5_K): same T0, 4-block-ahead distance and
// per-block line offsets as mode 2, but the rolling pointer walks the contiguous
// nr-row weight region in order and stops at its end, so it continues across short
// rows (down nb=2) and never forms a pointer past w + nr * row_bytes.
template <int QT>
static inline void qk_prefetch_block5(const uint8_t* p) noexcept {
    constexpr size_t kB = QT == 12 ? 144u : 176u;
    _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(p + 64), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(p + 128), _MM_HINT_T0);
    if constexpr (kB > 160u) _mm_prefetch(reinterpret_cast<const char*>(p + 160), _MM_HINT_T0);
}

// Prefetches the first min(4, nr * nb) blocks and returns the next block to prefetch.
template <int QT>
static inline const uint8_t* qk_prefetch_head5(const uint8_t* w, const uint8_t* end) noexcept {
    constexpr size_t kB = QT == 12 ? 144u : 176u;
    const uint8_t* pf = w;
    for (int k = 0; k < 4 && pf < end; ++k) {
        qk_prefetch_block5<QT>(pf);
        pf += kB;
    }
    return pf;
}

struct qk_pf5_state {
    const uint8_t* ptr;
    const uint8_t* end;
};

template <int PF, int QT>
static inline void q32_prefetch(const uint8_t* row, int i) noexcept {
    if constexpr (PF != 0) {
        constexpr size_t kB = QT == 7 ? 24u : 34u;
        constexpr size_t kAhead = PF == 1 ? 256u : (PF == 3 ? 1024u : 512u);
        constexpr int kHint = PF == 4 ? _MM_HINT_T1 : _MM_HINT_T0;
        const uintptr_t p =
            reinterpret_cast<uintptr_t>(row) + static_cast<uintptr_t>(i) * static_cast<uintptr_t>(kB) + kAhead;
        _mm_prefetch(reinterpret_cast<const char*>(p), kHint);
    } else {
        (void)row;
        (void)i;
    }
}

// ---- Q4_K / Q5_K: 256-value blocks, Q8_K activations -------------------------------
template <int QT>
static inline void qk_decode_block(const uint8_t* blk, float& dx, float& dminx, __m256i& mins_and_scales,
                                   __m256i& qh) noexcept {
    constexpr int kQhOff = 16;  // block_q5_K qh (block_q4_K has qs there)
    dx = q4k_h2f(q4k_rd16(blk + 0));
    dminx = q4k_h2f(q4k_rd16(blk + 2));
    mins_and_scales = q4k_unpack_scales(blk + 4);
    if constexpr (QT == 13)
        qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + kQhOff));
    else
        (void)qh;
}

template <int NT, int QT, int PF = 2>
MOE_TURBO_Q4K_NOINLINE void qk_rows_core(int nb, const uint8_t* row, const block_q8_K* const* y, __m256* accf,
                                         __m128* accm, qk_pf5_state* pf = nullptr) noexcept {
    constexpr size_t kB = QT == 12 ? 144u : 176u;
    constexpr int kQsOff = QT == 12 ? 16 : 48;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m16 = _mm256_set1_epi8(0x10);
    const uint8_t* pf_ptr = nullptr;
    const uint8_t* pf_end = nullptr;
    if constexpr (PF == 5) {
        pf_ptr = pf->ptr;
        pf_end = pf->end;
    }
    (void)pf;
    (void)pf_ptr;
    (void)pf_end;
    for (int i = 0; i < nb; ++i) {
        if constexpr (PF == 5) {
            if (pf_ptr < pf_end) {
                qk_prefetch_block5<QT>(pf_ptr);
                pf_ptr += kB;
            }
        } else {
            qk_prefetch<2, QT>(row, i);
        }
        const uint8_t* blk = row + static_cast<size_t>(i) * kB;
        float dx, dminx;
        __m256i mins_and_scales, qh = _mm256_setzero_si256();
        qk_decode_block<QT>(blk, dx, dminx, mins_and_scales, qh);
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_castsi256_si128(mins_and_scales);
        const __m256i scales = _mm256_inserti128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        const uint8_t* qs = blk + kQsOff;
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            const __m256i q4bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * j));
            __m256i ql = _mm256_and_si256(q4bits, m4);
            __m256i qh_nib = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            if constexpr (QT == 13) {
                const __m256i bm1 = _mm256_set1_epi8(static_cast<char>(1u << (2 * j)));
                const __m256i bm2 = _mm256_set1_epi8(static_cast<char>(1u << (2 * j + 1)));
                const __m256i hb_l =
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bm1), bm1), m16);
                const __m256i hb_h =
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bm2), bm2), m16);
                ql = _mm256_or_si256(ql, hb_l);
                qh_nib = _mm256_or_si256(qh_nib, hb_h);
            }
            const __m256i scale_l = _mm256_shuffle_epi8(
                scales, _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ4kScaleShuf[2 * j])));
            const __m256i scale_h = _mm256_shuffle_epi8(
                scales, _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ4kScaleShuf[2 * j + 1])));
            const int off = 64 * j;
            for (int t = 0; t < NT; ++t) {
                const block_q8_K* yt = y[t] + i;
                const __m256i q8l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yt->qs + off));
                sumi[t] = q4k_iq_acc(sumi[t], _mm256_maddubs_epi16(ql, q8l), scale_l);
                const __m256i q8h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yt->qs + off + 32));
                sumi[t] = q4k_iq_acc(sumi[t], _mm256_maddubs_epi16(qh_nib, q8h), scale_h);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* yt = y[t] + i;
            const float yd = yt->d;
            const float dmin = -yd * dminx;
            const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yt->bsums));
            const __m128i q8s =
                _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            const __m128 prevm = accm[t];
            accm[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins, q8s)), prevm);
            const __m256 prevf = accf[t];
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd * dx), _mm256_cvtepi32_ps(sumi[t]), prevf);
        }
    }
    if constexpr (PF == 5) pf->ptr = pf_ptr;
}

template <int NT, int QT, int PF = 2>
static void qk_multi_tile(int nb, int nr, float* out, int out_stride, const uint8_t* w, size_t row_bytes,
                          const block_q8_K* const* y) noexcept {
    qk_pf5_state pf{nullptr, nullptr};
    if constexpr (PF == 5) {
        const uint8_t* const end = w + static_cast<size_t>(nr) * row_bytes;
        pf.end = end;
        pf.ptr = qk_prefetch_head5<QT>(w, end);
    }
    (void)pf;
    for (int r = 0; r < nr; ++r) {
        alignas(32) __m256 accf[NT];
        alignas(16) __m128 accm[NT];
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_setzero_ps();
            accm[t] = _mm_setzero_ps();
        }
        qk_pf5_state* pf_arg = nullptr;
        if constexpr (PF == 5) pf_arg = &pf;
        qk_rows_core<NT, QT, PF>(nb, w + static_cast<size_t>(r) * row_bytes, y, accf, accm, pf_arg);
        float* dst = out + static_cast<size_t>(r) * static_cast<size_t>(out_stride);
        for (int t = 0; t < NT; ++t) {
            __m128 m = _mm_add_ps(accm[t], _mm_movehl_ps(accm[t], accm[t]));
            m = _mm_add_ss(m, _mm_movehdup_ps(m));
            dst[t] = q4k_hsum8(accf[t]) + _mm_cvtss_f32(m);
        }
    }
}

// One activation row x nr weight rows (decode shape): linear row streaming with a
// contiguous prefetch stream that continues across row and chunk boundaries.
template <int PF, int QT>
static void qk_act1_stripe_impl(int nb, int nr, float* out, int out_stride, const uint8_t* w,
                                const block_q8_K* y) noexcept {
    constexpr size_t kB = QT == 12 ? 144u : 176u;
    constexpr int kQsOff = QT == 12 ? 16 : 48;
    const size_t row_bytes = static_cast<size_t>(nb) * kB;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m16 = _mm256_set1_epi8(0x10);
    const __m128i mzero = _mm_setzero_si128();
    for (int r = 0; r < nr; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * row_bytes;
        __m256 acc = _mm256_setzero_ps();
        __m128 accm = _mm_setzero_ps();
        float summs = 0.f;
        for (int i = 0; i < nb; ++i) {
            qk_prefetch<PF, QT>(row, i);
            const uint8_t* blk = row + static_cast<size_t>(i) * kB;
            float dx, dminx;
            __m256i mins_and_scales, qh = _mm256_setzero_si256();
            qk_decode_block<QT>(blk, dx, dminx, mins_and_scales, qh);
            const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
            const __m128i sc128 = _mm256_castsi256_si128(mins_and_scales);
            const __m256i scales = _mm256_inserti128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
            const block_q8_K& yt = y[i];
            const float yd = yt.d;
            const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yt.bsums));
            const __m128i q8s =
                _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            if constexpr (QT == 12) {
                const float dmin = -yd * dminx;
                accm = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), accm);
            } else {
                // dot_q5_K_q8_K_opt accumulates the integer min sum as a scalar.
                const float dmin = -yd * dminx;
                const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
                const float min_term = static_cast<float>(_mm_extract_epi32(hsum, 0));
#if MOE_TURBO_Q4K_EXPLICIT_FMA
                summs = std::fma(dmin, min_term, summs);
#else
                summs += dmin * min_term;
#endif
            }
            const uint8_t* qs = blk + kQsOff;
            __m256i sumi = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j) {
                const __m256i q4bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * j));
                __m256i ql = _mm256_and_si256(q4bits, m4);
                __m256i qh_nib = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
                if constexpr (QT == 13) {
                    const __m256i bm1 = _mm256_set1_epi8(static_cast<char>(1u << (2 * j)));
                    const __m256i bm2 = _mm256_set1_epi8(static_cast<char>(1u << (2 * j + 1)));
                    const __m256i hb_l =
                        _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bm1), bm1), m16);
                    const __m256i hb_h =
                        _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bm2), bm2), m16);
                    ql = _mm256_or_si256(ql, hb_l);
                    qh_nib = _mm256_or_si256(qh_nib, hb_h);
                }
                const __m256i scale_l = _mm256_shuffle_epi8(
                    scales, _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ4kScaleShuf[2 * j])));
                const __m256i scale_h = _mm256_shuffle_epi8(
                    scales, _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ4kScaleShuf[2 * j + 1])));
                const int off = 64 * j;
                const __m256i q8l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yt.qs + off));
                sumi = q4k_iq_acc(sumi, _mm256_maddubs_epi16(ql, q8l), scale_l);
                const __m256i q8h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yt.qs + off + 32));
                sumi = q4k_iq_acc(sumi, _mm256_maddubs_epi16(qh_nib, q8h), scale_h);
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(yd * dx), _mm256_cvtepi32_ps(sumi), acc);
        }
        if constexpr (QT == 12) {
            __m128 m = _mm_add_ps(accm, _mm_movehl_ps(accm, accm));
            m = _mm_add_ss(m, _mm_movehdup_ps(m));
            out[static_cast<size_t>(r) * static_cast<size_t>(out_stride)] = q4k_hsum8(acc) + _mm_cvtss_f32(m);
        } else {
            out[static_cast<size_t>(r) * static_cast<size_t>(out_stride)] = q4k_hsum8(acc) + summs;
        }
    }
}

// ---- Q5_1 / Q8_0: 32-value blocks, Q8_1 / Q8_0 activations --------------------------
template <int QT>
static inline void q32_decode_weight(const uint8_t* xb, float& dx, float& mx, __m256i& qx) noexcept {
    if constexpr (QT == 7) {
        dx = q4k_h2f(q4k_rd16(xb + 0));
        mx = q4k_h2f(q4k_rd16(xb + 2));
        const __m128i tmp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 8));
        __m256i nib = _mm256_inserti128_si256(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4), 1);
        nib = _mm256_and_si256(nib, _mm256_set1_epi8(0x0F));
        uint32_t qh;
        std::memcpy(&qh, xb + 4, 4);
        const __m256i spread = _mm256_shuffle_epi8(
            _mm256_set1_epi32(static_cast<int>(qh)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ51Spread)));
        const __m256i sel = _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ51BitSel));
        const __m256i hi = _mm256_cmpeq_epi8(_mm256_and_si256(spread, sel), sel);
        qx = _mm256_or_si256(nib, _mm256_and_si256(hi, _mm256_set1_epi8(0x10)));
    } else {
        dx = q4k_h2f(q4k_rd16(xb + 0));
        mx = 0.f;
        qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 2));
    }
}

template <int QT>
static inline void q32_dot_block(const uint8_t* yb, float dx, float mx, __m256i qx, __m256& acc,
                                 float& summs) noexcept {
    if constexpr (QT == 7) {
        const float dy = q4k_h2f(q4k_rd16(yb + 0));
        const float ys = q4k_h2f(q4k_rd16(yb + 2));
        const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb + 4));
        const __m256i p32 = q32_pairs(qx, qy);
#if MOE_TURBO_Q4K_EXPLICIT_FMA
        summs = std::fma(mx, ys, summs);
#else
        summs += mx * ys;
#endif
        const float d = dx * dy;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p32), acc);
    } else {
        const float dy = q4k_h2f(q4k_rd16(yb + 0));
        const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb + 2));
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        const __m256i sy = _mm256_sign_epi8(qy, qx);
        const __m256i p32 = q32_pairs(ax, sy);
        const float d = dx * dy;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p32), acc);
    }
}

template <int NT, int QT>
MOE_TURBO_Q4K_NOINLINE void q32_rows_core(int nb, const uint8_t* row, const void* const* y, float* out) noexcept {
    constexpr size_t kW = QT == 7 ? 24u : 34u;
    constexpr size_t kA = QT == 7 ? 36u : 34u;
    __m256 accf[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) {
        accf[t] = _mm256_setzero_ps();
        summs[t] = 0.f;
    }
    for (int i = 0; i < nb; ++i) {
        q32_prefetch<2, QT>(row, i);
        const uint8_t* xb = row + static_cast<size_t>(i) * kW;
        float dx, mx;
        __m256i qx;
        q32_decode_weight<QT>(xb, dx, mx, qx);
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = static_cast<const uint8_t*>(y[t]) + static_cast<size_t>(i) * kA;
            q32_dot_block<QT>(yb, dx, mx, qx, accf[t], summs[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        if constexpr (QT == 7)
            out[t] = q4k_hsum8(accf[t]) + summs[t];
        else
            out[t] = q4k_hsum8(accf[t]);
    }
}

template <int NT, int QT>
static void q32_multi_tile(int nb, int nr, float* out, int out_stride, const uint8_t* w, size_t row_bytes,
                           const void* const* y) noexcept {
    for (int r = 0; r < nr; ++r)
        q32_rows_core<NT, QT>(nb, w + static_cast<size_t>(r) * row_bytes, y,
                              out + static_cast<size_t>(r) * static_cast<size_t>(out_stride));
}

template <int PF, int QT>
static void q32_act1_stripe_impl(int nb, int nr, float* out, int out_stride, const uint8_t* w, const void* y0) noexcept {
    constexpr size_t kW = QT == 7 ? 24u : 34u;
    constexpr size_t kA = QT == 7 ? 36u : 34u;
    const size_t row_bytes = static_cast<size_t>(nb) * kW;
    const uint8_t* y = static_cast<const uint8_t*>(y0);
    for (int r = 0; r < nr; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * row_bytes;
        __m256 acc = _mm256_setzero_ps();
        float summs = 0.f;
        for (int i = 0; i < nb; ++i) {
            q32_prefetch<PF, QT>(row, i);
            const uint8_t* xb = row + static_cast<size_t>(i) * kW;
            float dx, mx;
            __m256i qx;
            q32_decode_weight<QT>(xb, dx, mx, qx);
            q32_dot_block<QT>(y + static_cast<size_t>(i) * kA, dx, mx, qx, acc, summs);
        }
        if constexpr (QT == 7)
            out[static_cast<size_t>(r) * static_cast<size_t>(out_stride)] = q4k_hsum8(acc) + summs;
        else
            out[static_cast<size_t>(r) * static_cast<size_t>(out_stride)] = q4k_hsum8(acc);
    }
}

template <int QT>
static void qk_dispatch_pf(int pf, int nb, int nr, float* out, int out_stride, const uint8_t* w,
                           const void* const* act_rows) noexcept {
    const block_q8_K* y0 = static_cast<const block_q8_K*>(act_rows[0]);
    switch (pf) {
        case 0: qk_act1_stripe_impl<0, QT>(nb, nr, out, out_stride, w, y0); break;
        case 1: qk_act1_stripe_impl<1, QT>(nb, nr, out, out_stride, w, y0); break;
        case 3: qk_act1_stripe_impl<3, QT>(nb, nr, out, out_stride, w, y0); break;
        case 4: qk_act1_stripe_impl<4, QT>(nb, nr, out, out_stride, w, y0); break;
        default: qk_act1_stripe_impl<2, QT>(nb, nr, out, out_stride, w, y0); break;
    }
}

template <int QT>
static void q32_dispatch_pf(int pf, int nb, int nr, float* out, int out_stride, const uint8_t* w,
                            const void* const* act_rows) noexcept {
    switch (pf) {
        case 0: q32_act1_stripe_impl<0, QT>(nb, nr, out, out_stride, w, act_rows[0]); break;
        case 1: q32_act1_stripe_impl<1, QT>(nb, nr, out, out_stride, w, act_rows[0]); break;
        case 3: q32_act1_stripe_impl<3, QT>(nb, nr, out, out_stride, w, act_rows[0]); break;
        case 4: q32_act1_stripe_impl<4, QT>(nb, nr, out, out_stride, w, act_rows[0]); break;
        default: q32_act1_stripe_impl<2, QT>(nb, nr, out, out_stride, w, act_rows[0]); break;
    }
}

template <int QT, int PF = 2>
static void qk_multi_dispatch(int nt, int nb, int nr, float* out, int out_stride, const uint8_t* w,
                              size_t row_bytes, const block_q8_K* const* y) noexcept {
    switch (nt) {
        case 1: qk_multi_tile<1, QT, PF>(nb, nr, out, out_stride, w, row_bytes, y); break;
        case 2: qk_multi_tile<2, QT, PF>(nb, nr, out, out_stride, w, row_bytes, y); break;
        case 3: qk_multi_tile<3, QT, PF>(nb, nr, out, out_stride, w, row_bytes, y); break;
        case 4: qk_multi_tile<4, QT, PF>(nb, nr, out, out_stride, w, row_bytes, y); break;
        case 5: qk_multi_tile<5, QT, PF>(nb, nr, out, out_stride, w, row_bytes, y); break;
        case 6: qk_multi_tile<6, QT, PF>(nb, nr, out, out_stride, w, row_bytes, y); break;
        case 7: qk_multi_tile<7, QT, PF>(nb, nr, out, out_stride, w, row_bytes, y); break;
        default: qk_multi_tile<8, QT, PF>(nb, nr, out, out_stride, w, row_bytes, y); break;
    }
}

template <int QT>
static inline void qk_multi_dispatch_pf(int pf, int nt, int nb, int nr, float* out, int out_stride, const uint8_t* w,
                                        size_t row_bytes, const block_q8_K* const* y) noexcept {
    if (pf == 5)
        qk_multi_dispatch<QT, 5>(nt, nb, nr, out, out_stride, w, row_bytes, y);
    else
        qk_multi_dispatch<QT>(nt, nb, nr, out, out_stride, w, row_bytes, y);
}

template <int QT>
static void q32_multi_dispatch(int nt, int nb, int nr, float* out, int out_stride, const uint8_t* w,
                               size_t row_bytes, const void* const* y) noexcept {
    switch (nt) {
        case 1: q32_multi_tile<1, QT>(nb, nr, out, out_stride, w, row_bytes, y); break;
        case 2: q32_multi_tile<2, QT>(nb, nr, out, out_stride, w, row_bytes, y); break;
        case 3: q32_multi_tile<3, QT>(nb, nr, out, out_stride, w, row_bytes, y); break;
        case 4: q32_multi_tile<4, QT>(nb, nr, out, out_stride, w, row_bytes, y); break;
        case 5: q32_multi_tile<5, QT>(nb, nr, out, out_stride, w, row_bytes, y); break;
        case 6: q32_multi_tile<6, QT>(nb, nr, out, out_stride, w, row_bytes, y); break;
        case 7: q32_multi_tile<7, QT>(nb, nr, out, out_stride, w, row_bytes, y); break;
        default: q32_multi_tile<8, QT>(nb, nr, out, out_stride, w, row_bytes, y); break;
    }
}

}  // namespace

void MOE_TURBO_Q4K_NAME(q4k_products)(int type, int n, int nr, int m, float* out, int out_stride, const uint8_t* w,
                                      size_t row_bytes, const void* const* act_rows, bool q5k_rowdot_min) noexcept {
    if (n <= 0 || nr <= 0 || m <= 0 || !out || !w || !act_rows || out_stride < m) return;
    const int pf = prefetch_mode();
    if (type == 12 || type == 13) {
        const size_t kB = type == 12 ? 144u : 176u;
        if ((n % 256) != 0) return;
        const int nb = n / 256;
        if (row_bytes != static_cast<size_t>(nb) * kB) return;
        if (m == 1 && !(type == 13 && q5k_rowdot_min)) {
            if (type == 12)
                qk_dispatch_pf<12>(pf, nb, nr, out, out_stride, w, act_rows);
            else
                qk_dispatch_pf<13>(pf, nb, nr, out, out_stride, w, act_rows);
            return;
        }
        const block_q8_K* const* y = reinterpret_cast<const block_q8_K* const*>(act_rows);
        for (int t0 = 0; t0 < m;) {
            const int nt = (m - t0) < 8 ? (m - t0) : 8;
            if (type == 12)
                qk_multi_dispatch_pf<12>(pf, nt, nb, nr, out + t0, out_stride, w, row_bytes, y + t0);
            else
                qk_multi_dispatch_pf<13>(pf, nt, nb, nr, out + t0, out_stride, w, row_bytes, y + t0);
            t0 += nt;
        }
        return;
    }
    if (type == 7 || type == 8) {
        const size_t wb = type == 7 ? 24u : 34u;
        if ((n % 32) != 0) return;
        const int nb = n / 32;
        if (row_bytes != static_cast<size_t>(nb) * wb) return;
        if (m == 1) {
            if (type == 7)
                q32_dispatch_pf<7>(pf, nb, nr, out, out_stride, w, act_rows);
            else
                q32_dispatch_pf<8>(pf, nb, nr, out, out_stride, w, act_rows);
            return;
        }
        for (int t0 = 0; t0 < m;) {
            const int nt = (m - t0) < 8 ? (m - t0) : 8;
            if (type == 7)
                q32_multi_dispatch<7>(nt, nb, nr, out + t0, out_stride, w, row_bytes, act_rows + t0);
            else
                q32_multi_dispatch<8>(nt, nb, nr, out + t0, out_stride, w, row_bytes, act_rows + t0);
            t0 += nt;
        }
    }
}

}  // namespace strata::poly::moe_turbo_q4k
