// Parameterized AVX2+FMA / AVX-VNNI+FMA Router Lens Q8_32 kernels.
//
// Included by:
//   - engine/src/poly/cpu_iq_avx2_8row.cpp     (MOE_TURBO_LENS_VNNI=0, suffix _avx2)
//   - engine/src/poly/cpu_iq_avxvnni_8row.cpp  (MOE_TURBO_LENS_VNNI=1, suffix _avxvnni)
//   - offline SIMD emulation parity tests      (MOE_TURBO_LENS_EMU=1)
//
// Required macros before including this header:
//   MOE_TURBO_LENS_VNNI          0 (AVX2+FMA) or 1 (AVX2+FMA+AVX-VNNI)
//   MOE_TURBO_LENS_NAME(name)    name##_avx2 or name##_avxvnni
//
// No #pragma once: intentionally includable twice in different TUs with different ISA flags.

#if !defined(MOE_TURBO_LENS_VNNI) || !defined(MOE_TURBO_LENS_NAME)
#error "Define MOE_TURBO_LENS_VNNI and MOE_TURBO_LENS_NAME before including simd_kernels.hpp"
#endif

#include "scorer.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(MOE_TURBO_LENS_EMU)
#include <immintrin.h>
#endif

namespace moe_turbo::lens {

namespace {

// 8 int32 lanes, each the exact sum of 4 unsigned-byte ([0..127]) * signed-byte ([-127..127]) products.
// Pairwise sums are bounded by 2 * 127 * 127 = 32258 < 32767 (int16_t max), so AVX2 VPMADDUBSW never
// saturates and produces bit-identical int32 lanes to VEX VPDPBUSD and scalar int32 arithmetic.
static inline __m256i MOE_TURBO_LENS_NAME(lens_dot32_u8s8)(__m256i abs_x, __m256i signed_w) noexcept {
#if MOE_TURBO_LENS_VNNI
#if !defined(MOE_TURBO_LENS_EMU) && !defined(_MSC_VER) && \
    (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __m256i acc = _mm256_setzero_si256();
    // VEX-encoded AVX-VNNI (runs on Alder Lake / Raptor Lake hybrid CPUs without AVX-512).
    __asm__("vpdpbusd %2, %1, %0" : "+x"(acc) : "x"(abs_x), "x"(signed_w));
    return acc;
#else
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), abs_x, signed_w);
#endif
#else
    const __m256i p16 = _mm256_maddubs_epi16(abs_x, signed_w);
    return _mm256_madd_epi16(_mm256_set1_epi16(1), p16);
#endif
}

// Horizontally reduce four 8-lane int32 accumulators (for 4 experts) into one 4-lane __m128i:
// lane 0 = sum(d0), lane 1 = sum(d1), lane 2 = sum(d2), lane 3 = sum(d3).
static inline __m128i MOE_TURBO_LENS_NAME(lens_hsum4_epi32)(__m256i d0, __m256i d1, __m256i d2, __m256i d3) noexcept {
    const __m256i h01 = _mm256_hadd_epi32(d0, d1);
    const __m256i h23 = _mm256_hadd_epi32(d2, d3);
    const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
    const __m128i lo = _mm256_castsi256_si128(h0123);
    const __m128i hi = _mm256_extracti128_si256(h0123, 1);
    return _mm_add_epi32(lo, hi);
}

#if !MOE_TURBO_LENS_VNNI
static inline float lens_hmax_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    __m128 shuf = _mm_movehl_ps(m, m);
    m = _mm_max_ps(m, shuf);
    shuf = _mm_shuffle_ps(m, m, 0x55);
    m = _mm_max_ps(m, shuf);
    return _mm_cvtss_f32(m);
}
#endif

}  // namespace

#if !MOE_TURBO_LENS_VNNI
// Quantizer only needs AVX2+FMA and is emitted once (in the AVX2 TU) to avoid duplicate symbols.
void quantize_rows_avx2(const float* x_f32, int rows, int n_blocks,
                        int8_t* x_s8, uint8_t* x_abs, float* x_scale) noexcept {
    if (!x_f32 || !x_s8 || !x_abs || !x_scale || rows <= 0 || n_blocks <= 0) return;
    const int n_embd = n_blocks * kBlockSize;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 v_min = _mm256_set1_ps(-127.0f);
    const __m256 v_max = _mm256_set1_ps(127.0f);
    const __m256i zero256 = _mm256_setzero_si256();
    // De-interleave packus/packs lane swap from [a0..a3, c0..c3, a4..a7, c4..c7] -> sequential [0..31].
    const __m256i perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for (int r = 0; r < rows; ++r) {
        const float* xr = x_f32 + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_embd);
        int8_t* s8r = x_s8 + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_embd);
        uint8_t* absr = x_abs + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_embd);
        float* scr = x_scale + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_blocks);

        for (int b = 0; b < n_blocks; ++b) {
            const int k0 = b * kBlockSize;
            const __m256 v0 = _mm256_loadu_ps(xr + k0 + 0);
            const __m256 v1 = _mm256_loadu_ps(xr + k0 + 8);
            const __m256 v2 = _mm256_loadu_ps(xr + k0 + 16);
            const __m256 v3 = _mm256_loadu_ps(xr + k0 + 24);

            // Detect NaN/Inf across all 32 floats: (v - v) == 0 iff v is finite.
            const __m256 f0 = _mm256_cmp_ps(_mm256_sub_ps(v0, v0), _mm256_setzero_ps(), _CMP_EQ_OQ);
            const __m256 f1 = _mm256_cmp_ps(_mm256_sub_ps(v1, v1), _mm256_setzero_ps(), _CMP_EQ_OQ);
            const __m256 f2 = _mm256_cmp_ps(_mm256_sub_ps(v2, v2), _mm256_setzero_ps(), _CMP_EQ_OQ);
            const __m256 f3 = _mm256_cmp_ps(_mm256_sub_ps(v3, v3), _mm256_setzero_ps(), _CMP_EQ_OQ);
            const __m256 all_f = _mm256_and_ps(_mm256_and_ps(f0, f1), _mm256_and_ps(f2, f3));
            if (_mm256_movemask_ps(all_f) != 0xFF) {
                scr[b] = 0.0f;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(s8r + k0), zero256);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(absr + k0), zero256);
                continue;
            }

            const __m256 a0 = _mm256_andnot_ps(sign_mask, v0);
            const __m256 a1 = _mm256_andnot_ps(sign_mask, v1);
            const __m256 a2 = _mm256_andnot_ps(sign_mask, v2);
            const __m256 a3 = _mm256_andnot_ps(sign_mask, v3);
            const __m256 m01 = _mm256_max_ps(a0, a1);
            const __m256 m23 = _mm256_max_ps(a2, a3);
            const float amax = lens_hmax_ps(_mm256_max_ps(m01, m23));
            if (amax == 0.0f) {
                scr[b] = 0.0f;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(s8r + k0), zero256);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(absr + k0), zero256);
                continue;
            }

            scr[b] = amax / 127.0f;
            const __m256 vinv = _mm256_set1_ps(127.0f / amax);
            constexpr int kRound = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
            const __m256i i0 = _mm256_cvtps_epi32(
                _mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_round_ps(_mm256_mul_ps(v0, vinv), kRound))));
            const __m256i i1 = _mm256_cvtps_epi32(
                _mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_round_ps(_mm256_mul_ps(v1, vinv), kRound))));
            const __m256i i2 = _mm256_cvtps_epi32(
                _mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_round_ps(_mm256_mul_ps(v2, vinv), kRound))));
            const __m256i i3 = _mm256_cvtps_epi32(
                _mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_round_ps(_mm256_mul_ps(v3, vinv), kRound))));

            // Pack 4x8 int32 -> 2x16 int16 -> 1x32 int8, then restore sequential lane order.
            const __m256i p01 = _mm256_packs_epi32(i0, i1);
            const __m256i p23 = _mm256_packs_epi32(i2, i3);
            const __m256i packed_interleaved = _mm256_packs_epi16(p01, p23);
            const __m256i packed = _mm256_permutevar8x32_epi32(packed_interleaved, perm_idx);
            const __m256i packed_abs = _mm256_abs_epi8(packed);

            _mm256_storeu_si256(reinterpret_cast<__m256i*>(s8r + k0), packed);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(absr + k0), packed_abs);
        }
    }
}
#endif

/// Preemptible Q8_32 Router Lens GEMV kernel (AVX2+FMA or AVX-VNNI+FMA).
/// Streams each 4-expert weight quad ONCE from L3/DDR5 while reusing it across all
/// `1..8` activation rows resident in L1d cache.
bool MOE_TURBO_LENS_NAME(score_q8_32)(const QuadBlock* quads, int n_expert, int n_blocks,
                                      const int8_t* x_s8, const uint8_t* x_abs, const float* x_scale,
                                      int rows, const float* bias, float* out_scores,
                                      PreemptCallbackFn preempt_fn, void* preempt_ctx) noexcept {
    if (!quads || !x_s8 || !x_abs || !x_scale || !out_scores ||
        n_expert <= 0 || n_expert > kMaxExperts || n_blocks <= 0 || n_blocks > kMaxBlocks ||
        rows <= 0 || rows > kMaxLensRows) {
        return false;
    }
    if (preempt_fn && preempt_fn(preempt_ctx)) return false;

    const int n_embd = n_blocks * kBlockSize;
    const int n_quads = (n_expert + kQuadSize - 1) / kQuadSize;

    for (int q = 0; q < n_quads; ++q) {
        if (q > 0 && (q & (kPreemptQuadStride - 1)) == 0 && preempt_fn && preempt_fn(preempt_ctx)) {
            return false;
        }

        __m128 acc[kMaxLensRows];
        for (int r = 0; r < rows; ++r) acc[r] = _mm_setzero_ps();

        const QuadBlock* qbase = quads + static_cast<std::size_t>(q) * static_cast<std::size_t>(n_blocks);
        for (int b = 0; b < n_blocks; ++b) {
            const QuadBlock& qb = qbase[static_cast<std::size_t>(b)];
            const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qb.w[0]));
            const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qb.w[1]));
            const __m256i w2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qb.w[2]));
            const __m256i w3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qb.w[3]));
            const __m128 wsc = _mm_load_ps(qb.scale);
            const int k0 = b * kBlockSize;

            for (int r = 0; r < rows; ++r) {
                const float xsc_scalar = x_scale[static_cast<std::size_t>(r) * static_cast<std::size_t>(n_blocks) +
                                                 static_cast<std::size_t>(b)];
                if (xsc_scalar == 0.0f) continue;

                const __m256i xs = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(x_s8 + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_embd) + k0));
                const __m256i xa = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(x_abs + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_embd) + k0));

                const __m256i d0 = MOE_TURBO_LENS_NAME(lens_dot32_u8s8)(xa, _mm256_sign_epi8(w0, xs));
                const __m256i d1 = MOE_TURBO_LENS_NAME(lens_dot32_u8s8)(xa, _mm256_sign_epi8(w1, xs));
                const __m256i d2 = MOE_TURBO_LENS_NAME(lens_dot32_u8s8)(xa, _mm256_sign_epi8(w2, xs));
                const __m256i d3 = MOE_TURBO_LENS_NAME(lens_dot32_u8s8)(xa, _mm256_sign_epi8(w3, xs));

                const __m128i dots4 = MOE_TURBO_LENS_NAME(lens_hsum4_epi32)(d0, d1, d2, d3);
                const __m128 fdots = _mm_cvtepi32_ps(dots4);
                const __m128 sc = _mm_mul_ps(wsc, _mm_set1_ps(xsc_scalar));
                acc[r] = _mm_fmadd_ps(fdots, sc, acc[r]);
            }
        }

        const int e0 = q * kQuadSize;
        const int lim = (e0 + kQuadSize <= n_expert) ? kQuadSize : (n_expert - e0);
        alignas(16) float btmp[kQuadSize] = {};
        if (bias) {
            for (int lane = 0; lane < lim; ++lane) btmp[lane] = bias[e0 + lane];
        }
        const __m128 vbias = bias ? _mm_load_ps(btmp) : _mm_setzero_ps();
        alignas(16) float tmp[kQuadSize];
        for (int r = 0; r < rows; ++r) {
            const __m128 total = bias ? _mm_add_ps(acc[r], vbias) : acc[r];
            _mm_store_ps(tmp, total);
            float* dst = out_scores + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_expert) + e0;
            for (int lane = 0; lane < lim; ++lane) dst[lane] = tmp[lane];
        }
    }
    return true;
}

}  // namespace moe_turbo::lens
