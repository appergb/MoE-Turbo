#pragma once

#include "../domain/ports.hpp"
#include "../domain/types.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace moe_turbo::lens {

/// Portable C++20 block-32 activation quantizer.
/// Uses symmetric range [-127, 127] so |x_s8| is strictly in [0, 127] and matches
/// the AVX2 quantizer's rounding and non-finite safety behavior.
inline void quantize_rows_scalar(const float* x_f32, int rows, int n_blocks,
                                 int8_t* x_s8, uint8_t* x_abs, float* x_scale) noexcept {
    if (!x_f32 || !x_s8 || !x_abs || !x_scale || rows <= 0 || n_blocks <= 0) return;
    const int n_embd = n_blocks * kBlockSize;
    for (int r = 0; r < rows; ++r) {
        const float* xr = x_f32 + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_embd);
        int8_t* s8r = x_s8 + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_embd);
        uint8_t* absr = x_abs + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_embd);
        float* scr = x_scale + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_blocks);
        for (int b = 0; b < n_blocks; ++b) {
            const int k0 = b * kBlockSize;
            float amax = 0.0f;
            bool finite_ok = true;
            for (int i = 0; i < kBlockSize; ++i) {
                const float v = xr[k0 + i];
                if (!std::isfinite(v)) {
                    finite_ok = false;
                    break;
                }
                const float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            if (!finite_ok || amax == 0.0f) {
                scr[b] = 0.0f;
                for (int i = 0; i < kBlockSize; ++i) {
                    s8r[k0 + i] = 0;
                    absr[k0 + i] = 0;
                }
                continue;
            }
            scr[b] = amax / 127.0f;
            const float inv = 127.0f / amax;
            for (int i = 0; i < kBlockSize; ++i) {
                int qi = static_cast<int>(std::nearbyint(xr[k0 + i] * inv));
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                s8r[k0 + i] = static_cast<int8_t>(qi);
                absr[k0 + i] = static_cast<uint8_t>(qi < 0 ? -qi : qi);
            }
        }
    }
}

/// Portable C++20 preemptible Q8_32 Router Lens GEMV kernel.
/// Computes bit-exact int32 block dot products matching the AVX2 and AVX-VNNI kernels,
/// and checks `preempt_fn` before starting and every 16 experts (`kPreemptQuadStride` quads).
inline bool score_q8_32_scalar(const QuadBlock* quads, int n_expert, int n_blocks,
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
        float acc[kMaxLensRows][kQuadSize]{};
        const QuadBlock* qbase = quads + static_cast<std::size_t>(q) * static_cast<std::size_t>(n_blocks);

        for (int b = 0; b < n_blocks; ++b) {
            const QuadBlock& qb = qbase[static_cast<std::size_t>(b)];
            const int k0 = b * kBlockSize;
            for (int r = 0; r < rows; ++r) {
                const int8_t* xs = x_s8 + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_embd) + k0;
                const float xsc = x_scale[static_cast<std::size_t>(r) * static_cast<std::size_t>(n_blocks) +
                                          static_cast<std::size_t>(b)];
                if (xsc == 0.0f) continue;

                for (int lane = 0; lane < kQuadSize; ++lane) {
                    int32_t dot = 0;
                    const int8_t* w = qb.w[lane];
                    // Bit-exact with _mm256_sign_epi8(w, x_s8) * x_abs for all values in [-127, 127].
                    for (int i = 0; i < kBlockSize; ++i) {
                        dot += static_cast<int32_t>(xs[i]) * static_cast<int32_t>(w[i]);
                    }
                    const float sc = qb.scale[lane] * xsc;
                    acc[r][lane] = std::fmaf(static_cast<float>(dot), sc, acc[r][lane]);
                }
            }
        }

        const int e0 = q * kQuadSize;
        const int lim = (e0 + kQuadSize <= n_expert) ? kQuadSize : (n_expert - e0);
        for (int r = 0; r < rows; ++r) {
            float* dst = out_scores + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_expert) + e0;
            for (int lane = 0; lane < lim; ++lane) {
                float v = acc[r][lane];
                if (bias) v += bias[e0 + lane];
                dst[lane] = v;
            }
        }
    }
    return true;
}

inline ScoreBackend scalar_backend() noexcept {
    return ScoreBackend{"scalar", &score_q8_32_scalar, &quantize_rows_scalar};
}

// Optional x86 SIMD entry points instantiated by cpu_iq_avx2_8row.cpp (AVX2+FMA) and
// cpu_iq_avxvnni_8row.cpp (AVX-VNNI+FMA) via inference/experts/lens/compute/simd_kernels.hpp.
// Never referenced unless the Composition Root explicitly wires them under STRATA_POLY_HAVE_CPU_IQ8*.
void quantize_rows_avx2(const float* x_f32, int rows, int n_blocks,
                        int8_t* x_s8, uint8_t* x_abs, float* x_scale) noexcept;
bool score_q8_32_avx2(const QuadBlock* quads, int n_expert, int n_blocks,
                      const int8_t* x_s8, const uint8_t* x_abs, const float* x_scale,
                      int rows, const float* bias, float* out_scores,
                      PreemptCallbackFn preempt_fn, void* preempt_ctx) noexcept;
bool score_q8_32_avxvnni(const QuadBlock* quads, int n_expert, int n_blocks,
                         const int8_t* x_s8, const uint8_t* x_abs, const float* x_scale,
                         int rows, const float* bias, float* out_scores,
                         PreemptCallbackFn preempt_fn, void* preempt_ctx) noexcept;

}  // namespace moe_turbo::lens
