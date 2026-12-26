// q5k_opt.inc - multi-token Q5_K Opt-min kernel (AVX2 and AVX-VNNI units).
//
// Included immediately after cpu_q4k_compute.inc by cpu_iq_avx2_8row.cpp and
// cpu_iq_avxvnni_8row.cpp, which provide MOE_TURBO_Q4K_VNNI, the same weight
// decode helpers (qk_decode_block, q4k scale shuffle table, qk_prefetch,
// iq_acc/VNNI accumulation, hsum8) and MOE_TURBO_Q4K_EXPLICIT_FMA.
//
// Numeric contract: every token executes the exact dmin arithmetic of the
// official single-row dot_q5_K_q8_K_opt kernel (and qk_act1_stripe_impl<13>):
//   4-lane int32 product -> integer horizontal sum -> float min_term ->
//   per-block scalar summs accumulation (fma or += dmin*min_term under the same
//   contraction macro as the single path), then hsum8(accf) + summs.
// Each weight block is decoded once and applied to up to NT (<=8) tokens; the
// exported dispatcher chunks m > 8 into 8-token calls, matching the existing
// Q4_K/Q5_K multi-token contract and keeping the caller's out_stride layout.

#if !defined(MOE_TURBO_Q5K_OPT_NAME)
#error "q5k_opt.inc requires MOE_TURBO_Q5K_OPT_NAME"
#endif

namespace strata::poly::moe_turbo_q4k {
namespace {

template <int NT, int PF>
MOE_TURBO_Q4K_NOINLINE void q5k_opt_rows_core(int nb, const uint8_t* row, const block_q8_K* const* y,
                                              __m256* accf, float* summs, qk_pf5_state* pf) noexcept {
    constexpr size_t kB = 176u;
    constexpr int kQsOff = 48;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m16 = _mm256_set1_epi8(0x10);
    const __m128i mzero = _mm_setzero_si128();
    const uint8_t* pf_ptr = nullptr;
    const uint8_t* pf_end = nullptr;
    if constexpr (PF == 5) {
        pf_ptr = pf->ptr;
        pf_end = pf->end;
    }
    (void) pf;
    (void) pf_ptr;
    (void) pf_end;
    for (int i = 0; i < nb; ++i) {
        if constexpr (PF == 5) {
            if (pf_ptr < pf_end) {
                qk_prefetch_block5<13>(pf_ptr);
                pf_ptr += kB;
            }
        } else {
            qk_prefetch<2, 13>(row, i);
        }
        const uint8_t* blk = row + static_cast<size_t>(i) * kB;
        float dx, dminx;
        __m256i mins_and_scales, qh = _mm256_setzero_si256();
        qk_decode_block<13>(blk, dx, dminx, mins_and_scales, qh);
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
            const __m256i bm1 = _mm256_set1_epi8(static_cast<char>(1u << (2 * j)));
            const __m256i bm2 = _mm256_set1_epi8(static_cast<char>(1u << (2 * j + 1)));
            const __m256i hb_l = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bm1), bm1), m16);
            const __m256i hb_h = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bm2), bm2), m16);
            ql = _mm256_or_si256(ql, hb_l);
            qh_nib = _mm256_or_si256(qh_nib, hb_h);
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
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            const float min_term = static_cast<float>(_mm_extract_epi32(hsum, 0));
#if MOE_TURBO_Q4K_EXPLICIT_FMA
            summs[t] = std::fma(dmin, min_term, summs[t]);
#else
            summs[t] += dmin * min_term;
#endif
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd * dx), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
        }
    }
    if constexpr (PF == 5) pf->ptr = pf_ptr;
}

template <int NT, int PF>
static void q5k_opt_multi_tile(int nb, int nr, float* out, int out_stride, const uint8_t* w, size_t row_bytes,
                               const block_q8_K* const* y) noexcept {
    qk_pf5_state pf{nullptr, nullptr};
    if constexpr (PF == 5) {
        const uint8_t* const end = w + static_cast<size_t>(nr) * row_bytes;
        pf.end = end;
        pf.ptr = qk_prefetch_head5<13>(w, end);
    }
    (void) pf;
    for (int r = 0; r < nr; ++r) {
        alignas(32) __m256 accf[NT];
        alignas(32) float summs[NT];
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_setzero_ps();
            summs[t] = 0.f;
        }
        qk_pf5_state* pf_arg = nullptr;
        if constexpr (PF == 5) pf_arg = &pf;
        q5k_opt_rows_core<NT, PF>(nb, w + static_cast<size_t>(r) * row_bytes, y, accf, summs, pf_arg);
        float* dst = out + static_cast<size_t>(r) * static_cast<size_t>(out_stride);
        for (int t = 0; t < NT; ++t) dst[t] = q4k_hsum8(accf[t]) + summs[t];
    }
}

template <int NT>
static void q5k_opt_dispatch_pf(int pf, int nb, int nr, float* out, int out_stride, const uint8_t* w,
                                size_t row_bytes, const block_q8_K* const* y) noexcept {
    if (pf == 5)
        q5k_opt_multi_tile<NT, 5>(nb, nr, out, out_stride, w, row_bytes, y);
    else
        q5k_opt_multi_tile<NT, 2>(nb, nr, out, out_stride, w, row_bytes, y);
}

static void q5k_opt_dispatch(int pf, int nt, int nb, int nr, float* out, int out_stride, const uint8_t* w,
                             size_t row_bytes, const block_q8_K* const* y) noexcept {
    switch (nt) {
        case 1: q5k_opt_dispatch_pf<1>(pf, nb, nr, out, out_stride, w, row_bytes, y); break;
        case 2: q5k_opt_dispatch_pf<2>(pf, nb, nr, out, out_stride, w, row_bytes, y); break;
        case 3: q5k_opt_dispatch_pf<3>(pf, nb, nr, out, out_stride, w, row_bytes, y); break;
        case 4: q5k_opt_dispatch_pf<4>(pf, nb, nr, out, out_stride, w, row_bytes, y); break;
        case 5: q5k_opt_dispatch_pf<5>(pf, nb, nr, out, out_stride, w, row_bytes, y); break;
        case 6: q5k_opt_dispatch_pf<6>(pf, nb, nr, out, out_stride, w, row_bytes, y); break;
        case 7: q5k_opt_dispatch_pf<7>(pf, nb, nr, out, out_stride, w, row_bytes, y); break;
        default: q5k_opt_dispatch_pf<8>(pf, nb, nr, out, out_stride, w, row_bytes, y); break;
    }
}

}  // namespace

void MOE_TURBO_Q5K_OPT_NAME(q5k_opt_products)(int n, int nr, int m, float* out, int out_stride, const uint8_t* w,
                                               size_t row_bytes, const void* const* act_rows) noexcept {
    if (n <= 0 || (n % 256) != 0 || nr <= 0 || m <= 0 || out_stride < m || !out || !w || !act_rows) return;
    const int nb = n / 256;
    if (row_bytes != static_cast<size_t>(nb) * 176u) return;
    const int pf = prefetch_mode();
    const block_q8_K* const* y = reinterpret_cast<const block_q8_K* const*>(act_rows);
    for (int t0 = 0; t0 < m; t0 += 8) {
        const int nt = (m - t0) < 8 ? (m - t0) : 8;
        q5k_opt_dispatch(pf, nt, nb, nr, out + t0, out_stride, w, row_bytes, y + t0);
    }
}

}  // namespace strata::poly::moe_turbo_q4k
