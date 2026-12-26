// fused_gu.inc - single-token fused gate+up row-pair kernel for Q4_K / Q5_K.
//
// Included by the existing AVX2 and AVX-VNNI x86 kernel translation units
// immediately after cpu_q4k_compute.inc, which provides the decode helpers,
// scale tables, prefetch policy and VNNI accumulation used here.  No existing
// kernel source is modified: this file only adds a row-pair driver that loads
// each Q8_K activation block once for both the gate and the up weight row,
// keeping two independent weight streams in flight per core and preserving every
// per-row arithmetic operation and order of qk_act1_stripe_impl<PF, QT>.
//
// The including unit defines:
//   MOE_TURBO_BALANCE_NAME(name)   name_avx2 or name_avxvnni
// and has already defined MOE_TURBO_Q4K_VNNI / included cpu_q4k_compute.inc.

#if !defined(MOE_TURBO_BALANCE_NAME)
#error "fused_gu.inc requires MOE_TURBO_BALANCE_NAME"
#endif

namespace strata::poly::moe_turbo_q4k {
namespace {

template <int PF, int QT>
static inline void bal_pair_prefetch(const uint8_t* base, size_t bytes, size_t block) noexcept {
    if constexpr (PF != 0) {
        constexpr size_t kB = QT == 12 ? 144u : 176u;
        constexpr int kHint = PF == 4 ? _MM_HINT_T1 : _MM_HINT_T0;
        const size_t off = block * kB;
        if (off < bytes) {
            const char* const p = reinterpret_cast<const char*>(base + off);
            _mm_prefetch(p, kHint);
            _mm_prefetch(p + 64, kHint);
            _mm_prefetch(p + 128, kHint);
            if constexpr (kB > 160u) _mm_prefetch(p + 160, kHint);
        }
    }
}

template <int PF, int QT>
MOE_TURBO_Q4K_NOINLINE void bal_fused_gu_impl(int nb, int nr, float* out_g, float* out_u, int out_stride,
                                              const uint8_t* gate, const uint8_t* up, size_t row_bytes,
                                              const block_q8_K* y) noexcept {
    constexpr size_t kB = QT == 12 ? 144u : 176u;
    constexpr int kQsOff = QT == 12 ? 16 : 48;
    constexpr int kDist = PF == 1 ? 2 : (PF == 3 ? 8 : 4);
    const size_t total_blocks = static_cast<size_t>(nr) * static_cast<size_t>(nb);
    const size_t total_bytes = static_cast<size_t>(nr) * row_bytes;
    (void) total_blocks;
    (void) kDist;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m16 = _mm256_set1_epi8(0x10);
    const __m128i mzero = _mm_setzero_si128();

    for (int r = 0; r < nr; ++r) {
        const uint8_t* const grow = gate + static_cast<size_t>(r) * row_bytes;
        const uint8_t* const urow = up + static_cast<size_t>(r) * row_bytes;
        __m256 acc_g = _mm256_setzero_ps();
        __m256 acc_u = _mm256_setzero_ps();
        __m128 accm_g = _mm_setzero_ps();
        __m128 accm_u = _mm_setzero_ps();
        float summs_g = 0.f;
        float summs_u = 0.f;

        for (int i = 0; i < nb; ++i) {
            if constexpr (PF != 0) {
                const size_t flat = static_cast<size_t>(r) * static_cast<size_t>(nb) +
                                    static_cast<size_t>(i) + static_cast<size_t>(kDist);
                if (flat < total_blocks) {
                    bal_pair_prefetch<PF, QT>(gate, total_bytes, flat);
                    bal_pair_prefetch<PF, QT>(up, total_bytes, flat);
                }
            }
            const uint8_t* const bg = grow + static_cast<size_t>(i) * kB;
            const uint8_t* const bu = urow + static_cast<size_t>(i) * kB;
            float dx_g, dminx_g, dx_u, dminx_u;
            __m256i msg, msu;
            __m256i qhg = _mm256_setzero_si256();
            __m256i qhu = _mm256_setzero_si256();
            qk_decode_block<QT>(bg, dx_g, dminx_g, msg, qhg);
            qk_decode_block<QT>(bu, dx_u, dminx_u, msu, qhu);

            const __m128i mins_g = _mm256_extracti128_si256(msg, 1);
            const __m128i sc128_g = _mm256_castsi256_si128(msg);
            const __m256i scales_g = _mm256_inserti128_si256(_mm256_castsi128_si256(sc128_g), sc128_g, 1);
            const __m128i mins_u = _mm256_extracti128_si256(msu, 1);
            const __m128i sc128_u = _mm256_castsi256_si128(msu);
            const __m256i scales_u = _mm256_inserti128_si256(_mm256_castsi128_si256(sc128_u), sc128_u, 1);

            const block_q8_K& yt = y[i];
            const float yd = yt.d;
            const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yt.bsums));
            const __m128i q8s =
                _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod_g = _mm_madd_epi16(mins_g, q8s);
            const __m128i prod_u = _mm_madd_epi16(mins_u, q8s);
            if constexpr (QT == 12) {
                const float dmin_g = -yd * dminx_g;
                const float dmin_u = -yd * dminx_u;
                accm_g = _mm_fmadd_ps(_mm_set1_ps(dmin_g), _mm_cvtepi32_ps(prod_g), accm_g);
                accm_u = _mm_fmadd_ps(_mm_set1_ps(dmin_u), _mm_cvtepi32_ps(prod_u), accm_u);
            } else {
                const float dmin_g = -yd * dminx_g;
                const float dmin_u = -yd * dminx_u;
                const __m128i hsum_g = _mm_hadd_epi32(_mm_hadd_epi32(prod_g, mzero), mzero);
                const float min_g = static_cast<float>(_mm_extract_epi32(hsum_g, 0));
                const __m128i hsum_u = _mm_hadd_epi32(_mm_hadd_epi32(prod_u, mzero), mzero);
                const float min_u = static_cast<float>(_mm_extract_epi32(hsum_u, 0));
#if MOE_TURBO_Q4K_EXPLICIT_FMA
                summs_g = std::fma(dmin_g, min_g, summs_g);
                summs_u = std::fma(dmin_u, min_u, summs_u);
#else
                summs_g += dmin_g * min_g;
                summs_u += dmin_u * min_u;
#endif
            }

            const uint8_t* const qsg = bg + kQsOff;
            const uint8_t* const qsu = bu + kQsOff;
            __m256i sumi_g = _mm256_setzero_si256();
            __m256i sumi_u = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j) {
                const __m256i q4g = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qsg + 32 * j));
                __m256i qlg = _mm256_and_si256(q4g, m4);
                __m256i qhg_nib = _mm256_and_si256(_mm256_srli_epi16(q4g, 4), m4);
                const __m256i q4u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qsu + 32 * j));
                __m256i qlu = _mm256_and_si256(q4u, m4);
                __m256i qhu_nib = _mm256_and_si256(_mm256_srli_epi16(q4u, 4), m4);
                if constexpr (QT == 13) {
                    const __m256i bm1 = _mm256_set1_epi8(static_cast<char>(1u << (2 * j)));
                    const __m256i bm2 = _mm256_set1_epi8(static_cast<char>(1u << (2 * j + 1)));
                    const __m256i hb_lg = _mm256_and_si256(
                        _mm256_cmpeq_epi8(_mm256_and_si256(qhg, bm1), bm1), m16);
                    const __m256i hb_hg = _mm256_and_si256(
                        _mm256_cmpeq_epi8(_mm256_and_si256(qhg, bm2), bm2), m16);
                    qlg = _mm256_or_si256(qlg, hb_lg);
                    qhg_nib = _mm256_or_si256(qhg_nib, hb_hg);
                    const __m256i hb_lu = _mm256_and_si256(
                        _mm256_cmpeq_epi8(_mm256_and_si256(qhu, bm1), bm1), m16);
                    const __m256i hb_hu = _mm256_and_si256(
                        _mm256_cmpeq_epi8(_mm256_and_si256(qhu, bm2), bm2), m16);
                    qlu = _mm256_or_si256(qlu, hb_lu);
                    qhu_nib = _mm256_or_si256(qhu_nib, hb_hu);
                }
                const __m256i scale_lg = _mm256_shuffle_epi8(
                    scales_g, _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ4kScaleShuf[2 * j])));
                const __m256i scale_hg = _mm256_shuffle_epi8(
                    scales_g, _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ4kScaleShuf[2 * j + 1])));
                const __m256i scale_lu = _mm256_shuffle_epi8(
                    scales_u, _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ4kScaleShuf[2 * j])));
                const __m256i scale_hu = _mm256_shuffle_epi8(
                    scales_u, _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ4kScaleShuf[2 * j + 1])));
                const int off = 64 * j;
                const __m256i q8l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yt.qs + off));
                const __m256i q8h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yt.qs + off + 32));
                sumi_g = q4k_iq_acc(sumi_g, _mm256_maddubs_epi16(qlg, q8l), scale_lg);
                sumi_g = q4k_iq_acc(sumi_g, _mm256_maddubs_epi16(qhg_nib, q8h), scale_hg);
                sumi_u = q4k_iq_acc(sumi_u, _mm256_maddubs_epi16(qlu, q8l), scale_lu);
                sumi_u = q4k_iq_acc(sumi_u, _mm256_maddubs_epi16(qhu_nib, q8h), scale_hu);
            }
            acc_g = _mm256_fmadd_ps(_mm256_set1_ps(yd * dx_g), _mm256_cvtepi32_ps(sumi_g), acc_g);
            acc_u = _mm256_fmadd_ps(_mm256_set1_ps(yd * dx_u), _mm256_cvtepi32_ps(sumi_u), acc_u);
        }

        if constexpr (QT == 12) {
            __m128 mg = _mm_add_ps(accm_g, _mm_movehl_ps(accm_g, accm_g));
            mg = _mm_add_ss(mg, _mm_movehdup_ps(mg));
            out_g[static_cast<size_t>(r) * static_cast<size_t>(out_stride)] =
                q4k_hsum8(acc_g) + _mm_cvtss_f32(mg);
            __m128 mu = _mm_add_ps(accm_u, _mm_movehl_ps(accm_u, accm_u));
            mu = _mm_add_ss(mu, _mm_movehdup_ps(mu));
            out_u[static_cast<size_t>(r) * static_cast<size_t>(out_stride)] =
                q4k_hsum8(acc_u) + _mm_cvtss_f32(mu);
        } else {
            out_g[static_cast<size_t>(r) * static_cast<size_t>(out_stride)] = q4k_hsum8(acc_g) + summs_g;
            out_u[static_cast<size_t>(r) * static_cast<size_t>(out_stride)] = q4k_hsum8(acc_u) + summs_u;
        }
    }
}

template <int QT>
static void bal_fused_gu_pf(int pf, int nb, int nr, float* out_g, float* out_u, int out_stride,
                            const uint8_t* gate, const uint8_t* up, size_t row_bytes,
                            const block_q8_K* y) noexcept {
    switch (pf) {
        case 0: bal_fused_gu_impl<0, QT>(nb, nr, out_g, out_u, out_stride, gate, up, row_bytes, y); break;
        case 1: bal_fused_gu_impl<1, QT>(nb, nr, out_g, out_u, out_stride, gate, up, row_bytes, y); break;
        case 3: bal_fused_gu_impl<3, QT>(nb, nr, out_g, out_u, out_stride, gate, up, row_bytes, y); break;
        case 4: bal_fused_gu_impl<4, QT>(nb, nr, out_g, out_u, out_stride, gate, up, row_bytes, y); break;
        default: bal_fused_gu_impl<2, QT>(nb, nr, out_g, out_u, out_stride, gate, up, row_bytes, y); break;
    }
}

}  // namespace
}  // namespace strata::poly::moe_turbo_q4k

namespace moe_turbo::balance {

void MOE_TURBO_BALANCE_NAME(fused_gu)(int type, int n, int nr, float* out_g, float* out_u, int out_stride,
                                      const uint8_t* gate, const uint8_t* up, size_t row_bytes,
                                      const void* act0) noexcept {
    if ((type != 12 && type != 13) || n <= 0 || (n % 256) != 0 || nr <= 0 || out_stride < 1 || !out_g ||
        !out_u || !gate || !up || !act0) {
        return;
    }
    const int nb = n / 256;
    const size_t kB = type == 12 ? 144u : 176u;
    if (row_bytes != static_cast<size_t>(nb) * kB) return;
    const auto* const y = static_cast<const block_q8_K*>(act0);
    const int pf = strata::poly::moe_turbo_q4k::prefetch_mode();
    if (type == 12)
        strata::poly::moe_turbo_q4k::bal_fused_gu_pf<12>(pf, nb, nr, out_g, out_u, out_stride, gate, up,
                                                         row_bytes, y);
    else
        strata::poly::moe_turbo_q4k::bal_fused_gu_pf<13>(pf, nb, nr, out_g, out_u, out_stride, gate, up,
                                                         row_bytes, y);
}

}  // namespace moe_turbo::balance
