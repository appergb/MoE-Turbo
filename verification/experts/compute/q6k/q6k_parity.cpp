// q6k_parity.cpp - x86 hardware bitwise parity test for the MoE Turbo Q6_K compute
// kernels (cpu_q6k_compute.inc) against the baseline kernels selected by
// strata::quant / cpu_experts() on the same machine:
//   m = 1 one-row dot: dot_kernel(Q6_K, arith)->fn (dot_q6_K_q8_K_opt on AVX2 tier)
//   all m:             cpu_iq8_dot_rows(14, ...) (row_dot_q6k<NT> on AVX2/VNNI/AVX512)
//   m = 1 nr = 4:      cpu_dot_x4(14) where the selected tier has a four-row kernel
// Build on Windows/x86 against the patched engine (see README.md):
//   sources: q6k_parity.cpp, engine/src/poly/cpu_experts.cpp
//   libs:    strata_poly_cpu_iq8, strata_quant, Threads::Threads
// Exit: 0 pass, 77 skipped (no AVX2), 1 fail.
#include "cpu_experts.hpp"
#include "cpu_iq_avx2_8row.hpp"
#include "cpu_q6k_compute.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace Q = strata::quant;
namespace P = strata::poly;
namespace mt = strata::poly::moe_turbo_q6k;

namespace {

uint16_t finite_scale_half(std::mt19937& rng, int kind) {
    if (kind == 0) {
        static const uint16_t kSpecial[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3c00, 0xbc00,
                                            0x7bff, 0xfbff};
        if ((rng() % 8) == 0) return kSpecial[rng() % (sizeof(kSpecial) / sizeof(kSpecial[0]))];
    }
    const uint16_t sign = static_cast<uint16_t>((rng() & 1u) << 15);
    if (kind == 1) return static_cast<uint16_t>(sign | ((8u + rng() % 8u) << 10) | (rng() & 0x3ffu));
    return static_cast<uint16_t>(sign | ((rng() % 31u) << 10) | (rng() & 0x3ffu));
}

void fill_weight_row(uint8_t* bytes, int n, std::mt19937& rng, int kind, bool extreme) {
    const int nb = n / 256;
    for (int i = 0; i < nb; ++i) {
        uint8_t* b = bytes + static_cast<size_t>(i) * 210u;
        if (extreme) {
            for (size_t k = 0; k < 210u; ++k) b[k] = ((rng() & 1u) ? 0xffu : 0x00u);
        } else {
            for (size_t k = 0; k < 210u; ++k) b[k] = static_cast<uint8_t>(rng());
        }
        const uint16_t d = finite_scale_half(rng, kind);
        std::memcpy(b + 208u, &d, 2);
    }
}

void fill_acts(const Q::ActQuantFn act, size_t arow, int n, int m, std::mt19937& rng, std::vector<uint8_t>& a, int mode) {
    a.resize(static_cast<size_t>(m) * arow);
    std::vector<float> x(static_cast<size_t>(n));
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int k = 0; k < m; ++k) {
        for (int i = 0; i < n; ++i) {
            if (mode == 1) x[i] = (i & 1) ? -100.f : 100.f;
            else if (mode == 2) x[i] = 0.f;
            else x[i] = nd(rng) * (k % 4 == 0 ? 8.f : 1.f);
        }
        act(x.data(), a.data() + static_cast<size_t>(k) * arow, n);
    }
}

bool bits_equal(float a, float b) {
    uint32_t ab, bb;
    std::memcpy(&ab, &a, 4);
    std::memcpy(&bb, &b, 4);
    return ab == bb;
}

}  // namespace

int main() {
    if (!Q::isa_ok(Q::Isa::Avx2)) {
        std::printf("q6k_parity: host has no AVX2 (skip)\n");
        return 77;
    }
    const Q::Arith arith = Q::default_arith();
    std::printf("q6k_parity: isa=%s\n", Q::isa_name(Q::best_isa()));
    std::mt19937 rng(0x71364f00u);
    int failures = 0;
    long long checked = 0;

    using Fn = void (*)(int, int, int, int, float*, int, const uint8_t*, size_t, const void* const*);
    struct Kern {
        const char* name;
        Fn fn;
    };
    std::vector<Kern> kernels = {{"avx2", &mt::q6k_products_avx2}};
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
    kernels.push_back({"avxvnni", &mt::q6k_products_avxvnni});
#endif

    const Q::TypeInfo* ti = Q::type_info(14);
    const Q::ActKernel* act = Q::act_kernel(ti->act, arith);
    const Q::DotKernel* one = Q::dot_kernel(ti->type, arith);
    Q::DotKernel const* kernel_list[8];
    const int nk = Q::dot_kernels(ti->type, arith, kernel_list, 8);
    std::vector<const Q::DotKernel*> refs;
    for (int i = 0; i < nk; ++i)
        if (Q::isa_ok(kernel_list[i]->isa) && Q::dot_kernel_on(*kernel_list[i])) refs.push_back(kernel_list[i]);
    if (!act || !one || refs.empty()) {
        std::printf("q6k_parity: missing baseline kernel for type 14 (skip)\n");
        return 77;
    }
    const P::CpuDotX4 x4 = P::cpu_dot_x4(14);

    for (const Kern& kn : kernels) {
        for (int variant = 0; variant < 4; ++variant) {
            for (int n : {256, 512, 2048, 4096}) {
                const int nb = n / 256;
                const size_t row_bytes = static_cast<size_t>(nb) * 210u;
                const size_t arow = Q::row_bytes((int) ti->act, n);
                for (int nr : {1, 2, 4}) {
                    for (int m : {1, 2, 3, 4, 5, 7, 8, 9, 13, 16}) {
                        const int stride = m + 3;
                        for (int trial = 0; trial < 2; ++trial) {
                            std::vector<uint8_t> w(static_cast<size_t>(nr) * row_bytes);
                            for (int r = 0; r < nr; ++r)
                                fill_weight_row(w.data() + static_cast<size_t>(r) * row_bytes, n, rng, variant,
                                                (variant == 3 && (trial & 1)) || (trial == 1 && (rng() % 4) == 0));
                            std::vector<uint8_t> a;
                            fill_acts(act->fn, arow, n, m, rng, a, variant == 2 ? 2 : (variant == 1 ? 1 : 0));
                            std::vector<const void*> ap(static_cast<size_t>(m));
                            for (int k = 0; k < m; ++k) ap[static_cast<size_t>(k)] = a.data() + static_cast<size_t>(k) * arow;
                            std::vector<float> got(static_cast<size_t>(nr) * stride, -123.f);
                            kn.fn(14, n, nr, m, got.data(), stride, w.data(), row_bytes, ap.data());
                            for (int r = 0; r < nr; ++r) {
                                const uint8_t* wrow = w.data() + static_cast<size_t>(r) * row_bytes;
                                for (int k = 0; k < m; ++k) {
                                    const float have = got[static_cast<size_t>(r) * stride + k];
                                    // Every registered one-row baseline kernel of this arithmetic contract.
                                    for (const Q::DotKernel* ker : refs) {
                                        float ref = 0.f;
                                        ker->fn(n, &ref, wrow, ap[static_cast<size_t>(k)]);
                                        ++checked;
                                        if (!bits_equal(ref, have) && failures++ < 12) {
                                            uint32_t rb, hb;
                                            std::memcpy(&rb, &ref, 4);
                                            std::memcpy(&hb, &have, 4);
                                            std::printf("FAIL %s ref=%s n=%d nr=%d m=%d var=%d r=%d k=%d ref=%g(%08x) got=%g(%08x)\n",
                                                        kn.name, ker->name, n, nr, m, variant, r, k, ref, rb, have, hb);
                                        }
                                    }
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
                                    // Several-token baseline (row_dot_q6k<NT> in its selected tier).
                                    std::vector<float> ref(static_cast<size_t>(m));
                                    P::cpu_iq8_dot_rows(14, n, m, ref.data(), wrow, ap.data());
                                    for (int q = 0; q < m; ++q) {
                                        const float hq = got[static_cast<size_t>(r) * stride + q];
                                        ++checked;
                                        if (!bits_equal(ref[static_cast<size_t>(q)], hq) && failures++ < 12) {
                                            uint32_t rb, hb;
                                            std::memcpy(&rb, &ref[static_cast<size_t>(q)], 4);
                                            std::memcpy(&hb, &hq, 4);
                                            std::printf("FAIL %s iq8 n=%d nr=%d m=%d var=%d r=%d q=%d ref=%g(%08x) got=%g(%08x)\n",
                                                        kn.name, n, nr, m, variant, r, q, ref[static_cast<size_t>(q)], rb, hq, hb);
                                        }
                                    }
#endif
                                }
                            }
                            if (m == 1 && nr == 4 && x4.four != nullptr) {
                                float o[4];
                                x4.four(n, o, w.data(), row_bytes, ap[0]);
                                for (int q = 0; q < 4; ++q) {
                                    const float have = got[static_cast<size_t>(q) * stride];
                                    ++checked;
                                    if (!bits_equal(o[q], have) && failures++ < 12)
                                        std::printf("FAIL %s x4 n=%d q=%d ref=%g got=%g\n", kn.name, n, q, o[q], have);
                                }
                            }
                            for (int r = 0; r < nr; ++r)
                                for (int k = m; k < stride; ++k)
                                    if (got[static_cast<size_t>(r) * stride + k] != -123.f && failures++ < 12)
                                        std::printf("FAIL %s padding written n=%d nr=%d m=%d r=%d k=%d\n", kn.name, n, nr, m, r, k);
                        }
                    }
                }
            }
        }
    }
    for (const Kern& kn : kernels) {
        for (int pf = 0; pf <= 4; ++pf) {
            mt::override_prefetch(pf);
            for (int m : {1, 2, 8, 9}) {
                const int n = 512, nr = 4, stride = m + 1;
                const size_t row_bytes = 2 * 210u;
                const size_t arow = Q::row_bytes((int) ti->act, n);
                std::vector<uint8_t> w(static_cast<size_t>(nr) * row_bytes);
                for (int r = 0; r < nr; ++r) fill_weight_row(w.data() + static_cast<size_t>(r) * row_bytes, n, rng, 0, false);
                std::vector<uint8_t> a;
                fill_acts(act->fn, arow, n, m, rng, a, 0);
                std::vector<const void*> ap(static_cast<size_t>(m));
                for (int k = 0; k < m; ++k) ap[static_cast<size_t>(k)] = a.data() + static_cast<size_t>(k) * arow;
                std::vector<float> got(static_cast<size_t>(nr) * stride, -321.f);
                kn.fn(14, n, nr, m, got.data(), stride, w.data(), row_bytes, ap.data());
                for (int r = 0; r < nr; ++r) {
                    const uint8_t* wrow = w.data() + static_cast<size_t>(r) * row_bytes;
                    float ref1 = 0.f;
                    one->fn(n, &ref1, wrow, ap[0]);
                    std::vector<float> refm(static_cast<size_t>(m), 0.f);
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
                    P::cpu_iq8_dot_rows(14, n, m, refm.data(), wrow, ap.data());
#else
                    for (int k = 0; k < m; ++k) one->fn(n, &refm[static_cast<size_t>(k)], wrow, ap[static_cast<size_t>(k)]);
#endif
                    for (int k = 0; k < m; ++k) {
                        const float have = got[static_cast<size_t>(r) * stride + k];
                        ++checked;
                        if (!bits_equal(refm[static_cast<size_t>(k)], have) && failures++ < 12) {
                            uint32_t rb, hb;
                            std::memcpy(&rb, &refm[static_cast<size_t>(k)], 4);
                            std::memcpy(&hb, &have, 4);
                            std::printf("FAIL %s pf=%d n=%d m=%d r=%d k=%d ref=%g(%08x) got=%g(%08x)\n", kn.name, pf, n, m, r, k,
                                        refm[static_cast<size_t>(k)], rb, have, hb);
                        }
                        if (m == 1) {
                            ++checked;
                            if (!bits_equal(ref1, have) && failures++ < 12)
                                std::printf("FAIL %s pf=%d one n=%d r=%d ref=%g got=%g\n", kn.name, pf, n, r, ref1, have);
                        }
                    }
                }
            }
        }
    }
    mt::override_prefetch(-1);
    std::printf("q6k_parity: %lld comparisons, %d failures: %s\n", checked, failures, failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
