// q4k_parity.cpp - x86 hardware bitwise parity test for the MoE Turbo Q4_K-family
// compute kernels (cpu_q4k_compute.inc) against the baseline kernels selected by
// strata::quant / cpu_experts() on the same machine:
//   Q4_K (12) / Q5_K (13): m=1 one-row dot, m>1 cpu_iq8_dot_rows 8-row kernel,
//   Q5_1 (7) / Q8_0 (8):   one-row dot (and Q8_0/Q4_K x4 for m=1 nr=4).
// Build on Windows/x86 against the patched engine (see README.md):
//   sources: q4k_parity.cpp, engine/src/poly/cpu_experts.cpp
//   libs:    strata_poly_cpu_iq8, strata_quant, Threads::Threads
// Exit: 0 pass, 77 skipped (no AVX2), 1 fail.
#include "cpu_experts.hpp"
#include "cpu_iq_avx2_8row.hpp"
#include "cpu_q4k_compute.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace Q = strata::quant;
namespace P = strata::poly;
namespace mt = strata::poly::moe_turbo_q4k;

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

size_t wblock_bytes(int type) {
    return type == 12 ? 144u : type == 13 ? 176u : type == 7 ? 24u : 34u;
}

void fill_weight_row(int type, uint8_t* bytes, int n, std::mt19937& rng, int kind, bool extreme) {
    const int blck = (type == 12 || type == 13) ? 256 : 32;
    const size_t bb = wblock_bytes(type);
    const int nb = n / blck;
    for (int i = 0; i < nb; ++i) {
        uint8_t* b = bytes + static_cast<size_t>(i) * bb;
        if (extreme) {
            for (size_t k = 0; k < bb; ++k) b[k] = ((rng() & 1u) ? 0xffu : 0x00u);
        } else {
            for (size_t k = 0; k < bb; ++k) b[k] = static_cast<uint8_t>(rng());
        }
        const uint16_t d = finite_scale_half(rng, kind);
        std::memcpy(b, &d, 2);
        if (type == 12 || type == 13 || type == 7) {
            const uint16_t dm = finite_scale_half(rng, kind);
            std::memcpy(b + 2, &dm, 2);
        }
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
        std::printf("q4k_parity: host has no AVX2 (skip)\n");
        return 77;
    }
    const Q::Arith arith = Q::default_arith();
    std::printf("q4k_parity: isa=%s\n", Q::isa_name(Q::best_isa()));
    std::mt19937 rng(0x51a7c0deu);
    int failures = 0;
    long long checked = 0;
    using Fn = void (*)(int, int, int, int, float*, int, const uint8_t*, size_t, const void* const*, bool);
    struct Kern {
        const char* name;
        Fn fn;
    };
    std::vector<Kern> kernels_new = {{"avx2", &mt::q4k_products_avx2}};
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
    kernels_new.push_back({"avxvnni", &mt::q4k_products_avxvnni});
#endif

    for (int type : {12, 13, 7, 8}) {
        const Q::TypeInfo* ti = Q::type_info(type);
        const Q::ActKernel* act = Q::act_kernel(ti->act, arith);
        const Q::DotKernel* one = Q::dot_kernel(ti->type, arith);
        Q::DotKernel const* kernel_list[8];
        const int nk = Q::dot_kernels(ti->type, arith, kernel_list, 8);
        std::vector<const Q::DotKernel*> refs;
        for (int i = 0; i < nk; ++i)
            if (Q::isa_ok(kernel_list[i]->isa) && Q::dot_kernel_on(*kernel_list[i])) refs.push_back(kernel_list[i]);
        if (!act || !one) {
            std::printf("q4k_parity: missing baseline kernel for type %d (skip)\n", type);
            return 77;
        }
        const P::CpuDotX4 x4 = P::cpu_dot_x4(type);
        const int blck = (type == 12 || type == 13) ? 256 : 32;
        const size_t wb = wblock_bytes(type);
        const std::vector<int> ns = (type == 12 || type == 13) ? std::vector<int>{256, 512, 2048, 4096}
                                                                : std::vector<int>{64, 128, 512, 2048};
        for (const Kern& kn : kernels_new) {
            for (int variant = 0; variant < 4; ++variant) {
                for (int n : ns) {
                    const int nb = n / blck;
                    const size_t row_bytes = static_cast<size_t>(nb) * wb;
                    const size_t arow = Q::row_bytes((int) ti->act, n);
                    for (int nr : {1, 2, 4}) {
                        for (int m : {1, 2, 3, 4, 5, 7, 8, 9, 13, 16}) {
                            const int stride = m + 3;
                            for (int trial = 0; trial < 2; ++trial) {
                                std::vector<uint8_t> w(static_cast<size_t>(nr) * row_bytes);
                                for (int r = 0; r < nr; ++r)
                                    fill_weight_row(type, w.data() + static_cast<size_t>(r) * row_bytes, n, rng, variant,
                                                    (variant == 3 && (trial & 1)) || (trial == 1 && (rng() % 4) == 0));
                                std::vector<uint8_t> a;
                                fill_acts(act->fn, arow, n, m, rng, a, variant == 2 ? 2 : (variant == 1 ? 1 : 0));
                                std::vector<const void*> ap(static_cast<size_t>(m));
                                for (int k = 0; k < m; ++k) ap[static_cast<size_t>(k)] = a.data() + static_cast<size_t>(k) * arow;
                                std::vector<float> got(static_cast<size_t>(nr) * stride, -123.f);
                                kn.fn(type, n, nr, m, got.data(), stride, w.data(), row_bytes, ap.data(), false);
                                for (int r = 0; r < nr; ++r) {
                                    const uint8_t* wrow = w.data() + static_cast<size_t>(r) * row_bytes;
                                    // One-row baseline kernels (all registered on this host).
                                    for (int k = 0; k < m; ++k) {
                                        for (const Q::DotKernel* ker : refs) {
                                            float ref = 0.f;
                                            ker->fn(n, &ref, wrow, ap[static_cast<size_t>(k)]);
                                            const float have = got[static_cast<size_t>(r) * stride + k];
                                            ++checked;
                                            // Q5_K opt vs multi-token 8-row baseline differ in min-term rounding:
                                            // the engine uses opt for m==1 and the 8-row kernel for m>1.
                                            if (type == 13 && m > 1) continue;
                                            if (!bits_equal(ref, have) && failures++ < 12) {
                                                uint32_t rb, hb;
                                                std::memcpy(&rb, &ref, 4);
                                                std::memcpy(&hb, &have, 4);
                                                std::printf("FAIL %s ref=%s type=%d n=%d nr=%d m=%d var=%d r=%d k=%d ref=%g(%08x) got=%g(%08x)\n",
                                                            kn.name, ker->name, type, n, nr, m, variant, r, k, ref, rb, have, hb);
                                            }
                                        }
                                    }
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
                                    if ((type == 12 || type == 13) && m > 1) {
                                        std::vector<float> ref(static_cast<size_t>(m));
                                        P::cpu_iq8_dot_rows(type, n, m, ref.data(), wrow, ap.data());
                                        for (int k = 0; k < m; ++k) {
                                            const float have = got[static_cast<size_t>(r) * stride + k];
                                            ++checked;
                                            if (!bits_equal(ref[static_cast<size_t>(k)], have) && failures++ < 12) {
                                                uint32_t rb, hb;
                                                std::memcpy(&rb, &ref[static_cast<size_t>(k)], 4);
                                                std::memcpy(&hb, &have, 4);
                                                std::printf("FAIL %s iq8 type=%d n=%d nr=%d m=%d var=%d r=%d k=%d ref=%g(%08x) got=%g(%08x)\n",
                                                            kn.name, type, n, nr, m, variant, r, k, ref[static_cast<size_t>(k)], rb, have, hb);
                                            }
                                        }
                                    }
#endif
                                    if (m == 1 && nr == 4 && x4.four != nullptr) {
                                        float o[4];
                                        x4.four(n, o, w.data(), row_bytes, ap[0]);
                                        for (int q = 0; q < 4; ++q) {
                                            const float have = got[static_cast<size_t>(q) * stride];
                                            ++checked;
                                            if (!bits_equal(o[q], have) && failures++ < 12)
                                                std::printf("FAIL %s x4 type=%d n=%d var=%d q=%d ref=%g got=%g\n", kn.name, type, n, variant, q, o[q], have);
                                        }
                                    }
                                }
                                for (int r = 0; r < nr; ++r)
                                    for (int k = m; k < stride; ++k)
                                        if (got[static_cast<size_t>(r) * stride + k] != -123.f && failures++ < 12)
                                            std::printf("FAIL %s padding written type=%d\n", kn.name, type);
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
                                if (type == 13 && m == 1) {
                                    // Q5_K single-token row-dot min style (down inside a
                                    // run >= min_m, or MIN_M=1): compare CPU IQ8 m=1 path.
                                    std::vector<float> got2(static_cast<size_t>(nr) * stride, -321.f);
                                    kn.fn(type, n, nr, 1, got2.data(), stride, w.data(), row_bytes, ap.data(), true);
                                    for (int r = 0; r < nr; ++r) {
                                        float ref = 0.f;
                                        P::cpu_iq8_dot_rows(type, n, 1, &ref, w.data() + static_cast<size_t>(r) * row_bytes,
                                                            ap.data());
                                        const float have = got2[static_cast<size_t>(r) * stride];
                                        ++checked;
                                        if (!bits_equal(ref, have) && failures++ < 12) {
                                            uint32_t rb, hb;
                                            std::memcpy(&rb, &ref, 4);
                                            std::memcpy(&hb, &have, 4);
                                            std::printf("FAIL %s q5k-rowdot type=%d n=%d var=%d r=%d ref=%g(%08x) got=%g(%08x)\n",
                                                        kn.name, type, n, variant, r, ref, rb, have, hb);
                                        }
                                    }
                                }
#endif
                            }
                        }
                    }
                }
            }
        }
    }
    // Prefetch-mode sweep including the bounded cross-row rolling mode 5 of the
    // multi-token Q4_K/Q5_K kernels (default 2 vs 5 for prefill; 0..4 unchanged).
    for (const Kern& kn : kernels_new) {
        for (int pf = 0; pf <= 5; ++pf) {
            mt::override_prefetch(pf);
            for (int type : {12, 13}) {
                const Q::TypeInfo* ti = Q::type_info(type);
                const Q::ActKernel* act = Q::act_kernel(ti->act, arith);
                Q::DotKernel const* kernel_list[8];
                const int nk = Q::dot_kernels(ti->type, arith, kernel_list, 8);
                std::vector<const Q::DotKernel*> refs;
                for (int i = 0; i < nk; ++i)
                    if (Q::isa_ok(kernel_list[i]->isa) && Q::dot_kernel_on(*kernel_list[i])) refs.push_back(kernel_list[i]);
                if (!act || refs.empty()) {
                    std::printf("q4k_parity: missing baseline kernel for type %d (skip)\n", type);
                    return 77;
                }
                const size_t wb = wblock_bytes(type);
                for (int n : {512, 2048}) {
                    const int nb = n / 256;
                    const size_t row_bytes = static_cast<size_t>(nb) * wb;
                    const size_t arow = Q::row_bytes((int) ti->act, n);
                    for (int nr : {1, 2, 4}) {
                        for (int m : {1, 2, 8, 9, 16}) {
                            const int stride = m + 1;
                            std::vector<uint8_t> w(static_cast<size_t>(nr) * row_bytes);
                            for (int r = 0; r < nr; ++r)
                                fill_weight_row(type, w.data() + static_cast<size_t>(r) * row_bytes, n, rng, 0, false);
                            std::vector<uint8_t> a;
                            fill_acts(act->fn, arow, n, m, rng, a, 0);
                            std::vector<const void*> ap(static_cast<size_t>(m));
                            for (int k = 0; k < m; ++k)
                                ap[static_cast<size_t>(k)] = a.data() + static_cast<size_t>(k) * arow;
                            std::vector<float> got(static_cast<size_t>(nr) * stride, -123.f);
                            kn.fn(type, n, nr, m, got.data(), stride, w.data(), row_bytes, ap.data(), false);
                            for (int r = 0; r < nr; ++r) {
                                const uint8_t* wrow = w.data() + static_cast<size_t>(r) * row_bytes;
                                for (int k = 0; k < m; ++k) {
                                    const float have = got[static_cast<size_t>(r) * stride + k];
                                    if (!(type == 13 && m > 1)) {
                                        for (const Q::DotKernel* ker : refs) {
                                            float ref = 0.f;
                                            ker->fn(n, &ref, wrow, ap[static_cast<size_t>(k)]);
                                            ++checked;
                                            if (!bits_equal(ref, have) && failures++ < 12)
                                                std::printf("FAIL %s pf=%d ref=%s type=%d n=%d nr=%d m=%d r=%d k=%d\n",
                                                            kn.name, pf, ker->name, type, n, nr, m, r, k);
                                        }
                                    }
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
                                    if (m > 1) {
                                        std::vector<float> refm(static_cast<size_t>(m));
                                        P::cpu_iq8_dot_rows(type, n, m, refm.data(), wrow, ap.data());
                                        ++checked;
                                        if (!bits_equal(refm[static_cast<size_t>(k)], have) && failures++ < 12)
                                            std::printf("FAIL %s pf=%d iq8 type=%d n=%d nr=%d m=%d r=%d k=%d\n",
                                                        kn.name, pf, type, n, nr, m, r, k);
                                    }
#endif
                                }
                                for (int k = m; k < stride; ++k)
                                    if (got[static_cast<size_t>(r) * stride + k] != -123.f && failures++ < 12)
                                        std::printf("FAIL %s pf=%d padding type=%d n=%d nr=%d m=%d\n", kn.name, pf, type,
                                                    n, nr, m);
                            }
                            // Q5_K single-token row-dot min style runs the multi-row kernel (NT=1).
                            if (type == 13 && m == 1) {
                                std::vector<float> got2(static_cast<size_t>(nr) * stride, -321.f);
                                kn.fn(type, n, nr, 1, got2.data(), stride, w.data(), row_bytes, ap.data(), true);
                                for (int r = 0; r < nr; ++r) {
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
                                    float ref = 0.f;
                                    P::cpu_iq8_dot_rows(type, n, 1, &ref, w.data() + static_cast<size_t>(r) * row_bytes,
                                                        ap.data());
                                    ++checked;
                                    if (!bits_equal(ref, got2[static_cast<size_t>(r) * stride]) && failures++ < 12)
                                        std::printf("FAIL %s pf=%d q5k-rowdot type=%d n=%d nr=%d r=%d\n", kn.name, pf, type,
                                                    n, nr, r);
#endif
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    mt::override_prefetch(-1);
    std::printf("q4k_parity: %lld comparisons, %d failures: %s\n", checked, failures, failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
