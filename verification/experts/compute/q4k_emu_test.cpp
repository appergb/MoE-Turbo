// q4k_emu_test.cpp - portable bitwise parity test of cpu_q4k_compute.inc's AVX2 and
// AVX-VNNI kernels against scalar models of the baseline kernels selected by
// strata::quant for the UD-Q4_K_XL expert formats:
//   Q4_K (12), Q5_K (13) against Q8_K; Q5_1 (7) against Q8_1; Q8_0 (8) against Q8_0.
// Builds and runs on any host (including arm64) via q4k_emu_simd.hpp; the authoritative
// hardware test is q4k_parity.cpp on x86 with real intrinsics.
#include "cpu_q4k_compute.hpp"
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace mt = strata::poly::moe_turbo_q4k;

namespace {

float half_to_float(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 127 - 15 + 1;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            bits = sign | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

void decode_k_scales(const uint8_t* scales, int sc[8], int mn[8]) {
    for (int j = 0; j < 8; ++j) {
        if (j < 4) {
            sc[j] = scales[j] & 63;
            mn[j] = scales[j + 4] & 63;
        } else {
            sc[j] = (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4);
            mn[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        }
    }
}

float hsum8_ref(const float acc[8]) {
    const float h0 = acc[4] + acc[0], h1 = acc[5] + acc[1], h2 = acc[6] + acc[2], h3 = acc[7] + acc[3];
    return (h0 + h2) + (h1 + h3);
}

// Exact scalar model of the Q4_K / Q5_K AVX2/VNNI dot: one int32 8-lane sum per block,
// one block-level float FMA into 8 lanes; the min term either in 4 float lanes (the
// multi-token / row_dot path) or one integer sum followed by a single float multiply-add
// (Q5_K opt, m == 1).
float ref_kdot(bool q5, bool opt_min, const uint8_t* wrow, const block_q8_K* y, int nb) {
    const size_t kB = q5 ? 176u : 144u;
    const int qs_off = q5 ? 48 : 16;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float accm[4] = {0, 0, 0, 0};
    float summs = 0.f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = wrow + static_cast<size_t>(i) * kB;
        const float dx = half_to_float(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
        const float dminx = half_to_float(static_cast<uint16_t>(blk[2] | (blk[3] << 8)));
        int sc[8], mn[8];
        decode_k_scales(blk + 4, sc, mn);
        const float yd = y[i].d;
        int16_t q8s[8];
        for (int k = 0; k < 8; ++k) {
            const uint16_t a = static_cast<uint16_t>(y[i].bsums[2 * k]);
            const uint16_t b = static_cast<uint16_t>(y[i].bsums[2 * k + 1]);
            q8s[k] = static_cast<int16_t>(a + b);
        }
        const float dmin = -yd * dminx;
        const uint8_t* qs = blk + qs_off;
        const uint8_t* qh = blk + 16;
        if (opt_min) {
            uint32_t h = 0;
            for (int k = 0; k < 4; ++k) {
                const uint32_t p = static_cast<uint32_t>(mn[2 * k] * static_cast<int>(q8s[2 * k])) +
                                   static_cast<uint32_t>(mn[2 * k + 1] * static_cast<int>(q8s[2 * k + 1]));
                h += p;
            }
            summs = std::fma(dmin, static_cast<float>(static_cast<int32_t>(h)), summs);
        } else {
            for (int k = 0; k < 4; ++k) {
                const uint32_t p = static_cast<uint32_t>(mn[2 * k] * static_cast<int>(q8s[2 * k])) +
                                   static_cast<uint32_t>(mn[2 * k + 1] * static_cast<int>(q8s[2 * k + 1]));
                accm[k] = std::fma(dmin, static_cast<float>(static_cast<int32_t>(p)), accm[k]);
            }
        }
        int32_t sumi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int j = 0; j < 4; ++j) {
            for (int half = 0; half < 2; ++half) {
                const int sub = 2 * j + half;
                const uint8_t* q4 = qs + 32 * j;
                const int8_t* q8 = y[i].qs + 32 * sub;
                for (int l = 0; l < 8; ++l) {
                    uint32_t p4 = 0;
                    for (int m = 0; m < 4; ++m) {
                        const int k = 4 * l + m;
                        const uint8_t byte = q4[k];
                        uint8_t qv = half == 0 ? (byte & 0x0f) : (byte >> 4);
                        if (q5) qv = static_cast<uint8_t>(qv | (((qh[k] >> (2 * j + half)) & 1) << 4));
                        p4 += static_cast<uint32_t>(qv * static_cast<int>(q8[k]));
                    }
                    sumi[l] = static_cast<int32_t>(static_cast<uint32_t>(sumi[l]) +
                                                   static_cast<uint32_t>(sc[sub] * static_cast<int32_t>(p4)));
                }
            }
        }
        const float d = yd * dx;
        for (int l = 0; l < 8; ++l) acc[l] = std::fma(d, static_cast<float>(sumi[l]), acc[l]);
    }
    const float hsum = hsum8_ref(acc);
    if (opt_min) return hsum + summs;
    const float msum = (accm[0] + accm[2]) + (accm[1] + accm[3]);
    return hsum + msum;
}

// Exact scalar model of dot_q5_1_q8_1 (AVX2/VNNI share identical integer lanes):
// 8 int32 lanes of 4 (5-bit value * signed q8) products; d = x.d * y.d FMA per block;
// summs += x.m * y.s scalar (FMA contraction, matching -ffp-contract=fast).
float ref_q51(const uint8_t* wrow, const block_q8_1* y, int nb) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float summs = 0.f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = wrow + static_cast<size_t>(i) * 24u;
        const float dx = half_to_float(static_cast<uint16_t>(xb[0] | (xb[1] << 8)));
        const float mx = half_to_float(static_cast<uint16_t>(xb[2] | (xb[3] << 8)));
        const uint32_t qh = static_cast<uint32_t>(xb[4]) | (static_cast<uint32_t>(xb[5]) << 8) |
                            (static_cast<uint32_t>(xb[6]) << 16) | (static_cast<uint32_t>(xb[7]) << 24);
        uint8_t q5[32];
        for (int l = 0; l < 32; ++l) {
            const uint8_t byte = xb[8 + (l & 15)];
            const uint8_t low = (l < 16) ? (byte & 0x0f) : (byte >> 4);
            q5[l] = static_cast<uint8_t>(low | (((qh >> l) & 1) << 4));
        }
        const float dy = half_to_float(y[i].d);
        const float ys = half_to_float(y[i].s);
        summs = std::fma(mx, ys, summs);
        const float d = dx * dy;
        for (int l = 0; l < 8; ++l) {
            uint32_t p = 0;
            for (int k = 0; k < 4; ++k) {
                const int idx = 4 * l + k;
                p += static_cast<uint32_t>(static_cast<int>(q5[idx]) * static_cast<int>(y[i].qs[idx]));
            }
            acc[l] = std::fma(d, static_cast<float>(static_cast<int32_t>(p)), acc[l]);
        }
    }
    return hsum8_ref(acc) + summs;
}

// Exact scalar model of dot_q8_0_q8_0 (opt / VNNI): sign trick applied bytewise, 8
// int32 lanes of 4 products, d = x.d * y.d per block.
float ref_q80(const uint8_t* wrow, const block_q8_0* y, int nb) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = wrow + static_cast<size_t>(i) * 34u;
        const float dx = half_to_float(static_cast<uint16_t>(xb[0] | (xb[1] << 8)));
        const float dy = half_to_float(y[i].d);
        const float d = dx * dy;
        uint8_t ax[32];
        int8_t sy[32];
        for (int k = 0; k < 32; ++k) {
            const uint8_t qxb = xb[2 + k];
            const int8_t qx = static_cast<int8_t>(qxb);
            const int8_t qy = y[i].qs[k];
            if (qx < 0) {
                ax[k] = qx == -128 ? 0x80u : static_cast<uint8_t>(-qx);
                sy[k] = qy == -128 ? -128 : static_cast<int8_t>(-qy);
            } else if (qx == 0) {
                ax[k] = 0;
                sy[k] = 0;
            } else {
                ax[k] = qxb;
                sy[k] = qy;
            }
        }
        for (int l = 0; l < 8; ++l) {
            uint32_t p = 0;
            for (int k = 0; k < 4; ++k) {
                const int idx = 4 * l + k;
                p += static_cast<uint32_t>(static_cast<int>(ax[idx]) * static_cast<int>(sy[idx]));
            }
            acc[l] = std::fma(d, static_cast<float>(static_cast<int32_t>(p)), acc[l]);
        }
    }
    return hsum8_ref(acc);
}

uint16_t finite_scale_half(std::mt19937& rng, int kind) {
    if (kind == 0) {
        static const uint16_t kSpecials[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3c00, 0xbc00,
                                             0x7bff, 0xfbff};
        if ((rng() % 8) == 0) return kSpecials[rng() % (sizeof(kSpecials) / sizeof(kSpecials[0]))];
    }
    const uint16_t sign = static_cast<uint16_t>((rng() & 1u) << 15);
    if (kind == 1) return static_cast<uint16_t>(sign | ((8u + rng() % 8u) << 10) | (rng() & 0x3ffu));
    return static_cast<uint16_t>(sign | ((rng() % 31u) << 10) | (rng() & 0x3ffu));
}

void fill_weight_block(int type, uint8_t* blk, std::mt19937& rng, int kind) {
    const size_t bytes = type == 12 ? 144 : type == 13 ? 176 : type == 7 ? 24 : 34;
    if (kind == 2) {
        for (size_t k = 0; k < bytes; ++k) blk[k] = (rng() & 1) ? 0xffu : 0x00u;
    } else {
        for (size_t k = 0; k < bytes; ++k) blk[k] = static_cast<uint8_t>(rng());
    }
    const uint16_t d = finite_scale_half(rng, kind);
    std::memcpy(blk, &d, 2);
    if (type == 12 || type == 13) {
        const uint16_t dm = finite_scale_half(rng, kind);
        std::memcpy(blk + 2, &dm, 2);
    } else if (type == 7) {
        const uint16_t m = finite_scale_half(rng, kind);
        std::memcpy(blk + 2, &m, 2);
    }
}

void fill_act_block(int type, uint8_t* blk, std::mt19937& rng, int kind) {
    const int mode = kind == 3 ? 0 : kind;
    if (type == 12 || type == 13) {
        block_q8_K y;
        float d = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) * 0.000125f;
        if ((rng() % 32) == 0) d = 0.f;
        y.d = d;
        for (int i = 0; i < 256; ++i) {
            if (mode == 2) y.qs[i] = 0;
            else if (mode == 1) y.qs[i] = (i & 1) ? -128 : 127;
            else y.qs[i] = static_cast<int8_t>(rng());
        }
        for (int g = 0; g < 16; ++g) {
            int s = 0;
            for (int k = 0; k < 16; ++k) s += y.qs[g * 16 + k];
            y.bsums[g] = static_cast<int16_t>(s);
        }
        if (kind == 3)
            for (int g = 0; g < 16; ++g) y.bsums[g] = static_cast<int16_t>(rng());
        std::memcpy(blk, &y, sizeof y);
    } else if (type == 7) {
        const uint16_t d = finite_scale_half(rng, mode == 2 ? 3 : 0);
        const uint16_t s = finite_scale_half(rng, mode == 2 ? 3 : 0);
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, &s, 2);
        for (int i = 0; i < 32; ++i) {
            const int8_t v = mode == 2 ? 0 : (mode == 1 ? ((i & 1) ? -127 : 127) : static_cast<int8_t>(rng()));
            blk[4 + i] = static_cast<uint8_t>(v);
        }
    } else {
        const uint16_t d = finite_scale_half(rng, mode == 2 ? 3 : 0);
        std::memcpy(blk, &d, 2);
        for (int i = 0; i < 32; ++i) {
            const int8_t v = mode == 2 ? 0 : (mode == 1 ? ((i & 1) ? -127 : 127) : static_cast<int8_t>(rng()));
            blk[2 + i] = static_cast<uint8_t>(v);
        }
    }
}

using Fn = void (*)(int, int, int, int, float*, int, const uint8_t*, size_t, const void* const*, bool);

// Prefetch recorder for the emulator wrappers (q4k_emu_avx2.cpp / q4k_emu_avxvnni.cpp):
// every _mm_prefetch in cpu_q4k_compute.inc becomes moe_turbo_q4k_emu_prefetch().
struct PfTrace {
    bool armed = false;
    bool ok = true;
    uintptr_t lo = 0, hi = 0;
    std::vector<uintptr_t> expect;
    size_t at = 0;
};
PfTrace g_pf_trace;

void pf_trace_record(uintptr_t a, int hint) noexcept {
    if (!g_pf_trace.armed) return;
    // Mode 5 must use T0 (3 on x86/emulator), stay inside [w, w + nr*row_bytes), and
    // issue exactly each block's line offsets in block order.
    if (hint != 3 || a < g_pf_trace.lo || a >= g_pf_trace.hi || g_pf_trace.at >= g_pf_trace.expect.size() ||
        a != g_pf_trace.expect[g_pf_trace.at])
        g_pf_trace.ok = false;
    ++g_pf_trace.at;
}

void pf_trace_arm(const uint8_t* w, size_t row_bytes, int nr, int nb, int m, int type) {
    const size_t kB = type == 12 ? 144u : 176u;
    g_pf_trace.ok = true;
    g_pf_trace.lo = reinterpret_cast<uintptr_t>(w);
    g_pf_trace.hi = reinterpret_cast<uintptr_t>(w + static_cast<size_t>(nr) * row_bytes);
    g_pf_trace.expect.clear();
    // m > 8 runs separate 8-token chunks; each chunk repeats the bounded row sweep.
    for (int chunk = 0; chunk < (m + 7) / 8; ++chunk)
        for (int blk = 0; blk < nr * nb; ++blk) {
            const uintptr_t b = reinterpret_cast<uintptr_t>(w + static_cast<size_t>(blk) * kB);
            g_pf_trace.expect.push_back(b);
            g_pf_trace.expect.push_back(b + 64);
            g_pf_trace.expect.push_back(b + 128);
            if (kB > 160) g_pf_trace.expect.push_back(b + 160);
        }
    g_pf_trace.at = 0;
    g_pf_trace.armed = true;
}

bool pf_trace_check(const char* kernel, int type, int n, int nr, int m) {
    g_pf_trace.armed = false;
    if (g_pf_trace.ok && g_pf_trace.at == g_pf_trace.expect.size()) return true;
    std::printf("PF_TRACE FAIL %s type=%d n=%d nr=%d m=%d at=%zu want=%zu ok=%d\n", kernel, type, n, nr, m,
                g_pf_trace.at, g_pf_trace.expect.size(), g_pf_trace.ok ? 1 : 0);
    return false;
}

bool compare_case(int type, int n, int nr, int m, int out_stride, int kind, std::mt19937& rng, const char* kernel, Fn fn,
                  bool rowdot_min = false, size_t w_off = 64, bool trace_pf5 = false) {
    const int blck = (type == 12 || type == 13) ? 256 : 32;
    const size_t wb = type == 12 ? 144 : type == 13 ? 176 : type == 7 ? 24 : 34;
    const size_t ab = (type == 12 || type == 13) ? 292 : type == 7 ? 36 : 34;
    const int nb = n / blck;
    const size_t row_bytes = static_cast<size_t>(nb) * wb;
    std::vector<uint8_t> wbuf(static_cast<size_t>(nr) * row_bytes + w_off + 64);
    uint8_t* w = wbuf.data() + w_off;
    for (int r = 0; r < nr; ++r)
        for (int i = 0; i < nb; ++i)
            fill_weight_block(type, w + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(i) * wb, rng, kind);
    const size_t astride = static_cast<size_t>(nb) * ab;
    std::vector<uint8_t> abuf(static_cast<size_t>(m) * astride + 64);
    std::vector<const void*> ap(static_cast<size_t>(m));
    for (int k = 0; k < m; ++k) {
        uint8_t* a = abuf.data() + 64 + static_cast<size_t>(k) * astride;
        for (int i = 0; i < nb; ++i) fill_act_block(type, a + static_cast<size_t>(i) * ab, rng, kind);
        ap[static_cast<size_t>(k)] = a;
    }
    std::vector<float> got(static_cast<size_t>(nr) * out_stride, -777.f);
    if (trace_pf5) pf_trace_arm(w, row_bytes, nr, nb, m, type);
    fn(type, n, nr, m, got.data(), out_stride, w, row_bytes, ap.data(), rowdot_min && type == 13 && m == 1);
    if (trace_pf5 && !pf_trace_check(kernel, type, n, nr, m)) return false;
    for (int r = 0; r < nr; ++r) {
        const uint8_t* wrow = w + static_cast<size_t>(r) * row_bytes;
        for (int k = 0; k < m; ++k) {
            float want;
            if (type == 12) want = ref_kdot(false, false, wrow, static_cast<const block_q8_K*>(ap[k]), nb);
            else if (type == 13) want = ref_kdot(true, m == 1 && !rowdot_min, wrow, static_cast<const block_q8_K*>(ap[k]), nb);
            else if (type == 7) want = ref_q51(wrow, static_cast<const block_q8_1*>(ap[k]), nb);
            else want = ref_q80(wrow, static_cast<const block_q8_0*>(ap[k]), nb);
            const float have = got[static_cast<size_t>(r) * out_stride + k];
            uint32_t wbits, hbits;
            std::memcpy(&wbits, &want, 4);
            std::memcpy(&hbits, &have, 4);
            if (wbits != hbits) {
                std::printf("MISMATCH %s type=%d n=%d nr=%d m=%d stride=%d kind=%d r=%d k=%d ref=%08x(%g) got=%08x(%g)\n",
                            kernel, type, n, nr, m, out_stride, kind, r, k, wbits, want, hbits, have);
                return false;
            }
        }
        for (int t = m; t < out_stride; ++t)
            if (got[static_cast<size_t>(r) * out_stride + t] != -777.f) {
                std::printf("PADDING WRITTEN %s type=%d r=%d t=%d\n", kernel, type, r, t);
                return false;
            }
    }
    return true;
}

}  // namespace

extern "C" void moe_turbo_q4k_emu_prefetch(const char* p, int hint) noexcept {
    pf_trace_record(reinterpret_cast<uintptr_t>(p), hint);
}

int main() {
    std::mt19937 rng(0x4b51434bu);
    int cases = 0, failed = 0;
    struct Kern {
        const char* name;
        Fn fn;
    };
    const Kern kernels[] = {{"avxvnni", &mt::q4k_products_avxvnni}, {"avx2", &mt::q4k_products_avx2}};
    for (const Kern& k : kernels) {
        for (int kind : {0, 1, 2, 3}) {
            for (int type : {12, 13}) {
                for (int n : {256, 512, 2048, 4096}) {
                    for (int m : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16}) {
                        for (int nr : {1, 3, 4}) {
                            if (kind == 3 && type == 13) continue;
                            ++cases;
                            if (!compare_case(type, n, nr, m, m + 3, kind, rng, k.name, k.fn)) ++failed;
                            if (m == 1 && nr == 4) {
                                ++cases;
                                if (!compare_case(type, n, nr, 1, 1, kind, rng, k.name, k.fn)) ++failed;
                            }
                        }
                    }
                }
            }
            for (int type : {7, 8}) {
                for (int n : {64, 128, 512, 2048}) {
                    for (int m : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16}) {
                        for (int nr : {1, 3, 4}) {
                            ++cases;
                            if (!compare_case(type, n, nr, m, m + 3, kind, rng, k.name, k.fn)) ++failed;
                            if (m == 1 && nr == 4) {
                                ++cases;
                                if (!compare_case(type, n, nr, 1, 1, kind, rng, k.name, k.fn)) ++failed;
                            }
                        }
                    }
                }
            }
        }
    }
    for (const Kern& k : kernels) {
        for (int pf = 0; pf <= 5; ++pf) {
            mt::override_prefetch(pf);
            for (int type : {7, 8, 12, 13}) {
                for (int m : {1, 9}) {
                    ++cases;
                    if (!compare_case(type, 512, 4, m, m + 1, m == 1 ? 0 : 3, rng, k.name, k.fn)) ++failed;
                }
            }
        }
    }
    mt::override_prefetch(-1);
    // Q5_K row-dot min style for a single token (down inside a run of length >= min_m,
    // or STRATA_POLY_CPU_IQ8_MIN_M=1).
    for (const Kern& k : kernels) {
        for (int pf : {0, 1, 2, 3, 4, 5}) {
            mt::override_prefetch(pf);
            ++cases;
            if (!compare_case(13, 512, 4, 1, 1, 0, rng, k.name, k.fn, true)) ++failed;
            ++cases;
            if (!compare_case(13, 2048, 3, 1, 4, 2, rng, k.name, k.fn, true)) ++failed;
        }
    }
    mt::override_prefetch(-1);
    // Prefetch 5: bounded cross-row rolling stream for the multi-token Q4_K/Q5_K
    // kernel.  Covers short Down rows (nb=1/2), gate/up rows (nb=8), nr 1/2/4,
    // chunked m (8/9/16) and aligned/unaligned weight bases; verifies each block's
    // exact line offsets (0/64/128[/160]), once per block in order, inside
    // [w, w + nr*row_bytes), plus arithmetic parity.
    for (const Kern& k : kernels) {
        mt::override_prefetch(5);
        for (int type : {12, 13}) {
            for (int n : {256, 512, 2048}) {
                for (int nr : {1, 2, 4}) {
                    for (int m : {2, 8, 9, 16}) {
                        for (int kind : {0, 3}) {
                            for (size_t w_off : {size_t{1}, size_t{64}}) {
                                ++cases;
                                if (!compare_case(type, n, nr, m, m + 2, kind, rng, k.name, k.fn, false, w_off, true))
                                    ++failed;
                            }
                        }
                    }
                }
            }
        }
        // Q5_K row-dot min style m=1 runs the multi-row kernel with NT=1.
        ++cases;
        if (!compare_case(13, 512, 4, 1, 1, 3, rng, k.name, k.fn, true, 64, true)) ++failed;
        ++cases;
        if (!compare_case(13, 2048, 3, 1, 12, 3, rng, k.name, k.fn, true, 1, true)) ++failed;
        mt::override_prefetch(-1);
    }
    std::printf("q4k_emu_test: %d cases, %d failed\n", cases, failed);
    return failed ? 1 : 0;
}
