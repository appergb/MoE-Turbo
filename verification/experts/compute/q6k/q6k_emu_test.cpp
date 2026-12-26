// q6k_emu_test.cpp - portable bitwise parity test of cpu_q6k_compute.inc's AVX2 and
// AVX-VNNI kernels against a scalar model of PolyStrata's Q6_K (type 14) baseline
// arithmetic (dot_q6_K_q8_K_opt / row_dot_q6k) on the same ISA tier.
// Builds and runs on any host (including arm64) via q4k_emu_simd.hpp + q6k_emu_extras.hpp;
// the authoritative hardware test is q6k_parity.cpp on x86 with real intrinsics.
#include "cpu_q6k_compute.hpp"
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

namespace mt = strata::poly::moe_turbo_q6k;

namespace {

constexpr size_t kBlockBytes = 210;
constexpr size_t kActBytes = 292;

uint16_t rd16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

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

inline int16_t sat16(int32_t v) {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return static_cast<int16_t>(v);
}

// Exact scalar model of the Q6_K + Q8_K baseline arithmetic:
//   sumi = -(madd_epi16(bsums, scales16) << 5)
//        + sum_{j=0..1, sub=0..3} madd_epi16(maddubs_epi16(q6, q8), scale16)
//   d = y.d * h2f(x.d); acc[l] = fma(d, float(sumi[l]), acc[l]); hsum8(acc).
// Every int32 addition is modulo 2^32; maddubs pairs cannot saturate for 6-bit q6.
float ref_q6k(const uint8_t* wrow, const block_q8_K* y, int nb) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = wrow + static_cast<size_t>(i) * kBlockBytes;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const int8_t* q8 = y[i].qs;
        int32_t sumi[8];
        for (int l = 0; l < 8; ++l) {
            const int32_t p = static_cast<int32_t>(sc[2 * l]) * static_cast<int32_t>(y[i].bsums[2 * l]) +
                              static_cast<int32_t>(sc[2 * l + 1]) * static_cast<int32_t>(y[i].bsums[2 * l + 1]);
            const uint32_t sclsub = static_cast<uint32_t>(p) << 5;
            sumi[l] = static_cast<int32_t>(0u - sclsub);
        }
        for (int j = 0; j < 2; ++j) {
            const uint8_t* ql = blk + 64 * j;
            const uint8_t* qh = blk + 128 + 32 * j;
            uint8_t q[4][32];
            for (int k = 0; k < 32; ++k) {
                q[0][k] = static_cast<uint8_t>((ql[k] & 0x0f) | ((qh[k] & 3) << 4));
                q[1][k] = static_cast<uint8_t>((ql[32 + k] & 0x0f) | (((qh[k] >> 2) & 3) << 4));
                q[2][k] = static_cast<uint8_t>(((ql[k] >> 4) & 0x0f) | (((qh[k] >> 4) & 3) << 4));
                q[3][k] = static_cast<uint8_t>(((ql[32 + k] >> 4) & 0x0f) | (((qh[k] >> 6) & 3) << 4));
            }
            for (int sub = 0; sub < 4; ++sub) {
                const int16_t s0 = sc[8 * j + 2 * sub];
                const int16_t s1 = sc[8 * j + 2 * sub + 1];
                const int8_t* q8b = q8 + 128 * j + 32 * sub;
                int16_t p16[16];
                int16_t scale16[16];
                for (int l = 0; l < 16; ++l) {
                    const int32_t prod = static_cast<int32_t>(q[sub][2 * l]) * static_cast<int32_t>(q8b[2 * l]) +
                                         static_cast<int32_t>(q[sub][2 * l + 1]) * static_cast<int32_t>(q8b[2 * l + 1]);
                    p16[l] = sat16(prod);
                    scale16[l] = (l < 8) ? s0 : s1;
                }
                for (int l = 0; l < 8; ++l) {
                    const int32_t p = static_cast<int32_t>(p16[2 * l]) * static_cast<int32_t>(scale16[2 * l]) +
                                      static_cast<int32_t>(p16[2 * l + 1]) * static_cast<int32_t>(scale16[2 * l + 1]);
                    sumi[l] = static_cast<int32_t>(static_cast<uint32_t>(sumi[l]) + static_cast<uint32_t>(p));
                }
            }
        }
        const float d = y[i].d * half_to_float(rd16(blk + 208));
        for (int l = 0; l < 8; ++l) acc[l] = std::fma(d, static_cast<float>(sumi[l]), acc[l]);
    }
    const float h0 = acc[4] + acc[0];
    const float h1 = acc[5] + acc[1];
    const float h2 = acc[6] + acc[2];
    const float h3 = acc[7] + acc[3];
    return (h0 + h2) + (h1 + h3);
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

void fill_weight_block(uint8_t* blk, std::mt19937& rng, int kind) {
    if (kind == 2) {
        for (size_t k = 0; k < kBlockBytes; ++k) blk[k] = (rng() & 1) ? 0xffu : 0x00u;
    } else {
        for (size_t k = 0; k < kBlockBytes; ++k) blk[k] = static_cast<uint8_t>(rng());
    }
    const uint16_t d = finite_scale_half(rng, kind);
    std::memcpy(blk + 208, &d, 2);
}

void fill_act_block(uint8_t* blk, std::mt19937& rng, int kind) {
    block_q8_K y;
    const int mode = kind == 3 ? 0 : kind;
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
    if (kind == 3) {
        for (int g = 0; g < 16; ++g) y.bsums[g] = static_cast<int16_t>(rng());
    }
    std::memcpy(blk, &y, sizeof y);
}

using Fn = void (*)(int, int, int, int, float*, int, const uint8_t*, size_t, const void* const*);

bool compare_case(int n, int nr, int m, int out_stride, int kind, std::mt19937& rng, const char* kernel, Fn fn) {
    const int nb = n / 256;
    const size_t row_bytes = static_cast<size_t>(nb) * kBlockBytes;
    std::vector<uint8_t> wbuf(static_cast<size_t>(nr) * row_bytes + 64);
    uint8_t* w = wbuf.data() + 64;
    for (int r = 0; r < nr; ++r)
        for (int i = 0; i < nb; ++i)
            fill_weight_block(w + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(i) * kBlockBytes, rng,
                              kind);
    const size_t astride = static_cast<size_t>(nb) * kActBytes;
    std::vector<uint8_t> abuf(static_cast<size_t>(m) * astride + 64);
    std::vector<const void*> ap(static_cast<size_t>(m));
    for (int k = 0; k < m; ++k) {
        uint8_t* a = abuf.data() + 64 + static_cast<size_t>(k) * astride;
        for (int i = 0; i < nb; ++i) fill_act_block(a + static_cast<size_t>(i) * kActBytes, rng, kind);
        ap[static_cast<size_t>(k)] = a;
    }
    std::vector<float> got(static_cast<size_t>(nr) * out_stride, -777.f);
    fn(14, n, nr, m, got.data(), out_stride, w, row_bytes, ap.data());
    for (int r = 0; r < nr; ++r) {
        const uint8_t* wrow = w + static_cast<size_t>(r) * row_bytes;
        for (int k = 0; k < m; ++k) {
            const float want = ref_q6k(wrow, static_cast<const block_q8_K*>(ap[static_cast<size_t>(k)]), nb);
            const float have = got[static_cast<size_t>(r) * out_stride + k];
            uint32_t wbits, hbits;
            std::memcpy(&wbits, &want, 4);
            std::memcpy(&hbits, &have, 4);
            if (wbits != hbits) {
                std::printf("MISMATCH %s n=%d nr=%d m=%d stride=%d kind=%d r=%d k=%d ref=%08x(%g) got=%08x(%g)\n",
                            kernel, n, nr, m, out_stride, kind, r, k, wbits, want, hbits, have);
                return false;
            }
        }
        for (int t = m; t < out_stride; ++t)
            if (got[static_cast<size_t>(r) * out_stride + t] != -777.f) {
                std::printf("PADDING WRITTEN %s n=%d r=%d t=%d\n", kernel, n, r, t);
                return false;
            }
    }
    return true;
}

}  // namespace

int main() {
    std::mt19937 rng(0x71364b51u);
    int cases = 0, failed = 0;
    struct Kern {
        const char* name;
        Fn fn;
    };
    const Kern kernels[] = {{"avxvnni", &mt::q6k_products_avxvnni}, {"avx2", &mt::q6k_products_avx2}};
    for (const Kern& k : kernels) {
        for (int kind : {0, 1, 2, 3}) {
            for (int n : {256, 512, 2048, 4096}) {
                for (int m : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16}) {
                    for (int nr : {1, 3, 4}) {
                        ++cases;
                        if (!compare_case(n, nr, m, m + 3, kind, rng, k.name, k.fn)) ++failed;
                        if (m == 1 && nr == 4) {
                            ++cases;
                            if (!compare_case(n, nr, 1, 1, kind, rng, k.name, k.fn)) ++failed;
                        }
                    }
                }
            }
        }
    }
    for (const Kern& k : kernels) {
        for (int pf = 0; pf <= 4; ++pf) {
            mt::override_prefetch(pf);
            for (int m : {1, 9}) {
                ++cases;
                if (!compare_case(512, 4, m, m + 1, m == 1 ? 0 : 3, rng, k.name, k.fn)) ++failed;
            }
        }
    }
    mt::override_prefetch(-1);
    std::printf("q6k_emu_test: %d cases, %d failed\n", cases, failed);
    return failed ? 1 : 0;
}
