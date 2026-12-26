// q6k_rowtile_parity.cpp - bitwise check that calling the existing Q6_K
// row-stream kernel with a 16-row tile (the cold-balance down hook for
// single-use experts) is identical to the previous 4-row calls for every row.
#include "cpu_q6k_compute.hpp"

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace mt6 = strata::poly::moe_turbo_q6k;

namespace {

constexpr size_t kBlock = 210;

uint16_t finite_half(std::mt19937& rng) {
    const uint16_t sign = static_cast<uint16_t>((rng() & 1u) << 15);
    const uint16_t exp = static_cast<uint16_t>((rng() % 31u) << 10);
    return static_cast<uint16_t>(sign | exp | (rng() & 0x3FFu));
}

void fill_weight_row(uint8_t* row, int nb, std::mt19937& rng) {
    for (int i = 0; i < nb; ++i) {
        uint8_t* b = row + (size_t) i * kBlock;
        for (size_t k = 0; k < kBlock; ++k) b[k] = static_cast<uint8_t>(rng());
        const uint16_t d = finite_half(rng);
        std::memcpy(b + 208, &d, 2);
    }
}

void fill_act(uint8_t* p, int nb, std::mt19937& rng) {
    for (int i = 0; i < nb; ++i) {
        block_q8_K y{};
        y.d = static_cast<float>(static_cast<int>(rng() % 2001u) - 1000) / 31.0f;
        for (int k = 0; k < 256; ++k) y.qs[k] = static_cast<int8_t>(static_cast<int>(rng() % 256u) - 128);
        for (int k = 0; k < 16; ++k) y.bsums[k] = static_cast<int16_t>(static_cast<int>(rng() % 65536u) - 32768);
        std::memcpy(p + (size_t) i * sizeof(block_q8_K), &y, sizeof(y));
    }
}

uint32_t bits(float v) {
    uint32_t b;
    std::memcpy(&b, &v, 4);
    return b;
}

using Fn = void (*)(int, int, int, int, float*, int, const uint8_t*, size_t, const void* const*) noexcept;

bool check(Fn fn, int n, int m, int pf, std::mt19937& rng) {
    const int nb = n / 256;
    const size_t row_bytes = (size_t) nb * kBlock;
    const int rows = 16;
    std::vector<uint8_t> w((size_t) rows * row_bytes);
    for (int r = 0; r < rows; ++r) fill_weight_row(w.data() + (size_t) r * row_bytes, nb, rng);
    std::vector<uint8_t> act((size_t) m * (size_t) nb * sizeof(block_q8_K));
    std::vector<const void*> ap((size_t) m);
    for (int k = 0; k < m; ++k) {
        uint8_t* a = act.data() + (size_t) k * (size_t) nb * sizeof(block_q8_K);
        fill_act(a, nb, rng);
        ap[(size_t) k] = a;
    }
    constexpr int stride = 16;
    const float sentinel = -123.75f;
    std::vector<float> wide((size_t) rows * stride, sentinel);
    std::vector<float> chunked((size_t) rows * stride, sentinel);
    mt6::override_prefetch(pf);
    fn(14, n, rows, m, wide.data(), stride, w.data(), row_bytes, ap.data());
    for (int r0 = 0; r0 < rows; r0 += 4)
        fn(14, n, 4, m, chunked.data() + (size_t) r0 * stride, stride,
           w.data() + (size_t) r0 * row_bytes, row_bytes, ap.data());
    mt6::override_prefetch(-1);
    for (size_t i = 0; i < wide.size(); ++i) {
        if (bits(wide[i]) != bits(chunked[i])) {
            std::printf("Q6K ROWTILE MISMATCH n=%d m=%d pf=%d index=%zu wide=%08x chunked=%08x\n", n, m, pf,
                        i, bits(wide[i]), bits(chunked[i]));
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    std::mt19937 rng(0x71367431u);
    int cases = 0, failed = 0;
    struct Isa {
        const char* name;
        Fn fn;
    } isas[] = {{"avx2", &mt6::q6k_products_avx2}, {"avxvnni", &mt6::q6k_products_avxvnni}};
    for (const Isa& isa : isas) {
        for (int n : {512, 2048, 4096}) {
            for (int m : {1, 2}) {
                for (int pf : {0, 1, 2, 3, 4}) {
                    ++cases;
                    if (!check(isa.fn, n, m, pf, rng)) {
                        ++failed;
                        std::printf("FAIL %s n=%d m=%d pf=%d\n", isa.name, n, m, pf);
                    }
                }
            }
        }
    }
    std::printf("q6k_rowtile_parity: %d cases, %d failed\n", cases, failed);
    return failed == 0 ? 0 : 1;
}
