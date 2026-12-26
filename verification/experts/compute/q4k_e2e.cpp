// q4k_e2e.cpp - end-to-end bitwise parity of cpu_experts() with the MoE Turbo
// Q4_K-family compute path enabled (override_mode(1)) vs disabled (baseline,
// override_mode(0)), across delegate/prefill rows, repeated experts (m > 1),
// AVX2 vs AVX-VNNI paths, prefetch modes and the UD-Q4_K_XL expert format mixes
// (Q4_K/Q5_K gate+up with Q5_1/Q8_0/Q5_K/Q4_K down).  Build against the patched
// engine on x86 (see README.md).
// Exit: 0 pass, 77 skipped (optimized kernels not available), 1 fail.
#include "cpu_experts.hpp"
#include "cpu_q4k_compute.hpp"

#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace P = strata::poly;
namespace mt = strata::poly::moe_turbo_q4k;

namespace {

uint16_t scale_half(std::mt19937& rng) {
    const uint16_t sign = static_cast<uint16_t>((rng() & 1u) << 15);
    const uint16_t exp = static_cast<uint16_t>((rng() % 31u) << 10);
    return static_cast<uint16_t>(sign | exp | (rng() & 0x3ffu));
}

size_t wblock_bytes(int type) {
    return type == 12 ? 144u : type == 13 ? 176u : type == 7 ? 24u : 34u;
}

std::vector<uint8_t> matrix(int rows, int cols, int type, std::mt19937& rng) {
    const int blck = (type == 12 || type == 13) ? 256 : 32;
    const size_t bb = wblock_bytes(type);
    const int nb = cols / blck;
    const size_t row_bytes = static_cast<size_t>(nb) * bb;
    std::vector<uint8_t> bytes(static_cast<size_t>(rows) * row_bytes);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = bytes.data() + static_cast<size_t>(r) * row_bytes;
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = row + static_cast<size_t>(b) * bb;
            for (size_t k = 0; k < bb; ++k) blk[k] = static_cast<uint8_t>(rng());
            const uint16_t d = scale_half(rng);
            std::memcpy(blk, &d, 2);
            if (type == 12 || type == 13 || type == 7) {
                const uint16_t dm = scale_half(rng);
                std::memcpy(blk + 2, &dm, 2);
            }
        }
    }
    return bytes;
}

struct Weights {
    std::vector<uint8_t> g, u, d;
};

bool run_once(P::Workers& workers, const std::vector<P::CpuExpert>& jobs, int rows, int gu, int uu, int down, int n_embd,
              int n_ff, const std::vector<float>& x, std::vector<float>& out) {
    out.assign(static_cast<size_t>(rows) * n_embd, 0.f);
    P::cpu_experts(workers, jobs.data(), static_cast<int>(jobs.size()), rows, gu, uu, down, n_embd, n_ff, x.data(), 10.f,
                   false, out.data());
    for (float v : out)
        if (!std::isfinite(v)) return false;
    return true;
}

}  // namespace

int main() {
    if (!mt::active_for(false) && !mt::active_for(true)) {
        std::printf("q4k_e2e: optimized Q4_K-family kernels unavailable on this build/CPU (skip)\n");
        return 77;
    }
    constexpr int embd = 2048, ffn = 512;
    std::mt19937 rng(0x4b51344bu);
    // Expert matrices cached per weight type.
    std::vector<std::vector<Weights>> pools;
    auto ensure_pool = [&](int type) -> const std::vector<Weights>& {
        for (size_t i = 0; i < pools.size(); ++i)
            if (i == static_cast<size_t>(type) && !pools[i].empty()) return pools[i];
        if (pools.size() <= static_cast<size_t>(type)) pools.resize(static_cast<size_t>(type) + 1);
        auto& pool = pools[static_cast<size_t>(type)];
        pool.resize(12);
        for (auto& e : pool) {
            e.g = matrix(ffn, embd, type, rng);
            e.u = matrix(ffn, embd, type, rng);
            e.d = matrix(embd, ffn, type, rng);
        }
        return pool;
    };
    P::Workers workers(4);
    int failures = 0;
    long long comparisons = 0;
    auto check = [&](const char* tag, int gu, int uu, int down, int rows, int mode, int vnni, int pf, int repeat_one = 0) {
        const auto& wg = ensure_pool(gu);
        const auto& wu = ensure_pool(uu);
        const auto& wd = ensure_pool(down);
        std::mt19937 local_rng(0x9e3779b9u ^ static_cast<uint32_t>(rows * 977 + mode * 131 + vnni * 17 + pf));
        std::vector<P::CpuExpert> jobs;
        std::vector<float> x(static_cast<size_t>(rows) * embd);
        std::uniform_real_distribution<float> nd(-1.f, 1.f);
        for (float& v : x) v = nd(local_rng) * (local_rng() % 5 == 0 ? 6.f : 1.f);
        const int use_count = 8;
        if (repeat_one > 0) {
            // One expert used by 17 uses on a single token: exercises chunk m=16 + m=1
            // inside a down run that took the 8-row min-lane baseline style.
            const auto& e = wg[0];
            const auto& eu = wu[0];
            const auto& ed = wd[0];
            for (int k = 0; k < repeat_one; ++k)
                jobs.push_back({e.g.data(), eu.u.data(), ed.d.data(), 1.f / float(repeat_one), 0});
        } else {
            for (int row = 0; row < rows; ++row) {
                for (int k = 0; k < use_count; ++k) {
                    // Duplicate expert 3 for one use on row 0 so a single-row call also
                    // exercises an expert with m == 2 alongside m == 1 experts.
                    const int id = rows == 1 && k == 5 ? 3 : ((row + 5 * k) % 12);
                    const auto& e = wg[static_cast<size_t>(id)];
                    const auto& eu = wu[static_cast<size_t>(id)];
                    const auto& ed = wd[static_cast<size_t>(id)];
                    jobs.push_back({e.g.data(), eu.u.data(), ed.d.data(), static_cast<float>(8 - k) / 36.f, row});
                }
            }
        }
        std::vector<float> base, test;
        mt::override_vnni(1);
        mt::override_prefetch(2);
        mt::override_mode(0);
        if (!run_once(workers, jobs, rows, gu, uu, down, embd, ffn, x, base)) {
            std::printf("FAIL %s baseline non-finite\n", tag);
            ++failures;
            return;
        }
        mt::override_vnni(vnni);
        mt::override_prefetch(pf);
        mt::override_mode(mode);
        if (!run_once(workers, jobs, rows, gu, uu, down, embd, ffn, x, test)) {
            std::printf("FAIL %s optimized non-finite\n", tag);
            ++failures;
            return;
        }
        ++comparisons;
        if (std::memcmp(base.data(), test.data(), base.size() * sizeof(float)) != 0) {
            ++failures;
            size_t at = 0;
            while (at < base.size() && std::memcmp(&base[at], &test[at], sizeof(float)) == 0) ++at;
            uint32_t bb, tb;
            std::memcpy(&bb, &base[at], 4);
            std::memcpy(&tb, &test[at], 4);
            std::printf("FAIL %s types=%d/%d/%d rows=%d mode=%d vnni=%d pf=%d first_diff=%zu base=%08x test=%08x\n", tag,
                        gu, uu, down, rows, mode, vnni, pf, at, bb, tb);
        }
    };
    struct Mix { int gu, uu, down; };
    const Mix mixes[] = {{12, 12, 12}, {12, 12, 7}, {12, 12, 8}, {13, 13, 7},
                         {12, 12, 13}, {8, 8, 8}, {7, 7, 7}, {13, 13, 8}};
    for (const Mix& mx : mixes) {
        for (int rows : {1, 2, 5, 8}) {
            for (int vnni : {0, 1}) {
                for (int pf : {0, 1, 2, 3, 4, 5}) {
                    if (mx.gu == 12 && mx.down == 7 && rows == 1 && vnni == 1 && pf == 2) {
                        // also exercise partial-mode fallbacks on the target mix
                        check("decode_only_multi_fallback", mx.gu, mx.uu, mx.down, rows, 2, vnni, pf);
                        check("multi_only_decode_fallback", mx.gu, mx.uu, mx.down, rows, 3, vnni, pf);
                    }
                    check("optimized", mx.gu, mx.uu, mx.down, rows, 1, vnni, pf);
                    if (rows == 1 && vnni == 1 && pf == 2) {
                        check("repeat17", mx.gu, mx.uu, mx.down, 1, 1, vnni, pf, 17);
                    }
                }
            }
        }
    }
    mt::override_mode(-1);
    mt::override_vnni(-1);
    mt::override_prefetch(-1);
    std::printf("q4k_e2e: %lld configurations, %d failures: %s\n", comparisons, failures, failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
