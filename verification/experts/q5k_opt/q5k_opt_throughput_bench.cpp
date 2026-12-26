// q5k_opt_throughput_bench.cpp - Windows/x86 throughput microbenchmark for the
// Q5_K multi-token Opt-min slice, built by the same optional CMake snippet as
// the parity fixture (links verified_cpu_experts).
//
// Measures, on cold-ish 48 MiB weight pools (> typical L3), per-call latency
// and effective weight-read GB/s for gate/up n=2048 and down n=512 (nr=4 rows):
//   * new       : q5k_opt_products (AVX-VNNI; AVX2 when MOE_TURBO_Q4K_VNNI=0)
//   * existing  : q4k_products (baseline RowDot for m>1; single Opt for m==1)
//   * pertok    : existing single-row Opt called m times (m==1 reference)
// Before timing it checks bitwise equality: new == pertok == official AVX2 opt
// for every m in {1,2,3,4,8,15}; the baseline RowDot mismatch count is printed
// (rowdot differs on some outputs by design). Exit 0 unless bitwise sanity
// fails. No speedup is promised by this file; run it on the target hardware.

#if defined(_WIN32)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "cpu_q4k_compute.hpp"
#include "inference/experts/compute/q5k_opt/runtime.hpp"

#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace mt = strata::poly::moe_turbo_q4k;
namespace qo = moe_turbo::q5k_opt;
namespace Q = strata::quant;

namespace {

using NewFn = void (*)(int, int, int, float*, int, const uint8_t*, size_t, const void* const*) noexcept;
using Q4Fn = void (*)(int, int, int, int, float*, int, const uint8_t*, size_t, const void* const*, bool) noexcept;
using OfficialFn = Q::DotFn;

uint32_t fbits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}

uint16_t finite_half(std::mt19937& rng, int kind) {
    if (kind == 1)
        return static_cast<uint16_t>(((rng() & 1u) << 15) | ((8u + rng() % 8u) << 10) | (rng() & 0x3ffu));
    return static_cast<uint16_t>(((rng() & 1u) << 15) | ((rng() % 31u) << 10) | (rng() & 0x3ffu));
}

void fill_q5k_block(uint8_t* blk, std::mt19937& rng, int kind) {
    for (int i = 0; i < 176; ++i) blk[i] = static_cast<uint8_t>(rng());
    if (kind == 2)
        for (int i = 0; i < 176; ++i) blk[i] = (i & 1) ? 0x7fu : 0x80u;
    const uint16_t d = finite_half(rng, kind);
    const uint16_t dm = kind == 2 ? static_cast<uint16_t>(0x3c00u) : finite_half(rng, kind);
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &dm, 2);
}

void fill_q8k_block(uint8_t* blk, std::mt19937& rng, int kind) {
    block_q8_K y{};
    y.d = kind == 2 ? 0.125f : static_cast<float>(static_cast<int>(rng() % 2001u) - 1000) / 256.0f;
    if (y.d == 0.f) y.d = 0.03125f;
    for (int i = 0; i < 256; ++i)
        y.qs[i] = kind == 2 ? static_cast<int8_t>((i & 1) ? 127 : -127)
                            : static_cast<int8_t>(static_cast<int>(rng() % 256u) - 128);
    for (int g = 0; g < 16; ++g) {
        int s = 0;
        for (int k = 0; k < 16; ++k) s += y.qs[g * 16 + k];
        y.bsums[g] = static_cast<int16_t>(s);
    }
    std::memcpy(blk, &y, sizeof y);
}

double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

struct Sanity {
    long long checked = 0;
    long long new_vs_pertok = 0;
    long long new_vs_official = 0;
    long long official_checked = 0;
    long long rowdot_diff = 0;
    long long rowdot_checked = 0;
};

void call_new(NewFn fn, int n, int nr, int m, float* out, int stride, const uint8_t* w, size_t rb,
              const void* const* acts) {
    fn(n, nr, m, out, stride, w, rb, acts);
}

void call_existing(Q4Fn fn, int n, int nr, int m, float* out, int stride, const uint8_t* w, size_t rb,
                   const void* const* acts, bool rowdot_min) {
    fn(13, n, nr, m, out, stride, w, rb, acts, rowdot_min);
}

void call_pertok(Q4Fn fn, int n, int nr, int m, float* out, int stride, const uint8_t* w, size_t rb,
                 const void* const* acts) {
    for (int k = 0; k < m; ++k)
        fn(13, n, nr, 1, out + k, stride, w, rb, &acts[k], false);
}

double bench_one(NewFn nf, Q4Fn ef, int shape_idx, int n, int nr, size_t rb,
                 const std::vector<uint8_t>& weights, int pool_rows, const void* const* acts,
                 int m, int method, int trials, int& out_iters) {
    const size_t stride = static_cast<size_t>(m);
    std::vector<float> out(static_cast<size_t>(nr) * stride, 0.f);
    const size_t bytes_per_call = static_cast<size_t>(nr) * rb;
    const unsigned long long target_bytes = 8ull * 1024ull * 1024ull;
    int iters = static_cast<int>(target_bytes / bytes_per_call);
    if (iters < 64) iters = 64;
    if (iters > 12000) iters = 12000;
    out_iters = iters;
    std::vector<double> times;
    times.reserve(static_cast<size_t>(trials));
    const int blocks = pool_rows / nr;
    uintptr_t dummy = 0;
    for (int tr = 0; tr < trials; ++tr) {
        const int start_block = ((tr * blocks) / trials + method * (blocks / 3)) % blocks;
        const double t0 = now_sec();
        for (int it = 0; it < iters; ++it) {
            const int blk = (start_block + it) % blocks;
            const uint8_t* w = weights.data() + static_cast<size_t>(blk) * static_cast<size_t>(nr) * rb;
            if (method == 0)
                call_new(nf, n, nr, m, out.data(), m, w, rb, acts);
            else if (method == 1)
                call_existing(ef, n, nr, m, out.data(), m, w, rb, acts, false);
            else
                call_pertok(ef, n, nr, m, out.data(), m, w, rb, acts);
            dummy ^= static_cast<uintptr_t>(fbits(out[0]));
        }
        const double t1 = now_sec();
        times.push_back((t1 - t0) / static_cast<double>(iters));
    }
    if (dummy == 0x123456789ull) std::printf("");
    std::sort(times.begin(), times.end());
    (void) shape_idx;
    return times[times.size() / 2];
}

}  // namespace

int main() {
    if (!Q::isa_ok(Q::Isa::Avx2)) {
        std::printf("q5k_opt_throughput_bench: AVX2 unavailable (skip)\n");
        return 77;
    }
    const char* vnni_env = std::getenv("MOE_TURBO_Q4K_VNNI");
    const bool env_vnni_off = vnni_env != nullptr && vnni_env[0] == '0';
    const bool use_vnni = Q::isa_ok(Q::Isa::AvxVnni) && !env_vnni_off;
    NewFn nf = use_vnni ? &mt::q5k_opt_products_avxvnni : &mt::q5k_opt_products_avx2;
    Q4Fn ef = use_vnni ? &mt::q4k_products_avxvnni : &mt::q4k_products_avx2;
    const char* isa = use_vnni ? "avxvnni" : "avx2";
    std::printf("q5k_opt_throughput_bench: isa=%s threads=1\n", isa);

    const Q::DotKernel* d5 = Q::dot_kernel(Q::Type::Q5_K, Q::default_arith(), Q::Isa::Avx2);
    OfficialFn official = (d5 && d5->fn) ? d5->fn : nullptr;
    if (!official) {
        std::printf("q5k_opt_throughput_bench: official Q5_K AVX2 opt kernel missing (skip)\n");
        return 77;
    }
    std::printf("official_q5k=%s\n", d5->name);

    std::mt19937 rng(0x51a70be9u);
    const int shape_n[2] = {2048, 512};
    const int nr = 4;
    const char* shape_name[2] = {"gate_up_2048", "down_512"};
    const int ms[] = {1, 2, 3, 4, 8, 15};
    const int trials = 5;
    const unsigned long long pool_target = 64ull * 1024ull * 1024ull;
    Sanity sanity;

    for (int si = 0; si < 2; ++si) {
        const int n = shape_n[si];
        const int nb = n / 256;
        const size_t rb = static_cast<size_t>(nb) * 176u;
        const size_t ab = sizeof(block_q8_K);
        int pool_rows = static_cast<int>(pool_target / rb);
        pool_rows -= pool_rows % nr;
        if (pool_rows < 1024) pool_rows = 1024;
        std::vector<uint8_t> weights(static_cast<size_t>(pool_rows) * rb);
        for (int r = 0; r < pool_rows; ++r)
            for (int i = 0; i < nb; ++i)
                fill_q5k_block(weights.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(i) * 176u,
                               rng, (r + i) % 3);
        const int nt = 16;
        std::vector<uint8_t> actbuf(static_cast<size_t>(nt) * static_cast<size_t>(nb) * ab);
        for (int t = 0; t < nt; ++t)
            for (int i = 0; i < nb; ++i)
                fill_q8k_block(actbuf.data() + (static_cast<size_t>(t) * static_cast<size_t>(nb) +
                                                static_cast<size_t>(i)) * ab, rng, (t + i) % 3);
        const void* acts[16];
        for (int t = 0; t < nt; ++t)
            acts[t] = actbuf.data() + static_cast<size_t>(t) * static_cast<size_t>(nb) * ab;

        // Bitwise sanity against per-token existing Opt and official AVX2 opt;
        // also count baseline RowDot differences on the exact bench inputs.
        for (int m : ms) {
            const int stride = m + 2;
            std::vector<float> a_out(static_cast<size_t>(nr) * static_cast<size_t>(stride), -1.f);
            std::vector<float> p_out(static_cast<size_t>(nr) * static_cast<size_t>(stride), -2.f);
            std::vector<float> e_out(static_cast<size_t>(nr) * static_cast<size_t>(stride), -3.f);
            std::vector<float> o_out(static_cast<size_t>(nr) * static_cast<size_t>(stride), -4.f);
            const uint8_t* w0 = weights.data();
            call_new(nf, n, nr, m, a_out.data(), stride, w0, rb, acts);
            call_pertok(ef, n, nr, m, p_out.data(), stride, w0, rb, acts);
            call_existing(ef, n, nr, m, e_out.data(), stride, w0, rb, acts, false);
            for (int r = 0; r < nr; ++r)
                for (int t = 0; t < m; ++t) {
                    float s = 0.f;
                    official(n, &s, w0 + static_cast<size_t>(r) * rb, acts[t]);
                    o_out[static_cast<size_t>(r) * stride + static_cast<size_t>(t)] = s;
                }
            for (int r = 0; r < nr; ++r)
                for (int t = 0; t < m; ++t) {
                    ++sanity.checked;
                    const float nv = a_out[static_cast<size_t>(r) * stride + static_cast<size_t>(t)];
                    if (fbits(nv) != fbits(p_out[static_cast<size_t>(r) * stride + static_cast<size_t>(t)]))
                        ++sanity.new_vs_pertok;
                    if (m > 1) {
                        ++sanity.rowdot_checked;
                        if (fbits(nv) != fbits(e_out[static_cast<size_t>(r) * stride + static_cast<size_t>(t)]))
                            ++sanity.rowdot_diff;
                    }
                    ++sanity.official_checked;
                    if (fbits(nv) != fbits(o_out[static_cast<size_t>(r) * stride + static_cast<size_t>(t)]))
                        ++sanity.new_vs_official;
                }
        }

        std::printf("SHAPE %s n=%d nr=%d row_bytes=%zu pool_rows=%d pool_MiB=%.1f\n", shape_name[si], n, nr,
                    rb, pool_rows,
                    static_cast<double>(weights.size()) / (1024.0 * 1024.0));
        for (int m : ms) {
            int iters = 0;
            const double t_new = bench_one(nf, ef, si, n, nr, rb, weights, pool_rows, acts, m, 0, trials, iters);
            const double t_ex = bench_one(nf, ef, si, n, nr, rb, weights, pool_rows, acts, m, 1, trials, iters);
            const double t_pt = bench_one(nf, ef, si, n, nr, rb, weights, pool_rows, acts, m, 2, trials, iters);
            const double bytes = static_cast<double>(nr) * static_cast<double>(rb);
            const double us_new = t_new * 1e6, us_ex = t_ex * 1e6, us_pt = t_pt * 1e6;
            const double gb_new = bytes / (t_new * 1e9), gb_ex = bytes / (t_ex * 1e9),
                         gb_pt = bytes / (t_pt * 1e9);
            std::printf(
                "BENCH %-12s m=%2d iters=%d new=%8.3f us %6.2f GB/s | existing_rowdot=%8.3f us %6.2f GB/s "
                "| pertok_opt=%8.3f us %6.2f GB/s | new_vs_rowdot=%.3fx new_vs_pertok=%.3fx\n",
                shape_name[si], m, iters, us_new, gb_new, us_ex, gb_ex, us_pt, gb_pt,
                t_ex / t_new, t_pt / t_new);
        }
    }
    const bool ok = sanity.new_vs_pertok == 0 && sanity.new_vs_official == 0 && sanity.official_checked > 0;
    std::printf(
        "SANITY checked=%lld new_vs_pertok=%lld official_checked=%lld new_vs_official=%lld "
        "rowdot_diff=%lld/%lld => %s\n",
        sanity.checked, sanity.new_vs_pertok, sanity.official_checked, sanity.new_vs_official,
        sanity.rowdot_diff, sanity.rowdot_checked, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
