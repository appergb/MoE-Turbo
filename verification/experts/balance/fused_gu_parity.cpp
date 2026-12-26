// fused_gu_parity.cpp - portable emulator bitwise parity, padding, prefetch-bounds
// and multi-threaded stress test for inference/experts/balance/fused_gu.inc.
//
// The fused single-token gate+up pair kernel is compared bit-for-bit with two
// separate emulated cpu_q4k_compute.inc products calls (the production fallback)
// for both AVX2 and AVX-VNNI, across Q4_K/Q5_K, block counts, row counts, output
// strides, extreme byte/fp16 patterns and all prefetch modes 0..5.  The stress
// phase runs many concurrent calls from independent threads with no shared
// mutable state other than the telemetry-free prefetch hook.
#include "fused_gu.hpp"
#include "cpu_q4k_compute.hpp"

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace mb = moe_turbo::balance;
namespace mt = strata::poly::moe_turbo_q4k;

namespace {

struct PfRecorder {
    std::atomic<bool> armed{false};
    bool ok = true;
    std::uintptr_t lo = 0, hi = 0, lo2 = 0, hi2 = 0;
    int hint = 3;
    std::uint64_t calls = 0;
    std::uint64_t expected = 0;
};

PfRecorder g_pf;

void record_prefetch(const char* p, int hint) noexcept {
    if (!g_pf.armed.load(std::memory_order_relaxed)) return;
    const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(p);
    const bool in_first = a >= g_pf.lo && a < g_pf.hi;
    const bool in_second = a >= g_pf.lo2 && a < g_pf.hi2;
    if (hint != g_pf.hint || (!in_first && !in_second)) g_pf.ok = false;
    ++g_pf.calls;
}

constexpr std::uint16_t kFiniteHalfMax = 0x7BFFu;

std::uint16_t finite_half(std::mt19937& rng) {
    const std::uint16_t sign = static_cast<std::uint16_t>((rng() & 1u) << 15);
    const std::uint16_t exp = static_cast<std::uint16_t>((rng() % 31u) << 10);
    return static_cast<std::uint16_t>(sign | exp | (rng() & 0x3FFu));
}

float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x3FFu;
    std::uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            std::uint32_t e = 127 - 15 + 1;
            std::uint32_t m = mant;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

void fill_weight_block(int type, std::uint8_t* blk, std::mt19937& rng, int kind) {
    const size_t bytes = type == 12 ? 144u : 176u;
    for (size_t i = 0; i < bytes; ++i) blk[i] = static_cast<std::uint8_t>(rng());
    const std::uint16_t d = kind == 1 ? static_cast<std::uint16_t>(0x3C00u) : finite_half(rng);
    std::memcpy(blk + 0, &d, 2);
    const std::uint16_t dm = kind == 1 ? static_cast<std::uint16_t>(0x0000u) : finite_half(rng);
    std::memcpy(blk + 2, &dm, 2);
    if (kind == 2) {
        // Extreme signed scale bytes: min/max 6-bit values and alternating nibbles.
        for (int i = 4; i < 16; ++i) blk[i] = static_cast<std::uint8_t>((i & 1) ? 0xFFu : 0x00u);
        const size_t qs_off = type == 12 ? 16u : 48u;
        for (size_t i = qs_off; i < bytes; ++i) blk[i] = static_cast<std::uint8_t>((i & 1) ? 0x0Fu : 0xF0u);
        if (type == 13) {
            for (int i = 0; i < 32; ++i) blk[16 + i] = static_cast<std::uint8_t>((i & 1) ? 0xFFu : 0x00u);
        }
    }
}

void fill_activation_block(std::uint8_t* blk, std::mt19937& rng, int kind) {
    block_q8_K y{};
    y.d = kind == 1 ? 0.0f : (static_cast<float>(static_cast<int>(rng() % 2001u) - 1000) / 37.0f);
    for (int i = 0; i < 256; ++i) {
        int v = static_cast<int>(rng() % 256u) - 128;
        if (kind == 1) v = 0;
        else if (kind == 2) v = (i & 1) ? -127 : 127;
        y.qs[i] = static_cast<std::int8_t>(v);
    }
    for (int i = 0; i < 16; ++i) {
        std::int16_t v = static_cast<std::int16_t>(static_cast<int>(rng() % 65536u) - 32768);
        if (kind == 1) v = 0;
        else if (kind == 2) v = static_cast<std::int16_t>((i & 1) ? -32767 : 32767);
        y.bsums[i] = v;
    }
    std::memcpy(blk, &y, sizeof(y));
}

using FusedFn = void (*)(int, int, int, float*, float*, int, const std::uint8_t*, const std::uint8_t*, size_t,
                         const void*) noexcept;
using Q4kFn = void (*)(int, int, int, int, float*, int, const std::uint8_t*, size_t, const void* const*, bool) noexcept;

struct CaseOutcome {
    bool ok = true;
    char reason[256] = {};
};

std::uint32_t bits_of(float v) {
    std::uint32_t b;
    std::memcpy(&b, &v, 4);
    return b;
}

CaseOutcome run_case(FusedFn fused_fn, Q4kFn q4k_fn, int type, int n, int nr, int out_stride, int kind,
                     std::mt19937& rng) {
    CaseOutcome res;
    const int nb = n / 256;
    const size_t block_bytes = type == 12 ? 144u : 176u;
    const size_t row_bytes = static_cast<size_t>(nb) * block_bytes;
    const size_t act_bytes = static_cast<size_t>(nb) * sizeof(block_q8_K);

    std::vector<std::uint8_t> gate_buf(static_cast<size_t>(nr) * row_bytes);
    std::vector<std::uint8_t> up_buf(static_cast<size_t>(nr) * row_bytes);
    for (int r = 0; r < nr; ++r) {
        for (int i = 0; i < nb; ++i) {
            fill_weight_block(type, gate_buf.data() + (size_t) r * row_bytes + (size_t) i * block_bytes, rng, kind);
            fill_weight_block(type, up_buf.data() + (size_t) r * row_bytes + (size_t) i * block_bytes, rng, kind);
        }
    }
    std::vector<std::uint8_t> act_buf(act_bytes);
    for (int i = 0; i < nb; ++i) fill_activation_block(act_buf.data() + (size_t) i * sizeof(block_q8_K), rng, kind);

    const float kSentinel = -777.25f;
    const size_t out_n = static_cast<size_t>(nr) * static_cast<size_t>(out_stride);
    std::vector<float> got_g(out_n, kSentinel), got_u(out_n, kSentinel);
    std::vector<float> ref_g(out_n, kSentinel), ref_u(out_n, kSentinel);
    const void* act_ptr[1] = {act_buf.data()};

    fused_fn(type, n, nr, got_g.data(), got_u.data(), out_stride, gate_buf.data(), up_buf.data(), row_bytes,
             act_buf.data());
    q4k_fn(type, n, nr, 1, ref_g.data(), out_stride, gate_buf.data(), row_bytes, act_ptr, false);
    q4k_fn(type, n, nr, 1, ref_u.data(), out_stride, up_buf.data(), row_bytes, act_ptr, false);

    for (size_t i = 0; i < out_n; ++i) {
        const bool col0 = (i % static_cast<size_t>(out_stride)) == 0;
        if (bits_of(got_g[i]) != bits_of(ref_g[i]) || bits_of(got_u[i]) != bits_of(ref_u[i])) {
            std::snprintf(res.reason, sizeof(res.reason),
                          "mismatch type=%d n=%d nr=%d stride=%d kind=%d index=%zu "
                          "g=%08x/%08x u=%08x/%08x",
                          type, n, nr, out_stride, kind, i, bits_of(got_g[i]), bits_of(ref_g[i]),
                          bits_of(got_u[i]), bits_of(ref_u[i]));
            res.ok = false;
            return res;
        }
        if (!col0 && (bits_of(got_g[i]) != bits_of(kSentinel) || bits_of(got_u[i]) != bits_of(kSentinel))) {
            std::snprintf(res.reason, sizeof(res.reason), "padding written type=%d nr=%d stride=%d index=%zu",
                          type, nr, out_stride, i);
            res.ok = false;
            return res;
        }
    }
    return res;
}

bool test_prefetch(FusedFn fused_fn, int type, int n, int nr, int pf, std::mt19937& rng) {
    const int nb = n / 256;
    const size_t block_bytes = type == 12 ? 144u : 176u;
    const size_t row_bytes = static_cast<size_t>(nb) * block_bytes;
    const size_t total_bytes = static_cast<size_t>(nr) * row_bytes;
    std::vector<std::uint8_t> gate(total_bytes), up(total_bytes);
    for (auto& b : gate) b = static_cast<std::uint8_t>(rng());
    for (auto& b : up) b = static_cast<std::uint8_t>(rng());
    std::vector<std::uint8_t> act(static_cast<size_t>(nb) * sizeof(block_q8_K));
    for (int i = 0; i < nb; ++i) fill_activation_block(act.data() + (size_t) i * sizeof(block_q8_K), rng, 0);
    std::vector<float> og(nr, 0.f), ou(nr, 0.f);

    mt::override_prefetch(pf);
    g_pf.ok = true;
    g_pf.lo = reinterpret_cast<std::uintptr_t>(gate.data());
    g_pf.hi = g_pf.lo + total_bytes;
    g_pf.lo2 = reinterpret_cast<std::uintptr_t>(up.data());
    g_pf.hi2 = g_pf.lo2 + total_bytes;
    g_pf.hint = pf == 4 ? 2 : 3;
    g_pf.calls = 0;
    const int dist = pf == 0 ? 0 : (pf == 1 ? 2 : (pf == 3 ? 8 : 4));
    const std::uint64_t lines_per_block = type == 12 ? 3u : 4u;
    g_pf.expected = 0;
    if (pf != 0) {
        for (int flat = dist; flat < nr * nb; ++flat) g_pf.expected += 2u * lines_per_block;
    }
    g_pf.armed.store(true, std::memory_order_release);
    fused_fn(type, n, nr, og.data(), ou.data(), 1, gate.data(), up.data(), row_bytes, act.data());
    g_pf.armed.store(false, std::memory_order_release);
    const bool ok = g_pf.ok && g_pf.calls == g_pf.expected;
    if (!ok) {
        std::printf("PREFETCH FAIL type=%d n=%d nr=%d pf=%d calls=%llu want=%llu ok=%d\n", type, n, nr, pf,
                    static_cast<unsigned long long>(g_pf.calls),
                    static_cast<unsigned long long>(g_pf.expected), g_pf.ok ? 1 : 0);
    }
    return ok;
}

bool test_swiglu_equivalent(FusedFn fused_fn, Q4kFn q4k_fn, int type, int span, std::mt19937& rng) {
    constexpr int kRows = 512;
    constexpr int n = 2048;
    const int nb = n / 256;
    const size_t block_bytes = type == 12 ? 144u : 176u;
    const size_t row_bytes = static_cast<size_t>(nb) * block_bytes;
    std::vector<std::uint8_t> gate(static_cast<size_t>(kRows) * row_bytes);
    std::vector<std::uint8_t> up(static_cast<size_t>(kRows) * row_bytes);
    for (int r = 0; r < kRows; ++r) {
        for (int i = 0; i < nb; ++i) {
            fill_weight_block(type, gate.data() + (size_t) r * row_bytes + (size_t) i * block_bytes, rng, 0);
            fill_weight_block(type, up.data() + (size_t) r * row_bytes + (size_t) i * block_bytes, rng, 0);
        }
    }
    std::vector<std::uint8_t> act(static_cast<size_t>(nb) * sizeof(block_q8_K));
    for (int i = 0; i < nb; ++i) fill_activation_block(act.data() + (size_t) i * sizeof(block_q8_K), rng, 0);
    const void* act_ptr[1] = {act.data()};
    constexpr int kStride = 16;
    std::vector<float> fused_h(kRows), ref_h(kRows);
    for (int rb = 0; rb < kRows; rb += span) {
        const int nr = std::min(span, kRows - rb);
        float fg[32][kStride] = {}, fu[32][kStride] = {};
        float rg[32][kStride] = {}, ru[32][kStride] = {};
        fused_fn(type, n, nr, &fg[0][0], &fu[0][0], kStride, gate.data() + (size_t) rb * row_bytes,
                 up.data() + (size_t) rb * row_bytes, row_bytes, act.data());
        for (int q = 0; q < nr;) {
            const int step = q + 4 <= nr ? 4 : 1;
            q4k_fn(type, n, step, 1, &rg[q][0], kStride, gate.data() + (size_t) (rb + q) * row_bytes,
                   row_bytes, act_ptr, false);
            q4k_fn(type, n, step, 1, &ru[q][0], kStride, up.data() + (size_t) (rb + q) * row_bytes,
                   row_bytes, act_ptr, false);
            q += step;
        }
        for (int q = 0; q < nr; ++q) {
            const float g = std::min(fg[q][0] * 0.75f, 10.f);
            const float uv = std::clamp(fu[q][0] * 1.25f, -10.f, 10.f);
            fused_h[(size_t) rb + q] = g / (1.f + std::exp(-g)) * uv;
            const float rg2 = std::min(rg[q][0] * 0.75f, 10.f);
            const float ru2 = std::clamp(ru[q][0] * 1.25f, -10.f, 10.f);
            ref_h[(size_t) rb + q] = rg2 / (1.f + std::exp(-rg2)) * ru2;
        }
    }
    for (int r = 0; r < kRows; ++r) {
        if (bits_of(fused_h[(size_t) r]) != bits_of(ref_h[(size_t) r])) {
            std::printf("SWIGLU MISMATCH type=%d span=%d row=%d\n", type, span, r);
            return false;
        }
    }
    return true;
}

bool test_invalid_no_write(FusedFn fused_fn, int type, int n, int nr, int stride) {
    const int nb = n / 256;
    const size_t kb = type == 12 ? 144u : 176u;
    const size_t rb = static_cast<size_t>(nb) * kb;
    std::vector<std::uint8_t> g(static_cast<size_t>(nr) * rb), u(static_cast<size_t>(nr) * rb),
        a(static_cast<size_t>(nb) * sizeof(block_q8_K));
    std::vector<float> og(static_cast<size_t>(nr) * stride, 123.5f), ou(static_cast<size_t>(nr) * stride, -123.5f);
    // Invalid shape arguments must return without writing the output buffers.
    fused_fn(type, n, 0, og.data(), ou.data(), stride, g.data(), u.data(), rb, a.data());
    fused_fn(type, n, nr, og.data(), ou.data(), stride, g.data(), u.data(), rb + 1, a.data());
    fused_fn(type, n, nr, og.data(), ou.data(), 0, g.data(), u.data(), rb, a.data());
    for (float v : og) if (bits_of(v) != bits_of(123.5f)) return false;
    for (float v : ou) if (bits_of(v) != bits_of(-123.5f)) return false;
    return true;
}

}  // namespace

extern "C" void moe_turbo_q4k_emu_prefetch(const char* p, int hint) noexcept {
    record_prefetch(p, hint);
}

int main(int argc, char** argv) {
    int stress_threads = 16;
    int stress_iters = 512;
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--threads=", 10) == 0) stress_threads = std::max(1, std::atoi(argv[i] + 10));
        else if (std::strncmp(argv[i], "--iters=", 8) == 0) stress_iters = std::max(1, std::atoi(argv[i] + 8));
    }
    struct Isa {
        const char* name;
        FusedFn fused;
        Q4kFn q4k;
        Q4kFn other;
    };
#if defined(MOE_BALANCE_NATIVE)
    if (!mt::use_avx2()) return 77;
    std::vector<Isa> isas{{"avx2", &mb::fused_gu_avx2, &mt::q4k_products_avx2, &mt::q4k_products_avx2}};
#if defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
    if (mt::use_vnni()) {
        isas.push_back({"avxvnni", &mb::fused_gu_avxvnni, &mt::q4k_products_avxvnni, &mt::q4k_products_avx2});
        isas.front().other = &mt::q4k_products_avxvnni;
    }
#endif
    std::printf("balance_native: %zu supported variants\n", isas.size());
#else
    const Isa isas[] = {
        {"avx2", &mb::fused_gu_avx2, &mt::q4k_products_avx2, &mt::q4k_products_avxvnni},
        {"avxvnni", &mb::fused_gu_avxvnni, &mt::q4k_products_avxvnni, &mt::q4k_products_avx2},
    };

#endif
    std::mt19937 rng(0x62616c31u);
    int cases = 0, failed = 0;
    for (int pf : {0, 1, 2, 3, 4, 5}) {
        mt::override_prefetch(pf);
        for (const Isa& isa : isas) {
            for (int type : {12, 13}) {
                for (int kind : {0, 1, 2}) {
                    for (int n : {256, 512, 2048}) {
                        for (int nr : {1, 3, 8}) {
                            if (kind == 2 && n != 2048) continue;
                            for (int stride : {1, 3, 16}) {
                                if (pf != 2 && (stride != 16 || kind != 0 || nr == 1)) continue;
                                ++cases;
                                const CaseOutcome r =
                                    run_case(isa.fused, isa.q4k, type, n, nr, stride, kind, rng);
                                if (!r.ok) {
                                    ++failed;
                                    std::printf("FAIL %s pf=%d %s\n", isa.name, pf, r.reason);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Production full-span rows and larger block counts.
    mt::override_prefetch(3);
    for (const Isa& isa : isas) {
        for (int type : {12, 13}) {
            for (int nr : {16, 32}) {
                ++cases;
                const CaseOutcome r = run_case(isa.fused, isa.q4k, type, 2048, nr, 16, 0, rng);
                if (!r.ok) {
                    ++failed;
                    std::printf("FAIL full-span %s %s\n", isa.name, r.reason);
                }
            }
        }
    }
    // Use the exact same activation and weight bytes for the cross-ISA check.
    if (std::size(isas) > 1) {
        for (int type : {12, 13}) {
            ++cases;
            const auto cross = run_case(isas[0].fused, isas[1].q4k, type, 2048, 7, 16, 0, rng);
            if (!cross.ok) ++failed;
        }
    }
#if !defined(MOE_BALANCE_NATIVE)
    // Prefetch confinement and exact line/hint sequence for every mode.
    for (int pf : {0, 1, 2, 3, 4, 5}) {
        for (const Isa& isa : isas) {
            for (int type : {12, 13}) {
                ++cases;
                if (!test_prefetch(isa.fused, type, 2048, 5, pf, rng)) ++failed;
            }
        }
    }
    mt::override_prefetch(-1);

#endif
    // Hook-equivalent span chunking through the SwiGLU-clamp formula.
    mt::override_prefetch(3);
    for (const Isa& isa : isas) {
        for (int type : {12, 13}) {
            for (int span : {4, 7, 32}) {
                ++cases;
                if (!test_swiglu_equivalent(isa.fused, isa.q4k, type, span, rng)) ++failed;
            }
            ++cases;
            if (!test_invalid_no_write(isa.fused, type, 2048, 4, 16)) {
                ++failed;
                std::printf("FAIL invalid-args write %s type=%d\n", isa.name, type);
            }
        }
    }
    mt::override_prefetch(-1);

    // Strong multi-threaded stress: independent random shapes/patterns per thread.
    std::atomic<int> stress_failed{0};
    std::mutex fail_mu;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> threads;
    for (int t = 0; t < stress_threads; ++t) {
        threads.emplace_back([&, t] {
            std::mt19937 local(0x9E3779B9u ^ static_cast<std::uint32_t>(t * 2654435761u));
            for (int it = 0; it < stress_iters; ++it) {
                const Isa& isa = isas[local() % std::size(isas)];
                const int type = (local() & 1u) ? 13 : 12;
                const int nb_choices[] = {1, 2, 4, 8};
                const int n = nb_choices[local() % 4u] * 256;
                const int nr_choices[] = {1, 2, 4, 8, 16, 32};
                const int nr = nr_choices[local() % 6u];
                const int stride = (local() & 1u) ? 1 : 16;
                const int kind = static_cast<int>(local() % 3u);
                const CaseOutcome r = run_case(isa.fused, isa.q4k, type, n, nr, stride, kind, local);
                if (!r.ok) {
                    stress_failed.fetch_add(1, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lock(fail_mu);
                    std::printf("STRESS FAIL thread=%d it=%d %s %s\n", t, it, isa.name, r.reason);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    const double stress_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    failed += stress_failed.load();

    std::printf("fused_gu_parity: %d cases, %d stress calls (%d threads x %d iters, %.3fs), %d failed\n",
                cases, stress_threads * stress_iters, stress_threads, stress_iters, stress_s, failed);
    if (failed != 0) return 1;
    std::printf("fused_gu_parity: PASS\n");
    return 0;
}
