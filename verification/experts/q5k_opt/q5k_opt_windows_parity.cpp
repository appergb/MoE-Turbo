// q5k_opt_windows_parity.cpp - Windows/x86 MSVC CMake parity fixture for the
// independent Q5_K multi-token Opt-min slice (MOE_TURBO_COLD_Q5K_OPT).
//
// Contract:
//   * q5k_opt.inc (AVX-VNNI + AVX2) must reproduce, bit for bit, the official
//     single-row dot_q5_K_q8_K_opt kernel for every token, for m=1..16,
//     >8-token chunking, permutations, repeated tokens and weight-row reorder.
//   * cpu_experts() with the slice On must equal the official single-token
//     layer reference and the solo (rows=1) engine output for every token:
//     gate/up, down, mixed types, rows 1/2/3/4/8/15/16/17/18/33.
//   * Slice Observe must never change output (equal to Off baseline), counts
//     would-be calls, and never calls a kernel; Off leaves original RowDot /
//     alignment / existing slice behavior byte-for-byte unchanged.
//   * When MOE_TURBO_BRANCH_ALIGN cpu_q5k is non-Off the slice declines
//     (plan invalid, zero counters, On==Off==Observe).
//   * --slices leaves COLD_BALANCE/PAIRS/PAGES env untouched for combined runs.
//   * --env-only tests the real MOE_TURBO_COLD_Q5K_OPT env switch (call with
//     env off/on/observe and optional TRACE=1).
// Exit: 0 PASS, 77 skip (no AVX2 / official opt kernel), 1 FAIL. No tolerance.

#if defined(_WIN32)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "cpu_experts.hpp"
#include "cpu_q4k_compute.hpp"
#include "inference/experts/compute/q5k_opt/runtime.hpp"
#include "inference/speculation/alignment/runtime.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace P = strata::poly;
namespace Q = strata::quant;
namespace mt = strata::poly::moe_turbo_q4k;
namespace qo = moe_turbo::q5k_opt;

namespace {

constexpr int kEmbd = 2048;
constexpr int kFfn = 512;
constexpr int kExperts = 4;
constexpr int kTokens = 35;
constexpr float kLimit = 10.f;

Q::DotFn g_official_q5k = nullptr;
Q::DotFn g_official_q4k = nullptr;

float official_q5k_adapter(int n, const uint8_t* wrow, const void* act) {
    float s = 0.f;
    g_official_q5k(n, &s, wrow, act);
    return s;
}

uint32_t fbits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}

void set_env(const char* key, const char* value) {
#if defined(_WIN32)
    (void) _putenv_s(key, value);
#else
    (void) setenv(key, value, 1);
#endif
}

bool has_env(const char* key) {
    const char* v = std::getenv(key);
    return v != nullptr && v[0] != '\0';
}

bool g_keep_slices = false;
bool g_alignment_run = false;

void prepare_environment() {
    set_env("MOE_TURBO_Q4K_COMPUTE", "1");
    if (!has_env("MOE_TURBO_Q4K_VNNI")) set_env("MOE_TURBO_Q4K_VNNI", "1");
    set_env("MOE_TURBO_Q4K_PREFETCH", "2");
    set_env("MOE_TURBO_Q6K_COMPUTE", "0");
    set_env("STRATA_POLY_CPU_IQ8", "1");
    if (!g_alignment_run) set_env("MOE_TURBO_BRANCH_ALIGN", "off");
    set_env("MOE_TURBO_COLD_WAVE", "0");
    set_env("MOE_TURBO_COLD_DRAIN", "0");
    if (!g_keep_slices) {
        set_env("MOE_TURBO_COLD_BALANCE", "0");
        set_env("MOE_TURBO_COLD_PAIRS", "0");
        set_env("MOE_TURBO_COLD_PAGES", "0");
    }
    set_env("MOE_TURBO_STRIPE_PREFETCH", "0");
    set_env("MOE_TURBO_COLD_RUNAHEAD", "0");
}

uint16_t moderate_half(std::mt19937& rng) {
    const uint16_t sign = static_cast<uint16_t>((rng() & 1u) << 15);
    const uint16_t exp = static_cast<uint16_t>((11u + rng() % 4u) << 10);
    return static_cast<uint16_t>(sign | exp | (rng() & 0x3ffu));
}

void fill_q5k_block(uint8_t* blk, std::mt19937& rng) {
    for (int i = 0; i < 176; ++i) blk[i] = static_cast<uint8_t>(rng());
    const uint16_t d = moderate_half(rng), dm = moderate_half(rng);
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &dm, 2);
}

void fill_q8k_block(uint8_t* blk, std::mt19937& rng) {
    block_q8_K y{};
    y.d = static_cast<float>(static_cast<int>(rng() % 2001u) - 1000) / 256.0f;
    if (y.d == 0.f) y.d = 0.03125f;
    for (int i = 0; i < 256; ++i)
        y.qs[i] = static_cast<int8_t>(static_cast<int>(rng() % 256u) - 128);
    for (int g = 0; g < 16; ++g) {
        int s = 0;
        for (int k = 0; k < 16; ++k) s += y.qs[g * 16 + k];
        y.bsums[g] = static_cast<int16_t>(s);
    }
    std::memcpy(blk, &y, sizeof y);
}

// ---------------------------------------------------------------------------
// Section 1: direct new kernel vs official single-row Opt + existing RowDot.
// ---------------------------------------------------------------------------
using NewFn = void (*)(int, int, int, float*, int, const uint8_t*, size_t, const void* const*) noexcept;
using Q4Fn = void (*)(int, int, int, int, float*, int, const uint8_t*, size_t, const void* const*, bool) noexcept;

struct KernelResult {
    long long checked = 0;
    long long new_vs_official = 0;
    long long new_vs_single = 0;
    long long vnni_vs_avx2 = 0;
    long long chunk_bad = 0;
    long long perm_bad = 0;
    long long repeat_bad = 0;
    long long weight_bad = 0;
    long long padding_written = 0;
    long long invalid_written = 0;
    long long rowdot_diff = 0;
    long long rowdot_checked = 0;
    long long unaligned_bad = 0;
    long long tail_bad = 0;
};

void run_direct_shape(NewFn fn, NewFn other, Q4Fn q4fn, Q4Fn vnni_existing, const uint8_t* w, size_t rb,
                      const void* const* acts, const float* official, const float* single, int nt, int n,
                      int nr, KernelResult& r) {
    for (int m : {1, 2, 3, 4, 8, 9, 15, 16}) {
        const int stride = m + 3;
        std::vector<float> got(static_cast<size_t>(nr) * static_cast<size_t>(stride), -999.f);
        std::vector<float> got_other(static_cast<size_t>(nr) * static_cast<size_t>(stride), -999.f);
        std::vector<float> rowdot(static_cast<size_t>(nr) * static_cast<size_t>(stride), -999.f);
        fn(n, nr, m, got.data(), stride, w, rb, acts);
        other(n, nr, m, got_other.data(), stride, w, rb, acts);
        q4fn(13, n, nr, m, rowdot.data(), stride, w, rb, acts, false);
        for (int row = 0; row < nr; ++row) {
            for (int t = 0; t < m; ++t) {
                ++r.checked;
                const float v = got[static_cast<size_t>(row) * static_cast<size_t>(stride) + static_cast<size_t>(t)];
                if (fbits(v) != fbits(official[row * nt + t])) ++r.new_vs_official;
                if (fbits(v) != fbits(single[row * nt + t])) ++r.new_vs_single;
                if (fbits(v) != fbits(got_other[static_cast<size_t>(row) * static_cast<size_t>(stride) +
                                                  static_cast<size_t>(t)]))
                    ++r.vnni_vs_avx2;
                if (m > 1) {
                    ++r.rowdot_checked;
                    if (fbits(v) != fbits(rowdot[static_cast<size_t>(row) * static_cast<size_t>(stride) +
                                                  static_cast<size_t>(t)]))
                        ++r.rowdot_diff;
                }
            }
            for (int t = m; t < stride; ++t)
                if (got[static_cast<size_t>(row) * static_cast<size_t>(stride) + static_cast<size_t>(t)] != -999.f)
                    ++r.padding_written;
        }
        // Also check the existing VNNI single-row kernel on m==1 equals new/official.
        if (m == 1 && vnni_existing) {
            std::vector<float> se(static_cast<size_t>(nr) * 2, -77.f);
            vnni_existing(13, n, nr, 1, se.data(), 2, w, rb, acts, false);
            for (int row = 0; row < nr; ++row)
                if (fbits(se[static_cast<size_t>(row) * 2]) != fbits(got[static_cast<size_t>(row) * stride]))
                    ++r.new_vs_single;
        }
    }
    // >8 chunking vs official; token permutation; repeated token; weight-row reorder; invalid shapes.
    for (int m : {9, 15, 16}) {
        const int stride = m + 1;
        std::vector<float> got(static_cast<size_t>(nr) * static_cast<size_t>(stride), -999.f);
        fn(n, nr, m, got.data(), stride, w, rb, acts);
        for (int row = 0; row < nr; ++row)
            for (int t = 0; t < m; ++t) {
                ++r.checked;
                if (fbits(got[static_cast<size_t>(row) * static_cast<size_t>(stride) + static_cast<size_t>(t)]) !=
                    fbits(official[row * nt + t]))
                    ++r.chunk_bad;
            }
    }
    {
        const int m = 15, stride = m + 2;
        std::vector<const void*> perm(static_cast<size_t>(m));
        for (int t = 0; t < m; ++t) perm[static_cast<size_t>(t)] = acts[m - 1 - t];
        std::vector<float> got(static_cast<size_t>(nr) * static_cast<size_t>(stride), -999.f);
        fn(n, nr, m, got.data(), stride, w, rb, perm.data());
        for (int row = 0; row < nr; ++row)
            for (int t = 0; t < m; ++t) {
                ++r.checked;
                if (fbits(got[static_cast<size_t>(row) * static_cast<size_t>(stride) + static_cast<size_t>(t)]) !=
                    fbits(official[row * nt + (m - 1 - t)]))
                    ++r.perm_bad;
            }
    }
    for (int m : {2, 3, 4, 8, 15}) {
        const int dup = 5, stride = m + 1;
        std::vector<const void*> rep(static_cast<size_t>(m), acts[dup]);
        std::vector<float> got(static_cast<size_t>(nr) * static_cast<size_t>(stride), -999.f);
        fn(n, nr, m, got.data(), stride, w, rb, rep.data());
        for (int row = 0; row < nr; ++row)
            for (int t = 0; t < m; ++t) {
                ++r.checked;
                if (fbits(got[static_cast<size_t>(row) * static_cast<size_t>(stride) + static_cast<size_t>(t)]) !=
                    fbits(official[row * nt + dup]))
                    ++r.repeat_bad;
            }
    }
    {
        const int m = 15, stride = m + 1;
        std::vector<uint8_t> wp(static_cast<size_t>(nr) * rb);
        for (int row = 0; row < nr; ++row)
            std::memcpy(wp.data() + static_cast<size_t>(row) * rb,
                        w + static_cast<size_t>(nr - 1 - row) * rb, rb);
        std::vector<float> got(static_cast<size_t>(nr) * static_cast<size_t>(stride), -999.f);
        fn(n, nr, m, got.data(), stride, wp.data(), rb, acts);
        for (int row = 0; row < nr; ++row)
            for (int t = 0; t < m; ++t) {
                ++r.checked;
                if (fbits(got[static_cast<size_t>(row) * static_cast<size_t>(stride) + static_cast<size_t>(t)]) !=
                    fbits(official[(nr - 1 - row) * nt + t]))
                    ++r.weight_bad;
            }
    }
    {
        std::vector<float> sent(static_cast<size_t>(nr) * 5, -321.f);
        fn(n, nr, 4, sent.data(), 3, w, rb, acts);
        fn(n + 1, nr, 4, sent.data(), 5, w, rb, acts);
        fn(n, nr, 0, sent.data(), 5, w, rb, acts);
        fn(n, nr, 4, sent.data(), 5, w, rb + 1, acts);
        fn(n, 0, 4, sent.data(), 5, w, rb, acts);
        for (float v : sent)
            if (v != -321.f) ++r.invalid_written;
    }
    // Unaligned weight (offset 1 byte) and activation (offset 3 bytes) buffers,
    // plus row tails nr=1,3 (engine remainder rows), all against official.
    {
        const int m = 15, stride = m + 2;
        const int nb = n / 256;
        const size_t ab = sizeof(block_q8_K);
        std::vector<uint8_t> wu(static_cast<size_t>(nr) * rb + 8);
        std::memcpy(wu.data() + 1, w, static_cast<size_t>(nr) * rb);
        std::vector<uint8_t> au(static_cast<size_t>(nt) * static_cast<size_t>(nb) * ab + 8);
        for (int t = 0; t < nt; ++t)
            std::memcpy(au.data() + 3 + static_cast<size_t>(t) * static_cast<size_t>(nb) * ab, acts[t],
                        static_cast<size_t>(nb) * ab);
        std::vector<const void*> ua(static_cast<size_t>(nt));
        for (int t = 0; t < nt; ++t)
            ua[static_cast<size_t>(t)] = au.data() + 3 + static_cast<size_t>(t) * static_cast<size_t>(nb) * ab;
        std::vector<float> got(static_cast<size_t>(nr) * static_cast<size_t>(stride), -999.f);
        fn(n, nr, m, got.data(), stride, wu.data() + 1, rb, ua.data());
        for (int row = 0; row < nr; ++row)
            for (int t = 0; t < m; ++t) {
                ++r.checked;
                if (fbits(got[static_cast<size_t>(row) * static_cast<size_t>(stride) + static_cast<size_t>(t)]) !=
                    fbits(official[row * nt + t]))
                    ++r.unaligned_bad;
            }
        for (int nr_tail : {1, 3}) {
            std::vector<float> tail(static_cast<size_t>(nr_tail) * static_cast<size_t>(stride), -999.f);
            fn(n, nr_tail, m, tail.data(), stride, w, rb, acts);
            for (int row = 0; row < nr_tail; ++row)
                for (int t = 0; t < m; ++t) {
                    ++r.checked;
                    if (fbits(tail[static_cast<size_t>(row) * static_cast<size_t>(stride) +
                                   static_cast<size_t>(t)]) != fbits(official[row * nt + t]))
                        ++r.tail_bad;
                }
        }
    }
}

KernelResult run_kernel_suite(bool test_vnni) {
    KernelResult r;
    if (!test_vnni) return r;
    std::mt19937 rng(0x51a70b01u);
    constexpr int nt = 16, nr = 4;
    for (int shape = 0; shape < 2; ++shape) {
        const int n = shape == 0 ? 2048 : 512;
        const int nb = n / 256;
        const size_t rb = static_cast<size_t>(nb) * 176u;
        const size_t ab = sizeof(block_q8_K);
        for (int trial = 0; trial < 4; ++trial) {
            std::vector<uint8_t> w(static_cast<size_t>(nr) * rb);
            for (int row = 0; row < nr; ++row)
                for (int i = 0; i < nb; ++i)
                    fill_q5k_block(w.data() + static_cast<size_t>(row) * rb + static_cast<size_t>(i) * 176u, rng);
            std::vector<uint8_t> actbuf(static_cast<size_t>(nt) * static_cast<size_t>(nb) * ab);
            for (int t = 0; t < nt; ++t)
                for (int i = 0; i < nb; ++i)
                    fill_q8k_block(actbuf.data() + (static_cast<size_t>(t) * static_cast<size_t>(nb) +
                                                    static_cast<size_t>(i)) * ab, rng);
            const void* acts[nt];
            for (int t = 0; t < nt; ++t)
                acts[t] = actbuf.data() + static_cast<size_t>(t) * static_cast<size_t>(nb) * ab;
            std::vector<float> official(static_cast<size_t>(nr) * static_cast<size_t>(nt));
            for (int row = 0; row < nr; ++row)
                for (int t = 0; t < nt; ++t)
                    official[row * nt + t] = official_q5k_adapter(
                        n, w.data() + static_cast<size_t>(row) * rb, acts[t]);
            std::vector<float> single(static_cast<size_t>(nr) * static_cast<size_t>(nt));
            for (int t = 0; t < nt; ++t) {
                std::vector<float> o(static_cast<size_t>(nr) * 2, -77.f);
                mt::q4k_products_avx2(13, n, nr, 1, o.data(), 2, w.data(), rb, &acts[t], false);
                for (int row = 0; row < nr; ++row) single[row * nt + t] = o[static_cast<size_t>(row) * 2];
            }
            run_direct_shape(&mt::q5k_opt_products_avxvnni, &mt::q5k_opt_products_avx2,
                             &mt::q4k_products_avxvnni, &mt::q4k_products_avxvnni, w.data(), rb, acts,
                             official.data(), single.data(), nt, n, nr, r);
            // Also check the AVX2 new kernel against the same official reference.
            {
                std::vector<float> got(static_cast<size_t>(nr) * 5, -999.f);
                mt::q5k_opt_products_avx2(n, nr, 4, got.data(), 5, w.data(), rb, acts);
                for (int row = 0; row < nr; ++row)
                    for (int t = 0; t < 4; ++t) {
                        ++r.checked;
                        if (fbits(got[static_cast<size_t>(row) * 5 + static_cast<size_t>(t)]) !=
                            fbits(official[row * nt + t]))
                            ++r.new_vs_official;
                    }
            }
        }
    }
    return r;
}

// ---------------------------------------------------------------------------
// Section 2: end-to-end cpu_experts() parity and mode/counter invariants.
// ---------------------------------------------------------------------------
struct Matrix {
    std::vector<uint8_t> bytes;
    size_t row_bytes = 0;
    int type = 0;
    int rows = 0;
};

Matrix make_matrix(int rows, int cols, int type, std::mt19937& rng) {
    Matrix m;
    m.type = type;
    m.rows = rows;
    const size_t wb = type == 13 ? 176u : 144u;
    m.row_bytes = static_cast<size_t>(cols / 256) * wb;
    m.bytes.resize(static_cast<size_t>(rows) * m.row_bytes);
    const size_t nb = static_cast<size_t>(cols / 256);
    for (int r = 0; r < rows; ++r)
        for (size_t i = 0; i < nb; ++i) {
            uint8_t* blk = m.bytes.data() + static_cast<size_t>(r) * m.row_bytes + i * wb;
            for (size_t k = 0; k < wb; ++k) blk[k] = static_cast<uint8_t>(rng());
            const uint16_t d = moderate_half(rng), dm = moderate_half(rng);
            std::memcpy(blk, &d, 2);
            std::memcpy(blk + 2, &dm, 2);
        }
    return m;
}

struct ExpertWeights {
    Matrix gate[2], up[2], down[2];  // 0 = Q4_K (12), 1 = Q5_K (13)
};

ExpertWeights make_expert(std::mt19937& rng) {
    ExpertWeights e;
    const int types[2] = {12, 13};
    for (int ti = 0; ti < 2; ++ti) {
        e.gate[ti] = make_matrix(kFfn, kEmbd, types[ti], rng);
        e.up[ti] = make_matrix(kFfn, kEmbd, types[ti], rng);
        e.down[ti] = make_matrix(kEmbd, kFfn, types[ti], rng);
    }
    return e;
}

int type_slot(int type) { return type == 13 ? 1 : 0; }
Q::DotFn dot_for_type(int type) { return type == 13 ? g_official_q5k : g_official_q4k; }

struct Combo {
    int gu;
    int down;
    const char* name;
};

std::vector<float> official_layer(const ExpertWeights& ew, const Combo& c, const float* xrow,
                                  const Q::ActKernel* act_q8) {
    const int gu_ti = type_slot(c.gu), d_ti = type_slot(c.down);
    const Q::DotFn dgu = dot_for_type(c.gu), ddn = dot_for_type(c.down);
    const size_t arow = Q::row_bytes(static_cast<int>(Q::Type::Q8_K), kEmbd);
    const size_t hrow = Q::row_bytes(static_cast<int>(Q::Type::Q8_K), kFfn);
    std::vector<uint8_t> aq(arow), hq(hrow);
    act_q8->fn(xrow, aq.data(), kEmbd);
    std::vector<float> hidden(kFfn);
    const uint8_t* gptr = ew.gate[gu_ti].bytes.data();
    const uint8_t* uptr = ew.up[gu_ti].bytes.data();
    for (int j = 0; j < kFfn; ++j) {
        float g = 0.f, u = 0.f;
        dgu(kEmbd, &g, gptr + static_cast<size_t>(j) * ew.gate[gu_ti].row_bytes, aq.data());
        dgu(kEmbd, &u, uptr + static_cast<size_t>(j) * ew.up[gu_ti].row_bytes, aq.data());
        const float gv = std::min(g, kLimit);
        const float uv = std::clamp(u, -kLimit, kLimit);
        hidden[static_cast<size_t>(j)] = gv / (1.f + std::exp(-gv)) * uv;
    }
    act_q8->fn(hidden.data(), hq.data(), kFfn);
    std::vector<float> out(kEmbd);
    const uint8_t* dptr = ew.down[d_ti].bytes.data();
    for (int q = 0; q < kEmbd; ++q) {
        float s = 0.f;
        ddn(kFfn, &s, dptr + static_cast<size_t>(q) * ew.down[d_ti].row_bytes, hq.data());
        out[static_cast<size_t>(q)] = s;
    }
    return out;
}

struct Assign {
    int expert = 0;
    int src = 0;
};

struct Pattern {
    const char* name;
    std::vector<Assign> a;
};

std::vector<Pattern> make_patterns(int rows) {
    std::vector<Pattern> ps;
    {
        Pattern p{"all_same_expert", {}};
        for (int r = 0; r < rows; ++r) p.a.push_back({0, r});
        ps.push_back(std::move(p));
    }
    {
        Pattern p{"cyclic_experts", {}};
        for (int r = 0; r < rows; ++r) p.a.push_back({r % kExperts, r});
        ps.push_back(std::move(p));
    }
    {
        Pattern p{"repeat_same_x", {}};
        for (int r = 0; r < rows; ++r) p.a.push_back({0, 0});
        ps.push_back(std::move(p));
    }
    {
        Pattern p{"reversed_tokens", {}};
        for (int r = 0; r < rows; ++r) {
            const int src = rows - 1 - r;
            p.a.push_back({src % kExperts, src});
        }
        ps.push_back(std::move(p));
    }
    return ps;
}

std::vector<float> run_batch(P::Workers& workers, const std::vector<ExpertWeights>& experts,
                             const std::vector<float>& xpool, const Combo& combo, int rows,
                             const Pattern& pattern) {
    std::vector<float> xbatch(static_cast<size_t>(rows) * kEmbd);
    std::vector<P::CpuExpert> jobs;
    jobs.reserve(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
        const Assign a = pattern.a[static_cast<size_t>(r)];
        std::memcpy(xbatch.data() + static_cast<size_t>(r) * kEmbd,
                    xpool.data() + static_cast<size_t>(a.src) * kEmbd,
                    static_cast<size_t>(kEmbd) * sizeof(float));
        const ExpertWeights& ew = experts[static_cast<size_t>(a.expert)];
        P::CpuExpert j{};
        j.gate = ew.gate[type_slot(combo.gu)].bytes.data();
        j.up = ew.up[type_slot(combo.gu)].bytes.data();
        j.down = ew.down[type_slot(combo.down)].bytes.data();
        j.weight = 1.f;
        j.row = r;
        j.gate_scale = 1.f;
        j.up_scale = 1.f;
        jobs.push_back(j);
    }
    std::vector<float> out(static_cast<size_t>(rows) * kEmbd, -123.f);
    P::cpu_experts(workers, jobs.data(), static_cast<int>(jobs.size()), rows, combo.gu, combo.gu,
                   combo.down, kEmbd, kFfn, xbatch.data(), kLimit, false, out.data());
    return out;
}

std::vector<float> run_solo(P::Workers& workers, const std::vector<ExpertWeights>& experts,
                            const std::vector<float>& xpool, const Combo& combo, int expert, int src) {
    const ExpertWeights& ew = experts[static_cast<size_t>(expert)];
    P::CpuExpert j{};
    j.gate = ew.gate[type_slot(combo.gu)].bytes.data();
    j.up = ew.up[type_slot(combo.gu)].bytes.data();
    j.down = ew.down[type_slot(combo.down)].bytes.data();
    j.weight = 1.f;
    j.row = 0;
    j.gate_scale = 1.f;
    j.up_scale = 1.f;
    std::vector<float> out(kEmbd, -123.f);
    P::cpu_experts(workers, &j, 1, 1, combo.gu, combo.gu, combo.down, kEmbd, kFfn,
                   xpool.data() + static_cast<size_t>(src) * kEmbd, kLimit, false, out.data());
    return out;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b, size_t* first_bad = nullptr) {
    if (a.size() != b.size()) {
        if (first_bad) *first_bad = 0;
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i)
        if (fbits(a[i]) != fbits(b[i])) {
            if (first_bad) *first_bad = i;
            return false;
        }
    return true;
}

struct RowsRange {
    int rows[10] = {1, 2, 3, 4, 8, 15, 16, 17, 18, 33};
};
const RowsRange kRowsList;

struct CaseId {
    int combo = 0, rows = 0, pattern = 0;
    bool operator<(const CaseId& o) const {
        if (combo != o.combo) return combo < o.combo;
        if (rows != o.rows) return rows < o.rows;
        return pattern < o.pattern;
    }
};

using OutputMap = std::map<CaseId, std::vector<float>>;

struct SweepInputs {
    P::Workers* workers = nullptr;
    const std::vector<ExpertWeights>* experts = nullptr;
    const std::vector<float>* xpool = nullptr;
    const Q::ActKernel* act_q8 = nullptr;
};

void sweep_batch(const SweepInputs& in, const std::vector<Combo>& combos, OutputMap* store) {
    for (size_t ci = 0; ci < combos.size(); ++ci) {
        for (int rows : kRowsList.rows) {
            const std::vector<Pattern> patterns = make_patterns(rows);
            for (size_t pi = 0; pi < patterns.size(); ++pi) {
                std::vector<float> out = run_batch(*in.workers, *in.experts, *in.xpool, combos[ci], rows,
                                                   patterns[pi]);
                if (store)
                    (*store)[CaseId{static_cast<int>(ci), rows, static_cast<int>(pi)}] = std::move(out);
            }
        }
    }
}

std::map<std::tuple<int, int, int>, std::vector<float>> g_official_cache;
std::map<std::tuple<int, int, int>, std::vector<float>> g_solo_off, g_solo_obs, g_solo_on;

void print_mismatch(const char* kind, const Combo& c, int rows, const Pattern& p, int row, int q,
                    float ref, float got) {
    static int prints = 0;
    if (prints++ < 12)
        std::printf("  %s combo=%s rows=%d pattern=%s row=%d q=%d ref=%08x got=%08x\n", kind, c.name,
                    rows, p.name, row, q, fbits(ref), fbits(got));
}

int run_default(const std::vector<Combo>& combos, const Q::ActKernel* act_q8, P::Workers& workers,
                const std::vector<ExpertWeights>& experts, const std::vector<float>& xpool) {
    SweepInputs in{&workers, &experts, &xpool, act_q8};
    const auto align = moe_turbo::speculation::alignment::active_alignment_config().cpu_q5k;
    const bool align_off = align == moe_turbo::speculation::alignment::CpuQ5kMode::Off;
    const bool align_opt = align == moe_turbo::speculation::alignment::CpuQ5kMode::Opt;
    std::printf("q5k_opt_windows_parity: align=%s slices=%s\n",
                moe_turbo::speculation::alignment::cpu_q5k_mode_name(align),
                g_keep_slices ? "keep" : "isolated");

    // Official reference cache (no engine q5k telemetry involved).
    qo::set_override(qo::Config{qo::Mode::Off});
    g_official_cache.clear();
    g_solo_off.clear(); g_solo_obs.clear(); g_solo_on.clear();
    for (size_t ci = 0; ci < combos.size(); ++ci) {
        const Combo& c = combos[ci];
        for (int e = 0; e < kExperts; ++e)
            for (int src = 0; src < kTokens; ++src) {
                // Only sources used by patterns for rows<=33: src in [0,32].
                if (src > 32) continue;
                std::vector<float> r = official_layer(experts[static_cast<size_t>(e)], c,
                                                      xpool.data() + static_cast<size_t>(src) * kEmbd, act_q8);
                g_official_cache[std::make_tuple(static_cast<int>(ci), e, src)] = std::move(r);
            }
    }
    // Solo (rows=1) reference per mode; compare modes and official for align Off/Opt.
    auto compute_solo = [&](qo::Mode mode, std::map<std::tuple<int, int, int>, std::vector<float>>& dst) {
        qo::set_override(qo::Config{mode});
        qo::reset_telemetry();
        for (size_t ci = 0; ci < combos.size(); ++ci)
            for (int e = 0; e < kExperts; ++e)
                for (int src = 0; src <= 32; ++src)
                    dst[std::make_tuple(static_cast<int>(ci), e, src)] =
                        run_solo(workers, experts, xpool, combos[ci], e, src);
        qo::reset_telemetry();
    };
    compute_solo(qo::Mode::Off, g_solo_off);
    compute_solo(qo::Mode::Observe, g_solo_obs);
    compute_solo(qo::Mode::On, g_solo_on);
    long long solo_bad = 0, solo_vs_official_bad = 0;
    for (const auto& kv : g_solo_off) {
        if (!same_bits(kv.second, g_solo_obs.at(kv.first)) || !same_bits(kv.second, g_solo_on.at(kv.first)))
            ++solo_bad;
        if (align_off || align_opt) {
            if (!same_bits(kv.second, g_official_cache.at(kv.first))) ++solo_vs_official_bad;
        }
    }
    std::printf("SOLO: refs=%zu modes_mismatch=%lld vs_official_bad=%lld\n", g_solo_off.size(), solo_bad,
                solo_vs_official_bad);

    // Off baseline sweep.
    OutputMap off_outputs;
    qo::set_override(qo::Config{qo::Mode::Off});
    qo::reset_telemetry();
    sweep_batch(in, combos, &off_outputs);
    const qo::Counters c_off = qo::snapshot();

    // Observe sweep, comparing against Off.
    long long observe_vs_off_bad = 0, observe_checked = 0;
    qo::set_override(qo::Config{qo::Mode::Observe});
    qo::reset_telemetry();
    {
        for (size_t ci = 0; ci < combos.size(); ++ci) {
            for (int rows : kRowsList.rows) {
                const std::vector<Pattern> patterns = make_patterns(rows);
                for (size_t pi = 0; pi < patterns.size(); ++pi) {
                    std::vector<float> out = run_batch(workers, experts, xpool, combos[ci], rows, patterns[pi]);
                    const std::vector<float>& ref =
                        off_outputs.at(CaseId{static_cast<int>(ci), rows, static_cast<int>(pi)});
                    size_t fb = 0;
                    if (!same_bits(out, ref, &fb)) {
                        ++observe_vs_off_bad;
                        const float got = out[fb], rv = ref[fb];
                        (void) got; (void) rv;
                        std::printf("  OBSERVE_VS_OFF mismatch combo=%s rows=%d pattern=%s first_q=%zu\n",
                                    combos[ci].name, rows, patterns[pi].name, fb);
                    }
                    ++observe_checked;
                }
            }
        }
    }
    const qo::Counters c_obs = qo::snapshot();

    // On sweep: compare to Off, official (align Off/Opt), solo On; count per-row/case failures.
    long long on_vs_off_bad = 0, on_vs_official_bad = 0, on_vs_solo_bad = 0, on_rows = 0;
    qo::set_override(qo::Config{qo::Mode::On});
    qo::reset_telemetry();
    {
        for (size_t ci = 0; ci < combos.size(); ++ci) {
            const Combo& c = combos[ci];
            for (int rows : kRowsList.rows) {
                const std::vector<Pattern> patterns = make_patterns(rows);
                for (size_t pi = 0; pi < patterns.size(); ++pi) {
                    std::vector<float> out = run_batch(workers, experts, xpool, c, rows, patterns[pi]);
                    const std::vector<float>& ref_off =
                        off_outputs.at(CaseId{static_cast<int>(ci), rows, static_cast<int>(pi)});
                    size_t fb = 0;
                    if (!same_bits(out, ref_off, &fb)) {
                        ++on_vs_off_bad;
                        if (!align_off && on_vs_off_bad <= 12)
                            std::printf("  ON_VS_OFF mismatch combo=%s rows=%d pattern=%s first_q=%zu\n",
                                        c.name, rows, patterns[pi].name, fb);
                    }
                    for (int r = 0; r < rows; ++r) {
                        ++on_rows;
                        const Assign a = patterns[pi].a[static_cast<size_t>(r)];
                        const float* row = out.data() + static_cast<size_t>(r) * kEmbd;
                        const std::vector<float>& solo =
                            g_solo_on.at(std::make_tuple(static_cast<int>(ci), a.expert, a.src));
                        const std::vector<float>& offi =
                            g_official_cache.at(std::make_tuple(static_cast<int>(ci), a.expert, a.src));
                        for (int q = 0; q < kEmbd; ++q) {
                            if (fbits(row[q]) != fbits(solo[static_cast<size_t>(q)])) {
                                ++on_vs_solo_bad;
                                if (on_vs_solo_bad <= 12)
                                    print_mismatch("ON_VS_SOLO", c, rows, patterns[pi], r, q,
                                                   solo[static_cast<size_t>(q)], row[q]);
                                break;
                            }
                            if ((align_off || align_opt) &&
                                fbits(row[q]) != fbits(offi[static_cast<size_t>(q)])) {
                                ++on_vs_official_bad;
                                if (on_vs_official_bad <= 12)
                                    print_mismatch("ON_VS_OFFICIAL", c, rows, patterns[pi], r, q,
                                                   offi[static_cast<size_t>(q)], row[q]);
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    const qo::Counters c_on = qo::snapshot();
    qo::reset_override();

    // Baseline Off checks: Q4K control and Q5K rows==1 must already match official;
    // existing RowDot divergence for Q5K rows>1 must still be present (slice Off unchanged).
    long long off_official_bad = 0, off_q5k_multi_diff = 0, off_q5k_multi_checked = 0;
    {
        qo::set_override(qo::Config{qo::Mode::Off});
        for (size_t ci = 0; ci < combos.size(); ++ci) {
            const Combo& c = combos[ci];
            const bool q5k_layer = c.gu == 13 || c.down == 13;
            for (int rows : kRowsList.rows) {
                const std::vector<Pattern> patterns = make_patterns(rows);
                for (size_t pi = 0; pi < patterns.size(); ++pi) {
                    const std::vector<float>& out =
                        off_outputs.at(CaseId{static_cast<int>(ci), rows, static_cast<int>(pi)});
                    for (int r = 0; r < rows; ++r) {
                        const Assign a = patterns[pi].a[static_cast<size_t>(r)];
                        const std::vector<float>& offi =
                            g_official_cache.at(std::make_tuple(static_cast<int>(ci), a.expert, a.src));
                        bool eq = true;
                        for (int q = 0; q < kEmbd; ++q)
                            if (fbits(out[static_cast<size_t>(r) * kEmbd + static_cast<size_t>(q)]) !=
                                fbits(offi[static_cast<size_t>(q)])) {
                                eq = false;
                                break;
                            }
                        if (!q5k_layer || rows == 1) {
                            if (!eq) ++off_official_bad;
                        } else {
                            ++off_q5k_multi_checked;
                            if (!eq) ++off_q5k_multi_diff;
                        }
                    }
                }
            }
        }
        qo::reset_override();
    }

    // Counter invariants.
    int failures = 0;
    auto fail_if = [&](bool condition, const char* msg) {
        if (condition) {
            std::printf("FAIL: %s\n", msg);
            ++failures;
        }
    };
    const bool all_off_zero = c_off.attempts == 0 && c_off.gu_calls == 0 && c_off.down_calls == 0 &&
                              c_off.would_gu_calls == 0 && c_off.would_down_calls == 0;
    fail_if(!all_off_zero, "Off telemetry nonzero");
    fail_if(c_obs.gu_calls != 0 || c_obs.down_calls != 0, "Observe route wrote/called kernel");
    fail_if(c_obs.fallback_isa != 0 || c_obs.fallback_shape != 0, "Observe fallback isa/shape");
    fail_if(c_on.fallback_isa != 0 || c_on.fallback_shape != 0, "On fallback isa/shape");
    if (align_off) {
        fail_if(c_obs.attempts == 0 || c_obs.would_gu_calls == 0 || c_obs.would_down_calls == 0,
                "Observe did not count Q5K candidates");
        fail_if(c_on.gu_calls == 0 || c_on.down_calls == 0, "On did not route Q5K multi kernels");
        // chunks/rows bounds (m in [2,16] => chunks 1..2; rows >= 2*calls).
        fail_if(c_on.gu_chunks < c_on.gu_calls || c_on.gu_chunks > 2 * c_on.gu_calls, "On gu chunks bound");
        fail_if(c_on.down_chunks < c_on.down_calls || c_on.down_chunks > 2 * c_on.down_calls,
                "On down chunks bound");
        fail_if(c_on.gu_rows < 2 * c_on.gu_calls || c_on.gu_rows > 16 * c_on.gu_calls, "On gu rows bound");
        fail_if(c_on.down_rows < 2 * c_on.down_calls || c_on.down_rows > 16 * c_on.down_calls,
                "On down rows bound");
        if (!g_keep_slices) {
            fail_if(c_obs.would_gu_calls != c_on.gu_calls || c_obs.would_gu_rows != c_on.gu_rows ||
                        c_obs.would_gu_chunks != c_on.gu_chunks,
                    "Observe would_gu != On actual");
            fail_if(c_obs.would_down_calls != c_on.down_calls || c_obs.would_down_rows != c_on.down_rows ||
                        c_obs.would_down_chunks != c_on.down_chunks,
                    "Observe would_down != On actual");
            fail_if(c_obs.fallback_single != c_on.fallback_single || c_obs.attempts != c_on.attempts,
                    "Observe attempts/single != On");
        }
    } else {
        fail_if(c_obs.attempts != 0 || c_on.attempts != 0 || c_obs.would_gu_calls != 0 ||
                    c_obs.would_down_calls != 0,
                "alignment non-Off slice did not decline");
    }
    if (solo_bad != 0) { std::printf("FAIL: solo modes differ\n"); ++failures; }
    if ((align_off || align_opt) && solo_vs_official_bad != 0) {
        std::printf("FAIL: solo vs official\n");
        ++failures;
    }
    if (observe_vs_off_bad != 0) { std::printf("FAIL: Observe output changed\n"); ++failures; }
    if ((align_off || align_opt) && on_vs_solo_bad != 0) {
        std::printf("FAIL: On vs solo mismatch\n");
        ++failures;
    }
    if ((align_off || align_opt) && on_vs_official_bad != 0) {
        std::printf("FAIL: On vs official mismatch\n");
        ++failures;
    }
    if (align_off && on_vs_off_bad == 0) {
        std::printf("FAIL: On unexpectedly identical to Off baseline (RowDot) on all cases\n");
        ++failures;
    }
    if (align_off && off_official_bad != 0) { std::printf("FAIL: Off baseline rows1/Q4K changed\n"); ++failures; }
    if (align_off && (off_q5k_multi_checked == 0 || off_q5k_multi_diff == 0)) {
        std::printf("FAIL: Off baseline Q5K RowDot divergence not observed\n");
        ++failures;
    }
    if (align_opt && on_vs_off_bad != 0) { std::printf("FAIL: align opt On changed Off\n"); ++failures; }
    if (align == moe_turbo::speculation::alignment::CpuQ5kMode::RowDot &&
        (on_vs_off_bad != 0 || observe_vs_off_bad != 0)) {
        std::printf("FAIL: align rowdot modes differ\n");
        ++failures;
    }

    std::printf(
        "MODE_COUNTS off[attempts=%llu calls=%llu/%llu] obs[attempts=%llu calls=%llu/%llu would=%llu/%llu "
        "single=%llu] on[attempts=%llu calls=%llu/%llu rows=%llu/%llu chunks=%llu/%llu single=%llu isa=%llu "
        "shape=%llu]\n",
        static_cast<unsigned long long>(c_off.attempts), static_cast<unsigned long long>(c_off.gu_calls),
        static_cast<unsigned long long>(c_off.down_calls), static_cast<unsigned long long>(c_obs.attempts),
        static_cast<unsigned long long>(c_obs.gu_calls), static_cast<unsigned long long>(c_obs.down_calls),
        static_cast<unsigned long long>(c_obs.would_gu_calls),
        static_cast<unsigned long long>(c_obs.would_down_calls),
        static_cast<unsigned long long>(c_obs.fallback_single), static_cast<unsigned long long>(c_on.attempts),
        static_cast<unsigned long long>(c_on.gu_calls), static_cast<unsigned long long>(c_on.down_calls),
        static_cast<unsigned long long>(c_on.gu_rows), static_cast<unsigned long long>(c_on.down_rows),
        static_cast<unsigned long long>(c_on.gu_chunks), static_cast<unsigned long long>(c_on.down_chunks),
        static_cast<unsigned long long>(c_on.fallback_single), static_cast<unsigned long long>(c_on.fallback_isa),
        static_cast<unsigned long long>(c_on.fallback_shape));
    std::printf(
        "E2E: on_rows=%lld observe_cases=%lld on_vs_official=%lld on_vs_solo=%lld on_vs_off=%lld "
        "obs_vs_off=%lld solo_bad=%lld solo_vs_official=%lld off_official_bad=%lld off_q5k_multi=%lld/%lld\n",
        on_rows, observe_checked, on_vs_official_bad, on_vs_solo_bad, on_vs_off_bad, observe_vs_off_bad,
        solo_bad, solo_vs_official_bad, off_official_bad, off_q5k_multi_diff, off_q5k_multi_checked);
    return failures == 0 ? 0 : 1;
}

int run_env_only(const std::vector<Combo>& combos, const Q::ActKernel* /*act_q8*/, P::Workers& workers,
                 const std::vector<ExpertWeights>& experts, const std::vector<float>& xpool) {
    // Read env config first so active_config() caches the real environment value.
    const qo::Config env_cfg = qo::active_config();
    const bool env_trace = qo::trace_enabled();
    SweepInputs in{&workers, &experts, &xpool, nullptr};
    std::printf("env_only: mode=%d trace=%d\n", static_cast<int>(env_cfg.mode), env_trace ? 1 : 0);

    OutputMap base, routed, actual;
    qo::set_override(qo::Config{qo::Mode::Off});
    qo::reset_telemetry();
    sweep_batch(in, combos, &base);
    const qo::Counters c_base = qo::snapshot();
    qo::set_override(qo::Config{qo::Mode::On});
    qo::reset_telemetry();
    sweep_batch(in, combos, &routed);
    const qo::Counters c_routed = qo::snapshot();
    qo::reset_override();
    qo::reset_telemetry();
    sweep_batch(in, combos, &actual);
    const qo::Counters c_actual = qo::snapshot();

    int failures = 0;
    if (c_base.attempts != 0) { std::printf("FAIL env_only base counters nonzero\n"); ++failures; }
    if (c_routed.gu_calls == 0 || c_routed.down_calls == 0) {
        std::printf("FAIL env_only override On did not route\n");
        ++failures;
    }
    for (const auto& kv : base) {
        const auto it_act = actual.find(kv.first);
        if (it_act == actual.end()) { ++failures; continue; }
        const bool eq_base = same_bits(kv.second, it_act->second);
        const bool eq_on = same_bits(routed.at(kv.first), it_act->second);
        if (env_cfg.mode == qo::Mode::On) {
            if (!eq_on) {
                std::printf("FAIL env_only On differs from override On case=%d/%d/%d\n", kv.first.combo,
                            kv.first.rows, kv.first.pattern);
                ++failures;
            }
        } else {
            if (!eq_base) {
                std::printf("FAIL env_only mode=%d differs from baseline case=%d/%d/%d\n",
                            static_cast<int>(env_cfg.mode), kv.first.combo, kv.first.rows, kv.first.pattern);
                ++failures;
            }
        }
    }
    if (env_cfg.mode == qo::Mode::Off) {
        if (c_actual.attempts != 0 || c_actual.gu_calls != 0 || c_actual.down_calls != 0) {
            std::printf("FAIL env_only Off actual counters nonzero\n");
            ++failures;
        }
    } else if (env_cfg.mode == qo::Mode::Observe) {
        if (c_actual.gu_calls != 0 || c_actual.down_calls != 0 || c_actual.attempts == 0 ||
            c_actual.would_gu_calls == 0 || c_actual.would_down_calls == 0) {
            std::printf("FAIL env_only Observe counters\n");
            ++failures;
        }
    } else {
        if (!env_trace) {
            if (c_actual.attempts != 0 || c_actual.gu_calls != 0 || c_actual.down_calls != 0) {
                std::printf("FAIL env_only On production no-trace telemetry nonzero\n");
                ++failures;
            }
        } else {
            if (c_actual.gu_calls != c_routed.gu_calls || c_actual.down_calls != c_routed.down_calls ||
                c_actual.attempts != c_routed.attempts) {
                std::printf("FAIL env_only On trace counters != override On\n");
                ++failures;
            }
        }
    }
    std::printf("env_only: cases=%zu actual[attempts=%llu gu=%llu down=%llu would_gu=%llu would_down=%llu] "
                "failures=%d\n",
                actual.size(), static_cast<unsigned long long>(c_actual.attempts),
                static_cast<unsigned long long>(c_actual.gu_calls),
                static_cast<unsigned long long>(c_actual.down_calls),
                static_cast<unsigned long long>(c_actual.would_gu_calls),
                static_cast<unsigned long long>(c_actual.would_down_calls), failures);
    return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    bool env_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--slices") g_keep_slices = true;
        else if (a == "--alignment") g_alignment_run = true;
        else if (a == "--env-only") env_only = true;
        else {
            std::printf("usage: %s [--slices] [--alignment] [--env-only]\n", argv[0]);
            return 2;
        }
    }
    prepare_environment();
    if (!Q::isa_ok(Q::Isa::Avx2)) {
        std::printf("q5k_opt_windows_parity: AVX2 unavailable (skip)\n");
        return 77;
    }
    const Q::Arith arith = Q::default_arith();
    if (arith != Q::Arith::Avx2) {
        std::printf("q5k_opt_windows_parity: default_arith not Avx2 (skip)\n");
        return 77;
    }
    const Q::DotKernel* d5 = Q::dot_kernel(Q::Type::Q5_K, arith, Q::Isa::Avx2);
    const Q::DotKernel* d4 = Q::dot_kernel(Q::Type::Q4_K, arith, Q::Isa::Avx2);
    const Q::ActKernel* act_q8 = Q::act_kernel(Q::Type::Q8_K, arith);
    if (!d5 || !d5->fn || !d4 || !d4->fn || !act_q8 || !act_q8->fn) {
        std::printf("q5k_opt_windows_parity: missing official quant kernels (skip)\n");
        return 77;
    }
    g_official_q5k = d5->fn;
    g_official_q4k = d4->fn;
    std::printf("q5k_opt_windows_parity: isa=%s official_q5k=%s official_q4k=%s act=%s VNNI=%d\n",
                Q::isa_name(Q::best_isa()), d5->name, d4->name, act_q8->name,
                Q::isa_ok(Q::Isa::AvxVnni) ? 1 : 0);
    if (!std::strstr(d5->name, "q5_K_q8_K_opt")) {
        std::printf("q5k_opt_windows_parity: official Q5_K AVX2 kernel is not opt scalar-min\n");
        return 1;
    }

    std::mt19937 rng(0x51a7e2e0u);
    std::vector<ExpertWeights> experts;
    experts.reserve(kExperts);
    for (int e = 0; e < kExperts; ++e) experts.push_back(make_expert(rng));
    std::vector<float> xpool(static_cast<size_t>(kTokens) * kEmbd);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    for (float& v : xpool) v = dist(rng);
    const std::vector<Combo> combos = {
        {13, 13, "Q5K_gu+Q5K_down"},
        {13, 12, "Q5K_gu_only+Q4K_down"},
        {12, 13, "Q4K_gu+Q5K_down_only"},
        {12, 12, "Q4K_control"},
    };
    P::Workers workers(4);
    if (env_only) return run_env_only(combos, act_q8, workers, experts, xpool);

    int failures = 0;
    if (Q::isa_ok(Q::Isa::AvxVnni)) {
        const KernelResult kr = run_kernel_suite(true);
        std::printf(
            "KERNEL[avxvnni+avx2]: checked=%lld new_vs_official=%lld new_vs_single=%lld vnni_vs_avx2=%lld "
            "chunk=%lld perm=%lld repeat=%lld weight=%lld padding=%lld invalid=%lld unaligned=%lld tail=%lld "
            "rowdot_diff=%lld/%lld\n",
            kr.checked, kr.new_vs_official, kr.new_vs_single, kr.vnni_vs_avx2, kr.chunk_bad, kr.perm_bad,
            kr.repeat_bad, kr.weight_bad, kr.padding_written, kr.invalid_written, kr.unaligned_bad,
            kr.tail_bad, kr.rowdot_diff, kr.rowdot_checked);
        if (kr.checked == 0 || kr.new_vs_official != 0 || kr.new_vs_single != 0 || kr.vnni_vs_avx2 != 0 ||
            kr.chunk_bad != 0 || kr.perm_bad != 0 || kr.repeat_bad != 0 || kr.weight_bad != 0 ||
            kr.padding_written != 0 || kr.invalid_written != 0 || kr.unaligned_bad != 0 ||
            kr.tail_bad != 0 || kr.rowdot_checked == 0 || kr.rowdot_diff == 0) {
            std::printf("KERNEL: FAIL\n");
            ++failures;
        } else {
            std::printf("KERNEL: PASS\n");
        }
    } else {
        std::printf("KERNEL: SKIP (AVX-VNNI not available on this CPU; AVX2 e2e still runs)\n");
    }
    failures += run_default(combos, act_q8, workers, experts, xpool);
    if (failures == 0) {
        std::printf("q5k_opt_windows_parity: PASS\n");
        return 0;
    }
    std::printf("q5k_opt_windows_parity: FAIL (%d sections/checks failed)\n", failures);
    return 1;
}
