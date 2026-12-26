// parity.cpp - Windows-runnable bitwise consistency and activation validation for
// the cold-drain Wave scheduler.  Compiles against the staged engine's
// cpu_experts() and quant kernels (same linkage as scheduling/team_parity.cpp).
//
// It exercises the Wave-eligible Qwen4 shapes (n_embd=2048, n_ff=512, Q4_K/Q5_K
// gate+up, Q6_K/Q5_K down), compares drain OFF / ON / observe / separated key
// variants on identical inputs, checks posted-batch counts, and verifies that
// Wave-ineligible calls (single group, late wait callback) fall back identically.
#include "cpu_experts.hpp"
#include "inference/experts/drain/policy.hpp"
#include "inference/experts/drain/plan.hpp"
#if defined(__has_include) && __has_include("moe_turbo_wave.hpp")
#include "moe_turbo_wave.hpp"
#else
#include "inference/experts/scheduling/wave.hpp"
#endif
#include "strata/quant/types.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <vector>

using namespace strata::poly;
using Type = strata::quant::Type;
namespace md = moe_turbo::drain;
namespace sched = moe_turbo::scheduling;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

std::vector<uint8_t> make_matrix(int rows, int cols, Type type, std::mt19937& rng) {
    const auto& info = *strata::quant::type_info(int(type));
    std::vector<uint8_t> bytes(static_cast<size_t>(rows) * strata::quant::row_bytes(int(type), cols));
    for (auto& b : bytes) b = static_cast<uint8_t>(rng());
    for (size_t off = 0; off < bytes.size(); off += info.bytes) {
        const uint16_t scale = static_cast<uint16_t>(0x1800u + (rng() % 1024u));
        const size_t pos = type == Type::Q6_K ? 208 : 0;
        std::memcpy(bytes.data() + off + pos, &scale, 2);
        if (type == Type::Q4_K || type == Type::Q5_K || type == Type::Q5_1)
            std::memcpy(bytes.data() + off + 2, &scale, 2);
    }
    return bytes;
}

struct ExpertBuf {
    std::vector<uint8_t> g, u, d;
};

struct LayerPool {
    std::vector<ExpertBuf> e;
    Type down_type;
};

LayerPool make_pool(Type t, int n_pool, uint32_t seed) {
    constexpr int embd = 2048, ffn = 512;
    std::mt19937 rng(seed);
    LayerPool p{{}, t == Type::Q4_K ? Type::Q6_K : t};
    p.e.reserve(static_cast<size_t>(n_pool));
    for (int i = 0; i < n_pool; ++i) {
        p.e.push_back({make_matrix(ffn, embd, t, rng), make_matrix(ffn, embd, t, rng),
                       make_matrix(embd, ffn, p.down_type, rng)});
    }
    return p;
}

struct RunResult {
    std::vector<float> out;
    uint32_t posts = 0;
};

RunResult run_batch(Workers& workers, const LayerPool& pool, const std::vector<CpuExpert>& base_jobs,
                    int rows, Type type, const std::vector<float>& x, const std::function<void()>* meanwhile,
                    const uint8_t* late, const std::function<void(int)>* wait) {
    for (const auto& e : pool.e) {
        check(e.d.size() == 2048u * strata::quant::row_bytes(int(pool.down_type), 512),
              "down projection size does not match the dispatch type");
    }
    const uint32_t p0 = workers.posted();
    RunResult r;
    r.out.assign(static_cast<size_t>(rows) * 2048, -7.5f);
    cpu_experts(workers, base_jobs.data(), static_cast<int>(base_jobs.size()), rows, int(type), int(type),
                int(pool.down_type), 2048, 512, x.data(), 10.f, false, r.out.data(),
                meanwhile, late, wait);
    r.posts = workers.posted() - p0;
    for (float v : r.out) {
        check(std::isfinite(v), "non-finite output");
    }
    bool any = false;
    for (float v : r.out) any |= (v != 0.f);
    check(any, "all-zero output");
    return r;
}

void check_bitwise(const RunResult& a, const RunResult& b, const char* label) {
    if (std::memcmp(a.out.data(), b.out.data(), a.out.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: bitwise mismatch: %s\n", label);
        std::exit(1);
    }
    if (a.posts != b.posts) {
        std::fprintf(stderr, "FAIL: posted count mismatch: %s (%u vs %u)\n", label, a.posts, b.posts);
        std::exit(1);
    }
}

void run_case(Workers& workers, Type type, int rows, int n_pool, uint32_t seed, int* cases) {
    LayerPool pool = make_pool(type, n_pool, seed);
    const int embd = 2048;
    std::vector<CpuExpert> jobs;
    std::mt19937 rng(seed ^ 0x9e3779b9u);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> x(static_cast<size_t>(rows) * embd);
    for (float& v : x) v = dist(rng);
    for (int row = 0; row < rows; ++row) {
        for (int k = 0; k < n_pool; ++k) {
            const auto& e = pool.e[static_cast<size_t>(k)];
            jobs.push_back({e.g.data(), e.u.data(), e.d.data(), 0.5f + 0.1f * k, row, 1.f, 1.f});
        }
    }

    md::Config off;
    off.mode = md::Mode::Off;
    md::set_override(off);
    const RunResult base = run_batch(workers, pool, jobs, rows, type, x, nullptr, nullptr, nullptr);

    // Default adaptive plan.
    md::Config on;
    on.mode = md::Mode::On;
    md::set_override(on);
    md::reset_telemetry();
    char label[96];
    std::snprintf(label, sizeof(label), "default type=%d rows=%d", int(type), rows);
    const RunResult got = run_batch(workers, pool, jobs, rows, type, x, nullptr, nullptr, nullptr);
    check_bitwise(base, got, label);
    const md::Counters c = md::snapshot();
    check(c.calls >= 1 && c.active_calls >= 1 && c.gu_units > 0 && c.down_units > 0,
          "drain active counters");

    // Variant switches: fine=4/8/16, slow=1/4, tail=0/2, gu/down isolation.
    const md::Config variants[] = {
        [] { md::Config v; v.mode = md::Mode::On; v.fine_rows = 4; return v; }(),
        [] { md::Config v; v.mode = md::Mode::On; v.fine_rows = 8; v.slow_div = 4; v.tail_factor = 2; return v; }(),
        [] { md::Config v; v.mode = md::Mode::On; v.fine_rows = 16; v.slow_div = 1; v.tail_factor = 0; return v; }(),
        [] { md::Config v; v.mode = md::Mode::On; v.gu = false; return v; }(),
        [] { md::Config v; v.mode = md::Mode::On; v.down = false; return v; }(),
    };
    for (const md::Config& v : variants) {
        md::set_override(v);
        std::snprintf(label, sizeof(label), "variant fine=%d slow=%d tail=%d gu=%d down=%d type=%d rows=%d",
                      v.fine_rows, v.slow_div, v.tail_factor, v.gu ? 1 : 0, v.down ? 1 : 0, int(type), rows);
        check_bitwise(base, run_batch(workers, pool, jobs, rows, type, x, nullptr, nullptr, nullptr), label);
    }

    // Observe mode never changes the path and records projected plan counters.
    md::Config obs;
    obs.mode = md::Mode::Observe;
    md::set_override(obs);
    md::reset_telemetry();
    std::snprintf(label, sizeof(label), "observe type=%d rows=%d", int(type), rows);
    check_bitwise(base, run_batch(workers, pool, jobs, rows, type, x, nullptr, nullptr, nullptr), label);
    const md::Counters oc = md::snapshot();
    check(oc.calls >= 1 && oc.gu_units > 0 && oc.down_units > 0, "observe counters");

    // Wave-ineligible fallbacks: single expert (groups=1) and late/wait callback.
    md::Config single_on = on;
    md::set_override(single_on);
    {
        std::vector<CpuExpert> one(jobs.begin(), jobs.begin() + 1);
        md::set_override(off);
        const RunResult sb = run_batch(workers, pool, one, 1, type,
                                       std::vector<float>(x.begin(), x.begin() + embd), nullptr, nullptr, nullptr);
        md::set_override(single_on);
        const RunResult so = run_batch(workers, pool, one, 1, type,
                                       std::vector<float>(x.begin(), x.begin() + embd), nullptr, nullptr, nullptr);
        check_bitwise(sb, so, "single-group fallback");
    }
    {
        std::vector<uint8_t> late(jobs.size(), 0);
        for (size_t i = 0; i < late.size(); i += 2) late[i] = 1;
        std::atomic<int> waits{0};
        const std::function<void(int)> wait = [&](int) { waits.fetch_add(1, std::memory_order_relaxed); };
        md::set_override(off);
        const RunResult lb = run_batch(workers, pool, jobs, rows, type, x, nullptr, late.data(), &wait);
        const int wb = waits.exchange(0);
        md::set_override(single_on);
        const RunResult lo = run_batch(workers, pool, jobs, rows, type, x, nullptr, late.data(), &wait);
        const int wo = waits.exchange(0);
        check_bitwise(lb, lo, "late fallback");
        check(wb == wo && wb > 0, "late wait callback count");
    }

    md::set_override(off);
    ++*cases;
}

}  // namespace

int main() {
    // Restore the original scheduler toggles on exit.
    struct Guard {
        ~Guard() {
            md::reset_override();
            moe_turbo::scheduling::wave_override.store(-1, std::memory_order_relaxed);
        }
    } guard;
    moe_turbo::scheduling::wave_override.store(1, std::memory_order_relaxed);
    Workers workers(4);
    int cases = 0;
    run_case(workers, Type::Q4_K, 1, 4, 0x4b51u, &cases);
    run_case(workers, Type::Q4_K, 2, 4, 0x4b52u, &cases);
    run_case(workers, Type::Q4_K, 4, 3, 0x4b54u, &cases);
    run_case(workers, Type::Q4_K, 8, 2, 0x4b58u, &cases);
    run_case(workers, Type::Q5_K, 1, 4, 0x5511u, &cases);
    run_case(workers, Type::Q5_K, 4, 3, 0x5514u, &cases);
    std::printf("drain_parity: PASS (%d bitwise cases)\n", cases);
    return 0;
}
