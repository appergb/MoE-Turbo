// parity.cpp - Windows-runnable end-to-end bitwise parity and activation check
// for MOE_TURBO_COLD_PAGES against the staged frozen-15C cpu_experts().
// Builds and links like scheduling/team_parity.cpp / drain/parity.cpp.
#include "cpu_experts.hpp"
#include "inference/experts/prefetch/pages/policy.hpp"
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
#include <vector>

using namespace strata::poly;
using Type = strata::quant::Type;
namespace pp = moe_turbo::prefetch::pages;
namespace sched = moe_turbo::scheduling;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

std::vector<std::uint8_t> make_matrix(int rows, int cols, Type type, std::mt19937& rng) {
    const auto& info = *strata::quant::type_info(int(type));
    const std::size_t rb = strata::quant::row_bytes(int(type), cols);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(rows) * rb);
    for (auto& b : bytes) b = static_cast<std::uint8_t>(rng());
    for (std::size_t off = 0; off < bytes.size(); off += info.bytes) {
        const std::uint16_t scale = static_cast<std::uint16_t>(0x1800u + (rng() % 1024u));
        const std::size_t pos = type == Type::Q6_K ? 208 : 0;
        std::memcpy(bytes.data() + off + pos, &scale, 2);
        if (type == Type::Q4_K || type == Type::Q5_K) std::memcpy(bytes.data() + off + 2, &scale, 2);
    }
    return bytes;
}

struct ExpertBuf {
    std::vector<std::uint8_t> g, u, d;
};

struct Pool {
    std::vector<ExpertBuf> e;
};

Pool make_pool(Type gtype, Type dtype, int n_pool, std::uint32_t seed) {
    Pool p;
    std::mt19937 rng(seed);
    for (int i = 0; i < n_pool; ++i) {
        p.e.push_back({make_matrix(512, 2048, gtype, rng), make_matrix(512, 2048, gtype, rng),
                       make_matrix(2048, 512, dtype, rng)});
    }
    return p;
}

struct RunResult {
    std::vector<float> out;
    std::uint32_t posts = 0;
};

RunResult run_batch(Workers& workers, const Pool& pool, const std::vector<CpuExpert>& jobs, int rows, Type gtype,
                    Type dtype, const std::vector<float>& x, bool ungated = false,
                    const std::uint8_t* late = nullptr, const std::function<void(int)>* wait = nullptr) {
    const std::uint32_t p0 = workers.posted();
    RunResult r;
    r.out.assign(static_cast<std::size_t>(rows) * 2048, -7.5f);
    cpu_experts(workers, jobs.data(), static_cast<int>(jobs.size()), rows, int(gtype), int(gtype), int(dtype),
                2048, 512, x.data(), 10.f, false, r.out.data(), nullptr, late, wait, 0.f, 0.f, ungated, true,
                nullptr, nullptr);
    r.posts = workers.posted() - p0;
    for (float v : r.out) check(std::isfinite(v), "non-finite output");
    bool any = false;
    for (float v : r.out) any |= (v != 0.f);
    check(any, "all-zero output");
    return r;
}

void check_equal(const RunResult& a, const RunResult& b, const char* label) {
    if (std::memcmp(a.out.data(), b.out.data(), a.out.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: bitwise mismatch: %s\n", label);
        std::exit(1);
    }
    if (a.posts != b.posts) {
        std::fprintf(stderr, "FAIL: posted mismatch %s (%u vs %u)\n", label, a.posts, b.posts);
        std::exit(1);
    }
}

std::vector<CpuExpert> make_jobs(const Pool& p, int rows, const std::vector<float>& x) {
    (void) x;
    std::vector<CpuExpert> jobs;
    for (int row = 0; row < rows; ++row) {
        for (const auto& e : p.e) {
            CpuExpert j{};
            j.gate = e.g.data();
            j.up = e.u.data();
            j.down = e.d.data();
            j.weight = 0.5f;
            j.row = row;
            j.gate_scale = 1.f;
            j.up_scale = 1.f;
            jobs.push_back(j);
        }
    }
    return jobs;
}

void check_variant(Workers& workers, const Pool& pool, const std::vector<CpuExpert>& jobs, int rows, Type gtype,
                   Type dtype, const std::vector<float>& x, const RunResult& base, const pp::Config& cfg,
                   const char* label, bool expect_gu, bool expect_down) {
    pp::set_override(cfg);
    pp::reset_telemetry();
    const RunResult got = run_batch(workers, pool, jobs, rows, gtype, dtype, x);
    check_equal(base, got, label);
    const pp::Counters c = pp::snapshot();
    if (expect_gu) {
        check(c.gu_targets > 0 && c.gu_lines > 0 && c.gu_bytes == c.gu_lines * 64, "gu activation");
    } else {
        check(c.gu_targets == 0 && c.gu_lines == 0 && c.gu_bytes == 0, "gu isolated");
    }
    if (expect_down) {
        check(c.down_targets > 0 && c.down_lines > 0 && c.down_bytes == c.down_lines * 64, "down activation");
    } else {
        check(c.down_targets == 0 && c.down_lines == 0 && c.down_bytes == 0, "down isolated");
    }
}

void run_case(Workers& workers, Type gtype, Type dtype, int rows, int n_pool, std::uint32_t seed, int* cases) {
    Pool pool = make_pool(gtype, dtype, n_pool, seed);
    std::mt19937 rng(seed ^ 0x9E3779B9u);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> x(static_cast<std::size_t>(rows) * 2048);
    for (float& v : x) v = dist(rng);
    const auto jobs = make_jobs(pool, rows, x);

    pp::Config off;
    off.mode = pp::Mode::Off;
    pp::set_override(off);
    pp::reset_telemetry();
    const RunResult base = run_batch(workers, pool, jobs, rows, gtype, dtype, x);
    check(pp::snapshot().tasks == 0, "off emits no counters");

    pp::Config on;
    on.mode = pp::Mode::On;
    char label[128];
    std::snprintf(label, sizeof(label), "on g=%d d=%d rows=%d pool=%d", int(gtype), int(dtype), rows, n_pool);
    pp::set_override(on);
    pp::reset_telemetry();
    const RunResult got = run_batch(workers, pool, jobs, rows, gtype, dtype, x);
    check_equal(base, got, label);
    const pp::Counters c = pp::snapshot();
    if (n_pool > 1) {
        check(c.gu_targets > 0 && c.gu_lines > 0 && c.down_targets > 0 && c.down_lines > 0,
              "on activation counters");
        check(c.tasks == c.gu_tasks + c.down_tasks, "task counter partition");
        if (rows >= 2) check(c.gu_multi_targets > 0 && c.down_multi_targets > 0, "multiplicity counters");
    } else {
        check(c.tasks > 0 && c.gu_targets == 0 && c.down_targets == 0 &&
                  c.skip_no_next > 0 && c.gu_lines == 0 && c.down_lines == 0,
              "single-run fallback counters");
    }

    // Observe: no issued lines, bitwise/posts unchanged, would counters mirror On.
    pp::Config obs = on;
    obs.mode = pp::Mode::Observe;
    pp::set_override(obs);
    pp::reset_telemetry();
    const RunResult ob = run_batch(workers, pool, jobs, rows, gtype, dtype, x);
    check_equal(base, ob, label);
    const pp::Counters oc = pp::snapshot();
    check(oc.gu_lines == 0 && oc.down_lines == 0 && oc.gu_targets == 0 && oc.down_targets == 0,
          "observe zero issued");
    check(oc.would_gu_targets == c.gu_targets && oc.would_gu_lines == c.gu_lines &&
              oc.would_gu_bytes == c.gu_bytes && oc.would_down_targets == c.down_targets &&
              oc.would_down_lines == c.down_lines && oc.would_down_bytes == c.down_bytes,
          "observe would counters mirror on");

    // Isolated and parameter variants.
    pp::Config v = on;
    v.gu = false;
    check_variant(workers, pool, jobs, rows, gtype, dtype, x, base, v, "gu=0", false, n_pool > 1);
    v = on;
    v.down = false;
    check_variant(workers, pool, jobs, rows, gtype, dtype, x, base, v, "down=0", n_pool > 1, false);
    v = on;
    v.wait = false;
    check_variant(workers, pool, jobs, rows, gtype, dtype, x, base, v, "wait=0", n_pool > 1, n_pool > 1);
    v = on;
    v.window = 2;
    check_variant(workers, pool, jobs, rows, gtype, dtype, x, base, v, "window=2", n_pool > 1, n_pool > 1);
    v = on;
    v.window = 3;
    v.lines = 4;
    v.multi_lines = 0;
    v.hint = pp::Hint::T1;
    v.budget_kib = 1;
    check_variant(workers, pool, jobs, rows, gtype, dtype, x, base, v, "lines4cap1", n_pool > 1, n_pool > 1);
    v = on;
    v.hint = pp::Hint::T0;
    check_variant(workers, pool, jobs, rows, gtype, dtype, x, base, v, "hint t0", n_pool > 1, n_pool > 1);

    // Late experts: wave disabled, targets skipped, wait callback counts identical.
    if (rows == 2 && n_pool > 1) {
        std::vector<std::uint8_t> late(jobs.size(), 1);
        std::atomic<int> waits{0};
        const std::function<void(int)> wait = [&](int) { waits.fetch_add(1, std::memory_order_relaxed); };
        pp::set_override(off);
        const RunResult lb = run_batch(workers, pool, jobs, rows, gtype, dtype, x, false, late.data(), &wait);
        const int wb = waits.exchange(0);
        pp::set_override(on);
        pp::reset_telemetry();
        const RunResult lo = run_batch(workers, pool, jobs, rows, gtype, dtype, x, false, late.data(), &wait);
        const int wo = waits.exchange(0);
        check_equal(lb, lo, "late parity");
        check(wb == wo && wb > 0, "late wait callback count");
        const pp::Counters lc = pp::snapshot();
        check(lc.gu_lines == 0 && lc.down_lines == 0 && lc.skip_late > 0 && lc.tasks > 0,
              "late skips all prefetch lines");
    }

    // Ineligible ungated mode leaves pages off (counters zero) and bitwise equal.
    if (rows == 2) {
        pp::set_override(off);
        const RunResult ub = run_batch(workers, pool, jobs, rows, gtype, dtype, x, true);
        pp::set_override(on);
        pp::reset_telemetry();
        const RunResult uo = run_batch(workers, pool, jobs, rows, gtype, dtype, x, true);
        check_equal(ub, uo, "ungated fallback");
        check(pp::snapshot().tasks == 0, "ungated no pages activity");
    }

    pp::reset_override();
    ++*cases;
}

}  // namespace

int main() {
    struct Guard {
        ~Guard() {
            pp::reset_override();
            sched::wave_override.store(-1, std::memory_order_relaxed);
        }
    } guard;
    sched::wave_override.store(1, std::memory_order_relaxed);
    Workers workers(4);
    int cases = 0;
    // Real layout: Q4_K gate/up + Q6_K down, plus Q5_K variants and Q4_K down.
    run_case(workers, Type::Q4_K, Type::Q6_K, 2, 4, 0x50414745u, &cases);
    run_case(workers, Type::Q4_K, Type::Q6_K, 1, 4, 0x50414746u, &cases);
    run_case(workers, Type::Q4_K, Type::Q6_K, 3, 4, 0x50414747u, &cases);
    run_case(workers, Type::Q4_K, Type::Q6_K, 4, 3, 0x50414748u, &cases);
    run_case(workers, Type::Q5_K, Type::Q6_K, 2, 3, 0x50414749u, &cases);
    run_case(workers, Type::Q5_K, Type::Q6_K, 4, 3, 0x5041474Au, &cases);
    run_case(workers, Type::Q4_K, Type::Q4_K, 2, 3, 0x5041474Bu, &cases);
    run_case(workers, Type::Q5_K, Type::Q5_K, 2, 3, 0x5041474Cu, &cases);
    run_case(workers, Type::Q4_K, Type::Q6_K, 2, 1, 0x5041474Du, &cases);
    std::printf("cold_pages_parity: PASS (%d cases)\n", cases);
    return 0;
}
