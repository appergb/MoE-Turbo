// Native end-to-end parity & scheduling verification for MOE_TURBO_COLD_TEAM=1
// against strata::poly::cpu_experts() and strata::poly::Workers.
#include "cpu_experts.hpp"
#include "inference/experts/balance/policy.hpp"
#include "moe_turbo_host_tiles.hpp"
#include "moe_turbo_wave.hpp"
#if defined(__has_include) && __has_include("moe_turbo_team.hpp")
#include "moe_turbo_team.hpp"
#else
#include "inference/experts/scheduling/team.hpp"
#endif
#include "strata/quant/types.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace strata::poly;
using Type = strata::quant::Type;
namespace sched = moe_turbo::scheduling;
namespace balance = moe_turbo::balance;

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
    if (type == Type::F32) {
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        auto* fp = reinterpret_cast<float*>(bytes.data());
        for (size_t i = 0; i < static_cast<size_t>(rows) * static_cast<size_t>(cols); ++i) fp[i] = dist(rng);
        return bytes;
    }
    for (auto& b : bytes) b = static_cast<uint8_t>(rng());
    if (type == Type::F16) {
        for (size_t off = 0; off < bytes.size(); off += 2) {
            const uint16_t h = static_cast<uint16_t>(0x3000u + (rng() % 0x0400u));
            std::memcpy(bytes.data() + off, &h, 2);
        }
        return bytes;
    }
    for (size_t off = 0; off < bytes.size(); off += info.bytes) {
        const uint16_t scale = static_cast<uint16_t>(0x1800u + (rng() % 1024u));
        const size_t pos = type == Type::Q6_K ? 208 : 0;
        std::memcpy(bytes.data() + off + pos, &scale, 2);
        if (type == Type::Q4_K || type == Type::Q5_K || type == Type::Q5_1)
            std::memcpy(bytes.data() + off + 2, &scale, 2);
    }
    return bytes;
}

struct CaseCfg {
    const char* name;
    Type g_type;
    Type u_type;
    Type d_type;
    int rows;
    bool gelu;
    float situ_beta;
    float situ_lb;
    bool ungated_sqrelu;
    bool with_meanwhile;
    bool with_late;
    bool warm_next;
};

void verify_parity_case(Workers& workers, const CaseCfg& c, uint32_t seed) {
    constexpr int embd = 512, ffn = 256, n_pool = 12;
    std::mt19937 rng(seed);
    struct ExpertBuf {
        std::vector<uint8_t> g, u, d;
    };
    std::vector<ExpertBuf> pool;
    pool.reserve(n_pool);
    for (int e = 0; e < n_pool; ++e) {
        pool.push_back({make_matrix(ffn, embd, c.g_type, rng), make_matrix(ffn, embd, c.u_type, rng),
                        make_matrix(embd, ffn, c.d_type, rng)});
    }

    // Place a high-multiplicity expert at the end of the address range (index n_pool - 1)
    // so multiplicity-first ordering genuinely differs from address order.
    std::vector<CpuExpert> jobs;
    std::vector<uint8_t> late;
    std::vector<float> x(static_cast<size_t>(c.rows) * embd);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (float& v : x) v = dist(rng);

    for (int r = 0; r < c.rows; ++r) {
        const int picked[6] = {
            n_pool - 1,              // shared across all rows (heavy m = rows)
            (r % 2 == 0) ? 9 : 10,   // medium multiplicity
            (r * 3 + 0) % 8,
            (r * 3 + 1) % 8,
            (r * 3 + 2) % 8,
            (r + 5) % 8,
        };
        for (int k = 0; k < 6; ++k) {
            const int id = picked[k];
            const auto& w = pool[static_cast<size_t>(id)];
            jobs.push_back({w.g.data(), w.u.data(), w.d.data(), float(6 - k) / 21.f, r, 1.f, 1.f});
            late.push_back(c.with_late && (id == 1 || id == 10));
        }
    }

    std::vector<float> out_ref(x.size(), -1.f);
    std::vector<float> out_team(x.size(), -2.f);

    auto run_mode = [&](int mode, float* out, uint32_t& posts_delta, int& mw_count, int& wait_count) {
        sched::set_cold_team_override(mode);
        std::atomic<int> mw_calls{0};
        std::atomic<int> wait_calls{0};
        const std::function<void()> mw = [&] { mw_calls.fetch_add(1, std::memory_order_relaxed); };
        const std::function<void(int)> wait = [&](int) { wait_calls.fetch_add(1, std::memory_order_relaxed); };
        const moe_turbo::ExpertLookahead ahead{pool[0].g.data(), pool[1].u.data(),
                                               pool[0].g.size(), pool[1].u.size()};
        const bool stripes = moe_turbo::stripe_prefetch();
        const uint32_t p0 = workers.posted();
        cpu_experts(workers, jobs.data(), static_cast<int>(jobs.size()), c.rows, int(c.g_type), int(c.u_type),
                    int(c.d_type), embd, ffn, x.data(), 10.f, c.gelu, out, c.with_meanwhile ? &mw : nullptr,
                    c.with_late ? late.data() : nullptr, c.with_late ? &wait : nullptr, c.situ_beta, c.situ_lb,
                    c.ungated_sqrelu, stripes ? mode != 0 : c.warm_next, mode ? &ahead : nullptr);
        posts_delta = workers.posted() - p0;
        mw_count = mw_calls.load(std::memory_order_relaxed);
        wait_count = wait_calls.load(std::memory_order_relaxed);
    };

    uint32_t ref_posts = 0, team_posts = 0;
    int ref_mw = 0, team_mw = 0, ref_waits = 0, team_waits = 0;
    balance::set_override_mode(balance::Mode::Off);
    run_mode(0, out_ref.data(), ref_posts, ref_mw, ref_waits);
    balance::reset_override();
    run_mode(1, out_team.data(), team_posts, team_mw, team_waits);
    sched::set_cold_team_override(-1);

    if (std::memcmp(out_ref.data(), out_team.data(), out_ref.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: bitwise mismatch in case %s (rows=%d)\n", c.name, c.rows);
        std::exit(1);
    }
    bool nonzero = false;
    for (float v : out_ref) {
        check(std::isfinite(v), "non-finite output");
        nonzero |= (v != 0.f);
    }
    check(nonzero, "unexpected all-zero output");
    if (c.with_meanwhile) {
        check(ref_mw == 1 && team_mw == 1, "meanwhile must run exactly once");
    }
    if (c.with_late) {
        check(ref_waits > 0 && team_waits > 0, "late wait callback must run");
    }
    if (workers.threads() > 1) {
        const uint32_t expected_ref_posts = c.rows > 4 ? 3u : 2u;
        check(ref_posts == expected_ref_posts, "default path posted count unexpected");
        check(team_posts == 1u, "cold-team path must post exactly once per cpu_experts call");
    }
}

void verify_zero_experts(Workers& workers) {
    constexpr int rows = 6, embd = 512, ffn = 256;
    std::vector<float> x(rows * embd, 1.f);
    std::vector<float> out_ref(rows * embd, 9.f), out_team(rows * embd, 9.f);
    std::atomic<int> mw_ref{0}, mw_team{0};
    const std::function<void()> f_ref = [&] { mw_ref.fetch_add(1); };
    const std::function<void()> f_team = [&] { mw_team.fetch_add(1); };

    sched::set_cold_team_override(0);
    cpu_experts(workers, nullptr, 0, rows, int(Type::Q4_K), int(Type::Q4_K), int(Type::Q6_K), embd, ffn, x.data(), 10.f,
                false, out_ref.data(), &f_ref);
    sched::set_cold_team_override(1);
    cpu_experts(workers, nullptr, 0, rows, int(Type::Q4_K), int(Type::Q4_K), int(Type::Q6_K), embd, ffn, x.data(), 10.f,
                false, out_team.data(), &f_team);
    sched::set_cold_team_override(-1);

    check(mw_ref.load() == 1 && mw_team.load() == 1, "n=0 meanwhile mismatch");
    check(std::memcmp(out_ref.data(), out_team.data(), out_ref.size() * sizeof(float)) == 0, "n=0 output mismatch");
    for (float v : out_team) check(v == 0.f, "n=0 output must be zero");
}

void verify_reentrancy_and_interleave() {
    Workers pool(8);
    for (int round = 0; round < 300; ++round) {
        std::atomic<int> s0{0}, s1{0}, nested{0};
        const auto stage0 = [&](int) {
            s0.fetch_add(1, std::memory_order_relaxed);
            // Nested Workers::run inside a team stage must execute inline without deadlock.
            pool.run(3, [&](int) { nested.fetch_add(1, std::memory_order_relaxed); });
        };
        const auto stage1 = [&](int) { s1.fetch_add(1, std::memory_order_relaxed); };
        sched::StageTeam team;
        team.add(6, stage0);
        team.add(24, stage1);
        pool.run_team(team);
        check(s0.load() == 6 && s1.load() == 24 && nested.load() == 18, "team + nested run counts mismatch");

        // Interleave with standard Workers::run containing nested run_team.
        std::atomic<int> outer{0}, inner{0};
        pool.run(8, [&](int) {
            outer.fetch_add(1, std::memory_order_relaxed);
            sched::StageTeam sub;
            const auto sub_fn = [&](int) { inner.fetch_add(1, std::memory_order_relaxed); };
            sub.add(4, sub_fn);
            pool.run_team(sub);
        });
        check(outer.load() == 8 && inner.load() == 32, "run + nested run_team counts mismatch");
    }
}

void verify_sleep_wake() {
    Workers pool(4);
    for (int round = 0; round < 6; ++round) {
        // Sleep long enough for idle workers to exhaust kSpinsBeforeSleep and enter posted_.wait().
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        std::atomic<int> a{0}, b{0}, c{0};
        const auto s0 = [&](int) { a.fetch_add(1, std::memory_order_relaxed); };
        const auto s1 = [&](int) { b.fetch_add(1, std::memory_order_relaxed); };
        const auto s2 = [&](int) { c.fetch_add(1, std::memory_order_relaxed); };
        sched::StageTeam team;
        team.add(6, s0);
        team.add(32, s1);
        team.add(16, s2);
        pool.run_team(team);
        check(a.load() == 6 && b.load() == 32 && c.load() == 16, "sleep/wake run_team counts mismatch");

        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        std::atomic<int> r{0};
        pool.run(24, [&](int) { r.fetch_add(1, std::memory_order_relaxed); });
        check(r.load() == 24, "sleep/wake run counts mismatch");
    }
}

void verify_qwen4_shape(Workers& workers) {
    // Exact Qwen4-35B-A3B DFlash2 verify dimensions: n_embd=2048, n_ff=512, rows=6, 8 experts/token.
    constexpr int embd = 2048, ffn = 512, rows = 6, k_used = 8, n_pool = 24;
    std::mt19937 rng(0x51773435u);
    struct ExpertBuf {
        std::vector<uint8_t> g, u, d;
    };
    std::vector<ExpertBuf> pool;
    pool.reserve(n_pool);
    for (int e = 0; e < n_pool; ++e) {
        pool.push_back({make_matrix(ffn, embd, Type::Q4_K, rng), make_matrix(ffn, embd, Type::Q4_K, rng),
                        make_matrix(embd, ffn, Type::Q6_K, rng)});
    }
    std::vector<float> x(static_cast<size_t>(rows) * embd);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (float& v : x) v = dist(rng);

    std::vector<CpuExpert> jobs;
    jobs.reserve(rows * k_used);
    for (int r = 0; r < rows; ++r) {
        const int picked[k_used] = {
            n_pool - 1,                  // m = 6 at highest address
            n_pool - 2 - (r % 2),        // m = 3 each
            (r * 4 + 0) % 18,
            (r * 4 + 1) % 18,
            (r * 4 + 2) % 18,
            (r * 4 + 3) % 18,
            (r * 2 + 5) % 18,
            (r * 2 + 11) % 18,
        };
        for (int k = 0; k < k_used; ++k) {
            const auto& w = pool[static_cast<size_t>(picked[k])];
            jobs.push_back({w.g.data(), w.u.data(), w.d.data(), float(k_used - k) / 36.f, r, 1.f, 1.f});
        }
    }
    std::vector<float> out_ref(x.size(), -1.f), out_team(x.size(), -2.f);

    sched::set_cold_team_override(0);
    balance::set_override_mode(balance::Mode::Off);
    const uint32_t p0 = workers.posted();
    cpu_experts(workers, jobs.data(), static_cast<int>(jobs.size()), rows, int(Type::Q4_K), int(Type::Q4_K),
                int(Type::Q6_K), embd, ffn, x.data(), 10.f, false, out_ref.data(), nullptr, nullptr, nullptr, 0.f, 0.f,
                false, true);
    const uint32_t ref_posts = workers.posted() - p0;
    balance::reset_override();

    sched::set_cold_team_override(1);
    const uint32_t p1 = workers.posted();
    cpu_experts(workers, jobs.data(), static_cast<int>(jobs.size()), rows, int(Type::Q4_K), int(Type::Q4_K),
                int(Type::Q6_K), embd, ffn, x.data(), 10.f, false, out_team.data(), nullptr, nullptr, nullptr, 0.f, 0.f,
                false, true);
    const uint32_t team_posts = workers.posted() - p1;
    sched::set_cold_team_override(-1);

    check(std::memcmp(out_ref.data(), out_team.data(), out_ref.size() * sizeof(float)) == 0,
          "Qwen4 shape bitwise mismatch");
    check(ref_posts == 3u && team_posts == 1u, "Qwen4 shape posted reduction expected 3 -> 1");
    sched::wave_override.store(1);
    sched::set_cold_team_override(0);
    const auto dispatched = sched::wave_dispatches.load();
    for (int i = 0; i < 4; ++i) {
        const auto before = workers.posted();
        std::fill(out_team.begin(), out_team.end(), -19.f);
        cpu_experts(workers, jobs.data(), static_cast<int>(jobs.size()), rows, int(Type::Q4_K), int(Type::Q4_K),
                    int(Type::Q6_K), embd, ffn, x.data(), 10.f, false, out_team.data(), nullptr, nullptr, nullptr,
                    0.f, 0.f, false, true);
        check(workers.posted() - before == 2u, "Per-expert readiness must combine GU and down");
        check(std::memcmp(out_ref.data(), out_team.data(), out_ref.size() * sizeof(float)) == 0,
              "Pipelined down products changed the Qwen4 output");
    }
    check(sched::wave_dispatches.load() == dispatched + 4, "Missing wave dispatch telemetry");
    sched::set_cold_team_override(-1);
    sched::wave_override.store(-1);
}

}  // namespace

int main() {
    std::atomic<bool> finished{false};
    std::thread watchdog([&] {
        for (int i = 0; i < 300 && !finished.load(std::memory_order_acquire); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (!finished.load(std::memory_order_acquire)) {
            std::fprintf(stderr, "FAIL: team_parity timed out (potential deadlock)\n");
            std::_Exit(2);
        }
    });

    const CaseCfg cases[] = {
        {"q4k_q6k_r1", Type::Q4_K, Type::Q4_K, Type::Q6_K, 1, false, 0.f, 0.f, false, false, false, false},
        {"q4k_q6k_r2", Type::Q4_K, Type::Q4_K, Type::Q6_K, 2, false, 0.f, 0.f, false, true, false, true},
        {"q4k_q6k_r4", Type::Q4_K, Type::Q4_K, Type::Q6_K, 4, false, 0.f, 0.f, false, false, true, false},
        {"q4k_q6k_r6_dflash", Type::Q4_K, Type::Q4_K, Type::Q6_K, 6, false, 0.f, 0.f, false, true, true, true},
        {"q4k_q6k_r8", Type::Q4_K, Type::Q4_K, Type::Q6_K, 8, false, 0.f, 0.f, false, false, false, true},
        {"q5k_q51_r6", Type::Q5_K, Type::Q5_K, Type::Q5_1, 6, false, 0.f, 0.f, false, false, true, false},
        {"mixed_gu_q80_r6", Type::Q4_K, Type::Q5_K, Type::Q8_0, 6, false, 0.f, 0.f, false, true, false, false},
        {"q80_gelu_r6", Type::Q8_0, Type::Q8_0, Type::Q8_0, 6, true, 0.f, 0.f, false, false, true, false},
        {"q80_situ_r6", Type::Q8_0, Type::Q8_0, Type::Q8_0, 6, false, 4.f, 6.f, false, false, false, false},
        {"q80_sqrelu_r6", Type::Q8_0, Type::Q8_0, Type::Q8_0, 6, false, 0.f, 0.f, true, false, false, false},
        {"f32_f16_r6", Type::F32, Type::F32, Type::F16, 6, false, 0.f, 0.f, false, true, false, false},
    };

    int total = 0;
    for (int n_threads : {1, 4, 8}) {
        Workers workers(n_threads);
        uint32_t seed = static_cast<uint32_t>(1000 + n_threads * 97);
        for (const auto& c : cases) {
            verify_parity_case(workers, c, seed++);
            ++total;
        }
        verify_zero_experts(workers);
        ++total;
    }
    verify_reentrancy_and_interleave();
    verify_sleep_wake();
    {
        Workers qwen4_workers(8);
        verify_qwen4_shape(qwen4_workers);
        ++total;
    }

    finished.store(true, std::memory_order_release);
    watchdog.join();
    if (balance::env_config().mode == balance::Mode::On && balance::trace_enabled()) {
        const auto dispatch = balance::snapshot();
        check(dispatch.fused_rows > 0, "Cold gate/up parity missed the fused kernel");
        check(dispatch.down_rows > 0, "Cold down parity missed the expanded tile");
    }
    std::printf("Cold-team native parity: %d bitwise-exact cpu_experts cases + sleep/wake + 300 interleave rounds passed\n",
                total);
    return 0;
}
