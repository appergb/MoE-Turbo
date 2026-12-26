// Portable contract checks for inference/experts/scheduling/team.hpp:
// env toggle defaults/overrides, multiplicity-first + late-preserving run ordering,
// and barrier-free multi-stage team progress under absent, delayed, preempted,
// early-exiting, and E-core-reserved helpers.
#include "inference/experts/scheduling/team.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace moe_turbo::scheduling;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_env_and_override() {
    static_assert(!parse_cold_team_env(nullptr));
    static_assert(!parse_cold_team_env(""));
    static_assert(!parse_cold_team_env("0"));
    static_assert(!parse_cold_team_env("2"));
    static_assert(!parse_cold_team_env("10"));
    static_assert(!parse_cold_team_env("1 "));
    static_assert(!parse_cold_team_env("true"));
    static_assert(parse_cold_team_env("1"));

    const bool expected_env = parse_cold_team_env(std::getenv("MOE_TURBO_COLD_TEAM"));
    check(cold_team_enabled() == expected_env, "env default mismatch");
    set_cold_team_override(1);
    check(cold_team_enabled(), "override(1) did not enable");
    set_cold_team_override(0);
    check(!cold_team_enabled(), "override(0) did not disable");
    set_cold_team_override(-1);
    check(cold_team_enabled() == expected_env, "override(-1) did not restore env");
}

void test_order_runs() {
    // 6 runs with multiplicities: u0=1, u1=4, u2=2, u3=4 (late), u4=6 (late), u5=4
    // Expected: non-late descending (u1[4], u5[4], u2[2], u0[1]),
    //           then late descending (u4[6], u3[4]), preserving ties by ascending u.
    const std::vector<int> lens = {1, 4, 2, 4, 6, 4};
    std::vector<int> run = {0};
    for (int l : lens) run.push_back(run.back() + l);
    std::vector<int> by(static_cast<size_t>(run.back()));
    std::iota(by.begin(), by.end(), 0);

    std::vector<uint8_t> late(static_cast<size_t>(run.back()), 0);
    for (int i = run[3]; i < run[5]; ++i) late[static_cast<size_t>(i)] = 1;

    std::vector<int> order(lens.size());
    std::iota(order.begin(), order.end(), 0);
    order_runs(order, run, by, late.data());
    const std::vector<int> want_late = {1, 5, 2, 0, 4, 3};
    check(order == want_late, "order_runs with late partition and multiplicity failed");

    std::iota(order.begin(), order.end(), 0);
    order_runs(order, run, by, nullptr);
    const std::vector<int> want_nol = {4, 1, 3, 5, 2, 0};
    check(order == want_nol, "order_runs without late failed");

    // Large n_run (> 64) exercises std::stable_sort path.
    constexpr int big = 96;
    std::vector<int> big_run = {0};
    for (int u = 0; u < big; ++u) big_run.push_back(big_run.back() + 1 + (u % 5));
    std::vector<int> big_by(static_cast<size_t>(big_run.back()));
    std::iota(big_by.begin(), big_by.end(), 0);
    std::vector<uint8_t> big_late(static_cast<size_t>(big_run.back()), 0);
    for (int u = 0; u < big; u += 4)
        for (int i = big_run[static_cast<size_t>(u)]; i < big_run[static_cast<size_t>(u) + 1]; ++i)
            big_late[static_cast<size_t>(i)] = 1;
    std::vector<int> big_order(big);
    std::iota(big_order.begin(), big_order.end(), 0);
    order_runs(big_order, big_run, big_by, big_late.data());

    bool seen_late = false;
    for (size_t k = 0; k < big_order.size(); ++k) {
        const int u = big_order[k];
        const bool is_l = big_late[static_cast<size_t>(big_by[static_cast<size_t>(big_run[static_cast<size_t>(u)])])] != 0;
        if (is_l) seen_late = true;
        check(!(seen_late && !is_l), "large order_runs broke late partition");
        if (k > 0) {
            const int prev = big_order[k - 1];
            const bool prev_l =
                big_late[static_cast<size_t>(big_by[static_cast<size_t>(big_run[static_cast<size_t>(prev)])])] != 0;
            if (prev_l == is_l) {
                const int m_prev = big_run[static_cast<size_t>(prev) + 1] - big_run[static_cast<size_t>(prev)];
                const int m_cur = big_run[static_cast<size_t>(u) + 1] - big_run[static_cast<size_t>(u)];
                check(m_prev >= m_cur, "large order_runs not descending by multiplicity");
                if (m_prev == m_cur) check(prev < u, "large order_runs broke tie stability");
            }
        }
    }

    // Edge sizes: 0 and 1.
    std::vector<int> empty_order, empty_run = {0}, empty_by;
    order_runs(empty_order, empty_run, empty_by, nullptr);
    std::vector<int> one_order = {0}, one_run = {0, 3}, one_by = {0, 1, 2};
    order_runs(one_order, one_run, one_by, nullptr);
    check(one_order == std::vector<int>({0}), "single run order_runs failed");
}

void run_stage_team_scenario(int n0, int n1, int n2, int p_helpers, int e_helpers, int e_reserve,
                             int early_exit_helpers, int delayed_helpers, bool dynamic_migrate) {
    std::vector<uint32_t> s0(static_cast<size_t>(n0), 0);
    std::vector<uint32_t> s1(static_cast<size_t>(n1), 0);
    std::vector<uint32_t> s2(static_cast<size_t>(n2), 0);
    std::vector<std::atomic<int>> c0(static_cast<size_t>(n0));
    std::vector<std::atomic<int>> c1(static_cast<size_t>(n1));
    std::vector<std::atomic<int>> c2(static_cast<size_t>(n2));
    for (auto& a : c0) a.store(0, std::memory_order_relaxed);
    for (auto& a : c1) a.store(0, std::memory_order_relaxed);
    for (auto& a : c2) a.store(0, std::memory_order_relaxed);

    std::atomic<bool> data_err{false};
    std::atomic<bool> tail_err{false};
    std::atomic<int> last_claimed_calls{0};

    const auto f0 = [&](int i) {
        c0[static_cast<size_t>(i)].fetch_add(1, std::memory_order_relaxed);
        s0[static_cast<size_t>(i)] = static_cast<uint32_t>(i * 17 + 3);
    };
    const auto f1 = [&](int i) {
        c1[static_cast<size_t>(i)].fetch_add(1, std::memory_order_relaxed);
        uint32_t sum = 0;
        for (int k = 0; k < n0; ++k) {
            const uint32_t want = static_cast<uint32_t>(k * 17 + 3);
            if (s0[static_cast<size_t>(k)] != want) data_err.store(true, std::memory_order_relaxed);
            sum += s0[static_cast<size_t>(k)];
        }
        s1[static_cast<size_t>(i)] = sum ^ static_cast<uint32_t>(i * 31 + 7);
    };
    const auto f2 = [&](int i) {
        c2[static_cast<size_t>(i)].fetch_add(1, std::memory_order_relaxed);
        uint32_t acc = 0;
        if (n1 > 0) {
            const int probe = i % n1;
            if (s1[static_cast<size_t>(probe)] == 0) data_err.store(true, std::memory_order_relaxed);
            acc = s1[static_cast<size_t>(probe)];
        }
        s2[static_cast<size_t>(i)] = acc + static_cast<uint32_t>(i + 1);
    };

    StageTeam team;
    if (n0 > 0) check(team.add(n0, f0), "add stage 0 failed");
    if (n1 > 0) check(team.add(n1, f1), "add stage 1 failed");
    if (n2 > 0) check(team.add(n2, f2), "add stage 2 failed");
    if (team.n_stages == kMaxTeamStages) check(!team.add(1, f0), "add beyond max stages should fail");
    check(!team.add(0, f0), "add(0) should fail");

    std::atomic<bool> start{false};
    std::vector<std::thread> threads;
    const auto pause_fn = [] { std::this_thread::yield(); };
    const auto yield_fn = [] { std::this_thread::yield(); };

    // Fast P-core helpers (reserve = 0, or migrating between stages).
    for (int h = 0; h < p_helpers; ++h) {
        threads.emplace_back([&, h] {
            while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
            int calls = 0;
            const auto get_rsv = [&]() noexcept {
                if (dynamic_migrate && ((h + calls++) & 1)) return e_reserve;
                return 0;
            };
            int cur_rsv = 0;
            drain_team_helper(
                team,
                [&] {
                    cur_rsv = get_rsv();
                    return cur_rsv;
                },
                [&](const Stage& st, int task) {
                    if (cur_rsv > 0 && task >= tail_limit(st.n, cur_rsv))
                        tail_err.store(true, std::memory_order_relaxed);
                    st.fn(st.ctx, task);
                },
                pause_fn, yield_fn);
        });
    }

    // E-core helpers (reserve = e_reserve).
    for (int h = 0; h < e_helpers; ++h) {
        threads.emplace_back([&] {
            while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
            drain_team_helper(
                team, [&] { return e_reserve; },
                [&](const Stage& st, int task) {
                    if (task >= tail_limit(st.n, e_reserve)) tail_err.store(true, std::memory_order_relaxed);
                    st.fn(st.ctx, task);
                },
                pause_fn, yield_fn);
        });
    }

    // Early-exiting helpers: drain only whatever stage is active on arrival and leave the team completely.
    for (int h = 0; h < early_exit_helpers; ++h) {
        threads.emplace_back([&] {
            while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
            const int s = team.stage.load(std::memory_order_acquire);
            if (s < team.n_stages) {
                Stage& st = team.stages[static_cast<size_t>(s)];
                const int ran = drain_stage_tasks(st, e_reserve, [&](const Stage& cur, int task) {
                    if (e_reserve > 0 && task >= tail_limit(cur.n, e_reserve))
                        tail_err.store(true, std::memory_order_relaxed);
                    cur.fn(cur.ctx, task);
                });
                if (ran > 0 && st.left.fetch_sub(ran, std::memory_order_acq_rel) == ran) {
                    team.stage.store(s + 1, std::memory_order_release);
                }
            }
        });
    }

    // Delayed/preempted helpers: arrive late after sleeping briefly.
    for (int h = 0; h < delayed_helpers; ++h) {
        threads.emplace_back([&, h] {
            while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
            std::this_thread::sleep_for(std::chrono::microseconds(50 * (h + 1)));
            drain_team_helper(
                team, [&] { return (h & 1) ? e_reserve : 0; },
                [&](const Stage& st, int task) { st.fn(st.ctx, task); }, pause_fn, yield_fn);
        });
    }

    start.store(true, std::memory_order_release);
    drain_team_caller(
        team, [](const Stage& st, int task) { st.fn(st.ctx, task); },
        [&] { last_claimed_calls.fetch_add(1, std::memory_order_relaxed); }, pause_fn, yield_fn);
    for (auto& t : threads) t.join();

    check(last_claimed_calls.load() == 1, "on_last_claimed must run exactly once");
    check(!data_err.load(), "cross-stage happens-before data visibility violated");
    check(!tail_err.load(), "E-core helper claimed beyond tail_limit");
    for (int i = 0; i < n0; ++i) check(c0[static_cast<size_t>(i)].load() == 1, "stage 0 task visit count != 1");
    for (int i = 0; i < n1; ++i) check(c1[static_cast<size_t>(i)].load() == 1, "stage 1 task visit count != 1");
    for (int i = 0; i < n2; ++i) check(c2[static_cast<size_t>(i)].load() == 1, "stage 2 task visit count != 1");
}

void test_empty_team() {
    StageTeam empty;
    int called = 0;
    drain_team_caller(
        empty, [](const Stage&, int) {}, [&] { ++called; }, [] {}, [] {});
    check(called == 1, "empty team should still invoke on_last_claimed once");
}

}  // namespace

int main() {
    std::atomic<bool> finished{false};
    std::thread watchdog([&] {
        for (int i = 0; i < 150 && !finished.load(std::memory_order_acquire); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (!finished.load(std::memory_order_acquire)) {
            std::fprintf(stderr, "FAIL: team_contract timed out (potential deadlock)\n");
            std::_Exit(2);
        }
    });

    test_env_and_override();
    test_order_runs();
    test_empty_team();

    // 1. Caller alone (zero helpers present).
    run_stage_team_scenario(6, 64, 32, 0, 0, 0, 0, 0, false);
    run_stage_team_scenario(0, 1, 16, 0, 0, 0, 0, 0, false);
    // 2. All E-core helpers (must never deadlock on reserved tails).
    for (int reserve : {1, 4, 8, 16, 64}) {
        run_stage_team_scenario(6, 128, 64, 0, 6, reserve, 0, 0, false);
    }
    // 3. Mixed P-core + E-core + early-exiting + delayed helpers + dynamic migration.
    for (int round = 0; round < 32; ++round) {
        run_stage_team_scenario(6, 96, 48, 3, 4, 8, 2, 2, (round & 1) != 0);
    }
    // 4. Two-stage (rows == 1 path) and single-stage shapes.
    for (int round = 0; round < 16; ++round) {
        run_stage_team_scenario(0, 80, 64, 4, 4, 8, 1, 1, false);
        run_stage_team_scenario(0, 0, 64, 4, 4, 8, 1, 0, false);
    }
    // 5. Oversubscribed stress (24 helpers across 64 rounds).
    for (int round = 0; round < 64; ++round) {
        run_stage_team_scenario(6, 64, 32, 12, 12, 8, 0, 0, false);
    }

    finished.store(true, std::memory_order_release);
    watchdog.join();
    std::puts("Cold-team scheduling contract: all ordering, env, and barrier-free progress checks passed");
    return 0;
}
