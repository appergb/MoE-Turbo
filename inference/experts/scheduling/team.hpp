#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

#if defined(__has_include)
#  if __has_include("moe_turbo_reserve.hpp")
#    include "moe_turbo_reserve.hpp"
#  elif __has_include("reserve.hpp")
#    include "reserve.hpp"
#  elif __has_include("inference/experts/scheduling/reserve.hpp")
#    include "inference/experts/scheduling/reserve.hpp"
#  endif
#endif

namespace moe_turbo::scheduling {

constexpr int kMaxTeamStages = 3;
constexpr int kHelperSpinBeforeYield = 512;
constexpr int kCallerSpinBeforeYield = 4096;

constexpr bool parse_cold_team_env(const char* value) noexcept {
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}

inline std::atomic<int>& cold_team_override_slot() noexcept {
    static std::atomic<int> mode{-1};
    return mode;
}

// Test/benchmark override: -1 follows MOE_TURBO_COLD_TEAM, 0 forces off, 1 forces on.
inline void set_cold_team_override(int mode) noexcept {
    cold_team_override_slot().store(mode, std::memory_order_relaxed);
}

// Default OFF. Environment is read once and cached; callers cache the bool per call
// so no hot worker or task loop ever touches getenv.
inline bool cold_team_enabled() noexcept {
    const int ov = cold_team_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
        const char* value = std::getenv("MOE_TURBO_COLD_TEAM");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
        return parse_cold_team_env(value);
    }();
    return env_on;
}

// Order Gate+Up expert runs:
//   1. Non-late experts strictly precede late experts (preserving late priority).
//   2. Within each partition, heavier multiplicity runs first to cut tail skew
//      and hide multi-use activation quantization.
//   3. Ties preserve ascending run index (ascending gate weight address).
inline void order_runs(std::vector<int>& order, const std::vector<int>& run,
                       const std::vector<int>& by, const uint8_t* late) {
    const size_t n_run = order.size();
    if (n_run <= 1) return;
    const auto before = [&](int a, int b) noexcept -> bool {
        if (late != nullptr) {
            const bool la = late[by[static_cast<size_t>(run[static_cast<size_t>(a)])]] != 0;
            const bool lb = late[by[static_cast<size_t>(run[static_cast<size_t>(b)])]] != 0;
            if (la != lb) return !la;
        }
        const int ma = run[static_cast<size_t>(a) + 1] - run[static_cast<size_t>(a)];
        const int mb = run[static_cast<size_t>(b) + 1] - run[static_cast<size_t>(b)];
        return ma > mb;
    };
    if (n_run <= 64) {
        for (size_t i = 1; i < n_run; ++i) {
            const int key = order[i];
            size_t j = i;
            while (j > 0 && before(key, order[j - 1])) {
                order[j] = order[j - 1];
                --j;
            }
            order[j] = key;
        }
    } else {
        std::stable_sort(order.begin(), order.end(), before);
    }
}

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif

struct Stage {
    using Fn = void (*)(void*, int);
    Fn fn = nullptr;
    void* ctx = nullptr;
    int n = 0;
    alignas(64) std::atomic<int> next{0};
    alignas(64) std::atomic<int> left{0};
};

// Barrier-free multi-stage work queue for one posted worker team.
// Stage transitions depend strictly on task-completion counters (`left`), never on a
// fixed thread count arriving at a barrier: helpers may be absent, arrive late, get
// preempted, or stop claiming early on E-core tail limits without risking deadlock.
struct StageTeam {
    std::array<Stage, kMaxTeamStages> stages{};
    int n_stages = 0;
    alignas(64) std::atomic<int> stage{0};

    template<class Fn>
    bool add(int count, Fn& fn) noexcept {
        if (count <= 0 || n_stages >= kMaxTeamStages) return false;
        Stage& st = stages[static_cast<size_t>(n_stages++)];
        st.fn = [](void* raw, int task) { (*static_cast<Fn*>(raw))(task); };
        st.ctx = const_cast<void*>(static_cast<const void*>(&fn));
        st.n = count;
        st.next.store(0, std::memory_order_relaxed);
        st.left.store(count, std::memory_order_relaxed);
        return true;
    }

    template<class Fn>
    bool add(int, const Fn&&) = delete;
};

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

template<class InvokeFn>
inline int drain_stage_tasks(Stage& st, int reserve, InvokeFn&& invoke) {
    int ran = 0;
    while (st.next.load(std::memory_order_relaxed) < st.n) {
        const int i = claim(st.next, st.n, reserve);
        if (i >= st.n) break;
        invoke(st, i);
        ++ran;
    }
    return ran;
}

template<class PauseFn, class YieldFn>
inline int wait_stage_advance(const StageTeam& team, int current_stage, int spin_budget,
                              PauseFn&& pause_fn, YieldFn&& yield_fn) {
    int spins = 0;
    int next_s = team.stage.load(std::memory_order_acquire);
    while (next_s <= current_stage) {
        if (spins < spin_budget) {
            ++spins;
            pause_fn();
        } else {
            yield_fn();
            spins = 0;
        }
        next_s = team.stage.load(std::memory_order_acquire);
    }
    return next_s;
}

// Caller always drains with reserve == 0, guaranteeing completion even when zero
// helpers participate or all helpers stop at E-core tail limits. `on_last_claimed`
// runs right after all tasks of the final stage are claimed so the pool can clear
// its active batch pointer before waiting for in-flight final tasks.
template<class InvokeFn, class OnLastClaimed, class PauseFn, class YieldFn>
inline void drain_team_caller(StageTeam& team, InvokeFn&& invoke, OnLastClaimed&& on_last_claimed,
                              PauseFn&& pause_fn, YieldFn&& yield_fn) {
    if (team.n_stages <= 0) {
        on_last_claimed();
        return;
    }
    for (int s = 0; s < team.n_stages; ++s) {
        Stage& st = team.stages[static_cast<size_t>(s)];
        const int ran = drain_stage_tasks(st, 0, invoke);
        bool done_stage = false;
        if (ran > 0 && st.left.fetch_sub(ran, std::memory_order_acq_rel) == ran) {
            team.stage.store(s + 1, std::memory_order_release);
            done_stage = true;
        }
        if (s + 1 == team.n_stages) on_last_claimed();
        if (!done_stage) {
            wait_stage_advance(team, s, kCallerSpinBeforeYield, pause_fn, yield_fn);
        }
    }
}

// Helper drains across all stages within one posted work item.
// On the final stage it exits immediately once no claimable tasks remain so its
// busy mark clears promptly while P-cores/caller finish the reserved tail.
template<class ReserveFn, class InvokeFn, class PauseFn, class YieldFn>
inline bool drain_team_helper(StageTeam& team, ReserveFn&& reserve_fn, InvokeFn&& invoke,
                              PauseFn&& pause_fn, YieldFn&& yield_fn) {
    bool ran_any = false;
    int s = team.stage.load(std::memory_order_acquire);
    while (s < team.n_stages) {
        Stage& st = team.stages[static_cast<size_t>(s)];
        const int rsv = reserve_fn();
        const int ran = drain_stage_tasks(st, rsv, invoke);
        if (ran > 0) {
            ran_any = true;
            if (st.left.fetch_sub(ran, std::memory_order_acq_rel) == ran) {
                team.stage.store(s + 1, std::memory_order_release);
                ++s;
                continue;
            }
        }
        if (s + 1 >= team.n_stages) break;
        const int spin_budget = rsv > 0 ? (kHelperSpinBeforeYield / 2) : kHelperSpinBeforeYield;
        s = wait_stage_advance(team, s, spin_budget, pause_fn, yield_fn);
    }
    return ran_any;
}

}  // namespace moe_turbo::scheduling
