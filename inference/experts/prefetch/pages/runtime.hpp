#pragma once

// Composition root for MOE_TURBO_COLD_PAGES.
//
// The hook in cpu_experts.cpp calls three helpers only when a layer is
// eligible (raw Q4_K/Q5_K gate/up + raw Q4_K/Q5_K/Q6_K down, no T-MAC/LUT,
// no cold-runahead same-layer or stripe-prefetch path):
//
//   gu_task(...)      while run u computes its [r0,r1) gate/up task, warm the
//                     next 1..window runs' gate/up page entries [r0,r1);
//   down_task(...)    while down run u computes [r0,r1), warm the next runs'
//                     down page entries [r0,r1);
//   wait_hidden(...)  if the wave down task actually waits on another core's
//                     hidden-ready release, warm the blocked run's own down
//                     page entries once before spinning (unless the previous
//                     down iteration already prefetched that run).
//
// All target selection is deterministic (task row slice + run order + window).
// Prefetch sinks are read-only.  No allocation, timer, lock or fence is added.
// Observe mode invokes the planner with NullSink and never touches weights or
// changes the legacy warm_next/stripe path.

#include "plan.hpp"
#include "policy.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#define MOE_TURBO_PAGES_HAS_X86_HINT 1
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define MOE_TURBO_PAGES_HAS_X86_HINT 1
#endif

namespace moe_turbo::prefetch::pages {

struct HardwareSink {
    Hint hint = Hint::T2;

    void operator()(const std::uint8_t* p) const noexcept {
        if (!p) return;
        switch (hint) {
            case Hint::T2:
#if defined(MOE_TURBO_PAGES_HAS_X86_HINT)
                _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T2);
#elif defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(p, 0, 1);
#endif
                break;
            case Hint::T1:
#if defined(MOE_TURBO_PAGES_HAS_X86_HINT)
                _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T1);
#elif defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(p, 0, 2);
#endif
                break;
            default:
#if defined(MOE_TURBO_PAGES_HAS_X86_HINT)
                _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(p, 0, 3);
#endif
                break;
        }
    }
};

struct LayerPlan {
    Config cfg{};
    bool valid = false;
    bool count = false;

    bool observing() const noexcept { return valid && cfg.mode == Mode::Observe; }
    bool on() const noexcept { return valid && cfg.mode == Mode::On; }
    bool gu_requested() const noexcept { return valid && cfg.gu && cfg.mode != Mode::Off; }
    bool down_requested() const noexcept { return valid && cfg.down && cfg.mode != Mode::Off; }
    bool wait_requested() const noexcept { return valid && cfg.wait && cfg.mode != Mode::Off; }
    bool gu_owned() const noexcept { return on() && cfg.gu; }
    bool down_owned() const noexcept { return on() && cfg.down; }
};

inline LayerPlan make_layer_plan(bool eligible) noexcept {
    LayerPlan p;
    if (!eligible) return p;
    const Config cfg = active_config();
    if (cfg.mode == Mode::Off) return p;
    p.cfg = cfg;
    p.valid = true;
    p.count = trace_enabled();
    if (p.count) telemetry().report_on_exit.store(true, std::memory_order_relaxed);
    return p;
}

inline void add_counter(bool count, std::atomic<std::uint64_t>& counter, std::uint64_t n) noexcept {
    if (count && n) counter.fetch_add(n, std::memory_order_relaxed);
}

inline void add_delta(bool count, std::atomic<std::uint64_t>& counter) noexcept {
    if (count) counter.fetch_add(1, std::memory_order_relaxed);
}

inline std::size_t matrix_bytes_checked(int rows, std::size_t row_bytes) noexcept {
    if (rows <= 0 || row_bytes == 0) return 0;
    const std::size_t r = static_cast<std::size_t>(rows);
    if (row_bytes > static_cast<std::size_t>(-1) / r) return 0;
    return r * row_bytes;
}

// Next-run gate/up page hints for the task's row slice [r0,r1).
template <class Expert, class Sink = HardwareSink>
inline void gu_task(const LayerPlan& plan, int slot, int r0, int r1, int n_run, const int* byp,
                    const int* runp, const int* orderp, const Expert* experts, const std::uint8_t* late,
                    int n_ff, std::size_t gu_row, std::size_t u_row, Sink sink = Sink{}) noexcept {
    if (!plan.gu_requested()) return;
    const bool cnt = plan.count;
    const bool obs = plan.observing();
    Telemetry* const tp = cnt ? &telemetry() : nullptr;
    if (cnt) {
        tp->tasks.fetch_add(1, std::memory_order_relaxed);
        tp->gu_tasks.fetch_add(1, std::memory_order_relaxed);
    }
    if (!byp || !runp || !orderp || !experts || n_run <= 0 || slot < 0 || slot >= n_run || r0 < 0 ||
        r1 <= r0 || n_ff <= 0 || r1 > n_ff || gu_row == 0 || u_row == 0) {
        if (cnt) add_delta(true, tp->skip_bounds);
        return;
    }
    const std::size_t gate_bytes = matrix_bytes_checked(n_ff, gu_row);
    const std::size_t up_bytes = matrix_bytes_checked(n_ff, u_row);
    if (gate_bytes == 0 || up_bytes == 0) {
        if (cnt) add_delta(true, tp->skip_bounds);
        return;
    }
    if constexpr (std::is_same<Sink, HardwareSink>::value) sink.hint = plan.cfg.hint;

    const int window = static_cast<int>(plan.cfg.window);
    int targets[3] = {};
    const int nt = window_targets(slot, n_run, window, targets);
    if (nt == 0) {
        if (cnt) add_delta(true, tp->skip_no_next);
        return;
    }
    for (int ti = 0; ti < nt; ++ti) {
        const int s2 = targets[ti];
        const int u2 = orderp[s2];
        if (u2 < 0 || u2 >= n_run) {
            if (cnt) add_delta(true, tp->skip_null);
            continue;
        }
        const int b = runp[u2];
        const int e = runp[u2 + 1];
        if (b < 0 || e <= b) {
            if (cnt) add_delta(true, tp->skip_null);
            continue;
        }
        const int job = byp[b];
        if (job < 0) {
            if (cnt) add_delta(true, tp->skip_null);
            continue;
        }
        if (late && late[job]) {
            if (cnt) add_delta(true, tp->skip_late);
            continue;
        }
        const Expert& ex = experts[job];
        if (ex.tmac_gate || ex.tmac_up) {
            if (cnt) add_delta(true, tp->skip_tmac);
            continue;
        }
        if (!ex.gate || !ex.up) {
            if (cnt) add_delta(true, tp->skip_null);
            continue;
        }
        const RangeView vg{ex.gate, gate_bytes, gu_row, r0, r1};
        const RangeView vu{ex.up, up_bytes, u_row, r0, r1};
        if (!valid_range(vg) || !valid_range(vu)) {
            if (cnt) add_delta(true, tp->skip_bounds);
            continue;
        }
        const int uses = e - b;
        const bool multi = uses >= static_cast<int>(plan.cfg.multi_min);
        const int depth = lines_for_uses(plan.cfg, uses);
        const int cap = max_lines_for(plan.cfg);
        std::uint32_t gl = 0, ul = 0;
        if (obs) {
            gl = prefetch_page_entries(vg, depth, cap, NullSink{});
            ul = prefetch_page_entries(vu, depth, cap, NullSink{});
        } else {
            gl = prefetch_page_entries(vg, depth, cap, sink);
            ul = prefetch_page_entries(vu, depth, cap, sink);
        }
        const std::uint64_t lines = static_cast<std::uint64_t>(gl) + static_cast<std::uint64_t>(ul);
        if (cnt) {
            if (obs) {
                tp->would_gu_targets.fetch_add(1, std::memory_order_relaxed);
                if (multi) tp->would_gu_multi_targets.fetch_add(1, std::memory_order_relaxed);
                add_counter(true, tp->would_gu_lines, lines);
                add_counter(true, tp->would_gu_bytes, bytes_for_lines(gl + ul));
            } else {
                tp->gu_targets.fetch_add(1, std::memory_order_relaxed);
                if (multi) tp->gu_multi_targets.fetch_add(1, std::memory_order_relaxed);
                add_counter(true, tp->gu_lines, lines);
                add_counter(true, tp->gu_bytes, bytes_for_lines(gl + ul));
            }
        }
    }
}

// Next-run down page hints for the task's row slice [r0,r1).
template <class Expert, class Sink = HardwareSink>
inline void down_task(const LayerPlan& plan, int u, int r0, int r1, int n_run, const int* byp,
                      const int* runp, const Expert* experts, const std::uint8_t* late, int n_embd,
                      std::size_t d_row, Sink sink = Sink{}) noexcept {
    if (!plan.down_requested()) return;
    const bool cnt = plan.count;
    const bool obs = plan.observing();
    Telemetry* const tp = cnt ? &telemetry() : nullptr;
    if (cnt) {
        tp->tasks.fetch_add(1, std::memory_order_relaxed);
        tp->down_tasks.fetch_add(1, std::memory_order_relaxed);
    }
    if (!byp || !runp || !experts || n_run <= 0 || u < 0 || u >= n_run || r0 < 0 || r1 <= r0 ||
        n_embd <= 0 || r1 > n_embd || d_row == 0) {
        if (cnt) add_delta(true, tp->skip_bounds);
        return;
    }
    const std::size_t down_bytes = matrix_bytes_checked(n_embd, d_row);
    if (down_bytes == 0) {
        if (cnt) add_delta(true, tp->skip_bounds);
        return;
    }
    if constexpr (std::is_same<Sink, HardwareSink>::value) sink.hint = plan.cfg.hint;

    const int window = static_cast<int>(plan.cfg.window);
    int targets[3] = {};
    const int nt = window_targets(u, n_run, window, targets);
    if (nt == 0) {
        if (cnt) add_delta(true, tp->skip_no_next);
        return;
    }
    for (int ti = 0; ti < nt; ++ti) {
        const int t = targets[ti];
        const int b = runp[t];
        const int e = runp[t + 1];
        if (b < 0 || e <= b) {
            if (cnt) add_delta(true, tp->skip_null);
            continue;
        }
        const int job = byp[b];
        if (job < 0) {
            if (cnt) add_delta(true, tp->skip_null);
            continue;
        }
        if (late && late[job]) {
            if (cnt) add_delta(true, tp->skip_late);
            continue;
        }
        const Expert& ex = experts[job];
        if (ex.tmac_down) {
            if (cnt) add_delta(true, tp->skip_tmac);
            continue;
        }
        if (!ex.down) {
            if (cnt) add_delta(true, tp->skip_null);
            continue;
        }
        const RangeView v{ex.down, down_bytes, d_row, r0, r1};
        if (!valid_range(v)) {
            if (cnt) add_delta(true, tp->skip_bounds);
            continue;
        }
        const int uses = e - b;
        const bool multi = uses >= static_cast<int>(plan.cfg.multi_min);
        const int depth = lines_for_uses(plan.cfg, uses);
        const int cap = max_lines_for(plan.cfg);
        std::uint32_t dl = 0;
        if (obs)
            dl = prefetch_page_entries(v, depth, cap, NullSink{});
        else
            dl = prefetch_page_entries(v, depth, cap, sink);
        if (cnt) {
            if (obs) {
                tp->would_down_targets.fetch_add(1, std::memory_order_relaxed);
                if (multi) tp->would_down_multi_targets.fetch_add(1, std::memory_order_relaxed);
                add_counter(true, tp->would_down_lines, dl);
                add_counter(true, tp->would_down_bytes, bytes_for_lines(dl));
            } else {
                tp->down_targets.fetch_add(1, std::memory_order_relaxed);
                if (multi) tp->down_multi_targets.fetch_add(1, std::memory_order_relaxed);
                add_counter(true, tp->down_lines, dl);
                add_counter(true, tp->down_bytes, bytes_for_lines(dl));
            }
        }
    }
}

// Acquire-load wait loop identical to scheduling::wait_hidden(), with an
// optional one-time prefetch of the blocked run's own [r0,r1) down stripe when
// a wait is actually observed.  A previous down iteration (u > 0 with down
// prefetch enabled) already covered this run's stripe; avoid duplicating it.
template <class Pause, class Sink = HardwareSink>
inline void wait_hidden(const LayerPlan& plan, int u, int r0, int r1, std::atomic<int>& left,
                        const std::uint8_t* cur_down, bool cur_ok, int cur_uses, int n_embd,
                        std::size_t d_row, Pause&& pause, Sink sink = Sink{}) noexcept {
    if (!plan.valid) {
        while (left.load(std::memory_order_acquire) != -1) pause();
        return;
    }
    const bool cnt = plan.count;
    const bool obs = plan.observing();
    Telemetry* const tp = cnt ? &telemetry() : nullptr;
    if (cnt) tp->wait_calls.fetch_add(1, std::memory_order_relaxed);
    if (!plan.cfg.wait) {
        if (cnt) add_delta(true, tp->skip_wait_disabled);
        while (left.load(std::memory_order_acquire) != -1) pause();
        return;
    }
    if (left.load(std::memory_order_acquire) == -1) {
        if (cnt) add_delta(true, tp->wait_ready);
        return;
    }
    if (cnt) {
        if (obs)
            tp->would_wait_events.fetch_add(1, std::memory_order_relaxed);
        else
            tp->wait_events.fetch_add(1, std::memory_order_relaxed);
    }
    const bool covered = plan.cfg.down && u > 0;
    if (!obs && plan.cfg.wait) {
        if (covered) {
            if (cnt) add_delta(true, tp->skip_wait_covered);
        } else if (!cur_ok || !cur_down || cur_uses <= 0 || n_embd <= 0 || r0 < 0 || r1 <= r0 ||
                   r1 > n_embd || d_row == 0) {
            if (cnt) add_delta(true, tp->skip_null);
        } else {
            const std::size_t down_bytes = matrix_bytes_checked(n_embd, d_row);
            const RangeView v{cur_down, down_bytes, d_row, r0, r1};
            if (!valid_range(v)) {
                if (cnt) add_delta(true, tp->skip_bounds);
            } else {
                if constexpr (std::is_same<Sink, HardwareSink>::value) sink.hint = plan.cfg.hint;
                const int depth = lines_for_uses(plan.cfg, cur_uses);
                const int cap = max_lines_for(plan.cfg);
                const std::uint32_t lines = prefetch_page_entries(v, depth, cap, sink);
                if (cnt) {
                    tp->wait_prefetched.fetch_add(1, std::memory_order_relaxed);
                    add_counter(true, tp->wait_lines, lines);
                    add_counter(true, tp->wait_bytes, bytes_for_lines(lines));
                }
            }
        }
    } else if (obs) {
        if (covered) {
            if (cnt) add_delta(true, tp->skip_wait_covered);
        } else if (!cur_ok || !cur_down || cur_uses <= 0 || n_embd <= 0 || r0 < 0 || r1 <= r0 ||
                   r1 > n_embd || d_row == 0) {
            if (cnt) add_delta(true, tp->skip_null);
        } else {
            const std::size_t down_bytes = matrix_bytes_checked(n_embd, d_row);
            const RangeView v{cur_down, down_bytes, d_row, r0, r1};
            if (valid_range(v)) {
                const int depth = lines_for_uses(plan.cfg, cur_uses);
                const int cap = max_lines_for(plan.cfg);
                const std::uint32_t lines = prefetch_page_entries(v, depth, cap, NullSink{});
                if (cnt) {
                    add_counter(true, tp->would_wait_lines, lines);
                    add_counter(true, tp->would_wait_bytes, bytes_for_lines(lines));
                }
            } else if (cnt) {
                add_delta(true, tp->skip_bounds);
            }
        }
    }

    std::uint64_t spins = 0;
    while (left.load(std::memory_order_acquire) != -1) {
        ++spins;
        pause();
    }
    if (cnt && spins != 0) tp->wait_spins.fetch_add(spins, std::memory_order_relaxed);
}

}  // namespace moe_turbo::prefetch::pages
