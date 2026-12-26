#pragma once

// Pure scheduling plan for the single-queue Wave CPU expert path.
//
// The plan turns each contiguous row phase into fine row units and describes
// how many consecutive units a fast/P or slow/E worker claims at once:
//   * fast workers claim the original coarse block size (per for GU, d_per for
//     down) when enough work remains;
//   * slow workers claim a smaller chunk (fast / slow_div) so their last task
//     covers the same wall-time window as a fast worker's task;
//   * once fewer than tail_units remain, every claim shrinks to one unit so the
//     final wave is distributed on demand at fine granularity.
// Every claim is a single relaxed fetch_add; no timers and no per-unit CAS.
// Units are disjoint contiguous row ranges; the caller computes each row once
// with the same kernel grouping and output order as the original task mapping.

#include "policy.hpp"

#include <algorithm>
#include <atomic>

namespace moe_turbo::drain {

struct PhasePlan {
    bool adaptive = false;
    int unit_rows = 0;
    int total_units = 0;
    int units_per_run = 0;  // GU only
    int fast_chunk = 1;     // in units
    int slow_chunk = 1;     // in units
    int tail_units = 0;     // remaining-unit threshold for single-unit claims
    int tail_chunk = 1;
};

struct Plan {
    bool valid = false;
    bool trace = false;
    int participants = 0;
    int n_run = 0;
    int n_ff = 0;
    int n_embd = 0;
    PhasePlan gu;
    PhasePlan down;
};

inline Plan make_plan(const Config& cfg, int n_run, int n_ff, int n_embd, int gu_per, int d_per,
                      int participants) noexcept {
    Plan p;
    if (!cfg.gu && !cfg.down) return p;
    const int unit = cfg.fine_rows;
    if (unit != 4 && unit != 8 && unit != 16) return p;
    if (n_run <= 0 || n_ff <= 0 || n_embd <= 0 || gu_per <= 0 || d_per <= 0 || participants <= 0) return p;
    if ((n_ff % unit) != 0 || (n_embd % unit) != 0 || (gu_per % unit) != 0 || (d_per % unit) != 0) return p;
    const int gu_units_per_run = n_ff / unit;
    const int gu_base = gu_per / unit;
    const int down_total = n_embd / unit;
    const int down_base = d_per / unit;
    if (gu_units_per_run <= 0 || gu_base <= 0 || down_total <= 0 || down_base <= 0) return p;

    p.valid = true;
    p.trace = cfg.trace;
    p.participants = participants;
    p.n_run = n_run;
    p.n_ff = n_ff;
    p.n_embd = n_embd;

    p.gu.adaptive = cfg.gu;
    p.gu.unit_rows = unit;
    p.gu.units_per_run = gu_units_per_run;
    p.gu.total_units = n_run * gu_units_per_run;
    p.gu.fast_chunk = gu_base;
    p.gu.slow_chunk = cfg.gu ? std::max(1, gu_base / cfg.slow_div) : gu_base;
    p.gu.tail_chunk = 1;
    if (cfg.gu && cfg.tail_factor > 0) {
        const long long window = static_cast<long long>(participants) * gu_base * cfg.tail_factor;
        p.gu.tail_units = static_cast<int>(std::min<long long>(p.gu.total_units, window));
    }

    p.down.adaptive = cfg.down;
    p.down.unit_rows = unit;
    p.down.total_units = down_total;
    p.down.fast_chunk = down_base;
    p.down.slow_chunk = cfg.down ? std::max(1, down_base / cfg.slow_div) : down_base;
    p.down.tail_chunk = 1;
    if (cfg.down && cfg.tail_factor > 0) {
        const long long window = static_cast<long long>(participants) * down_base * cfg.tail_factor;
        p.down.tail_units = static_cast<int>(std::min<long long>(p.down.total_units, window));
    }
    return p;
}

inline int choose_chunk(const PhasePlan& p, bool slow, int remaining_units) noexcept {
    if (remaining_units <= 0 || p.total_units <= 0 || p.fast_chunk <= 0) return 0;
    if (p.adaptive && p.tail_units > 0 && remaining_units <= p.tail_units) {
        return std::min(std::max(1, p.tail_chunk), remaining_units);
    }
    const int base = (p.adaptive && slow) ? p.slow_chunk : p.fast_chunk;
    return std::min(std::max(1, base), remaining_units);
}

// One relaxed counter update per claimed range.  Chunk choice is advisory; the
// fetch_add assigns the unique interval, clamped to total_units, so every unit is
// claimed exactly once even when racing workers pick different chunk sizes.
inline bool claim_units(std::atomic<int>& next, const PhasePlan& p, bool slow, int& begin, int& count) noexcept {
    if (p.total_units <= 0 || p.fast_chunk <= 0) return false;
    const int seen = next.load(std::memory_order_relaxed);
    if (seen >= p.total_units) return false;
    const int remaining = p.total_units - seen;
    const int take = choose_chunk(p, slow, remaining);
    if (take <= 0) return false;
    const int at = next.fetch_add(take, std::memory_order_relaxed);
    if (at >= p.total_units) return false;
    begin = at;
    count = std::min(take, p.total_units - at);
    return count > 0;
}

inline void gu_unit_span(const Plan& plan, int unit, int& slot, int& r0, int& r1) noexcept {
    slot = unit / plan.gu.units_per_run;
    const int within = unit - slot * plan.gu.units_per_run;
    r0 = within * plan.gu.unit_rows;
    r1 = std::min(plan.n_ff, r0 + plan.gu.unit_rows);
}

inline void down_unit_span(const Plan& plan, int begin_unit, int end_unit, int& r0, int& r1) noexcept {
    r0 = begin_unit * plan.down.unit_rows;
    r1 = std::min(plan.n_embd, end_unit * plan.down.unit_rows);
}

}  // namespace moe_turbo::drain
