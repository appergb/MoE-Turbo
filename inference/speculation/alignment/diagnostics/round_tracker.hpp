#pragma once

#include "../domain/ports.hpp"

#include <algorithm>
#include <cstdint>

namespace moe_turbo::speculation::alignment {

/// Allocation-free alignment observer tracking per-round widths, probe clamping,
/// kernel dispatch deltas, and bounded per-round trace filtering.
class RoundTracker final : public IAlignmentObserver {
public:
    void reset() noexcept override { stats_ = AlignmentStats{}; }

    bool observe_round(const AlignmentConfig& cfg, const RoundTraceEntry& e) noexcept override {
        ++stats_.total_rounds;
        if (e.branched) ++stats_.branched_rounds;
        else ++stats_.linear_rounds;

        if (e.window_nodes <= 1) ++stats_.rounds_t1;
        else if (e.window_nodes == 2) ++stats_.rounds_t2;
        else ++stats_.rounds_ge3;

        if (e.probe_forced && e.linear_budget >= 1 && e.window_nodes > e.linear_budget) {
            ++stats_.probe_widened_rounds;
        }
        if (e.probe_clamped) ++stats_.probe_clamped_rounds;

        stats_.totals.attn_prep_lin += e.delta.attn_prep_lin;
        stats_.totals.attn_prep_tree += e.delta.attn_prep_tree;
        stats_.totals.attn_prep_unfused += e.delta.attn_prep_unfused;
        stats_.totals.qsa_uniform_calls += e.delta.qsa_uniform_calls;
        stats_.totals.cpu_q5k_m1 += e.delta.cpu_q5k_m1;
        stats_.totals.cpu_q5k_multi += e.delta.cpu_q5k_multi;
        stats_.totals.wide_mma_calls += e.delta.wide_mma_calls;
        stats_.totals.wide_native_calls += e.delta.wide_native_calls;
        stats_.totals.gr_mma_calls += e.delta.gr_mma_calls;
        stats_.totals.gr_dp4a_calls += e.delta.gr_dp4a_calls;

        if (!cfg.trace) return false;
        if (stats_.emitted_round_lines >= static_cast<std::uint64_t>((std::max)(1, cfg.trace_max))) return false;
        if (cfg.trace_pos >= 0) {
            const std::int64_t lo = cfg.trace_pos - static_cast<std::int64_t>(cfg.trace_span);
            const std::int64_t hi = cfg.trace_pos + static_cast<std::int64_t>(cfg.trace_span);
            const std::int64_t r_lo = e.pos;
            const std::int64_t r_hi = e.pos + static_cast<std::int64_t>((std::max)(1, e.n_acc)) - 1;
            if (r_hi < lo || r_lo > hi) return false;
        }
        ++stats_.emitted_round_lines;
        return true;
    }

    AlignmentStats snapshot() const noexcept override { return stats_; }

private:
    AlignmentStats stats_{};
};

}  // namespace moe_turbo::speculation::alignment
