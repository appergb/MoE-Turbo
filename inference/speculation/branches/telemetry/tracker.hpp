#pragma once

#include "../domain/ports.hpp"

#include <cmath>
#include <cstddef>

namespace moe_turbo::speculation::branches {

/// Allocation-free telemetry tracker for 4-stage branch diagnostics and verification outcomes.
class TelemetryTracker final : public IBranchTelemetry {
public:
    void reset() noexcept override { stats_ = BranchStats{}; }

    void record_fallback(FallbackReason reason) noexcept override {
        const std::size_t idx = static_cast<std::size_t>(reason);
        if (idx < stats_.fallback_counts.size()) {
            ++stats_.fallback_counts[idx];
        }
        if (is_eligibility_reason(reason) && stats_.first_elig_reject == FallbackReason::None) {
            stats_.first_elig_reject = reason;
        }
    }

    void record_outcome(const BranchStepOutcome& outcome) noexcept override {
        if (outcome.is_lookup_round) {
            ++stats_.lookup_rounds;
            return;
        }
        if (outcome.has_root_top1_p && std::isfinite(outcome.root_top1_p)) {
            const double p = static_cast<double>(outcome.root_top1_p);
            ++stats_.root_p1_samples;
            stats_.sum_root_p1 += p;
            if (p < stats_.min_root_p1) stats_.min_root_p1 = p;
        }
        if (outcome.has_alt_p && std::isfinite(outcome.alt_p)) {
            const double ap = static_cast<double>(outcome.alt_p);
            ++stats_.alt_p_samples;
            stats_.sum_alt_p += ap;
            if (ap > stats_.max_alt_p) stats_.max_alt_p = ap;
        }
        if (outcome.had_branch_candidate) {
            ++stats_.cand_branched_rounds;
        } else if (outcome.fallback == FallbackReason::LinearCandidateFromDrafter) {
            ++stats_.cand_linear_rounds;
        }
        if (outcome.is_t1_round) {
            ++stats_.t1_rounds;
            if (outcome.fallback != FallbackReason::None) {
                record_fallback(outcome.fallback);
            }
            if (outcome.elig_reason != FallbackReason::None &&
                stats_.first_elig_reject == FallbackReason::None) {
                stats_.first_elig_reject = outcome.elig_reason;
            }
            return;
        }

        ++stats_.total_rounds;
        const std::uint64_t win_n = static_cast<std::uint64_t>(outcome.window_nodes > 0 ? outcome.window_nodes : 0);
        const std::uint64_t bud_n =
            static_cast<std::uint64_t>(outcome.linear_budget_nodes > 0 ? outcome.linear_budget_nodes : 0);
        stats_.total_all_budget_nodes += bud_n;

        if (outcome.branched) {
            ++stats_.branched_rounds;
            if (outcome.probe_forced) ++stats_.probe_forced_rounds;
            stats_.total_branch_nodes += win_n;
            stats_.total_budget_nodes += bud_n;
            const int accepted_drafts = outcome.committed_tokens > 1 ? (outcome.committed_tokens - 1) : 0;
            if (outcome.took_alt_branch) {
                ++stats_.alt_branch_hits;
                const int fork_prefix = outcome.fork_depth > 0 ? outcome.fork_depth : 0;
                const int alt_extra = accepted_drafts > fork_prefix ? (accepted_drafts - fork_prefix) : 0;
                stats_.alt_branch_tokens += static_cast<std::uint64_t>(alt_extra);
                stats_.spine_tokens += static_cast<std::uint64_t>(fork_prefix);
            } else {
                stats_.spine_tokens += static_cast<std::uint64_t>(accepted_drafts);
            }
        } else {
            ++stats_.collapsed_linear_rounds;
            stats_.total_linear_nodes += win_n;
            if (outcome.fallback != FallbackReason::None) {
                record_fallback(outcome.fallback);
            }
            if (outcome.elig_reason != FallbackReason::None &&
                stats_.first_elig_reject == FallbackReason::None) {
                stats_.first_elig_reject = outcome.elig_reason;
            }
        }
    }

    BranchStats snapshot() const noexcept override { return stats_; }

private:
    BranchStats stats_{};
};

}  // namespace moe_turbo::speculation::branches
