#pragma once

#include "adapters/env_config.hpp"
#include "domain/ports.hpp"
#include "domain/types.hpp"
#include "eligibility/gate.hpp"
#include "planner/tail_replacer.hpp"
#include "telemetry/tracker.hpp"
#include "topology/single_branch.hpp"

#include <cstdio>

namespace moe_turbo::speculation::branches {

/// Lightweight adapter binding any callable `(int t) -> double` and `(int d) -> double`
/// to `IBranchCostEstimator` without heap allocation.
template <typename WindowMsFn, typename DepthCalFn>
class FunctionCostEstimator final : public IBranchCostEstimator {
public:
    FunctionCostEstimator(WindowMsFn&& win_fn, DepthCalFn&& cal_fn) noexcept
        : win_fn_(win_fn), cal_fn_(cal_fn) {}

    double estimate_window_ms(int t) const noexcept override { return win_fn_(t); }
    double depth_calibration(int d) const noexcept override { return cal_fn_(d); }

private:
    WindowMsFn win_fn_;
    DepthCalFn cal_fn_;
};

/// Single Composition Root wiring `EligibilityGate`, `TailReplacer`, and `TelemetryTracker`
/// behind the domain ports in `domain/ports.hpp`.
///
/// Value-semantic, allocation-free, default OFF (`MOE_TURBO_BRANCH_VERIFY=1` opts in).
class Runtime {
public:
    Runtime() noexcept : Runtime(active_branch_config()) {}
    explicit Runtime(const BranchConfig& cfg) noexcept : cfg_(cfg) {}

    bool active() const noexcept { return cfg_.active(); }
    bool trace_enabled() const noexcept { return cfg_.active() && cfg_.trace; }
    const BranchConfig& config() const noexcept { return cfg_; }
    BranchSelectParams select_params() const noexcept { return make_select_params(cfg_); }

    void reset_request() noexcept {
        telemetry_.reset();
    }

    EligibilityDecision check_eligibility(const EligibilityInputs& in) const noexcept {
        const IBranchEligibilityGate& gate = gate_;
        return gate.evaluate(cfg_, in);
    }

    template <typename WindowMsFn, typename DepthCalFn>
    BranchPlan plan(const CandidateTree& cand,
                    int linear_budget_nodes,
                    int max_allowed_nodes,
                    bool all_cached,
                    WindowMsFn&& win_fn,
                    DepthCalFn&& cal_fn) const noexcept {
        const FunctionCostEstimator<WindowMsFn, DepthCalFn> est(
            static_cast<WindowMsFn&&>(win_fn), static_cast<DepthCalFn&&>(cal_fn));
        const IBranchPlanner& planner = planner_;
        return planner.plan(cfg_, cand, linear_budget_nodes, max_allowed_nodes, all_cached, est);
    }

    void record_fallback(FallbackReason reason) noexcept {
        IBranchTelemetry& tel = telemetry_;
        tel.record_fallback(reason);
    }

    void observe_outcome(const BranchStepOutcome& outcome) noexcept {
        IBranchTelemetry& tel = telemetry_;
        tel.record_outcome(outcome);
    }

    BranchStats stats() const noexcept {
        const IBranchTelemetry& tel = telemetry_;
        return tel.snapshot();
    }

    void emit_trace_summary(FILE* out = stderr) const noexcept {
        if (!trace_enabled() || !out) return;
        const BranchStats s = stats();
        auto fc = [&](FallbackReason r) noexcept -> unsigned long long {
            return static_cast<unsigned long long>(s.fallback_counts[static_cast<std::size_t>(r)]);
        };
        const double avg_w =
            s.branched_rounds > 0 ? static_cast<double>(s.total_branch_nodes) / static_cast<double>(s.branched_rounds)
                                  : 0.0;
        const double avg_lin =
            s.collapsed_linear_rounds > 0
                ? static_cast<double>(s.total_linear_nodes) / static_cast<double>(s.collapsed_linear_rounds)
                : 0.0;
        const double avg_budget =
            s.total_rounds > 0
                ? static_cast<double>(s.total_all_budget_nodes) / static_cast<double>(s.total_rounds)
                : 0.0;
        unsigned long long elig_fail = 0;
        for (std::size_t i = static_cast<std::size_t>(FallbackReason::Disabled);
             i <= static_cast<std::size_t>(FallbackReason::ContextFull); ++i) {
            elig_fail += static_cast<unsigned long long>(s.fallback_counts[i]);
        }
        const double avg_root_p1 =
            s.root_p1_samples > 0 ? s.sum_root_p1 / static_cast<double>(s.root_p1_samples) : 0.0;
        const double min_root_p1 = (s.root_p1_samples > 0 && s.min_root_p1 <= 1.0) ? s.min_root_p1 : 0.0;
        const double avg_alt_p =
            s.alt_p_samples > 0 ? s.sum_alt_p / static_cast<double>(s.alt_p_samples) : 0.0;
        std::fprintf(
            out,
            "moe-turbo: branch-verify: rounds=%llu branched=%llu linear=%llu t1=%llu lookup=%llu "
            "alt_hits=%llu alt_tok=%llu spine_tok=%llu avg_nodes=%.2f avg_lin=%.2f avg_budget=%.2f\n"
            "moe-turbo: branch-diag: elig_fail=%llu(reason=%s) sel_tree=%llu sel_lin=%llu sel_off=%llu "
            "guard_skip=%llu topo_err=%llu gate_depth=%llu gate_ent=%llu budget_small=%llu cost_rate=%llu "
            "post_elig=%llu probe=%llu root_p1[avg=%.3f min=%.3f] alt_p[n=%llu avg=%.3f max=%.3f]\n",
            static_cast<unsigned long long>(s.total_rounds),
            static_cast<unsigned long long>(s.branched_rounds),
            static_cast<unsigned long long>(s.collapsed_linear_rounds),
            static_cast<unsigned long long>(s.t1_rounds),
            static_cast<unsigned long long>(s.lookup_rounds),
            static_cast<unsigned long long>(s.alt_branch_hits),
            static_cast<unsigned long long>(s.alt_branch_tokens),
            static_cast<unsigned long long>(s.spine_tokens),
            avg_w, avg_lin, avg_budget,
            elig_fail, fallback_reason_name(s.first_elig_reject),
            static_cast<unsigned long long>(s.cand_branched_rounds),
            static_cast<unsigned long long>(s.cand_linear_rounds),
            fc(FallbackReason::DrafterTreeModeOff),
            fc(FallbackReason::MainLoopGuardSkipped),
            fc(FallbackReason::InvalidTopologyOrDuplicateSibling),
            fc(FallbackReason::ForkDepthExceeded),
            fc(FallbackReason::ForkEntropyGateFiltered),
            fc(FallbackReason::LinearBudgetTooSmallForReplace),
            fc(FallbackReason::BranchBelowRateThreshold),
            fc(FallbackReason::PostPlanVerifyIneligible),
            static_cast<unsigned long long>(s.probe_forced_rounds),
            avg_root_p1, min_root_p1,
            static_cast<unsigned long long>(s.alt_p_samples), avg_alt_p, s.max_alt_p);
    }

private:
    BranchConfig cfg_{};
    EligibilityGate gate_{};
    TailReplacer planner_{};
    TelemetryTracker telemetry_{};
};

}  // namespace moe_turbo::speculation::branches
