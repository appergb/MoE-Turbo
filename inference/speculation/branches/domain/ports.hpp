#pragma once

#include "types.hpp"

#include <array>

namespace moe_turbo::speculation::branches {

/// Port: fail-closed runtime eligibility check for 16K CUDA sparse single-branch verification.
class IBranchEligibilityGate {
public:
    virtual ~IBranchEligibilityGate() = default;
    virtual EligibilityDecision evaluate(const BranchConfig& cfg,
                                         const EligibilityInputs& in) const noexcept = 0;
};

/// Port: verify window latency and per-depth acceptance calibration supplier (injected from host).
class IBranchCostEstimator {
public:
    virtual ~IBranchCostEstimator() = default;
    /// Estimated round time (ms) for a linear verify window of `t` nodes (1 <= t <= 8).
    virtual double estimate_window_ms(int t) const noexcept = 0;
    /// Calibrated acceptance multiplier for 0-based draft depth `d` (0 <= d < 7).
    virtual double depth_calibration(int d) const noexcept = 0;
};

/// Port: high-entropy sparse single-branch planner (replaces deep tail rather than widening).
class IBranchPlanner {
public:
    virtual ~IBranchPlanner() = default;
    virtual BranchPlan plan(const BranchConfig& cfg,
                            const CandidateTree& cand,
                            int linear_budget_nodes,
                            int max_allowed_nodes,
                            bool all_cached,
                            const IBranchCostEstimator& estimator) const noexcept = 0;
};

/// Port: allocation-free telemetry collector for branch decisions and verification outcomes.
class IBranchTelemetry {
public:
    virtual ~IBranchTelemetry() = default;
    virtual void reset() noexcept = 0;
    virtual void record_fallback(FallbackReason reason) noexcept = 0;
    virtual void record_outcome(const BranchStepOutcome& outcome) noexcept = 0;
    virtual BranchStats snapshot() const noexcept = 0;
};

}  // namespace moe_turbo::speculation::branches
