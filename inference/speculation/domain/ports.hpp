#pragma once

#include "types.hpp"

#include <array>

namespace moe_turbo::speculation {

/// Port: estimates main-model verification latency V(t) and drafter overhead across window widths.
class IVerifyCostModel {
public:
    virtual ~IVerifyCostModel() = default;

    /// Fill verify_ms[1..max_t] (excluding draft overhead) with monotonic positive estimates.
    virtual void predict_verify_curve(int max_t, std::array<double, kMaxWidth + 1>& out_ms) const noexcept = 0;

    /// Predict verify time V(t) for a single window width t in [1, kMaxWidth].
    virtual double predict_verify_ms(int t) const noexcept = 0;

    /// Predict draft overhead included in a speculated round (or exposed fused wait when prefetched).
    virtual double ask_overhead_ms(bool prefetched) const noexcept = 0;

    /// Whether live wall-clock verify latency has been anchored from real rounds.
    virtual bool has_live_measurements() const noexcept = 0;

    /// Whether live draft latency has been measured.
    virtual bool has_measured_ask_ms() const noexcept = 0;

    /// Current base verify cost estimate V(1).
    virtual double base_verify_ms() const noexcept = 0;

    /// Current marginal slope estimate dV/dt.
    virtual double marginal_slope_ms() const noexcept = 0;
};

/// Port: maps raw drafter per-position probabilities to calibrated conditional acceptance probabilities.
class IAcceptanceCalibrator {
public:
    virtual ~IAcceptanceCalibrator() = default;

    /// Calibrated conditional acceptance probability P(accept_i | accept_{0..i-1}) in [0, 0.995].
    virtual double calibrated_prob(int depth, float raw_prob) const noexcept = 0;

    /// Calibrated multiplier for depth `depth` (0-based).
    virtual double multiplier(int depth) const noexcept = 0;
};

/// Port: tracks CUDA graph warm widths and amortized capture penalty for unrecorded widths.
class IGraphCaptureTracker {
public:
    virtual ~IGraphCaptureTracker() = default;

    /// Whether width t has already been executed/recorded on this engine.
    virtual bool is_warm(int t) const noexcept = 0;

    /// Amortized one-time graph capture penalty (in same units as base_verify_ms) for selecting width t.
    virtual double amortized_penalty_ms(int t, double base_verify_ms) const noexcept = 0;

    /// Bitmask of warm widths (bit t set => width t executed).
    virtual std::uint32_t warm_mask() const noexcept = 0;

    /// Current estimated capture latency in ms.
    virtual double estimated_capture_ms() const noexcept = 0;
};

/// Port: decides whether invoking the drafter pays vs direct autoregressive verify (t = 1).
class ISpeculationGate {
public:
    virtual ~ISpeculationGate() = default;

    /// Decide whether to invoke the drafter for this round.
    virtual bool should_ask(bool live_timing, double est_v1_ms, double est_ask_ms) noexcept = 0;

    /// Record completed clean round outcome.
    virtual void observe(bool asked, int committed, double round_ms) noexcept = 0;

    /// Whether drafting is currently judged profitable.
    virtual bool pays() const noexcept = 0;
};

/// Port: pure domain policy choosing verify window width t in [1, 1 + avail] (drafts k in [0, avail]).
class IWindowPolicy {
public:
    virtual ~IWindowPolicy() = default;

    virtual WindowDecision select(const PolicyConfig& cfg,
                                  const float* probs,
                                  int avail,
                                  bool prefetched,
                                  const IVerifyCostModel& cost,
                                  const IAcceptanceCalibrator& calibrator,
                                  const IGraphCaptureTracker& graph) const noexcept = 0;
};

}  // namespace moe_turbo::speculation
