#pragma once

#include "adapters/env_config.hpp"
#include "calibration/acceptance.hpp"
#include "cost/verify_model.hpp"
#include "domain/ports.hpp"
#include "domain/types.hpp"
#include "graph/capture_tracker.hpp"
#include "policy/speculation_gate.hpp"
#include "policy/window_selector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace moe_turbo::speculation {

/// Single Composition Root wiring concrete adapters (OnlineVerifyCostModel,
/// EmpiricalBayesCalibrator, GraphCaptureTracker, RenewalSpeculationGate, WindowSelector)
/// behind the domain ports in `domain/ports.hpp`.
///
/// Value-semantic, allocation-free, lock-free, O(kMaxWidth) per decode round.
/// Safe to default-construct, copy, and move (matching Guesses value semantics in main.cpp).
class Runtime {
public:
    Runtime() noexcept : Runtime(active_env_config()) {}

    explicit Runtime(const PolicyConfig& cfg) noexcept : cfg_(cfg) {
        calibrator_.set_enabled(cfg_.enable_calibration);
        gate_.set_enabled(cfg_.enable_gate);
        reconfigure_models();
    }

    bool active() const noexcept { return cfg_.active(); }
    const PolicyConfig& config() const noexcept { return cfg_; }

    /// Update hardware spill scale forwarded from Session::configure_spec() -> Guesses::set_mtp_cpu_scale().
    void set_cpu_scale(float cpu_scale) noexcept {
        if (std::isfinite(cpu_scale) && cpu_scale >= 1.0f) {
            cpu_scale_ = std::clamp(cpu_scale, 1.0f, 1.5f);
            reconfigure_models();
        }
    }

    /// Forwarded from Guesses::set_default_min_slope(). Only affects fallback when user did not override.
    void set_default_min_slope(double min_slope) noexcept {
        if (std::isfinite(min_slope) && min_slope > 0.0 && min_slope < 0.9) {
            engine_min_slope_hint_ = min_slope;
        }
    }

    /// Per-request reset: preserves learned hardware verify latencies and warm CUDA graph mask,
    /// while clearing per-request acceptance calibration so a new domain starts clean.
    void soft_reset_for_request() noexcept {
        calibrator_.reset();
        cost_model_.soft_reset_for_request();
        gate_.soft_reset_for_request();
        round_ = cost_model_.has_live_measurements() ? 1 : 0;
        last_decision_ = WindowDecision{};
    }

    /// Begin a decode round for an at-once block drafter (e.g. DFlash2).
    /// Returns whether the drafter should be invoked this round.
    bool begin(bool blocks, bool policy_fixed, bool all_cached, double one_hint) noexcept {
        ++round_;
        policy_fixed_ = policy_fixed;
        all_cached_ = all_cached;
        if (std::isfinite(one_hint) && one_hint > 0.0) {
            one_hint_ = one_hint;
        }
        reconfigure_models();
        cost_model_.begin_round(round_);
        if (!blocks) return false;
        const bool live = cfg_.uses_live_timing(policy_fixed_);
        if (!live) return true;
        return gate_.should_ask(live, cost_model_.base_verify_ms(), cost_model_.ask_overhead_ms(false));
    }

    /// Choose verify draft count k in [0, avail] (verify window width 1 + k) after DFlash2 proposes
    /// `avail` tokens with raw probabilities `probs[0..avail-1]`.
    int choose_block(const float* probs, int avail, double ask_ms, bool prefetched) noexcept {
        if (cfg_.uses_live_timing(policy_fixed_)) {
            cost_model_.observe_ask(ask_ms);
        }
        const IWindowPolicy& policy = selector_;
        const IVerifyCostModel& cost = cost_model_;
        const IAcceptanceCalibrator& cal = calibrator_;
        const IGraphCaptureTracker& graph = graph_tracker_;
        last_decision_ = policy.select(cfg_, probs, avail, prefetched, cost, cal, graph);
        return last_decision_.drafts;
    }

    /// Feed back verified draft acceptance (`sent` submitted, `right` accepted).
    void observe_block(const float* probs, int n_probs, int sent, int right) noexcept {
        calibrator_.observe(probs, n_probs, sent, right);
    }

    /// Feed back host wait time for an async fused draft pass.
    void observe_fused_wait(double wait_ms) noexcept {
        if (cfg_.uses_live_timing(policy_fixed_)) {
            cost_model_.observe_fused_wait(wait_ms);
        }
    }

    /// Complete the decode round and update cost/graph/gate state.
    /// Returns counted round ms (0.0 for recorded or warmup rounds, matching Guesses::end contract).
    double end(int width, int committed, double total_ms, double round_ask_ms, bool asked,
               bool recorded, bool fused, bool warmup, bool history = false) noexcept {
        const int t = std::clamp(width, 1, kMaxWidth);
        const bool live = cfg_.uses_live_timing(policy_fixed_);
        const double expected_total =
            (asked ? cost_model_.ask_overhead_ms(fused && round_ask_ms <= 0.0) : 0.0) +
            cost_model_.predict_verify_ms(t);

        // Always record executed width into warm graph mask (including when recorded == true,
        // because that round just instantiated the CUDA graph for width t).
        graph_tracker_.observe_round(t, total_ms, expected_total, recorded,
                                     cost_model_.has_live_measurements());

        if (recorded || warmup) {
            cost_model_.rollback_disturbed_round();
            return 0.0;
        }
        if (!live) {
            return (std::isfinite(total_ms) && total_ms > 0.0) ? total_ms : 0.0;
        }
        if (!std::isfinite(total_ms) || total_ms <= 0.0) return 0.0;

        const double ask_in_round = (std::isfinite(round_ask_ms) && round_ask_ms > 0.0) ? round_ask_ms : 0.0;
        const double fused_draft_ms =
            (fused && ask_in_round <= 0.0 && cost_model_.has_measured_ask_ms())
                ? cost_model_.ask_overhead_ms(false)
                : 0.0;
        const double verify_ms = (std::max)(0.0, total_ms - ask_in_round - fused_draft_ms);
        const double bounded_v = cost_model_.observe_verify(t, verify_ms);
        const double ask_cap = (asked && cost_model_.has_measured_ask_ms())
                                   ? (std::min)(ask_in_round, 2.0 * cost_model_.ask_overhead_ms(false))
                                   : ask_in_round;
        const double seen_ms = bounded_v + ask_cap + fused_draft_ms;
        if (!history) gate_.observe(asked, committed, seen_ms);
        return seen_ms;
    }

    bool has_ask_ms() const noexcept { return cost_model_.has_measured_ask_ms(); }
    double ask_ms() const noexcept {
        return cost_model_.has_measured_ask_ms() ? cost_model_.ask_overhead_ms(false) : 0.0;
    }

    double estimate_window_ms(int t, double ask_base = -1.0) const noexcept {
        const double ab = (ask_base >= 0.0 && std::isfinite(ask_base))
                              ? ask_base
                              : cost_model_.ask_overhead_ms(false);
        return ab + cost_model_.predict_verify_ms(t);
    }

    double depth_cal(int depth) const noexcept { return calibrator_.multiplier(depth); }
    const WindowDecision& last_decision() const noexcept { return last_decision_; }

    RuntimeSnapshot snapshot() const noexcept {
        RuntimeSnapshot s{};
        s.mode = cfg_.mode;
        s.live_timing = cfg_.uses_live_timing(policy_fixed_);
        s.resident_ratio = effective_resident_ratio();
        s.base_verify_ms = cost_model_.base_verify_ms();
        s.slope_ms = cost_model_.marginal_slope_ms();
        s.ask_ms = cost_model_.ask_overhead_ms(false);
        s.capture_ms = graph_tracker_.estimated_capture_ms();
        s.warm_width_mask = graph_tracker_.warm_mask();
        s.verify_samples = cost_model_.samples();
        s.gate_pays = gate_.pays();
        return s;
    }

private:
    double effective_resident_ratio() const noexcept {
        if (cfg_.resident_override >= 0.0) return cfg_.resident_override;
        return resident_ratio_from_cpu_scale(cpu_scale_, all_cached_);
    }

    void reconfigure_models() noexcept {
        const bool live = cfg_.uses_live_timing(policy_fixed_);
        cost_model_.configure(cfg_, effective_resident_ratio(), one_hint_, live);
        graph_tracker_.configure(cfg_.initial_capture_ms, cfg_.capture_horizon, live);
    }

    PolicyConfig cfg_{};
    bool policy_fixed_ = false;
    bool all_cached_ = false;
    float cpu_scale_ = 1.5f;  // Conservative partial-cache default until set_cpu_scale() is called.
    double one_hint_ = 1.0;
    double engine_min_slope_hint_ = 0.16;
    std::int64_t round_ = 0;

    OnlineVerifyCostModel cost_model_{};
    EmpiricalBayesCalibrator calibrator_{};
    GraphCaptureTracker graph_tracker_{};
    RenewalSpeculationGate gate_{};
    WindowSelector selector_{};
    WindowDecision last_decision_{};
};

}  // namespace moe_turbo::speculation
