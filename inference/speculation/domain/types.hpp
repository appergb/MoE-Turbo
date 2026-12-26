#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace moe_turbo::speculation {

inline constexpr int kMaxWidth = 16;
inline constexpr int kMaxDrafts = kMaxWidth - 1;
inline constexpr int kDefaultMaxWidth = 8;
inline constexpr int kDefaultMinWidth = 2;

/// Full bitmask for verify window widths 1..8 (bits 1..8 set).
inline constexpr std::uint32_t kAllWidths1To8 = 0x1FEu;
/// Full bitmask for verify window widths 2..8 (bits 2..8 set).
inline constexpr std::uint32_t kAllWidths2To8 = 0x1FCu;
/// Sparse CUDA-graph-friendly 4-bucket ladder {2, 4, 6, 8} + fallback {1}.
inline constexpr std::uint32_t kBucketedWidths12468 =
    (1u << 1) | (1u << 2) | (1u << 4) | (1u << 6) | (1u << 8);

enum class PolicyMode : std::uint8_t {
    Off = 0,         ///< Strictly preserve upstream Guesses behavior.
    Calibrated = 1,  ///< Deterministic resident-aware cost curve + online acceptance calibration.
    Adaptive = 2,    ///< Online verify/draft cost RLS + capture amortization + safe fallback gate.
};

/// Immutable configuration value object parsed once at the boundary (Composition Root).
struct PolicyConfig {
    PolicyMode mode = PolicyMode::Off;
    bool valid = true;

    /// Bitmask of allowed verify window widths t (bit t = 1 allows window of t tokens).
    std::uint32_t allowed_width_mask = kAllWidths1To8;
    int min_width = kDefaultMinWidth;
    int max_width = kDefaultMaxWidth;
    bool allow_fallback_t1 = true;

    /// Resident expert ratio override in [0, 1]; negative means infer from engine cpu_scale / all_cached.
    double resident_override = -1.0;
    /// Explicit marginal verify slope ratio (delta_v / v1); negative means derive from resident ratio.
    double slope_override = -1.0;
    /// Explicit draft overhead ratio (ask_ms / v1); negative means derive from resident ratio.
    double ask_override = -1.0;

    /// Bounds on online learned marginal slope ratio (b / a).
    double min_slope_ratio = 0.04;
    double max_slope_ratio = 0.85;

    /// CUDA graph capture amortization parameters (capture_horizon == 0 disables penalty).
    double initial_capture_ms = 30.0;
    int capture_horizon = 48;

    /// Streaming partial-cache warmup filter (prevents steady-state expert swaps from starving RLS).
    int warmup_steps = 4;
    int heavy_swap_burst = 32;

    /// Feature toggles.
    bool enable_calibration = true;
    bool enable_gate = true;
    /// When true in Adaptive mode, learn live timings even if STRATA_SPEC_FIXED=1 is set.
    bool live_override = false;

    constexpr bool active() const noexcept { return mode != PolicyMode::Off; }

    constexpr bool allows_width(int t) const noexcept {
        return t >= 1 && t <= kMaxWidth && ((allowed_width_mask >> t) & 1u) != 0u;
    }

    constexpr bool uses_stream_warmup_filter() const noexcept {
        return mode == PolicyMode::Adaptive && warmup_steps >= 0 && heavy_swap_burst > 0;
    }

    constexpr bool uses_live_timing(bool policy_fixed) const noexcept {
        return mode == PolicyMode::Adaptive && (!policy_fixed || live_override);
    }
};

/// Normalized resident-ratio-aware cost prior (dimensionless ratios relative to V(1)).
struct CostPrior {
    double slope_ratio = 0.14;  ///< (V(t+1) - V(t)) / V(1)
    double ask_ratio = 0.10;    ///< ask_ms / V(1)
};

/// Convert PolyStrata's cpu_scale in [1.0, 1.5] (from main.cpp:1096) into an estimated resident ratio in [0, 1].
inline double resident_ratio_from_cpu_scale(float cpu_scale, bool all_cached) noexcept {
    if (all_cached) return 1.0;
    if (!std::isfinite(cpu_scale) || cpu_scale <= 1.0f) return 0.85;
    const double clamped = std::clamp(static_cast<double>(cpu_scale), 1.0, 1.5);
    const double frac = (clamped - 1.0) / 0.5;
    const double spill = 0.15 + 0.65 * frac;  // [0.15, 0.80]
    return std::clamp(1.0 - spill, 0.0, 1.0);
}

/// Smooth physical prior mapping resident expert fraction r in [0, 1] to (slope_ratio, ask_ratio).
/// Calibrated against partial-cache offload (r in [0.17, 0.23] -> slope ~0.134..0.148, ask ~0.10)
/// and full-VRAM residency (r = 1.0 -> slope ~0.055, ask ~0.14).
inline CostPrior derive_cost_prior(const PolicyConfig& cfg, double resident_ratio) noexcept {
    const double r = std::isfinite(resident_ratio) ? std::clamp(resident_ratio, 0.0, 1.0) : 0.20;
    const double miss = 1.0 - r;
    const double default_slope = 0.055 + 0.135 * miss * miss;
    const double default_ask = 0.09 + 0.05 * r;
    CostPrior prior{};
    prior.slope_ratio = (cfg.slope_override >= 0.0 && std::isfinite(cfg.slope_override))
                            ? std::clamp(cfg.slope_override, 0.02, 0.85)
                            : std::clamp(default_slope, cfg.min_slope_ratio, cfg.max_slope_ratio);
    prior.ask_ratio = (cfg.ask_override >= 0.0 && std::isfinite(cfg.ask_override))
                          ? std::clamp(cfg.ask_override, 0.0, 0.80)
                          : std::clamp(default_ask, 0.0, 0.80);
    return prior;
}

/// Streaming warmup predicate for partial-cache CUDA/offload engines:
/// Treats only the initial `warmup_steps` decode steps OR heavy cold-swap storms
/// (`swaps_now - swaps0 >= heavy_swap_burst`) as transient warmup, so steady-state
/// per-step expert swaps do not permanently discard verify/draft latency samples.
inline bool is_streaming_warmup(const PolicyConfig& cfg, std::int64_t decode_step,
                                std::int64_t swaps_now, std::int64_t swaps0) noexcept {
    if (decode_step <= static_cast<std::int64_t>(cfg.warmup_steps)) return true;
    const std::int64_t delta = swaps_now > swaps0 ? (swaps_now - swaps0) : 0;
    return delta >= static_cast<std::int64_t>(cfg.heavy_swap_burst);
}

/// Output of window width selection (strictly lossless: only selects draft count k in [0, avail]).
struct WindowDecision {
    int drafts = 0;                ///< Selected drafts k in [0, avail].
    int width = 1;                 ///< Verify window width t = 1 + drafts in [1, 1 + avail].
    double expected_tokens = 1.0;  ///< Expected committed tokens E[committed | k].
    double expected_ms = 1.0;      ///< Estimated effective round cost (including capture amortization).
    double expected_rate = 1.0;    ///< Expected tokens / ms (or normalized rate in fixed mode).
};

/// Completed decode round telemetry fed back after target verification finishes.
struct RoundOutcome {
    int width = 1;           ///< Verified window width t in [1, kMaxWidth].
    int committed = 1;       ///< Committed tokens written in this round (>= 1).
    double total_ms = 0.0;   ///< Wall-clock round time (draft + verify + commit) in ms.
    double ask_ms = 0.0;     ///< Explicit draft time spent in this round in ms.
    bool asked = false;      ///< Whether the drafter ran in this round.
    bool recorded = false;   ///< Whether the backend recorded a CUDA graph in this round.
    bool fused = false;      ///< Whether next round's draft was fused inside this verify pass.
    bool warmup = false;     ///< Whether this round suffered cold-swap warmup churn.
};

/// Read-only diagnostic snapshot for verification and telemetry.
struct RuntimeSnapshot {
    PolicyMode mode = PolicyMode::Off;
    bool live_timing = false;
    double resident_ratio = 0.20;
    double base_verify_ms = 1.0;
    double slope_ms = 0.14;
    double ask_ms = 0.10;
    double capture_ms = 30.0;
    std::uint32_t warm_width_mask = 0;
    int verify_samples = 0;
    bool gate_pays = true;
};

}  // namespace moe_turbo::speculation
