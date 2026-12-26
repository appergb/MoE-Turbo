#pragma once

#include "../domain/ports.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace moe_turbo::speculation {

/// Tracks which verify window widths have already been captured as CUDA graphs on the loaded
/// engine and applies a bounded amortized capture hurdle to unrecorded widths so cold/short
/// requests do not waste VRAM and capture latency on marginally different widths.
class GraphCaptureTracker final : public IGraphCaptureTracker {
public:
    static constexpr double kMinCaptureMs = 2.0;
    static constexpr double kMaxCaptureMs = 250.0;

    void configure(double initial_capture_ms, int horizon_rounds, bool live_timing) noexcept {
        if (std::isfinite(initial_capture_ms) && initial_capture_ms >= 0.0) {
            if (capture_count_ == 0) {
                capture_ms_ = std::clamp(initial_capture_ms, 0.0, kMaxCaptureMs);
            }
        }
        horizon_ = std::clamp(horizon_rounds, 0, 500);
        live_timing_ = live_timing;
    }

    void observe_round(int t, double observed_ms, double expected_ms, bool recorded,
                       bool has_live_baseline) noexcept {
        if (t >= 1 && t <= kMaxWidth) {
            warm_mask_ |= (1u << t);
        }
        if (live_timing_ && has_live_baseline && recorded && std::isfinite(observed_ms) &&
            std::isfinite(expected_ms) && observed_ms > expected_ms) {
            const double excess = std::clamp(observed_ms - expected_ms, kMinCaptureMs, kMaxCaptureMs);
            capture_ms_ = (capture_count_ == 0) ? excess : (0.70 * capture_ms_ + 0.30 * excess);
            ++capture_count_;
        }
    }

    bool is_warm(int t) const noexcept override {
        return t >= 1 && t <= kMaxWidth && ((warm_mask_ >> t) & 1u) != 0u;
    }

    double amortized_penalty_ms(int t, double base_verify_ms) const noexcept override {
        if (horizon_ <= 0 || capture_ms_ <= 0.0) return 0.0;
        if (warm_mask_ == 0u || is_warm(t)) return 0.0;
        if (live_timing_ && base_verify_ms > 1.5) {
            return capture_ms_ / static_cast<double>(horizon_);
        }
        // Normalized unit mode (fixed_costs): scale capture penalty relative to a ~20 ms base step.
        const double normalized_capture = std::clamp(capture_ms_ / 20.0, 0.10, 4.0);
        return (normalized_capture * (std::max)(1e-3, base_verify_ms)) / static_cast<double>(horizon_);
    }

    std::uint32_t warm_mask() const noexcept override { return warm_mask_; }
    double estimated_capture_ms() const noexcept override { return capture_ms_; }

private:
    std::uint32_t warm_mask_ = 0;
    double capture_ms_ = 30.0;
    int capture_count_ = 0;
    int horizon_ = 48;
    bool live_timing_ = false;
};

}  // namespace moe_turbo::speculation
