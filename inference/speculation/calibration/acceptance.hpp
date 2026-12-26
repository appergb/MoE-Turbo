#pragma once

#include "../domain/ports.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace moe_turbo::speculation {

/// Online per-position Empirical-Bayes acceptance calibrator.
/// Uses right-censored updates (only positions actually verified up to and including the first
/// rejection) and shrinks sparse tail positions toward the global drafter calibration ratio.
/// Strictly deterministic: depends only on draft probabilities and accept/reject outcomes.
class EmpiricalBayesCalibrator final : public IAcceptanceCalibrator {
public:
    static constexpr double kDecay = 0.95;
    static constexpr double kPriorWeight = 3.0;
    static constexpr double kGlobalMin = 0.45;
    static constexpr double kGlobalMax = 1.30;
    static constexpr double kPosMin = 0.40;
    static constexpr double kPosMax = 1.35;
    static constexpr double kMaxProb = 0.995;

    explicit EmpiricalBayesCalibrator(bool enabled = true) noexcept : enabled_(enabled) {}

    void set_enabled(bool enabled) noexcept { enabled_ = enabled; }
    bool enabled() const noexcept { return enabled_; }

    void reset() noexcept {
        pred_sum_.fill(0.0);
        acc_sum_.fill(0.0);
    }

    /// Update calibration from verified drafts `probs[0..n_probs-1]` where `sent` drafts were
    /// submitted to verification and `right` prefix drafts were accepted.
    void observe(const float* probs, int n_probs, int sent, int right) noexcept {
        if (!enabled_ || !probs || n_probs <= 0 || sent <= 0) return;
        const int clamped_right = std::clamp(right, 0, sent);
        const int tested = (std::min)({sent, n_probs, clamped_right + 1, kMaxDrafts});
        for (int i = 0; i < tested; ++i) {
            const float raw = probs[i];
            const double q = (std::isfinite(raw) && raw > 0.0f)
                                 ? std::clamp(static_cast<double>(raw), 0.01, 0.999)
                                 : 0.01;
            const double y = (i < clamped_right) ? 1.0 : 0.0;
            pred_sum_[static_cast<std::size_t>(i)] = pred_sum_[static_cast<std::size_t>(i)] * kDecay + q;
            acc_sum_[static_cast<std::size_t>(i)] = acc_sum_[static_cast<std::size_t>(i)] * kDecay + y;
        }
    }

    double multiplier(int depth) const noexcept override {
        if (!enabled_) return 1.0;
        const int idx = std::clamp(depth, 0, kMaxDrafts - 1);
        double tot_acc = 0.0;
        double tot_pred = 0.0;
        for (int j = 0; j < kMaxDrafts; ++j) {
            tot_acc += acc_sum_[static_cast<std::size_t>(j)];
            tot_pred += pred_sum_[static_cast<std::size_t>(j)];
        }
        const double g_cal =
            std::clamp((tot_acc + kPriorWeight) / (tot_pred + kPriorWeight), kGlobalMin, kGlobalMax);
        const double num = acc_sum_[static_cast<std::size_t>(idx)] + kPriorWeight * g_cal;
        const double den = pred_sum_[static_cast<std::size_t>(idx)] + kPriorWeight;
        return std::clamp(num / den, kPosMin, kPosMax);
    }

    double calibrated_prob(int depth, float raw_prob) const noexcept override {
        if (!std::isfinite(raw_prob) || raw_prob <= 0.0f) return 0.0;
        const double p = std::clamp(static_cast<double>(raw_prob), 0.0, 1.0);
        return std::clamp(p * multiplier(depth), 0.0, kMaxProb);
    }

private:
    bool enabled_ = true;
    std::array<double, kMaxDrafts> pred_sum_{};
    std::array<double, kMaxDrafts> acc_sum_{};
};

}  // namespace moe_turbo::speculation
