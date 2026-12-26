#pragma once

#include "../domain/ports.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace moe_turbo::speculation {

/// Coupled Bayesian Affine RLS + bounded monotonic per-width residual verify cost model.
///
/// Models main-model verification time V(t) for window widths t in [1, kMaxWidth] as:
///     V(t) = a + b * (t - 1) + r_t
/// where (a, b) are fitted jointly via exponentially-weighted ridge regression (forgetting
/// factor lambda = 0.94, strictly positive definite det >= tau_a * tau_b = 9.0) anchored to
/// a resident-expert-ratio prior, and r_t captures bounded per-width non-linearities while
/// strictly enforcing monotonicity V(t) >= V(t-1) + 0.01 * a.
///
/// Also maintains outlier-clamped EMAs for standalone DFlash2 draft cost (ask_ms) and exposed
/// fused prefetch wait time, with transactional rollback on disturbed (recorded / warmup) rounds.
class OnlineVerifyCostModel final : public IVerifyCostModel {
public:
    static constexpr double kForgetting = 0.94;
    static constexpr double kPriorTauA = 1.5;
    static constexpr double kPriorTauB = 6.0;
    static constexpr double kResidualDecay = 0.90;
    static constexpr double kResidualPriorW = 4.0;
    static constexpr std::int64_t kResidualFreshRounds = 64;

    void configure(const PolicyConfig& cfg, double resident_ratio, double one_hint,
                   bool live_timing) noexcept {
        cfg_ = cfg;
        resident_ratio_ = std::clamp(resident_ratio, 0.0, 1.0);
        prior_ = derive_cost_prior(cfg_, resident_ratio_);
        live_timing_ = live_timing;
        if (std::isfinite(one_hint) && one_hint > 0.0) {
            one_hint_ = one_hint;
        }
        if (!live_timing_ || n_obs_ == 0) {
            a_ = (live_timing_ && one_hint_ > 0.0) ? one_hint_ : 1.0;
            b_ = prior_.slope_ratio * a_;
            a_anchor_ = a_;
        }
    }

    void begin_round(std::int64_t round_idx) noexcept {
        round_ = round_idx;
        prev_ask_ms_ = ask_ms_;
        prev_ask_at_ = ask_at_;
        prev_pref_ms_ = pref_wait_ms_;
        prev_pref_at_ = pref_at_;
    }

    void rollback_disturbed_round() noexcept {
        ask_ms_ = prev_ask_ms_;
        ask_at_ = prev_ask_at_;
        pref_wait_ms_ = prev_pref_ms_;
        pref_at_ = prev_pref_at_;
    }

    void observe_ask(double ask_ms) noexcept {
        if (!live_timing_) return;
        if (std::isfinite(ask_ms) && ask_ms > 0.0) {
            if (ask_fresh(ask_at_) && ask_ms_ > 0.0) {
                const double capped = (std::min)(ask_ms, 2.0 * ask_ms_);
                ask_ms_ += 0.15 * (capped - ask_ms_);
            } else {
                ask_ms_ = ask_ms;
            }
            ask_at_ = round_;
        } else if (ask_ms == 0.0 && ask_at_ > 0) {
            ask_at_ = round_;
        }
    }

    void observe_fused_wait(double wait_ms) noexcept {
        if (!live_timing_ || !std::isfinite(wait_ms)) return;
        const double w = (std::max)(0.0, wait_ms);
        if (ask_fresh(pref_at_)) {
            const double cap = (std::max)(2.0 * pref_wait_ms_, 4.0);
            pref_wait_ms_ += 0.15 * ((std::min)(w, cap) - pref_wait_ms_);
        } else {
            pref_wait_ms_ = w;
        }
        pref_at_ = round_;
    }

    /// Observe a clean (non-recorded, non-warmup) round's verify latency (ms) at width t.
    /// Returns the bounded, outlier-clamped verify latency used in the update.
    double observe_verify(int t, double verify_ms) noexcept {
        if (!live_timing_ || !std::isfinite(verify_ms) || verify_ms <= 0.05) {
            return (std::max)(0.0, std::isfinite(verify_ms) ? verify_ms : 0.0);
        }
        t = std::clamp(t, 1, kMaxWidth);
        const double x = static_cast<double>(t - 1);

        if (n_obs_ == 0) {
            // Invert the resident-aware prior at width t so V(1) and slope are well-scaled from round 1
            // even when t == 1 is never executed.
            const double scale = 1.0 + prior_.slope_ratio * x;
            a_ = (std::max)(0.1, verify_ms / scale);
            b_ = std::clamp(prior_.slope_ratio * a_, cfg_.min_slope_ratio * a_, cfg_.max_slope_ratio * a_);
            a_anchor_ = a_;
            s00_ = 1.0;
            s01_ = x;
            s11_ = x * x;
            s0y_ = verify_ms;
            s1y_ = x * verify_ms;
            n_obs_ = 1;
            res_last_[static_cast<std::size_t>(t)] = round_;
            high_streak_ = 0;
            return verify_ms;
        }

        const double pred = predict_verify_ms(t);
        double weight = 1.0;
        if (verify_ms > 2.2 * pred) {
            ++high_streak_;
            if (high_streak_ < 2) {
                weight = 0.25;  // Attenuate isolated OS/swap spike; adapt fully if sustained >= 2 rounds.
            }
        } else {
            high_streak_ = 0;
        }

        const double clamped_v = std::clamp(verify_ms, 0.45 * pred, 2.0 * pred);

        s00_ = s00_ * kForgetting + weight;
        s01_ = s01_ * kForgetting + weight * x;
        s11_ = s11_ * kForgetting + weight * x * x;
        s0y_ = s0y_ * kForgetting + weight * clamped_v;
        s1y_ = s1y_ * kForgetting + weight * x * clamped_v;

        const double b_ref = prior_.slope_ratio * a_anchor_;
        const double mat_a = s00_ + kPriorTauA;
        const double mat_b = s01_;
        const double mat_d = s11_ + kPriorTauB;
        const double rhs0 = s0y_ + kPriorTauA * a_anchor_;
        const double rhs1 = s1y_ + kPriorTauB * b_ref;
        const double det = mat_a * mat_d - mat_b * mat_b;  // Guaranteed >= kPriorTauA * kPriorTauB = 9.0.

        const double a_raw = (mat_d * rhs0 - mat_b * rhs1) / det;
        const double b_raw = (mat_a * rhs1 - mat_b * rhs0) / det;

        a_ = (std::max)(0.1, a_raw);
        b_ = std::clamp(b_raw, cfg_.min_slope_ratio * a_, cfg_.max_slope_ratio * a_);
        // Gently track global level shifts (context growth / thermal drift) without chasing single-round noise.
        a_anchor_ += 0.05 * (a_ - a_anchor_);

        const double affine_pred = a_ + b_ * x;
        const double residual = clamped_v - affine_pred;
        const std::size_t idx = static_cast<std::size_t>(t);
        res_sum_[idx] = res_sum_[idx] * kResidualDecay + weight * residual;
        res_w_[idx] = res_w_[idx] * kResidualDecay + weight;
        res_last_[idx] = round_;
        ++n_obs_;

        return clamped_v;
    }

    void soft_reset_for_request() noexcept {
        // Preserve learned hardware latency curve (a_, b_, RLS statistics, ask_ms_),
        // only re-basing round timestamps so freshness checks remain valid on the next request.
        round_ = (n_obs_ > 0 || ask_at_ > 0 || pref_at_ > 0) ? 1 : 0;
        if (ask_at_ > 0) ask_at_ = 1;
        if (pref_at_ > 0) pref_at_ = 1;
        for (int t = 1; t <= kMaxWidth; ++t) {
            if (res_last_[static_cast<std::size_t>(t)] > 0) {
                res_last_[static_cast<std::size_t>(t)] = 1;
            }
        }
        prev_ask_ms_ = ask_ms_;
        prev_ask_at_ = ask_at_;
        prev_pref_ms_ = pref_wait_ms_;
        prev_pref_at_ = pref_at_;
        high_streak_ = 0;
    }

    void predict_verify_curve(int max_t, std::array<double, kMaxWidth + 1>& out_ms) const noexcept override {
        const int lim = std::clamp(max_t, 1, kMaxWidth);
        if (!live_timing_ || n_obs_ == 0) {
            const double base = (live_timing_ && one_hint_ > 0.0) ? one_hint_ : 1.0;
            const double slope = prior_.slope_ratio * base;
            out_ms[0] = 0.0;
            for (int t = 1; t <= lim; ++t) {
                out_ms[static_cast<std::size_t>(t)] = base + slope * static_cast<double>(t - 1);
            }
            return;
        }
        out_ms[0] = 0.0;
        for (int t = 1; t <= lim; ++t) {
            double v = a_ + b_ * static_cast<double>(t - 1);
            const std::size_t idx = static_cast<std::size_t>(t);
            if (res_last_[idx] > 0 && (round_ - res_last_[idx]) <= kResidualFreshRounds && res_w_[idx] > 0.0) {
                const double r = res_sum_[idx] / (res_w_[idx] + kResidualPriorW);
                v += std::clamp(r, -0.15 * a_, 0.25 * a_);
            }
            v = (std::max)(0.1, v);
            if (t > 1) {
                v = (std::max)(v, out_ms[static_cast<std::size_t>(t - 1)] + 0.01 * a_);
            }
            out_ms[idx] = v;
        }
    }

    double predict_verify_ms(int t) const noexcept override {
        t = std::clamp(t, 1, kMaxWidth);
        std::array<double, kMaxWidth + 1> curve{};
        predict_verify_curve(t, curve);
        return curve[static_cast<std::size_t>(t)];
    }

    double ask_overhead_ms(bool prefetched) const noexcept override {
        if (!live_timing_) {
            return prior_.ask_ratio * base_verify_ms();
        }
        if (prefetched && ask_fresh(pref_at_)) {
            return (std::max)(0.2, pref_wait_ms_);
        }
        if (ask_fresh(ask_at_) && ask_ms_ > 0.0) {
            return ask_ms_;
        }
        return prior_.ask_ratio * base_verify_ms();
    }

    bool has_live_measurements() const noexcept override { return live_timing_ && n_obs_ > 0; }
    bool has_measured_ask_ms() const noexcept override {
        return live_timing_ && ask_fresh(ask_at_) && ask_ms_ > 0.0;
    }
    double base_verify_ms() const noexcept override {
        if (!live_timing_ || n_obs_ == 0) {
            return (live_timing_ && one_hint_ > 0.0) ? one_hint_ : 1.0;
        }
        return a_;
    }
    double marginal_slope_ms() const noexcept override {
        if (!live_timing_ || n_obs_ == 0) {
            return prior_.slope_ratio * base_verify_ms();
        }
        return b_;
    }

    int samples() const noexcept { return n_obs_; }
    double resident_ratio() const noexcept { return resident_ratio_; }

private:
    bool ask_fresh(std::int64_t at) const noexcept { return at > 0 && (round_ - at) <= 64; }

    PolicyConfig cfg_{};
    CostPrior prior_{};
    double resident_ratio_ = 0.20;
    double one_hint_ = 1.0;
    bool live_timing_ = false;

    std::int64_t round_ = 0;
    int n_obs_ = 0;
    int high_streak_ = 0;

    // Affine parameters & sufficient statistics.
    double a_ = 1.0;
    double b_ = 0.14;
    double a_anchor_ = 1.0;
    double s00_ = 0.0;
    double s01_ = 0.0;
    double s11_ = 0.0;
    double s0y_ = 0.0;
    double s1y_ = 0.0;

    // Per-width bounded residuals.
    std::array<double, kMaxWidth + 1> res_sum_{};
    std::array<double, kMaxWidth + 1> res_w_{};
    std::array<std::int64_t, kMaxWidth + 1> res_last_{};

    // Drafter latency EMAs with rollback snapshots.
    double ask_ms_ = 0.0;
    double prev_ask_ms_ = 0.0;
    std::int64_t ask_at_ = 0;
    std::int64_t prev_ask_at_ = 0;

    double pref_wait_ms_ = 0.0;
    double prev_pref_ms_ = 0.0;
    std::int64_t pref_at_ = 0;
    std::int64_t prev_pref_at_ = 0;
};

}  // namespace moe_turbo::speculation
