#pragma once

#include "../domain/ports.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace moe_turbo::speculation {

/// Renewal-reward speculation gate with safe fallback and bounded recovery probes.
///
/// Compares speculated throughput (tokens / ms) against un-speculated AR throughput (1 / V(1)).
/// Seeds the AR baseline from the fitted verify model V(1) when speculation is clearly winning
/// (>= +10% over 1 / V(1)), avoiding wasteful forced AR probes on short generations while still
/// falling back promptly if acceptance collapses or drafting becomes unprofitable.
class RenewalSpeculationGate final : public ISpeculationGate {
public:
    static constexpr int kSeedAfterSpecRounds = 16;
    static constexpr double kSeedWinMargin = 1.10;
    static constexpr double kStayOnRatio = 0.92;
    static constexpr double kTurnBackOnRatio = 0.98;
    static constexpr double kStrongLeadRatio = 1.15;

    explicit RenewalSpeculationGate(bool enabled = true) noexcept : enabled_(enabled) {}

    void set_enabled(bool enabled) noexcept { enabled_ = enabled; }
    bool enabled() const noexcept { return enabled_; }

    void reset() noexcept {
        tokens_[0] = tokens_[1] = 0.0;
        ms_[0] = ms_[1] = 0.0;
        seen_[0] = seen_[1] = 0;
        rounds_ = 0;
        pays_ = true;
    }

    void soft_reset_for_request() noexcept {
        if (pays_ && seen_[1] > 0) {
            rounds_ = 0;
        } else {
            reset();
        }
    }

    bool should_ask(bool live_timing, double est_v1_ms, double est_ask_ms) noexcept override {
        ++rounds_;
        if (!enabled_ || !live_timing) return true;

        // Seed AR baseline from fitted V(1) if fast block drafter is already clearly ahead.
        if (seen_[0] == 0 && seen_[1] >= kSeedAfterSpecRounds && est_v1_ms > 0.1 && est_ask_ms >= 0.0 &&
            est_ask_ms < 0.35 * est_v1_ms && tokens_[1] > 0.0 && ms_[1] > 0.0 &&
            tokens_[1] * est_v1_ms >= kSeedWinMargin * ms_[1]) {
            seen_[0] = 2;
            tokens_[0] = 2.0;
            ms_[0] = 2.0 * est_v1_ms;
        }

        if (seen_[1] < kSeedAfterSpecRounds) return true;
        if (seen_[0] < 2) return false;

        const double with_rate_num = tokens_[1] * ms_[0];
        const double without_rate_num = tokens_[0] * ms_[1];
        pays_ = pays_ ? (with_rate_num >= kStayOnRatio * without_rate_num)
                      : (with_rate_num >= kTurnBackOnRatio * without_rate_num);

        // Bounded periodic probe: when off, check every 8th round so recovery is fast;
        // when strongly winning, probe AR only every 128th round (< 0.5% cost).
        const std::int64_t period = !pays_ ? 8 : (with_rate_num > kStrongLeadRatio * without_rate_num ? 128 : 32);
        return (rounds_ % period == 0) ? !pays_ : pays_;
    }

    void observe(bool asked, int committed, double round_ms) noexcept override {
        if (!enabled_ || committed <= 0 || !std::isfinite(round_ms) || round_ms <= 0.0) return;
        const int idx = asked ? 1 : 0;
        if (++seen_[idx] <= 4 && asked) return;  // Ignore first 4 cold calibration rounds.
        const double keep = (asked == pays_) ? 0.95 : 0.72;
        tokens_[idx] = tokens_[idx] * keep + static_cast<double>(committed);
        ms_[idx] = ms_[idx] * keep + round_ms;
    }

    bool pays() const noexcept override { return pays_; }
    int seen(bool asked) const noexcept { return seen_[asked ? 1 : 0]; }

private:
    bool enabled_ = true;
    double tokens_[2] = {};
    double ms_[2] = {};
    int seen_[2] = {};
    std::int64_t rounds_ = 0;
    bool pays_ = true;
};

}  // namespace moe_turbo::speculation
