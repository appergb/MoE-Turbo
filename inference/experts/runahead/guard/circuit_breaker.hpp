#pragma once

#include "../domain/types.hpp"

#include <algorithm>
#include <cstdint>

namespace moe_turbo::runahead {

/// Adaptive budget decision emitted by the circuit breaker for the next layer gap.
struct BreakerBudget {
    bool allow = false;
    bool is_probe = false;
    uint8_t max_candidates = 0;
    uint32_t layer_budget_bytes = 0;
    uint32_t expert_budget_bytes = 0;
};

/// 3-state circuit breaker (Closed -> Open -> HalfOpen) with soft throttling and
/// exponential cooldown backoff. Protects DDR5 bandwidth and laptop TDP whenever
/// workload routing becomes too high-entropy for speculative next-layer prefetch.
class CircuitBreaker {
public:
    CircuitBreaker() noexcept = default;

    void reset(const Config& cfg) noexcept {
        state_ = BreakerState::closed;
        win_hits_ = 0;
        win_total_ = 0;
        total_resolved_ = 0;
        bad_windows_ = 0;
        cur_cooldown_ = cfg.breaker_cooldown_layers;
        cooldown_left_ = 0;
        probe_hits_ = 0;
        probe_total_ = 0;
        ewma_hit_pct_q8_ = 60u << 8;  // Neutral optimistic prior during initial window.
    }

    BreakerState state() const noexcept { return state_; }
    uint16_t cooldown_left() const noexcept { return cooldown_left_; }

    /// Advance one layer tick (drives Open -> HalfOpen transition after cooldown).
    void on_layer_tick(const Config& cfg, Stats& stats) noexcept {
        if (cfg.breaker_min_hit_pct == 0) {
            state_ = BreakerState::closed;
            stats.breaker_state = state_;
            return;
        }
        if (state_ == BreakerState::open) {
            if (cooldown_left_ > 0) --cooldown_left_;
            if (cooldown_left_ == 0) {
                state_ = BreakerState::half_open;
                probe_hits_ = 0;
                probe_total_ = 0;
                ++stats.breaker_probes;
            }
        }
        stats.breaker_state = state_;
    }

    /// Record resolved prediction outcomes (hits out of total issued candidates).
    void observe_outcome(const Config& cfg, uint32_t hits, uint32_t total, Stats& stats) noexcept {
        if (total == 0) return;
        if (hits > total) hits = total;
        total_resolved_ += total;

        const uint32_t sample_pct_q8 = (hits * 100u * 256u) / total;
        ewma_hit_pct_q8_ = (ewma_hit_pct_q8_ * 3u + sample_pct_q8) / 4u;

        if (cfg.breaker_min_hit_pct == 0) {
            state_ = BreakerState::closed;
            stats.breaker_state = state_;
            return;
        }

        if (state_ == BreakerState::half_open) {
            probe_hits_ += hits;
            probe_total_ += total;
            if (probe_total_ >= cfg.breaker_probe_candidates) {
                if (probe_hits_ * 100u >= static_cast<uint32_t>(cfg.breaker_min_hit_pct) * probe_total_) {
                    state_ = BreakerState::closed;
                    bad_windows_ = 0;
                    win_hits_ = 0;
                    win_total_ = 0;
                    cur_cooldown_ = cfg.breaker_cooldown_layers;
                    ewma_hit_pct_q8_ = (probe_hits_ * 100u * 256u) / probe_total_;
                    ++stats.breaker_recoveries;
                } else {
                    const uint32_t doubled = static_cast<uint32_t>(cur_cooldown_) * 2u;
                    cur_cooldown_ = static_cast<uint16_t>(
                        (std::min<uint32_t>)(doubled, static_cast<uint32_t>(cfg.breaker_max_cooldown_layers)));
                    trip_open(stats);
                }
            }
            stats.breaker_state = state_;
            return;
        }

        if (state_ == BreakerState::closed) {
            win_hits_ += hits;
            win_total_ += total;
            if (win_total_ >= cfg.breaker_window) {
                const uint32_t min_pct = static_cast<uint32_t>(cfg.breaker_min_hit_pct);
                const uint32_t severe_pct = min_pct / 2u;
                const uint32_t lhs = win_hits_ * 100u;
                if (lhs < severe_pct * win_total_) {
                    // Catastrophic waste window trips immediately.
                    trip_open(stats);
                } else if (lhs < min_pct * win_total_) {
                    ++bad_windows_;
                    if (bad_windows_ >= cfg.breaker_max_bad_windows) {
                        trip_open(stats);
                    }
                } else {
                    bad_windows_ = 0;
                    if (cur_cooldown_ > cfg.breaker_cooldown_layers) {
                        cur_cooldown_ = cfg.breaker_cooldown_layers;
                    }
                }
                win_hits_ = 0;
                win_total_ = 0;
            }
        }
        stats.breaker_state = state_;
    }

    /// Compute the active budget scale for the next layer gap.
    BreakerBudget budget(const Config& cfg) const noexcept {
        BreakerBudget b{};
        if (!cfg.next_enabled()) return b;

        if (cfg.breaker_min_hit_pct == 0) {
            b.allow = true;
            b.max_candidates = cfg.max_candidates;
            b.layer_budget_bytes = cfg.layer_budget_bytes;
            b.expert_budget_bytes = cfg.expert_budget_bytes;
            return b;
        }

        if (state_ == BreakerState::open) {
            b.allow = false;
            return b;
        }

        if (state_ == BreakerState::half_open) {
            b.allow = true;
            b.is_probe = true;
            b.max_candidates = 1;
            const uint32_t probe_bytes = (std::max<uint32_t>)(64u * 1024u, cfg.layer_budget_bytes / 4u);
            b.layer_budget_bytes = probe_bytes;
            b.expert_budget_bytes = (std::min)(cfg.expert_budget_bytes, probe_bytes);
            return b;
        }

        // Closed state: apply smooth adaptive throttling once an initial window has resolved.
        b.allow = true;
        b.max_candidates = cfg.max_candidates;
        b.layer_budget_bytes = cfg.layer_budget_bytes;
        b.expert_budget_bytes = cfg.expert_budget_bytes;
        if (total_resolved_ >= cfg.breaker_window) {
            const uint32_t ewma_pct = ewma_hit_pct_q8_ >> 8;
            if (ewma_pct < 35u) {
                b.max_candidates = 1;
                b.layer_budget_bytes = (std::max<uint32_t>)(64u * 1024u, cfg.layer_budget_bytes / 4u);
                b.expert_budget_bytes = (std::min)(cfg.expert_budget_bytes, b.layer_budget_bytes);
            } else if (ewma_pct < 55u) {
                b.max_candidates = static_cast<uint8_t>((std::max<int>)(2, static_cast<int>(cfg.max_candidates) / 2));
                if (b.max_candidates > cfg.max_candidates) b.max_candidates = cfg.max_candidates;
                b.layer_budget_bytes = (std::max<uint32_t>)(128u * 1024u, cfg.layer_budget_bytes / 2u);
                b.expert_budget_bytes = (std::min)(cfg.expert_budget_bytes, b.layer_budget_bytes);
            }
        }
        return b;
    }

private:
    void trip_open(Stats& stats) noexcept {
        state_ = BreakerState::open;
        cooldown_left_ = cur_cooldown_ > 0 ? cur_cooldown_ : 1u;
        bad_windows_ = 0;
        win_hits_ = 0;
        win_total_ = 0;
        ++stats.breaker_trips;
    }

    BreakerState state_ = BreakerState::closed;
    uint32_t win_hits_ = 0;
    uint32_t win_total_ = 0;
    uint64_t total_resolved_ = 0;
    uint8_t bad_windows_ = 0;
    uint16_t cur_cooldown_ = 80;
    uint16_t cooldown_left_ = 0;
    uint32_t probe_hits_ = 0;
    uint32_t probe_total_ = 0;
    uint32_t ewma_hit_pct_q8_ = 60u << 8;
};

}  // namespace moe_turbo::runahead
