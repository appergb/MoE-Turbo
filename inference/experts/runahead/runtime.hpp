#pragma once

#include "adapters/env_config.hpp"
#include "domain/ports.hpp"
#include "domain/types.hpp"
#include "execution/channel.hpp"
#include "execution/same_layer.hpp"
#include "guard/circuit_breaker.hpp"
#include "guard/validator.hpp"
#include "predictor/multi_row_history.hpp"

#include <array>
#include <cstdio>
#include <cstdint>

namespace moe_turbo::runahead {

/// Single Composition Root wiring `MultiRowHistory`, `CircuitBreaker`, `PlanValidator`,
/// and conserved telemetry for the Bell cold-expert runahead slice.
///
/// Design invariants:
///   - Default OFF (`MOE_TURBO_COLD_RUNAHEAD=1` or mode string opts in).
///   - Zero dynamic allocation after construction (value-semantic fixed-capacity tables).
///   - Strictly advisory: never mutates expert residency, routing, or FP32 outputs.
///   - Exact accounting conservation: `issued == hit + waste + pending` always,
///     and `issued == hit + waste` at every step/sequence boundary.
class ColdRunaheadRuntime {
public:
    ColdRunaheadRuntime() noexcept : ColdRunaheadRuntime(active_config()) {}
    explicit ColdRunaheadRuntime(const Config& cfg) noexcept : cfg_(cfg) {
        breaker_.reset(cfg_);
        stats_.breaker_state = breaker_.state();
    }

    const Config& config() const noexcept { return cfg_; }
    bool active() const noexcept { return cfg_.active(); }
    bool next_layer_active() const noexcept { return cfg_.next_enabled(); }
    bool same_layer_active() const noexcept { return cfg_.same_enabled(); }
    bool trace_enabled() const noexcept { return cfg_.active() && cfg_.trace; }

    void init_same_layer_context(SameLayerContext& ctx) const noexcept {
        ctx.configure(cfg_);
    }

    /// Reset sequence-scoped predictor history and flush any unresolved predictions
    /// (preserves lifetime observability counters for multi-turn/session reporting).
    void reset_sequence() noexcept {
        flush_pending_as_waste();
        last_observed_layer_ = -1;
        history_.reset();
        validator_.reset();
    }

    /// Reset all state including cumulative statistics (intended for offline tests).
    void reset_all() noexcept {
        pending_layer_ = -1;
        pending_count_ = 0;
        last_observed_layer_ = -1;
        history_.reset();
        validator_.reset();
        stats_ = {};
        breaker_.reset(cfg_);
        stats_.breaker_state = breaker_.state();
    }

    /// Observe actual cold misses for `layer`, score prior predictions, update
    /// multi-row history & circuit breaker, and build a validated next-layer plan.
    template <BackingResolver Resolver>
    void observe_and_plan(int layer, int n_layers, const int32_t* cold_ids, int n_cold,
                          const Resolver& resolver, const MappedRange* views, std::size_t n_views,
                          Plan& out_plan) noexcept {
        out_plan.clear();
        if (!cfg_.active() || layer < 0 || layer >= n_layers || layer >= kMaxLayers) return;

        // 1. Score any pending prediction from an earlier layer (preserve pending on split-bell chunk 2).
        const bool same_layer_chunk = (layer == last_observed_layer_);
        if (!same_layer_chunk) {
            resolve_pending(layer, cold_ids, n_cold);
        }
        last_observed_layer_ = layer;

        // 2. Always update multi-row history (even while breaker is Open so recovery is warm).
        std::array<RankedCandidate, kMaxRanked> ranked{};
        const int n_ranked = history_.observe_and_rank(
            layer, n_layers, cold_ids, n_cold, cfg_.min_confidence, ranked);

        if (same_layer_chunk && pending_layer_ == layer + 1) return;

        // 3. Advance circuit breaker tick for this layer.
        breaker_.on_layer_tick(cfg_, stats_);

        // 4. Plan validated next-layer candidates if enabled and permitted by breaker.
        if (!cfg_.next_enabled() || layer + 1 >= n_layers || layer + 1 >= kMaxLayers) return;

        const BreakerBudget b = breaker_.budget(cfg_);
        if (!b.allow) {
            ++stats_.plans_skipped_breaker;
            return;
        }
        if (n_ranked <= 0) return;

        validator_.build(layer + 1, n_layers, history_.step_epoch(), ranked, n_ranked,
                         cfg_, b, resolver, views, n_views, stats_, out_plan);
    }

    /// Record whether `Workers::publish_runahead(plan)` accepted the plan.
    /// Must be called after `observe_and_plan()` when `!plan.empty()`.
    void record_publish_result(const Plan& plan, bool published) noexcept {
        if (plan.empty()) return;
        if (!published) {
            ++stats_.plans_skipped_busy;
            return;
        }
        ++stats_.plans_published;
        pending_layer_ = plan.target_layer;
        pending_count_ = plan.n_candidates;
        for (uint8_t i = 0; i < plan.n_candidates; ++i) {
            pending_candidates_[static_cast<std::size_t>(i)] = plan.candidates[static_cast<std::size_t>(i)];
        }
        stats_.issued += plan.n_candidates;
        stats_.pending = pending_count_;
    }

    /// Flush any still-pending prediction at the end of a decode step (e.g., when
    /// the predicted next layer achieved 100% VRAM hits and never rang the bell).
    void flush_pending_as_waste() noexcept {
        if (pending_layer_ < 0 || pending_count_ == 0) return;
        const uint32_t missed = static_cast<uint32_t>(pending_count_);
        stats_.waste += missed;
        pending_layer_ = -1;
        pending_count_ = 0;
        stats_.pending = 0;
        breaker_.observe_outcome(cfg_, 0u, missed, stats_);
    }

    void absorb_worker_telemetry(uint64_t next_bytes, uint64_t preemptions) noexcept {
        stats_.next_read_bytes += next_bytes;
        stats_.read_bytes = stats_.next_read_bytes + stats_.same_read_bytes;
        stats_.preemptions += preemptions;
    }

    void record_same_layer_telemetry(uint64_t same_bytes, uint64_t hints) noexcept {
        stats_.same_read_bytes += same_bytes;
        stats_.read_bytes = stats_.next_read_bytes + stats_.same_read_bytes;
        stats_.same_layer_hints += hints;
    }

    const Stats& stats() const noexcept { return stats_; }

    void emit_trace_summary(FILE* out = stderr) const noexcept {
        if (!out) return;
        const Stats& s = stats_;
        const char* st_name = s.breaker_state == BreakerState::closed
                                  ? "closed"
                                  : (s.breaker_state == BreakerState::open ? "open" : "half_open");
        std::fprintf(
            out,
            "moe-turbo: cold-runahead: issued=%llu hit=%llu waste=%llu pending=%llu hit_pct=%.1f%% "
            "read_bytes=%llu (next=%llu same=%llu) plans=%llu skipped_breaker=%llu skipped_busy=%llu "
            "skipped_hot=%llu skipped_invalid=%llu skipped_dedup=%llu preempt=%llu "
            "breaker=%s trips=%llu probes=%llu recov=%llu\n",
            static_cast<unsigned long long>(s.issued),
            static_cast<unsigned long long>(s.hit),
            static_cast<unsigned long long>(s.waste),
            static_cast<unsigned long long>(s.pending),
            100.0 * s.hit_rate(),
            static_cast<unsigned long long>(s.read_bytes),
            static_cast<unsigned long long>(s.next_read_bytes),
            static_cast<unsigned long long>(s.same_read_bytes),
            static_cast<unsigned long long>(s.plans_published),
            static_cast<unsigned long long>(s.plans_skipped_breaker),
            static_cast<unsigned long long>(s.plans_skipped_busy),
            static_cast<unsigned long long>(s.skipped_hot),
            static_cast<unsigned long long>(s.skipped_invalid),
            static_cast<unsigned long long>(s.skipped_dedup),
            static_cast<unsigned long long>(s.preemptions),
            st_name,
            static_cast<unsigned long long>(s.breaker_trips),
            static_cast<unsigned long long>(s.breaker_probes),
            static_cast<unsigned long long>(s.breaker_recoveries));
    }

private:
    void resolve_pending(int actual_layer, const int32_t* cold_ids, int n_cold) noexcept {
        if (pending_layer_ < 0 || pending_count_ == 0) return;

        uint32_t hits = 0;
        const uint32_t total = static_cast<uint32_t>(pending_count_);
        if (pending_layer_ == actual_layer && cold_ids && n_cold > 0) {
            std::array<uint8_t, kMaxExperts> present{};
            for (int i = 0; i < n_cold; ++i) {
                const int32_t id = cold_ids[i];
                if (id >= 0 && id < kMaxExperts) present[static_cast<std::size_t>(id)] = 1u;
            }
            for (uint8_t i = 0; i < pending_count_; ++i) {
                const int16_t cand = pending_candidates_[static_cast<std::size_t>(i)];
                if (cand >= 0 && cand < kMaxExperts && present[static_cast<std::size_t>(cand)]) ++hits;
            }
        }
        const uint32_t misses = total - hits;
        stats_.hit += hits;
        stats_.waste += misses;
        pending_layer_ = -1;
        pending_count_ = 0;
        stats_.pending = 0;
        breaker_.observe_outcome(cfg_, hits, total, stats_);
    }

    Config cfg_{};
    MultiRowHistory history_{};
    CircuitBreaker breaker_{};
    PlanValidator validator_{};
    Stats stats_{};

    int32_t pending_layer_ = -1;
    int32_t last_observed_layer_ = -1;
    uint8_t pending_count_ = 0;
    std::array<int16_t, kMaxCandidates> pending_candidates_{};
};

}  // namespace moe_turbo::runahead
