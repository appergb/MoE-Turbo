#pragma once

#include "adapters/env_config.hpp"
#include "compute/scorer.hpp"
#include "compute/weights.hpp"
#include "domain/ports.hpp"
#include "domain/types.hpp"
#include "../runahead/guard/circuit_breaker.hpp"
#include "../runahead/guard/validator.hpp"
#include "../runahead/predictor/multi_row_history.hpp"
#include "predictor/ranker.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>

namespace moe_turbo::lens {

/// Single Composition Root for the next-layer Router Lens candidate generator.
///
/// Wires:
///   - `RouterWeightTable` (load-time packed Q8_32 router weights + optional bias)
///   - `ScoreBackend` (injected ISA backend: AVX-VNNI / AVX2 / Scalar)
///   - `ActivationSnapshot` (zero-allocation pre-ack snapshot of Bell `hx`)
///   - `ColdCandidateRanker` (all-expert competition -> cold-only margin/consensus filter)
///   - `runahead::PlanValidator` + `runahead::CircuitBreaker` (reused verbatim from runahead)
///   - Optional `runahead::MultiRowHistory` fallback ONLY in `hybrid` mode
///
/// Guarantees:
///   - Default OFF (`MOE_TURBO_ROUTER_LENS` unset or `0`): zero RAM, zero hot-path overhead.
///   - Strictly advisory read-only prefetch plans: never modifies routing, weights, precision,
///     CPU/GPU assignment, or computation order.
///   - Zero dynamic allocation during inference; non-blocking & preemptible every 16 experts.
///   - Exact conservation:
///       proposed == proposed_matched + proposed_mismatched + proposed_pending
///       issued   == issued_matched   + issued_mismatched   + issued_pending
///       pending == 0 at every step / reset / unwind / teardown boundary.
///   - Explicit metric discipline: `matched` / `mismatched` track ROUTING MATCH ONLY
///     (candidate executed as cold expert on layer L+1), NOT LLC hardware cache hits.
class RouterLensRuntime {
public:
    RouterLensRuntime() noexcept
        : RouterLensRuntime(active_config(), scalar_backend()) {}

    explicit RouterLensRuntime(const Config& cfg,
                               ScoreBackend backend = scalar_backend()) noexcept
        : cfg_(cfg), ra_cfg_(cfg.to_runahead_config()),
          backend_(backend.valid() ? backend : scalar_backend()) {
        breaker_.reset(ra_cfg_);
        stats_.breaker_state = breaker_.state();
    }

    const Config& config() const noexcept { return cfg_; }
    const ScoreBackend& backend() const noexcept { return backend_; }
    bool active() const noexcept { return cfg_.active(); }
    bool is_diag() const noexcept { return cfg_.is_diag(); }
    bool publishes_plans() const noexcept { return cfg_.publishes_plans(); }
    bool trace_enabled() const noexcept { return cfg_.active() && cfg_.trace; }

    void set_backend(ScoreBackend backend) noexcept {
        if (backend.valid()) backend_ = backend;
    }

    RouterWeightTable& weights() noexcept { return weights_; }
    const RouterWeightTable& weights() const noexcept { return weights_; }
    bool has_layer_weights(int layer) const noexcept { return weights_.has_layer(layer); }

    /// True if `capture_snapshot()` should spend ~0.3–2 us quantizing `hx` before `ack`
    /// for `layer` -> `layer + 1`. Skips quantization when `layer + 1` has no weights or
    /// when the circuit breaker is Open with remaining cooldown > 1.
    bool needs_snapshot(int layer, int n_layers, int rows) const noexcept {
        if (!cfg_.active()) return false;
        if (layer < 0 || layer + 1 >= n_layers || layer + 1 >= kMaxLayers) return false;
        if (rows <= 0 || rows > static_cast<int>(cfg_.max_rows) || rows > kMaxLensRows) return false;
        if (!weights_.has_layer(layer + 1)) return false;
        if (!cfg_.is_diag() && cfg_.breaker_min_hit_pct > 0 &&
            breaker_.state() == moe_turbo::runahead::BreakerState::open &&
            breaker_.cooldown_left() > 1u) {
            return false;
        }
        return true;
    }

    /// Capture & quantize Bell's current-layer hidden state `hx` BEFORE writing `h_bell_->ack`.
    /// Must be called while GPU is still blocked at `bell_add(layer)` so `hx` is immutable.
    /// Zero dynamic allocation; takes < 2 us for 8 rows x 2048 dims.
    void capture_snapshot(int layer, int n_layers, int n_embd, int n_expert, int n_used,
                          int rows, const float* hx) noexcept {
        snap_.clear();
        if (!cfg_.active()) return;
        snap_.layer = layer;
        snap_.n_layers = n_layers;
        snap_.n_embd = n_embd;
        snap_.n_expert = n_expert;
        snap_.n_used = n_used;
        snap_.rows = rows;

        if (layer < 0 || n_layers <= 0 || n_layers > kMaxLayers ||
            n_expert <= 0 || n_expert > kMaxExperts || n_used <= 0 ||
            n_embd < kBlockSize || n_embd > kMaxEmbd || (n_embd % kBlockSize) != 0 ||
            rows <= 0 || rows > static_cast<int>(cfg_.max_rows) || rows > kMaxLensRows ||
            hx == nullptr) {
            snap_.shape_rejected = true;
            snap_.valid = true;
            return;
        }

        snap_.n_blocks = n_embd / kBlockSize;
        snap_.valid = true;
        if (!needs_snapshot(layer, n_layers, rows)) {
            return;
        }

        backend_.quantize(hx, rows, snap_.n_blocks,
                          snap_.x_s8.data(), snap_.x_abs.data(), snap_.x_scale.data());
        snap_.quantized = true;
    }

    void clear_snapshot() noexcept { snap_.clear(); }

    /// Request/sequence boundary reset: flush pending predictions as cancelled,
    /// reset layer ordering & dedup & hybrid history, preserve immutable weights
    /// and lifetime observability counters.
    void reset_sequence() noexcept {
        flush_pending(FlushReason::reset);
        snap_.clear();
        last_observed_layer_ = -1;
        step_epoch_ = (step_epoch_ == UINT32_MAX) ? 1u : (step_epoch_ + 1u);
        validator_.reset();
        if (cfg_.hybrid_fallback()) history_.reset();
    }

    /// Full reset including cumulative counters (for offline unit tests).
    void reset_all() noexcept {
        clear_pending();
        snap_.clear();
        last_observed_layer_ = -1;
        step_epoch_ = 1u;
        validator_.reset();
        history_.reset();
        stats_ = {};
        ra_stats_ = {};
        breaker_.reset(ra_cfg_);
        stats_.breaker_state = breaker_.state();
    }

    /// Post-ack entry point: resolve previous pending predictions against actual layer `layer`
    /// cold misses, score target layer `layer + 1` using captured activation snapshot (preemptible!),
    /// rank cold-only candidates, validate via PlanValidator, and fill `out_plan` if publishing.
    template <BackingResolver Resolver, PreemptSignal PreemptFn>
    void observe_and_plan(int layer, int n_layers, const int32_t* cold_ids, int n_cold,
                          const Resolver& resolver, const MappedRange* views, std::size_t n_views,
                          const PreemptFn& should_preempt, Plan& out_plan) noexcept {
        out_plan.clear();
        if (!cfg_.active()) {
            snap_.clear();
            return;
        }

        const bool shape_layer_ok = (layer >= 0 && layer < n_layers && layer < kMaxLayers);
        if (!shape_layer_ok) {
            ++stats_.degraded_shape;
            flush_pending(FlushReason::unwind);
            snap_.clear();
            return;
        }

        ++stats_.layers_observed;

        // 1. Detect split-bell duplicate chunk of the same layer vs normal advance / wrap / skipped bell.
        const bool same_layer_chunk = (layer == last_observed_layer_);
        if (same_layer_chunk) {
            ++stats_.degraded_layer_order;
            if (cfg_.hybrid_fallback()) {
                std::array<RankedCandidate, kMaxRanked> dummy{};
                (void) history_.observe_and_rank(layer, n_layers, cold_ids, n_cold, 2u, dummy);
            }
            snap_.clear();
            return;
        }

        if (last_observed_layer_ >= 0 && layer < last_observed_layer_) {
            ++step_epoch_;
            if (step_epoch_ == 0) step_epoch_ = 1u;
        }

        // Resolve any pending predictions from an earlier layer (exact conservation!).
        resolve_pending(layer, cold_ids, n_cold);
        last_observed_layer_ = layer;

        // Maintain hybrid fallback history if enabled (always runs so fallback stays warm).
        std::array<RankedCandidate, kMaxRanked> hist_ranked{};
        int n_hist_ranked = 0;
        if (cfg_.hybrid_fallback()) {
            n_hist_ranked = history_.observe_and_rank(layer, n_layers, cold_ids, n_cold, 2u, hist_ranked);
        }

        // Advance circuit breaker tick in publishing modes (never suppress diag mode).
        moe_turbo::runahead::BreakerBudget budget{};
        if (cfg_.publishes_plans()) {
            breaker_.on_layer_tick(ra_cfg_, ra_stats_);
            sync_breaker_stats();
            budget = breaker_.budget(ra_cfg_);
        } else {
            budget.allow = true;
            budget.max_candidates = cfg_.max_candidates;
            budget.layer_budget_bytes = cfg_.layer_budget_bytes;
            budget.expert_budget_bytes = cfg_.expert_budget_bytes;
        }

        // Last trunk layer has no L+1 target: done cleanly (not a degradation).
        const int target_layer = layer + 1;
        if (target_layer >= n_layers || target_layer >= kMaxLayers) {
            snap_.clear();
            return;
        }

        if (cfg_.publishes_plans() && !budget.allow) {
            ++stats_.degraded_breaker;
            snap_.clear();
            return;
        }

        // Check snapshot validity & layer match before scoring.
        const bool snap_layer_match = snap_.valid && snap_.layer == layer;
        if (!snap_layer_match) {
            ++stats_.degraded_layer_order;
            snap_.clear();
            try_hybrid_fallback(target_layer, n_layers, hist_ranked, n_hist_ranked,
                                budget, resolver, views, n_views, out_plan);
            return;
        }
        if (snap_.shape_rejected) {
            ++stats_.degraded_shape;
            snap_.clear();
            try_hybrid_fallback(target_layer, n_layers, hist_ranked, n_hist_ranked,
                                budget, resolver, views, n_views, out_plan);
            return;
        }

        const LayerWeightView w = weights_.layer_view(target_layer);
        if (!w.valid() || w.n_embd != snap_.n_embd || w.n_expert != snap_.n_expert) {
            ++stats_.degraded_no_weights;
            snap_.clear();
            try_hybrid_fallback(target_layer, n_layers, hist_ranked, n_hist_ranked,
                                budget, resolver, views, n_views, out_plan);
            return;
        }

        if (!snap_.quantized) {
            ++stats_.degraded_no_weights;
            snap_.clear();
            return;
        }

        // 2. Run preemptible Q8_32 Router Lens GEMV for target_layer = layer + 1.
        auto preempt_trampoline = [](void* ctx) noexcept -> bool {
            return static_cast<bool>((*static_cast<const PreemptFn*>(ctx))());
        };
        const bool completed = backend_.score(
            w.quads, w.n_expert, w.n_blocks,
            snap_.x_s8.data(), snap_.x_abs.data(), snap_.x_scale.data(),
            snap_.rows, w.bias, score_buf_.data(),
            preempt_trampoline, const_cast<PreemptFn*>(&should_preempt));

        const int rows = snap_.rows;
        const int n_expert = snap_.n_expert;
        const int n_used = snap_.n_used;
        snap_.clear();

        if (!completed) {
            ++stats_.degraded_preempted;
            return;
        }
        ++stats_.layers_scored;

        // 3. Rank genuinely cold candidates against full all-expert Top-n_used competition.
        std::array<RankedCandidate, kMaxRanked> ranked{};
        int n_ranked = 0;
        const RankOutcome outcome = ColdCandidateRanker::rank(
            target_layer, rows, n_expert, n_used, score_buf_.data(), cfg_, resolver, ranked, n_ranked);

        if (outcome == RankOutcome::all_hot) {
            ++stats_.degraded_all_hot;
            return;
        }
        if (outcome == RankOutcome::low_confidence || n_ranked <= 0) {
            ++stats_.degraded_low_conf;
            try_hybrid_fallback(target_layer, n_layers, hist_ranked, n_hist_ranked,
                                budget, resolver, views, n_views, out_plan);
            return;
        }

        // 4. Record proposed set (bounded by active candidate budget) so issued is strictly a subset.
        const int propose_cap = (std::min<int>)(
            n_ranked, static_cast<int>((std::min<uint8_t>)(budget.max_candidates, static_cast<uint8_t>(kMaxCandidates))));
        if (propose_cap <= 0) {
            ++stats_.degraded_low_conf;
            return;
        }

        record_proposed(target_layer, ranked, propose_cap);

        // Diagnostic-only mode: never validates/publishes prefetch plans; stops here cleanly.
        if (cfg_.is_diag()) return;

        // 5. Validate strictly through runahead::PlanValidator (reuses physical-mapping,
        //    FileView bounds, hot/T-MAC rejection, coalescing, per-step dedup, byte caps).
        std::array<RankedCandidate, kMaxRanked> proposed_only{};
        for (int i = 0; i < propose_cap; ++i) {
            proposed_only[static_cast<std::size_t>(i)] = ranked[static_cast<std::size_t>(i)];
        }
        validator_.build(target_layer, n_layers, step_epoch_, proposed_only, propose_cap,
                         ra_cfg_, budget, resolver, views, n_views, ra_stats_, out_plan);

        if (out_plan.n_candidates < static_cast<uint8_t>(propose_cap)) {
            stats_.degraded_validator +=
                static_cast<uint64_t>(propose_cap) - static_cast<uint64_t>(out_plan.n_candidates);
        }
    }

    /// Record whether `Workers::publish_runahead(plan)` accepted the validated plan.
    /// Must be called after `observe_and_plan()` whenever `!plan.empty()`.
    void record_publish_result(const Plan& plan, bool published) noexcept {
        if (plan.empty() || !cfg_.publishes_plans()) return;
        if (!published) {
            ++stats_.degraded_channel_busy;
            return;
        }
        ++stats_.plans_published;
        pending_issued_count_ = plan.n_candidates;
        for (uint8_t i = 0; i < plan.n_candidates; ++i) {
            pending_issued_[static_cast<std::size_t>(i)] = plan.candidates[static_cast<std::size_t>(i)];
        }
        stats_.issued += plan.n_candidates;
        stats_.issued_pending = pending_issued_count_;
    }

    /// Flush any unresolved pending predictions at step exit, unwind, or reset boundary.
    /// Restores exact quiescent conservation (`proposed_pending == 0 && issued_pending == 0`),
    /// clears `last_observed_layer_`, and advances `step_epoch_` so a single-layer step
    /// followed by the same layer in the next step is never misclassified as a split-bell chunk.
    void flush_pending(FlushReason reason) noexcept {
        last_observed_layer_ = -1;
        ++step_epoch_;
        if (step_epoch_ == 0) step_epoch_ = 1u;
        if (pending_layer_ < 0 || (pending_proposed_count_ == 0 && pending_issued_count_ == 0)) {
            clear_pending();
            return;
        }
        if (reason == FlushReason::step_end) {
            ++stats_.degraded_skipped_bell;
        } else {
            ++stats_.degraded_cancelled;
        }

        const uint32_t prop_miss = static_cast<uint32_t>(pending_proposed_count_);
        const uint32_t iss_miss = static_cast<uint32_t>(pending_issued_count_);
        stats_.proposed_mismatched += prop_miss;
        stats_.issued_mismatched += iss_miss;
        clear_pending();

        if (cfg_.publishes_plans() && iss_miss > 0) {
            breaker_.observe_outcome(ra_cfg_, 0u, iss_miss, ra_stats_);
            sync_breaker_stats();
        }
    }

    void absorb_worker_telemetry(uint64_t bytes, uint64_t preemptions) noexcept {
        stats_.prefetch_bytes_issued += bytes;
        stats_.worker_preemptions += preemptions;
    }

    const Stats& stats() const noexcept { return stats_; }

    /// Emit strict, unambiguous summary noting explicitly that matched/mismatched are
    /// ROUTING MATCH ONLY (not LLC hardware cache hits).
    void emit_trace_summary(FILE* out = stderr) const noexcept {
        if (!out) return;
        const Stats& s = stats_;
        const char* m_name = cfg_.mode == Mode::diag
                                 ? "diag"
                                 : (cfg_.mode == Mode::cpu
                                        ? "cpu"
                                        : (cfg_.mode == Mode::hybrid ? "hybrid" : "off"));
        const char* b_name = s.breaker_state == moe_turbo::runahead::BreakerState::closed
                                 ? "closed"
                                 : (s.breaker_state == moe_turbo::runahead::BreakerState::open ? "open"
                                                                                               : "half_open");
        std::fprintf(
            out,
            "moe-turbo: router-lens (mode=%s isa=%s layers=%d wt_kib=%llu): "
            "proposed=%llu route_match=%llu route_miss=%llu pending=%llu (route_match_pct=%.1f%%, NOT LLC hit) | "
            "issued=%llu route_match=%llu route_miss=%llu pending=%llu (route_match_pct=%.1f%%, NOT LLC hit) | "
            "advisory_prefetch_bytes=%llu plans=%llu scored=%llu/%llu fallback_hist=%llu | "
            "degraded=%llu [no_wt=%llu shape=%llu order=%llu skip_bell=%llu preempt=%llu "
            "all_hot=%llu low_conf=%llu breaker=%llu val=%llu busy=%llu cancel=%llu] "
            "breaker=%s trips=%llu probes=%llu recov=%llu\n",
            m_name,
            backend_.name ? backend_.name : "scalar",
            weights_.loaded_layers(),
            static_cast<unsigned long long>(weights_.total_bytes() / 1024u),
            static_cast<unsigned long long>(s.proposed),
            static_cast<unsigned long long>(s.proposed_matched),
            static_cast<unsigned long long>(s.proposed_mismatched),
            static_cast<unsigned long long>(s.proposed_pending),
            100.0 * s.proposed_route_match_rate(),
            static_cast<unsigned long long>(s.issued),
            static_cast<unsigned long long>(s.issued_matched),
            static_cast<unsigned long long>(s.issued_mismatched),
            static_cast<unsigned long long>(s.issued_pending),
            100.0 * s.issued_route_match_rate(),
            static_cast<unsigned long long>(s.prefetch_bytes_issued),
            static_cast<unsigned long long>(s.plans_published),
            static_cast<unsigned long long>(s.layers_scored),
            static_cast<unsigned long long>(s.layers_observed),
            static_cast<unsigned long long>(s.fallback_history),
            static_cast<unsigned long long>(s.degraded_total()),
            static_cast<unsigned long long>(s.degraded_no_weights),
            static_cast<unsigned long long>(s.degraded_shape),
            static_cast<unsigned long long>(s.degraded_layer_order),
            static_cast<unsigned long long>(s.degraded_skipped_bell),
            static_cast<unsigned long long>(s.degraded_preempted),
            static_cast<unsigned long long>(s.degraded_all_hot),
            static_cast<unsigned long long>(s.degraded_low_conf),
            static_cast<unsigned long long>(s.degraded_breaker),
            static_cast<unsigned long long>(s.degraded_validator),
            static_cast<unsigned long long>(s.degraded_channel_busy),
            static_cast<unsigned long long>(s.degraded_cancelled),
            b_name,
            static_cast<unsigned long long>(s.breaker_trips),
            static_cast<unsigned long long>(s.breaker_probes),
            static_cast<unsigned long long>(s.breaker_recoveries));
    }

private:
    void clear_pending() noexcept {
        pending_layer_ = -1;
        pending_proposed_count_ = 0;
        pending_issued_count_ = 0;
        stats_.proposed_pending = 0;
        stats_.issued_pending = 0;
    }

    void sync_breaker_stats() noexcept {
        stats_.breaker_trips = ra_stats_.breaker_trips;
        stats_.breaker_probes = ra_stats_.breaker_probes;
        stats_.breaker_recoveries = ra_stats_.breaker_recoveries;
        stats_.breaker_state = breaker_.state();
    }

    void record_proposed(int target_layer, const std::array<RankedCandidate, kMaxRanked>& ranked,
                         int count) noexcept {
        pending_layer_ = target_layer;
        pending_proposed_count_ = static_cast<uint8_t>(count);
        pending_issued_count_ = 0;
        for (int i = 0; i < count; ++i) {
            pending_proposed_[static_cast<std::size_t>(i)] =
                static_cast<int16_t>(ranked[static_cast<std::size_t>(i)].expert);
        }
        stats_.proposed += static_cast<uint64_t>(count);
        stats_.proposed_pending = pending_proposed_count_;
        stats_.issued_pending = 0;
    }

    void resolve_pending(int actual_layer, const int32_t* cold_ids, int n_cold) noexcept {
        if (pending_layer_ < 0 || (pending_proposed_count_ == 0 && pending_issued_count_ == 0)) {
            clear_pending();
            return;
        }

        uint32_t prop_hits = 0;
        uint32_t iss_hits = 0;
        const uint32_t prop_total = static_cast<uint32_t>(pending_proposed_count_);
        const uint32_t iss_total = static_cast<uint32_t>(pending_issued_count_);

        if (actual_layer == pending_layer_ && cold_ids && n_cold > 0) {
            std::array<uint8_t, kMaxExperts> present{};
            for (int i = 0; i < n_cold; ++i) {
                const int32_t id = cold_ids[i];
                if (id >= 0 && id < kMaxExperts) present[static_cast<std::size_t>(id)] = 1u;
            }
            for (uint8_t i = 0; i < pending_proposed_count_; ++i) {
                const int16_t c = pending_proposed_[static_cast<std::size_t>(i)];
                if (c >= 0 && c < kMaxExperts && present[static_cast<std::size_t>(c)]) ++prop_hits;
            }
            for (uint8_t i = 0; i < pending_issued_count_; ++i) {
                const int16_t c = pending_issued_[static_cast<std::size_t>(i)];
                if (c >= 0 && c < kMaxExperts && present[static_cast<std::size_t>(c)]) ++iss_hits;
            }
        } else if (actual_layer > pending_layer_) {
            // Intermediate layer(s) achieved 100% VRAM hit and skipped ringing the bell.
            ++stats_.degraded_skipped_bell;
        } else if (actual_layer < pending_layer_) {
            // Step wrap or layer misalignment before pending_layer_ was reached.
            ++stats_.degraded_layer_order;
            ++stats_.degraded_skipped_bell;
        }

        stats_.proposed_matched += prop_hits;
        stats_.proposed_mismatched += (prop_total - prop_hits);
        stats_.issued_matched += iss_hits;
        stats_.issued_mismatched += (iss_total - iss_hits);
        clear_pending();

        if (cfg_.publishes_plans() && iss_total > 0) {
            breaker_.observe_outcome(ra_cfg_, iss_hits, iss_total, ra_stats_);
            sync_breaker_stats();
        }
    }

    template <BackingResolver Resolver>
    void try_hybrid_fallback(int target_layer, int n_layers,
                             const std::array<RankedCandidate, kMaxRanked>& hist_ranked, int n_hist,
                             const moe_turbo::runahead::BreakerBudget& budget,
                             const Resolver& resolver, const MappedRange* views, std::size_t n_views,
                             Plan& out_plan) noexcept {
        if (!cfg_.hybrid_fallback() || !budget.allow || n_hist <= 0) return;
        const int cap = (std::min<int>)(
            n_hist, static_cast<int>((std::min<uint8_t>)(budget.max_candidates, static_cast<uint8_t>(kMaxCandidates))));
        if (cap <= 0) return;

        ++stats_.fallback_history;
        record_proposed(target_layer, hist_ranked, cap);

        std::array<RankedCandidate, kMaxRanked> proposed_only{};
        for (int i = 0; i < cap; ++i) {
            proposed_only[static_cast<std::size_t>(i)] = hist_ranked[static_cast<std::size_t>(i)];
        }
        validator_.build(target_layer, n_layers, step_epoch_, proposed_only, cap,
                         ra_cfg_, budget, resolver, views, n_views, ra_stats_, out_plan);
        if (out_plan.n_candidates < static_cast<uint8_t>(cap)) {
            stats_.degraded_validator +=
                static_cast<uint64_t>(cap) - static_cast<uint64_t>(out_plan.n_candidates);
        }
    }

    Config cfg_{};
    moe_turbo::runahead::Config ra_cfg_{};
    ScoreBackend backend_{};
    RouterWeightTable weights_{};
    ActivationSnapshot snap_{};
    std::array<float, static_cast<std::size_t>(kMaxLensRows) * kMaxExperts> score_buf_{};

    moe_turbo::runahead::CircuitBreaker breaker_{};
    moe_turbo::runahead::PlanValidator validator_{};
    moe_turbo::runahead::MultiRowHistory history_{};
    moe_turbo::runahead::Stats ra_stats_{};
    Stats stats_{};

    uint32_t step_epoch_ = 1u;
    int32_t last_observed_layer_ = -1;
    int32_t pending_layer_ = -1;
    uint8_t pending_proposed_count_ = 0;
    uint8_t pending_issued_count_ = 0;
    std::array<int16_t, kMaxCandidates> pending_proposed_{};
    std::array<int16_t, kMaxCandidates> pending_issued_{};
};

}  // namespace moe_turbo::lens
