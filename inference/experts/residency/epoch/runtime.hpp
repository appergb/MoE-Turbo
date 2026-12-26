#pragma once

#include "adapters/env_config.hpp"
#include "domain/ports.hpp"
#include "domain/types.hpp"
#include "observe/residency_digest.hpp"
#include "policy/budget_policy.hpp"
#include "policy/epoch_schedule.hpp"
#include "sync/loan_signal.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace moe_turbo::residency::epoch {

/// Single Composition Root wiring `Config`, `EpochSchedule`, `BudgetPolicy`,
/// `LoanProgressSignal`, and `ResidencyDigestEmitter` for deterministic epoch-gated
/// asynchronous expert residency.
///
/// Design invariants:
///   - Default OFF (`MOE_TURBO_RESIDENCY_EPOCH` unset or `0` leaves Engine untouched).
///   - Preserves asynchronous H2D loan return, swap follower, and overlapped async ranker.
///   - Preserves exact router picks and model weights (never alters routing or math).
///   - Visibility of async loan batches and swap arrivals depends strictly on deterministic
///     verify-iteration boundaries rather than worker thread / PCIe race timing.
///   - Forced drain (prefill, VMM shrink/resize, reset, teardown) bypasses epoch holds
///     unconditionally for deadlock-free shutdown and safe error fallback.
template <DigestSink Sink = FileDigestSink>
class BasicResidencyEpochRuntime {
public:
    BasicResidencyEpochRuntime() noexcept : BasicResidencyEpochRuntime(active_config(), Sink{}) {}
    explicit BasicResidencyEpochRuntime(const Config& cfg, Sink sink = Sink{}) noexcept
        : cfg_(cfg), sink_(sink) {}

    const Config& config() const noexcept { return cfg_; }
    const EpochSchedule& schedule() const noexcept { return sched_; }
    const Stats& stats() const noexcept { return stats_; }
    Sink& sink() noexcept { return sink_; }
    const Sink& sink() const noexcept { return sink_; }

    bool enabled() const noexcept { return cfg_.enabled(); }
    bool gate_active() const noexcept { return cfg_.gate_active(); }
    bool observe_only() const noexcept { return cfg_.observe_only(); }
    bool digest_boundaries() const noexcept { return cfg_.digest_boundaries(); }
    bool digest_per_epoch() const noexcept { return cfg_.digest_per_epoch(); }
    bool is_force_drain() const noexcept { return sched_.force_drain(); }

    class ForceDrainGuard {
    public:
        explicit ForceDrainGuard(EpochSchedule& sched) noexcept
            : sched_(sched), prev_(sched.force_drain()) {
            sched_.set_force_drain(true);
        }
        ~ForceDrainGuard() noexcept { sched_.set_force_drain(prev_); }
        ForceDrainGuard(const ForceDrainGuard&) = delete;
        ForceDrainGuard& operator=(const ForceDrainGuard&) = delete;

    private:
        EpochSchedule& sched_;
        bool prev_;
    };

    ForceDrainGuard force_drain_scope() noexcept { return ForceDrainGuard(sched_); }

    InitialBudgetDecision plan_initial_budget(std::size_t total_candidates,
                                              bool expert_cap_explicit,
                                              std::size_t pool_grain) const noexcept {
        return epoch::plan_initial_budget(cfg_, total_candidates, expert_cap_explicit, pool_grain);
    }

    InitialBudgetValidation validate_initial_budget(std::size_t requested_experts,
                                                    std::size_t actual_experts,
                                                    std::size_t requested_pool_bytes,
                                                    std::size_t actual_pool_bytes) noexcept {
        const InitialBudgetValidation v = epoch::validate_initial_budget(
            cfg_, requested_experts, actual_experts, requested_pool_bytes, actual_pool_bytes);
        if (v.experts_short || v.pool_short) ++stats_.init_fallbacks;
        return v;
    }

    void begin_verify_epoch() noexcept {
        sched_.begin_verify_epoch(cfg_, stats_);
    }

    uint64_t current_epoch() const noexcept { return sched_.global_epoch(); }
    uint64_t next_epoch() const noexcept { return sched_.global_epoch() + 1; }

    void on_loan_begin(std::size_t total_entries, std::size_t batch_size, uint64_t loan_fnv) noexcept {
        sched_.on_loan_begin(total_entries, batch_size, loan_fnv, stats_);
    }

    void on_loan_fallback_sync() noexcept {
        sched_.on_loan_fallback_sync(stats_);
        signal_.notify();
    }

    void notify_loan_progress() noexcept { signal_.notify(); }

    std::size_t loan_batch_limit(bool wait) const noexcept {
        return sched_.loan_batch_limit(cfg_, wait);
    }

    std::size_t loan_entry_limit(bool wait) const noexcept {
        return sched_.loan_entry_limit(cfg_, wait);
    }

    bool should_wait_for_loan(bool wait, std::size_t published_entries) const noexcept {
        return sched_.should_wait_for_loan(cfg_, wait, published_entries);
    }

    template <class GetRecorded, class GetDone>
    bool wait_loan_recorded(std::size_t target_batches, GetRecorded&& get_recorded,
                            GetDone&& get_done) noexcept {
        const bool waited = signal_.wait_until(target_batches, get_recorded, get_done);
        if (waited) ++stats_.loan_sync_waits;
        return waited;
    }

    void on_loan_batches_published(std::size_t entries_published, std::size_t batches_published,
                                   std::size_t extra_ready_batches = 0) noexcept {
        sched_.on_loan_batches_published(entries_published, batches_published, extra_ready_batches, stats_);
    }

    void on_loan_finished(bool completed_all) noexcept {
        sched_.on_loan_finished(completed_all, stats_);
    }

    void on_swap_dispatched(int slot_idx) noexcept {
        sched_.on_swap_dispatched(slot_idx, cfg_, stats_);
    }

    bool is_swap_due(int slot_idx) const noexcept {
        return sched_.is_swap_due(slot_idx, cfg_);
    }

    bool will_swap_commit_next_epoch(int slot_idx) const noexcept {
        return sched_.will_swap_commit_at(slot_idx, sched_.global_epoch() + 1, cfg_);
    }

    void on_swap_committed(int slot_idx, bool forced) noexcept {
        sched_.on_swap_committed(slot_idx, forced, stats_);
    }

    void on_swap_held() noexcept {
        sched_.on_swap_held(stats_);
    }

    void on_rank_outcome(bool hit) noexcept {
        sched_.on_rank_outcome(hit);
    }

    template <class Layers>
    void emit_init_digest(const Layers& layers, int n_expert, const uint8_t* exp_base,
                          const uint8_t* coming, std::size_t coming_size,
                          std::size_t vpool_mib, std::size_t arena_mib) noexcept {
        if (!digest_boundaries()) return;
        const ResidencyDigest d = compute_residency_digest(layers, n_expert, exp_base, coming, coming_size);
        ResidencyDigestEmitter<Sink>::emit_init(sink_, cfg_, vpool_mib, arena_mib, d, stats_);
    }

    template <class Layers>
    void emit_shrink_digest(const Layers& layers, int n_expert, const uint8_t* exp_base,
                            const uint8_t* coming, std::size_t coming_size,
                            std::size_t req_bytes, int cached_before, int cached_after) noexcept {
        ++stats_.shrinks;
        if (!digest_boundaries()) return;
        const ResidencyDigest d = compute_residency_digest(layers, n_expert, exp_base, coming, coming_size);
        ResidencyDigestEmitter<Sink>::emit_shrink(
            sink_, sched_.global_epoch(), sched_.request_index(), req_bytes,
            cached_before, cached_after, d, stats_);
    }

    template <class Layers>
    void emit_loan_begin_digest(const Layers& layers, int n_expert, const uint8_t* exp_base,
                                const uint8_t* coming, std::size_t coming_size,
                                std::size_t total, std::size_t batches, uint64_t loan_fnv) noexcept {
        if (!digest_boundaries()) return;
        const ResidencyDigest d = compute_residency_digest(layers, n_expert, exp_base, coming, coming_size);
        ResidencyDigestEmitter<Sink>::emit_loan_begin(
            sink_, sched_.global_epoch(), sched_.request_index(), total, batches, loan_fnv, d, stats_);
    }

    template <class Layers>
    void emit_epoch_digest(const Layers& layers, int n_expert, const uint8_t* exp_base,
                           const uint8_t* coming, std::size_t coming_size,
                           int64_t pos, int rows, std::size_t loan_pub, std::size_t loan_tot) noexcept {
        if (!digest_per_epoch()) return;
        const ResidencyDigest d = compute_residency_digest(layers, n_expert, exp_base, coming, coming_size);
        ResidencyDigestEmitter<Sink>::emit_epoch(
            sink_, sched_.global_epoch(), sched_.request_index(), sched_.request_epoch(),
            pos, rows, loan_pub, loan_tot, sched_.step_counts(), d, stats_);
    }

    template <class Layers>
    void on_reset(const Layers& layers, int n_expert, const uint8_t* exp_base,
                  const uint8_t* coming, std::size_t coming_size) noexcept {
        sched_.on_reset(stats_);
        if (!digest_boundaries()) return;
        const ResidencyDigest d = compute_residency_digest(layers, n_expert, exp_base, coming, coming_size);
        ResidencyDigestEmitter<Sink>::emit_reset(
            sink_, sched_.global_epoch(), sched_.request_index(), d, stats_);
    }

    template <class Layers>
    void emit_summary_digest(const Layers& layers, int n_expert, const uint8_t* exp_base,
                             const uint8_t* coming, std::size_t coming_size) noexcept {
        if (!digest_boundaries()) return;
        const ResidencyDigest d = compute_residency_digest(layers, n_expert, exp_base, coming, coming_size);
        ResidencyDigestEmitter<Sink>::emit_summary(sink_, cfg_, stats_, d);
    }

private:
    Config cfg_{};
    EpochSchedule sched_{};
    LoanProgressSignal signal_{};
    Stats stats_{};
    Sink sink_{};
};

using ResidencyEpochRuntime = BasicResidencyEpochRuntime<FileDigestSink>;

}  // namespace moe_turbo::residency::epoch
