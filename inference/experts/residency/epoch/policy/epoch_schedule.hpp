#pragma once

#include "../domain/types.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace moe_turbo::residency::epoch {

/// Pure deterministic epoch state machine for asynchronous expert loan return and swaps.
///
/// Invariants:
///   - Zero OS, CUDA, mutex, or heap dependencies.
///   - Every visibility decision is strictly a function of `(global_epoch_, loan_, slot_commit_epoch_)`
///     and `Config`, never of thread completion order or wall-clock time.
///   - Within any single verify epoch, repeated polls of `finish_async_loan_return(false)` are
///     strictly idempotent (`allowed_batches` changes ONLY in `begin_verify_epoch()`).
///   - Forced drain (`ForceDrainScope`) unconditionally unlocks all in-flight loans and swaps
///     for prefill, VMM shrink/resize, sequence reset, and engine teardown (zero deadlock).
class EpochSchedule {
public:
    uint64_t global_epoch() const noexcept { return global_epoch_; }
    uint64_t request_index() const noexcept { return request_index_; }
    uint64_t request_epoch() const noexcept { return request_epoch_; }
    const LoanEpochState& loan() const noexcept { return loan_; }
    const EpochStepCounts& step_counts() const noexcept { return step_; }
    bool force_drain() const noexcept { return force_drain_; }

    void set_force_drain(bool on) noexcept { force_drain_ = on; }

    void reset_all() noexcept {
        global_epoch_ = 0;
        request_index_ = 0;
        request_epoch_ = 0;
        loan_ = {};
        slot_active_.fill(0);
        slot_commit_epoch_.fill(0);
        step_ = {};
        force_drain_ = false;
    }

    void begin_verify_epoch(const Config& cfg, Stats& stats) noexcept {
        ++global_epoch_;
        ++request_epoch_;
        ++stats.epochs;
        step_ = {};
        if (loan_.active) {
            const uint64_t tick_idx = loan_.ticks++;
            if (cfg.gate_active()) {
                const uint64_t inc = tick_idx > (UINT64_MAX / std::max<uint32_t>(1u, cfg.loan_batches))
                                         ? UINT64_MAX
                                         : tick_idx * static_cast<uint64_t>(cfg.loan_batches);
                const uint64_t want = (inc > UINT64_MAX - cfg.loan_init)
                                          ? UINT64_MAX
                                          : static_cast<uint64_t>(cfg.loan_init) + inc;
                loan_.allowed_batches = static_cast<std::size_t>(
                    std::min<uint64_t>(static_cast<uint64_t>(loan_.total_batches), want));
            } else {
                loan_.allowed_batches = loan_.total_batches;
            }
        }
    }

    void on_loan_begin(std::size_t total_entries, std::size_t batch_size, uint64_t loan_fnv,
                       Stats& stats) noexcept {
        loan_ = {};
        if (total_entries == 0 || batch_size == 0) return;
        loan_.active = true;
        loan_.total_entries = total_entries;
        loan_.batch_size = batch_size;
        loan_.total_batches = (total_entries + batch_size - 1) / batch_size;
        loan_.ticks = 0;
        loan_.allowed_batches = 0;
        loan_.loan_fnv = loan_fnv;
        ++stats.loans_started;
    }

    void on_loan_fallback_sync(Stats& stats) noexcept {
        loan_ = {};
        ++stats.loan_sync_fallbacks;
    }

    /// Maximum number of loan batches permitted to become visible at this call.
    std::size_t loan_batch_limit(const Config& cfg, bool wait) const noexcept {
        if (!loan_.active) return 0;
        if (wait || !cfg.gate_active() || force_drain_) return loan_.total_batches;
        return loan_.allowed_batches;
    }

    /// Maximum number of loan entries permitted to become visible at this call.
    std::size_t loan_entry_limit(const Config& cfg, bool wait) const noexcept {
        if (!loan_.active) return 0;
        const std::size_t lim_b = loan_batch_limit(cfg, wait);
        if (lim_b >= loan_.total_batches) return loan_.total_entries;
        return std::min(loan_.total_entries, lim_b * loan_.batch_size);
    }

    /// True iff epoch gating requires waiting for `loan_batch_limit(cfg, wait)` before returning.
    /// Returns false when already satisfied within the current epoch (strict idempotence).
    bool should_wait_for_loan(const Config& cfg, bool wait, std::size_t published_entries) const noexcept {
        if (!loan_.active) return false;
        if (wait) return true;
        if (!cfg.gate_active() || force_drain_) return false;
        return published_entries < loan_entry_limit(cfg, false);
    }

    void on_loan_batches_published(std::size_t entries_published, std::size_t batches_published,
                                   std::size_t extra_ready_batches, Stats& stats) noexcept {
        step_.loan_published += static_cast<uint32_t>(entries_published);
        stats.loan_batches_committed += static_cast<uint64_t>(batches_published);
        stats.loan_batches_held += static_cast<uint64_t>(extra_ready_batches);
    }

    void on_loan_finished(bool completed_all, Stats& stats) noexcept {
        if (loan_.active) {
            if (completed_all) ++stats.loans_completed;
            else ++stats.loan_partial_failures;
        }
        loan_ = {};
    }

    void on_swap_dispatched(int slot_idx, const Config& cfg, Stats& stats) noexcept {
        if (slot_idx >= 0 && static_cast<std::size_t>(slot_idx) < kMaxSwapSlots) {
            const std::size_t idx = static_cast<std::size_t>(slot_idx);
            slot_active_[idx] = 1;
            const uint64_t lag = cfg.gate_active() ? static_cast<uint64_t>(std::max<uint32_t>(1u, cfg.swap_lag)) : 1u;
            slot_commit_epoch_[idx] = global_epoch_ + lag;
        }
        ++step_.swap_dispatched;
        ++stats.swaps_dispatched;
    }

    /// True iff swap slot `slot_idx` is eligible to become visible at `global_epoch_`.
    bool is_swap_due(int slot_idx, const Config& cfg) const noexcept {
        if (!cfg.gate_active() || force_drain_) return true;
        if (slot_idx < 0 || static_cast<std::size_t>(slot_idx) >= kMaxSwapSlots) return true;
        const std::size_t idx = static_cast<std::size_t>(slot_idx);
        if (!slot_active_[idx]) return true;
        return slot_commit_epoch_[idx] <= global_epoch_;
    }

    /// True iff swap slot `slot_idx` will be due at `target_epoch` (used by `kick_async_rank()`).
    bool will_swap_commit_at(int slot_idx, uint64_t target_epoch, const Config& cfg) const noexcept {
        if (!cfg.gate_active()) return true;
        if (slot_idx < 0 || static_cast<std::size_t>(slot_idx) >= kMaxSwapSlots) return true;
        const std::size_t idx = static_cast<std::size_t>(slot_idx);
        if (!slot_active_[idx]) return true;
        return slot_commit_epoch_[idx] <= target_epoch;
    }

    uint64_t swap_commit_epoch(int slot_idx) const noexcept {
        if (slot_idx < 0 || static_cast<std::size_t>(slot_idx) >= kMaxSwapSlots) return 0;
        const std::size_t idx = static_cast<std::size_t>(slot_idx);
        return slot_active_[idx] ? slot_commit_epoch_[idx] : 0;
    }

    void on_swap_committed(int slot_idx, bool forced, Stats& stats) noexcept {
        if (slot_idx >= 0 && static_cast<std::size_t>(slot_idx) < kMaxSwapSlots) {
            const std::size_t idx = static_cast<std::size_t>(slot_idx);
            slot_active_[idx] = 0;
            slot_commit_epoch_[idx] = 0;
        }
        ++step_.swap_landed;
        ++stats.swaps_committed;
        if (forced) ++stats.swaps_force_drained;
    }

    void on_swap_held(Stats& stats) noexcept {
        ++step_.swap_held;
        ++stats.swaps_held;
    }

    void on_rank_outcome(bool hit) noexcept {
        step_.rank_hit = hit ? 1 : 0;
    }

    void on_reset(Stats& stats) noexcept {
        ++request_index_;
        request_epoch_ = 0;
        step_ = {};
        ++stats.resets;
    }

private:
    uint64_t global_epoch_ = 0;
    uint64_t request_index_ = 0;
    uint64_t request_epoch_ = 0;
    LoanEpochState loan_{};
    std::array<uint8_t, kMaxSwapSlots> slot_active_{};
    std::array<uint64_t, kMaxSwapSlots> slot_commit_epoch_{};
    EpochStepCounts step_{};
    bool force_drain_ = false;
};

}  // namespace moe_turbo::residency::epoch
