#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace moe_turbo::residency::epoch {

inline constexpr std::size_t kMaxSwapSlots = 256;
inline constexpr uint32_t kMaxLoanBatchesPerEpoch = 64;
inline constexpr uint32_t kMaxLoanInitBatches = 64;
inline constexpr uint32_t kMinSwapLag = 1;
inline constexpr uint32_t kMaxSwapLag = 8;
inline constexpr uint32_t kMaxInitExperts = 65536;
inline constexpr uint32_t kMaxPoolMib = 131072;

inline constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
inline constexpr uint64_t kFnvPrime = 1099511628211ULL;

enum class Mode : uint8_t {
    off = 0,
    observe = 1,
    gated = 2,
};

enum class DigestLevel : uint8_t {
    none = 0,
    boundaries = 1,
    per_epoch = 2,
};

struct Config {
    Mode mode = Mode::off;
    DigestLevel digest = DigestLevel::none;
    uint32_t loan_batches = 1;
    uint32_t loan_init = 0;
    uint32_t swap_lag = 1;
    uint32_t init_experts = 0;
    uint32_t pool_mib = 0;
    bool strict_init = false;
    bool valid = true;

    constexpr bool enabled() const noexcept { return valid && mode != Mode::off; }
    constexpr bool gate_active() const noexcept { return valid && mode == Mode::gated; }
    constexpr bool observe_only() const noexcept { return valid && mode == Mode::observe; }
    constexpr bool digest_boundaries() const noexcept {
        return enabled() && static_cast<uint8_t>(digest) >= static_cast<uint8_t>(DigestLevel::boundaries);
    }
    constexpr bool digest_per_epoch() const noexcept {
        return enabled() && static_cast<uint8_t>(digest) >= static_cast<uint8_t>(DigestLevel::per_epoch);
    }
};

struct InitialBudgetDecision {
    std::size_t effective_init_experts = 0;
    bool clamp_init_experts = false;
    std::size_t effective_pool_bytes = 0;
    bool clamp_pool_bytes = false;
};

struct InitialBudgetValidation {
    bool experts_short = false;
    bool pool_short = false;
    bool should_throw = false;
};

struct LoanEpochState {
    bool active = false;
    std::size_t total_entries = 0;
    std::size_t batch_size = 64;
    std::size_t total_batches = 0;
    uint64_t ticks = 0;
    std::size_t allowed_batches = 0;
    uint64_t loan_fnv = kFnvOffsetBasis;
};

struct EpochStepCounts {
    uint32_t loan_published = 0;
    uint32_t swap_landed = 0;
    uint32_t swap_dispatched = 0;
    uint32_t swap_held = 0;
    int8_t rank_hit = -1;  // -1: n/a, 0: sync fallback, 1: async ranker hit
};

struct ResidencyDigest {
    uint32_t cached = 0;
    uint32_t coming = 0;
    uint64_t set_fnv = kFnvOffsetBasis;
    uint64_t slot_fnv = kFnvOffsetBasis;
    uint64_t coming_fnv = kFnvOffsetBasis;
};

struct InvariantReport {
    bool ok = true;
    uint32_t counted_cached = 0;
    uint32_t counted_coming = 0;
    uint32_t overlap_count = 0;
    uint32_t gpu_slot_mismatches = 0;
    uint32_t gpu_zslot_mismatches = 0;
    bool cached_count_mismatch = false;
    bool coming_count_mismatch = false;
};

struct Stats {
    uint64_t epochs = 0;
    uint64_t resets = 0;
    uint64_t shrinks = 0;
    uint64_t loans_started = 0;
    uint64_t loans_completed = 0;
    uint64_t loan_batches_committed = 0;
    uint64_t loan_batches_held = 0;
    uint64_t loan_sync_waits = 0;
    uint64_t loan_sync_fallbacks = 0;
    uint64_t loan_partial_failures = 0;
    uint64_t swaps_dispatched = 0;
    uint64_t swaps_committed = 0;
    uint64_t swaps_held = 0;
    uint64_t swaps_force_drained = 0;
    uint64_t init_fallbacks = 0;
    uint64_t digest_lines = 0;
};

}  // namespace moe_turbo::residency::epoch
