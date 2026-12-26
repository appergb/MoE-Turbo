#pragma once

#include "../domain/types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace moe_turbo::residency::epoch {

/// Align `bytes` upward to a non-zero `grain` without overflow.
constexpr std::size_t align_up_grain(std::size_t bytes, std::size_t grain) noexcept {
    if (bytes == 0 || grain == 0) return bytes;
    const std::size_t rem = bytes % grain;
    if (rem == 0) return bytes;
    const std::size_t add = grain - rem;
    return (SIZE_MAX - bytes < add) ? bytes : (bytes + add);
}

/// Pure deterministic initial-cache & vpool ceiling planner.
///
/// Never freezes swaps or alters routing. When `STRATA_GPU_EXPERTS` is already active
/// (`expert_cap_explicit == true`), that upstream knob retains full precedence for expert count.
constexpr InitialBudgetDecision plan_initial_budget(const Config& cfg,
                                                    std::size_t total_candidates,
                                                    bool expert_cap_explicit,
                                                    std::size_t pool_grain) noexcept {
    InitialBudgetDecision dec{};
    if (!cfg.gate_active()) return dec;

    if (!expert_cap_explicit && cfg.init_experts > 0) {
        dec.clamp_init_experts = true;
        dec.effective_init_experts = std::min<std::size_t>(total_candidates, cfg.init_experts);
    }
    if (cfg.pool_mib > 0) {
        dec.clamp_pool_bytes = true;
        const std::size_t raw_bytes = static_cast<std::size_t>(cfg.pool_mib) << 20;
        dec.effective_pool_bytes = pool_grain > 0 ? align_up_grain(raw_bytes, pool_grain) : raw_bytes;
    }
    return dec;
}

/// Evaluate whether realized VRAM allocations satisfied requested deterministic ceilings.
constexpr InitialBudgetValidation validate_initial_budget(const Config& cfg,
                                                          std::size_t requested_experts,
                                                          std::size_t actual_experts,
                                                          std::size_t requested_pool_bytes,
                                                          std::size_t actual_pool_bytes) noexcept {
    InitialBudgetValidation res{};
    if (!cfg.gate_active()) return res;
    if (requested_experts > 0 && actual_experts < requested_experts) {
        res.experts_short = true;
    }
    if (requested_pool_bytes > 0 && actual_pool_bytes < requested_pool_bytes) {
        res.pool_short = true;
    }
    res.should_throw = cfg.strict_init && (res.experts_short || res.pool_short);
    return res;
}

/// Strict total order for `shrink_cache()` candidate priority:
/// higher `recent`, then higher `prior`, then lower `il`, then lower `e`.
/// Eliminates std::sort implementation-defined ordering on ties across compilers/runs.
template <class Held>
constexpr bool strict_held_higher(const Held& a, const Held& b) noexcept {
    if (a.recent != b.recent) return a.recent > b.recent;
    if (a.prior != b.prior) return a.prior > b.prior;
    if (a.il != b.il) return a.il < b.il;
    return a.e < b.e;
}

/// Verify internal CPU/GPU residency index consistency:
///   1. `host_slots[i] != nullptr` and `coming[i] != 0` are strictly disjoint.
///   2. `cached_count` equals exact number of non-null `host_slots`.
///   3. `coming_count` equals exact number of non-zero `coming` flags.
///   4. Optional GPU `d_slots` mirrors `host_slots` identically.
///   5. Optional GPU `d_zslots` maps resident slots to `host_slots[i]` and cold slots to `zero_slot`.
inline InvariantReport verify_residency_invariants(const void* const* host_slots,
                                                   const uint8_t* coming,
                                                   std::size_t count,
                                                   uint32_t expected_cached,
                                                   uint32_t expected_coming,
                                                   const void* const* gpu_slots = nullptr,
                                                   const void* const* gpu_zslots = nullptr,
                                                   const void* zero_slot = nullptr) noexcept {
    InvariantReport rep{};
    for (std::size_t i = 0; i < count; ++i) {
        const void* const s = host_slots ? host_slots[i] : nullptr;
        const bool is_res = (s != nullptr);
        const bool is_com = (coming != nullptr && coming[i] != 0);
        if (is_res) ++rep.counted_cached;
        if (is_com) ++rep.counted_coming;
        if (is_res && is_com) ++rep.overlap_count;
        if (gpu_slots != nullptr && gpu_slots[i] != s) {
            ++rep.gpu_slot_mismatches;
        }
        if (gpu_zslots != nullptr) {
            const void* const want_z = is_res ? s : zero_slot;
            if (gpu_zslots[i] != want_z) ++rep.gpu_zslot_mismatches;
        }
    }
    rep.cached_count_mismatch = (rep.counted_cached != expected_cached);
    rep.coming_count_mismatch = (rep.counted_coming != expected_coming);
    rep.ok = (rep.overlap_count == 0) &&
             (rep.gpu_slot_mismatches == 0) &&
             (rep.gpu_zslot_mismatches == 0) &&
             !rep.cached_count_mismatch &&
             !rep.coming_count_mismatch;
    return rep;
}

}  // namespace moe_turbo::residency::epoch
