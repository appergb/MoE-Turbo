#pragma once

// Pure host eligibility gate and persistent-grid planner for active_rows.
// Zero environment reads, zero CUDA runtime headers, 100% deterministic offline.

#include "../domain/codec.hpp"
#include "../domain/types.hpp"

#include <cstddef>
#include <cstdint>

namespace moe_turbo::experts::compute::active_rows {

inline constexpr bool format_supported(int type) noexcept {
    return type == kTypeQ4K || type == kTypeQ5K || type == kTypeQ6K;
}

inline constexpr bool is_aligned(std::uintptr_t addr, std::size_t align) noexcept {
    return addr != 0u && (addr & (align - 1u)) == 0u;
}

inline constexpr bool offset_aligned(int type, std::size_t byte_offset) noexcept {
    const std::size_t align = codec::weight_fast_align(type);
    return (byte_offset & (kMinScalarAlignBytes - 1u)) == 0u && (byte_offset & (align - 1u)) == 0u;
}

inline constexpr bool down_single_step(int n_ff) noexcept {
    return n_ff == kSingleStepDim;
}

/// Choose a fixed persistent grid size at CUDA Graph capture time that:
///  - saturates all SMs (`sm_count * ctas_per_sm`),
///  - never exceeds the worst-case number of active tasks (`max_tasks`),
///  - stays strictly bounded in [1, kMaxPersistentCtas].
inline constexpr int select_persistent_ctas(int max_tasks, int sm_count, int ctas_per_sm) noexcept {
    if (max_tasks <= 0) return 0;
    const int eff_sm = sm_count > 0 ? sm_count : 36;
    const int eff_mult = ctas_per_sm > 0 ? ctas_per_sm : kDefaultCtasPerSm;
    int target = eff_sm * eff_mult;
    if (target < kMinPersistentCtas) target = kMinPersistentCtas;
    if (target > kMaxPersistentCtas) target = kMaxPersistentCtas;
    return max_tasks < target ? max_tasks : target;
}

/// Evaluate whether active_rows takes this poly_moe_fused_run() invocation.
/// When returning BypassReason::None, fills `out` with the exact CUDA Graph launch plan.
inline BypassReason evaluate_dispatch(const PolicyConfig& cfg, const DispatchInput& in,
                                      LaunchPlan& out) noexcept {
    out = LaunchPlan{};
    if (!cfg.enabled()) return BypassReason::Disabled;
    if (!in.sm_ok) return BypassReason::ArchUnsupported;
    if (!format_supported(in.gu_type) || !format_supported(in.d_type)) {
        return BypassReason::FormatUnsupported;
    }
    if (in.n_tok < 1 || in.n_used < 1) return BypassReason::RowsOrSlotsOutOfRange;
    const std::int64_t rr64 = static_cast<std::int64_t>(in.n_tok) * static_cast<std::int64_t>(in.n_used);
    if (rr64 < 1 || rr64 > kMaxActiveSlots) return BypassReason::RowsOrSlotsOutOfRange;
    const int rr = static_cast<int>(rr64);

    if (in.n_embd < kMinBlockPairK || in.n_embd > kMaxDim || (in.n_embd % kMinBlockPairK) != 0) {
        return BypassReason::GeometryUnsupported;
    }
    if (in.n_ff < kMinBlockPairK || in.n_ff > kMaxDim || (in.n_ff % kMinBlockPairK) != 0) {
        return BypassReason::GeometryUnsupported;
    }

    if (!offset_aligned(in.gu_type, in.up_off) || !offset_aligned(in.d_type, in.down_off)) {
        return BypassReason::OffsetUnaligned;
    }

    if (!in.has_table || !in.has_ids || !is_aligned(in.xq_addr, kInputAlignBytes) ||
        !is_aligned(in.hq_addr, kInputAlignBytes) || in.out_addr == 0u) {
        return BypassReason::BufferOrPointerInvalid;
    }

    if (!is_aligned(in.grp_addr, 16u) || in.grp_bytes < sizeof(ActiveRowsPlan)) {
        return BypassReason::GroupBufferMissing;
    }

    // For single-row all-resident calls (n_tok == 1 and no CPU placeholder), there are no
    // duplicate experts and no placeholder experts to compact, so launching a separate plan
    // kernel would add pure overhead. Defer cleanly to existing short_rows / baseline.
    if (in.n_tok == 1 && !in.has_cpu_placeholder) {
        return BypassReason::SingleRowNoPlaceholder;
    }

    const int gu_tiles_x = in.n_ff / kGuTileRows;
    const int dn_tiles_x = (in.n_embd + kDownTileRows - 1) / kDownTileRows;
    const int max_gu_tasks = rr * gu_tiles_x;
    const int max_dn_tasks = rr * dn_tiles_x;
    const int ctas_per_sm = cfg.ctas_per_sm();

    out.rr = rr;
    out.gu_tiles_x = gu_tiles_x;
    out.dn_tiles_x = dn_tiles_x;
    out.baseline_gu_ctas = max_gu_tasks;
    out.baseline_dn_ctas = max_dn_tasks;
    out.gu_grid_ctas = select_persistent_ctas(max_gu_tasks, in.sm_count, ctas_per_sm);
    out.dn_grid_ctas = select_persistent_ctas(max_dn_tasks, in.sm_count, ctas_per_sm);
    out.plan_threads = (rr <= 64) ? 64 : kPlanThreads;
    out.down_single_step = down_single_step(in.n_ff);
    out.work_steal = cfg.uses_work_stealing();
    out.trace = cfg.trace;
    return BypassReason::None;
}

}  // namespace moe_turbo::experts::compute::active_rows
