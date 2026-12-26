#pragma once

// Pure host-side eligibility gate and launch-plan builder for early_dispatch.
// Zero environment reads, zero global state, zero CUDA runtime headers: 100%
// deterministic and unit-testable offline.

#include "../domain/types.hpp"

#include <cstdint>

namespace moe_turbo::experts::early_dispatch {

inline constexpr bool is_aligned_16(const void* p) noexcept {
    return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & (kAlign16 - 1u)) == 0u;
}

/// Choose dedicated float4 h_x_ PCIe copy CTAs so 64 KiB (rows=8) transfers at
/// full PCIe Gen4 x8 write bandwidth in parallel with the 64 router GEMV CTAs,
/// while keeping total CTAs <= 69 (< 72 = 2 CTAs/SM on 36-SM RTX 4070 Laptop).
inline constexpr int select_copy_ctas(int rows) noexcept {
    if (rows <= 1) return 1;
    if (rows <= 3) return 2;
    return 4;
}

/// Choose fan-out block count (512 threads/CTA, 1 float4 = 16 B per lane) for
/// vectorized 128-bit bell return. Matches bell-fan scaling without excess polling.
inline constexpr int select_return_blocks(int elements) noexcept {
    if (elements >= 8192) return 4;
    if (elements >= 4096) return 2;
    return 1;
}

/// Strict pre-bell eligibility evaluation. Returns BypassReason::None and fills
/// `out` ONLY when the fused single-launch kernel is provably bit-identical to
/// the original router_scores + route_card + count_picks + publish_cold_jobs
/// (+ optional poly_moe_group<64>) sequence.
inline BypassReason evaluate_pre_bell(const PolicyConfig& cfg, const PreBellGateInput& in,
                                      PreBellPlan& out) noexcept {
    out = PreBellPlan{};
    if (!cfg.uses_pre_bell()) return BypassReason::Disabled;

    // Only fire inside whole_rec_ loops (run()/step()/step_batch() whole-pass graph
    // capture and whole-pass run_direct() fallback), where moe_card_ring() is
    // guaranteed to run immediately after layer_head(). Rejects both standalone
    // L.heads graph recording and non-whole up()/on_card() paths that skip
    // moe_card_ring() and would otherwise double-ring in moe_card().
    if (!in.whole_rec) return BypassReason::NotWholeOrDirect;

    if (!in.bell_active || !in.bell_early_ring) return BypassReason::BellInactive;
    if (in.bell_defer) return BypassReason::DeferredBell;
    if (in.block_pass) return BypassReason::BlockPass;
    if (in.dump) return BypassReason::DumpActive;
    if (in.has_ecard) return BypassReason::ExternalCard;
    if (in.tail_skip_or_renorm) return BypassReason::TailFilterActive;
    if (in.route_bias_or_consensus) return BypassReason::RouteBiasActive;
    if (in.bf16_tc_or_wide_override) return BypassReason::WideOrTcBf16Override;

    if (!in.layer_moe || in.batched || in.layer_card_disabled || !in.mmvq_ids_supported ||
        !in.card_moe_ready || in.router_rows_to_host || in.ahead_active) {
        return BypassReason::LayerUnsupported;
    }

    if (in.rows < 1 || in.rows > kMaxRows) return BypassReason::RowsOutOfRange;
    if (in.stage_rows > 0 && in.rows >= in.stage_rows) return BypassReason::RowsOutOfRange;
    if (in.bell_jobs_cap < in.rows * kUsedExperts) return BypassReason::RowsOutOfRange;
    if (in.bell_chunk_rows > 0 && in.rows > in.bell_chunk_rows) return BypassReason::DualBell;

    if (in.n_expert != kExperts || in.n_used != kUsedExperts || in.n_embd != kEmbd) {
        return BypassReason::GeometryMismatch;
    }

    if (in.gate_type != kTypeBf16 || in.gate_scale != 1.0f ||
        in.gate_n_in != kEmbd || in.gate_n_out != kExperts) {
        return BypassReason::WeightTypeOrScale;
    }

    if (!is_aligned_16(in.gate_ptr) || !is_aligned_16(in.xn_ptr) || !is_aligned_16(in.hx_ptr)) {
        return BypassReason::PointerNullOrUnaligned;
    }
    if (in.rl_ptr == nullptr || in.ids_ptr == nullptr || in.wts_ptr == nullptr ||
        in.slots_ptr == nullptr || in.bell_ptr == nullptr || in.bell_seq_ptr == nullptr ||
        in.done_cnt_ptr == nullptr) {
        return BypassReason::PointerNullOrUnaligned;
    }

    bool run_sh_cta = false;
    bool defer_sh = false;
    if (in.fuse_sh_gate) {
        if (cfg.defers_shgate()) {
            // Defer sh_gate_inp GEMV into moe_shared strictly after bell->ring.
            run_sh_cta = false;
            defer_sh = true;
        } else {
            if (in.sh_gate_type != kTypeBf16 || in.sh_gate_scale != 1.0f ||
                in.sh_gate_n_in != kEmbd || in.sh_gate_n_out != 1) {
                return BypassReason::WeightTypeOrScale;
            }
            if (!is_aligned_16(in.sh_gate_ptr) || in.sg_ptr == nullptr) {
                return BypassReason::PointerNullOrUnaligned;
            }
            run_sh_cta = true;
            defer_sh = false;
        }
    }

    out.rows = in.rows;
    out.copy_ctas = select_copy_ctas(in.rows);
    out.run_sh_gate_cta = run_sh_cta;
    out.defer_sh_gate = defer_sh;
    out.build_groups = in.want_group && in.rows > 1 && in.rows * kUsedExperts <= kMaxBellJobs &&
                       in.grp_ptr != nullptr;
    return BypassReason::None;
}

/// Strict eligibility evaluation for vectorized 128-bit bell return.
inline BypassReason evaluate_return(const PolicyConfig& cfg, const ReturnGateInput& in,
                                    ReturnPlan& out) noexcept {
    out = ReturnPlan{};
    if (!cfg.uses_vec4_return()) return BypassReason::Disabled;
    if (in.is_profile_mode || in.verify_q8_taking) return BypassReason::ReturnProfileOrVerifyQ8;
    if (in.elements <= 0 || (in.elements & 3) != 0) return BypassReason::ReturnAlignmentOrSize;
    if (in.bell_ptr == nullptr || in.seq_ptr == nullptr ||
        !is_aligned_16(in.hy_ptr) || !is_aligned_16(in.acc_ptr)) {
        return BypassReason::ReturnAlignmentOrSize;
    }
    out.elements = in.elements;
    out.blocks = select_return_blocks(in.elements);
    return BypassReason::None;
}

}  // namespace moe_turbo::experts::early_dispatch
