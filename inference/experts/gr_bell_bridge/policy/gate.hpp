#pragma once

#include "../domain/types.hpp"

#include <cstdint>

namespace moe_turbo::experts::gr_bell_bridge {

namespace detail {

inline bool aligned_to(const void* p, uintptr_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u;
}

inline constexpr int rows_bucket_for(int rows) noexcept {
    if (rows <= 1) return 1;
    if (rows <= 2) return 2;
    if (rows <= 4) return 4;
    if (rows <= 8) return 8;
    return 16;
}

}  // namespace detail

// Pure host eligibility gate for the fused B.hc_ffn GR-up + 8-slice Router + single bell bridge.
// Strictly preserves exact routing, FP32/Q8_1/BF16 arithmetic and reduction order, weights, precision,
// and state. Zero CUDA or environment dependencies.
inline BypassReason evaluate_bridge_gate(const Config& cfg,
                                         const BridgeGateInput& in,
                                         BridgePlan& out) noexcept {
    out = BridgePlan{};
    if (!cfg.enabled()) return BypassReason::Disabled;

    // Context guard:
    //   - whole_rec == true: whole-pass CUDA Graph capture OR whole-pass run_direct() fallback
    //     where layer_head() is guaranteed to be followed immediately by moe_card_ring() -> moe_shared() -> moe_card().
    //   - !recording && !graphs_enabled: unrecorded non-graph direct pass (e.g. diagnostic event probes)
    //     where standalone per-layer L.heads graph caching is inactive and moe_card_ring() runs in lockstep.
    const bool ctx_ok = in.whole_rec || (!in.recording && !in.graphs_enabled);
    if (!ctx_ok || in.dump || in.diverge_capture || in.block_pass || in.side_shgate_pending) {
        return BypassReason::ContextIneligible;
    }

    if (!in.bell_active || !in.bell_early_ring || in.bell_defer || in.has_ecard || in.router_rows_to_host) {
        return BypassReason::BellIneligible;
    }

    if (!in.layer_moe || in.batched || in.layer_card_disabled || !in.mmvq_ids_supported || !in.card_moe_ready) {
        return BypassReason::LayerIneligible;
    }

    if (in.tail_skip_or_renorm || in.route_bias_or_consensus || in.ahead_active || in.bf16_wide_override) {
        return BypassReason::RoutingOptionMismatch;
    }

    if (in.n_expert != kExperts || in.n_used != kUsed || in.n_embd != kEmbd ||
        in.hc != kHc || in.hc_dim != kHcDim || in.hc_lr != kHcLr ||
        in.bell_jobs_cap != kMaxBellJobs || in.stage_rows < 2) {
        return BypassReason::ShapeMismatch;
    }

    const int max_rows_mode = cfg.allows_wide() ? kMaxRows : kShortRows;
    if (in.rows < 1 || in.rows > max_rows_mode || in.rows >= in.stage_rows) {
        return BypassReason::RowsOutOfRange;
    }

    const bool wide = in.rows > kShortRows;
    if (!wide && in.rows >= 3 && in.force_short_down_mma) {
        return BypassReason::GrPathMismatch;
    }
    // All supported widths fit the native queue in a single publication.
    if (in.bell_chunk_rows != 0 || in.rows * in.n_used > in.bell_jobs_cap)
        return BypassReason::BellIneligible;
    if (wide && !in.gr_lo_q8_ptr) return BypassReason::MissingBuffer;
    if (wide && !in.gr_down_mma_enabled) return BypassReason::DownMmaUnavailable;

    // GR weights check: B.hc_ffn must be Q8_0 (scale=1.0), non-FP8, non-Q8Planes, with either merged
    // down_inject [hc_dim -> hc_lr + hc] or no inject [hc_dim -> hc_lr], and Q8_0 up [hc_lr -> hc_dim].
    if (in.hc_fp8_active || in.gr_planes_mma_active || !in.q_first || in.gr_has_split_inject) {
        return BypassReason::GrPathMismatch;
    }
    const int expected_down_out = in.gr_has_merged_down_inject ? (kHcLr + kHc) : kHcLr;
    if (in.gr_norm_ptr == nullptr || in.gr_down_ptr == nullptr || in.gr_up_ptr == nullptr ||
        in.gr_down_type != kTypeQ8_0 || in.gr_down_scale != 1.0f ||
        in.gr_down_n_in != kHcDim || in.gr_down_n_out != expected_down_out ||
        in.gr_up_type != kTypeQ8_0 || in.gr_up_scale != 1.0f ||
        in.gr_up_n_in != kHcLr || in.gr_up_n_out != kHcDim) {
        return BypassReason::GrPathMismatch;
    }
    if (in.gr_has_merged_down_inject && in.out_inj_ptr == nullptr) {
        return BypassReason::MissingBuffer;
    }

    // Router weights check: BF16 [256, 2048] scale=1.0; if fuse_sh_gate is active and async side is wanted,
    // verify sh_gate_inp is BF16 [1, 2048] scale=1.0.
    if (in.gate_ptr == nullptr || in.gate_type != kTypeBf16 || in.gate_scale != 1.0f ||
        in.gate_n_in != kEmbd || in.gate_n_out != kExperts) {
        return BypassReason::RouterWeightMismatch;
    }

    const bool sh_gate_bf16_ok =
        in.fuse_sh_gate && in.sh_gate_ptr != nullptr && in.sg_ptr != nullptr &&
        in.sh_gate_type == kTypeBf16 && in.sh_gate_scale == 1.0f &&
        in.sh_gate_n_in == kEmbd && in.sh_gate_n_out == 1 &&
        detail::aligned_to(in.sh_gate_ptr, 16u);

    // Required buffers
    if (in.r_ptr == nullptr || in.ao_ptr == nullptr || in.prev_inj_ptr == nullptr ||
        in.gr_xn_ptr == nullptr || in.q8_ptr == nullptr || in.gr_lo_ptr == nullptr ||
        in.gr_gate_ptr == nullptr || in.xn_ptr == nullptr || in.hx_ptr == nullptr ||
        in.rl_ptr == nullptr || in.ids_ptr == nullptr || in.wts_ptr == nullptr ||
        in.slots_ptr == nullptr || in.bell_ptr == nullptr || in.bell_seq_ptr == nullptr ||
        in.cnt_ptr == nullptr || (!wide && in.gr_q8_cnt_ptr == nullptr)) {
        return BypassReason::MissingBuffer;
    }

    // Alignment guards for vectorized 128-bit float4 / uint4 loads & stores
    if (!detail::aligned_to(in.gate_ptr, 16u) ||
        !detail::aligned_to(in.xn_ptr, 16u) ||
        !detail::aligned_to(in.hx_ptr, 16u) ||
        !detail::aligned_to(in.gr_gate_ptr, 16u) ||
        !detail::aligned_to(in.rl_ptr, 4u) ||
        (in.xq_ptr != nullptr && !detail::aligned_to(in.xq_ptr, 4u)) ||
        (in.gr_lo_q8_ptr != nullptr && !detail::aligned_to(in.gr_lo_q8_ptr, 4u))) {
        return BypassReason::MisalignedPointer;
    }

    out.rows = in.rows;
    out.max_rows_bucket = detail::rows_bucket_for(in.rows);
    out.use_down_mma = wide;
    out.inline_lo_quant = !wide;
    out.defer_xq = (in.xq_ptr != nullptr);
    out.async_side_shgate = cfg.wants_async_side() && in.has_side_stream && sh_gate_bf16_ok;
    out.defer_sh_gate = in.fuse_sh_gate && !out.async_side_shgate;
    out.build_groups = in.want_group && in.rows >= 2 && (in.rows * kUsed <= kMaxGroupSlots) &&
                       (in.grp_ptr != nullptr);
    return BypassReason::None;
}

}  // namespace moe_turbo::experts::gr_bell_bridge
