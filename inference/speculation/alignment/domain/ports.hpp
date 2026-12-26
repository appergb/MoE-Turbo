#pragma once

#include "types.hpp"

namespace moe_turbo::speculation::alignment {

/// Pure policy port governing tree-verify parity fixes and opt-in width/co-execution alignment.
class IAlignmentPolicy {
public:
    virtual ~IAlignmentPolicy() = default;

    /// Chooses linear fused, tree fused, or unfused Q/K/V/idx_Q prep.
    virtual AttnPrepMode select_attn_prep(const AlignmentConfig& cfg,
                                          bool is_tree_verify,
                                          bool base_fused_eligible,
                                          bool has_device_at) const noexcept = 0;

    /// Returns true iff QSA block scoring must clamp to committed blocks [0, pos / idx_block).
    virtual bool use_uniform_committed_qsa(const AlignmentConfig& cfg,
                                           bool is_tree_verify) const noexcept = 0;

    /// Returns true iff wide_mmvq fast MMA (Q4_K/Q5_K/Q6_K) should run for `ncols <= 8`.
    virtual bool wide_mma_fast_enabled(const AlignmentConfig& cfg,
                                       bool env_fast_kq,
                                       int ncols) const noexcept = 0;

    /// Returns true iff Q6_K GR-up INT8 MMA should run for `rows <= 16`.
    virtual bool gr_mma_q6k_enabled(const AlignmentConfig& cfg,
                                    bool env_gr_mma,
                                    int rows) const noexcept = 0;

    /// Returns true iff `keep_budget=1` should clamp a probe-forced widening round back to linear.
    virtual bool should_clamp_probe_widening(const AlignmentConfig& cfg,
                                             bool probe_forced,
                                             int selected_nodes,
                                             int linear_budget) const noexcept = 0;
};

/// Pure observer port for request-level alignment telemetry and bounded per-round trace filtering.
class IAlignmentObserver {
public:
    virtual ~IAlignmentObserver() = default;

    virtual void reset() noexcept = 0;
    /// Records one verification round; returns true if the round should be printed under `cfg`.
    virtual bool observe_round(const AlignmentConfig& cfg, const RoundTraceEntry& entry) noexcept = 0;
    virtual AlignmentStats snapshot() const noexcept = 0;
};

}  // namespace moe_turbo::speculation::alignment
