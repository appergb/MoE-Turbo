#pragma once

#include "../domain/ports.hpp"

namespace moe_turbo::speculation::alignment {

/// Deterministic alignment policy enforcing tree-verify kernel parity and opt-in width invariance.
class AlignmentPolicy final : public IAlignmentPolicy {
public:
    AttnPrepMode select_attn_prep(const AlignmentConfig& cfg,
                                  bool is_tree_verify,
                                  bool base_fused_eligible,
                                  bool has_device_at) const noexcept override {
        if (!base_fused_eligible) return AttnPrepMode::Unfused;
        if (!is_tree_verify) return AttnPrepMode::LinearFused;
        if (cfg.attn_prep_tree && has_device_at) return AttnPrepMode::TreeFused;
        return AttnPrepMode::Unfused;
    }

    bool use_uniform_committed_qsa(const AlignmentConfig& cfg,
                                   bool is_tree_verify) const noexcept override {
        return is_tree_verify && cfg.qsa_uniform_committed;
    }

    bool wide_mma_fast_enabled(const AlignmentConfig& cfg,
                               bool env_fast_kq,
                               int ncols) const noexcept override {
        if (ncols < 1 || ncols > 8) return false;
        switch (cfg.wide_mma) {
            case WideMmaMode::Off:
                return env_fast_kq && ncols >= 3;
            case WideMmaMode::Native:
                return false;
            case WideMmaMode::Mma:
                return true;
        }
        return env_fast_kq && ncols >= 3;
    }

    bool gr_mma_q6k_enabled(const AlignmentConfig& cfg,
                            bool env_gr_mma,
                            int rows) const noexcept override {
        if (rows < 1 || rows > 16) return false;
        switch (cfg.gr_mma) {
            case GrMmaMode::Off:
                return env_gr_mma && rows >= 3;
            case GrMmaMode::Dp4a:
                return false;
            case GrMmaMode::Mma:
                return true;
        }
        return env_gr_mma && rows >= 3;
    }

    bool should_clamp_probe_widening(const AlignmentConfig& cfg,
                                     bool probe_forced,
                                     int selected_nodes,
                                     int linear_budget) const noexcept override {
        return cfg.keep_budget && probe_forced && linear_budget >= 1 && selected_nodes > linear_budget;
    }
};

}  // namespace moe_turbo::speculation::alignment
