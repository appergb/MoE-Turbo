#pragma once

#include "../domain/ports.hpp"

namespace moe_turbo::speculation::commit {

/// Pure policy deciding FMA pinning, CUDA FP16 QSA uniform-committed scoring, and opt-in audit gating.
class CommitPolicy final : public ICommitPolicy {
public:
    bool ordered_conv_fma_for_tree(const CommitConfig& cfg) const noexcept override {
        return cfg.conv_fma == ConvFmaMode::Tree || cfg.conv_fma == ConvFmaMode::All;
    }

    bool ordered_conv_fma_for_linear(const CommitConfig& cfg) const noexcept override {
        return cfg.conv_fma == ConvFmaMode::All;
    }

    bool qsa_f16_uniform_committed(const CommitConfig& cfg, bool is_tree_verify) const noexcept override {
        return is_tree_verify && cfg.qsa_f16_uniform;
    }

    bool should_audit_commit(const CommitConfig& cfg,
                             bool need_compact,
                             std::uint64_t audits_completed) const noexcept override {
        if (!cfg.audit || cfg.audit_max <= 0) return false;
        if (audits_completed >= static_cast<std::uint64_t>(cfg.audit_max)) return false;
        return cfg.audit_all || need_compact;
    }
};

}  // namespace moe_turbo::speculation::commit
