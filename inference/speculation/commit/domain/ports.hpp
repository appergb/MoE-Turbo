#pragma once

#include "types.hpp"

#include <cstddef>
#include <cstdint>

namespace moe_turbo::speculation::commit {

/// Port: validates pre-order DFS commit path and rollback invariants before in-place GPU compaction.
class ICommitValidator {
public:
    virtual ~ICommitValidator() = default;
    virtual CommitValidationResult validate(const CommitValidationInput& input) const noexcept = 0;
};

/// Port: pure deterministic policy controlling GDN conv4 FMA parity, CUDA FP16 QSA uniformity, and audit gating.
class ICommitPolicy {
public:
    virtual ~ICommitPolicy() = default;

    virtual bool ordered_conv_fma_for_tree(const CommitConfig& cfg) const noexcept = 0;
    virtual bool ordered_conv_fma_for_linear(const CommitConfig& cfg) const noexcept = 0;
    virtual bool qsa_f16_uniform_committed(const CommitConfig& cfg, bool is_tree_verify) const noexcept = 0;
    virtual bool should_audit_commit(const CommitConfig& cfg,
                                     bool need_compact,
                                     std::uint64_t audits_completed) const noexcept = 0;
};

/// Port: pure host-side reference comparators used by opt-in commit-slot auditing (never called on hot path).
class ICommitAuditEngine {
public:
    virtual ~ICommitAuditEngine() = default;

    virtual std::uint64_t hash_bytes(const void* data, std::size_t nbytes) const noexcept = 0;

    virtual std::uint64_t count_compacted_byte_mismatches(const std::uint8_t* pre_rows,
                                                          const std::uint8_t* post_rows,
                                                          std::size_t row_bytes,
                                                          int n_keep,
                                                          const std::int8_t* path_idx) const noexcept = 0;

    virtual std::uint64_t count_gdn_conv_shift_mismatches(const float* pre_past,
                                                          const float* post_past,
                                                          const float* pre_raw_qkv,
                                                          int conv_dim,
                                                          int n_keep,
                                                          const std::int8_t* path_idx) const noexcept = 0;

    virtual std::uint64_t count_gdn_rec_column_mismatches(const float* pre_col,
                                                          const float* post_col,
                                                          const float* pre_qkv,
                                                          const float* pre_alpha,
                                                          const float* pre_beta,
                                                          int v_heads,
                                                          int k_heads,
                                                          int h,
                                                          int j,
                                                          int n_keep,
                                                          const std::int8_t* path_idx,
                                                          float& max_abs_err_out,
                                                          std::uint32_t& max_ulp_out) const noexcept = 0;

    virtual std::uint64_t count_ple_hist_shift_mismatches(const float* pre_hist,
                                                          const float* post_hist,
                                                          const float* pre_ro_in,
                                                          int channels,
                                                          int hlen,
                                                          int n_keep,
                                                          const std::int8_t* path_idx) const noexcept = 0;

    virtual std::uint64_t count_qsa_pool_block_mismatches(const float* pre_raw_ring,
                                                          const float* compacted_kraw,
                                                          const float* w_k_norm,
                                                          const float* post_pool_f32,
                                                          int idx_dim,
                                                          int idx_block,
                                                          int n_rot,
                                                          float theta_scale,
                                                          float eps,
                                                          std::int64_t pos0,
                                                          std::int64_t turn0,
                                                          std::int64_t p_end,
                                                          bool pool_is_fp16,
                                                          float abs_tol,
                                                          float& max_abs_err_out) const noexcept = 0;
};

/// Port: bounded, allocation-free round and audit telemetry observer.
class ICommitObserver {
public:
    virtual ~ICommitObserver() = default;

    virtual void reset() noexcept = 0;
    virtual bool observe_round(const CommitConfig& cfg, const CommitRoundRecord& rec) noexcept = 0;
    virtual void observe_audit(const CommitSlotAuditResult& res) noexcept = 0;
    virtual CommitStats snapshot() const noexcept = 0;
};

}  // namespace moe_turbo::speculation::commit
