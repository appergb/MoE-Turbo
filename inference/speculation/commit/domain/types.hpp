#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace moe_turbo::speculation::commit {

inline constexpr int kMaxCommitNodes = 8;
inline constexpr int kIdxRawRingSize = 32;
inline constexpr int kPleRingSize = 32;
inline constexpr int kGdnSdim = 128;
inline constexpr int kGdnConvTaps = 3;

enum class ConvFmaMode : std::uint8_t {
    Off = 0,   ///< Legacy unpinned expression in both linear and tree GDN conv4 kernels.
    Tree = 1,  ///< Explicit left-to-right fmaf order in tree RO conv4 kernel only (zero linear impact).
    All = 2,   ///< Explicit left-to-right fmaf order in both linear RO and tree RO conv4 kernels.
};

inline constexpr const char* conv_fma_mode_name(ConvFmaMode mode) noexcept {
    switch (mode) {
        case ConvFmaMode::Off:
            return "off";
        case ConvFmaMode::Tree:
            return "tree";
        case ConvFmaMode::All:
            return "all";
    }
    return "tree";
}

enum class CommitViolation : std::uint8_t {
    None = 0,
    InvalidKeepCount = 1,
    InvalidWindowSize = 2,
    RootNotZero = 3,
    PathNotStrictlyIncreasing = 4,
    PathExceedsWindow = 5,
    InvalidTreeParentEdge = 6,
    InvalidTreeDepth = 7,
    MissingCompactTable = 8,
    MissingQsaStash = 9,
};

inline constexpr const char* commit_violation_name(CommitViolation v) noexcept {
    switch (v) {
        case CommitViolation::None:
            return "none";
        case CommitViolation::InvalidKeepCount:
            return "invalid_keep_count";
        case CommitViolation::InvalidWindowSize:
            return "invalid_window_size";
        case CommitViolation::RootNotZero:
            return "root_not_zero";
        case CommitViolation::PathNotStrictlyIncreasing:
            return "path_not_strictly_increasing";
        case CommitViolation::PathExceedsWindow:
            return "path_exceeds_window";
        case CommitViolation::InvalidTreeParentEdge:
            return "invalid_tree_parent_edge";
        case CommitViolation::InvalidTreeDepth:
            return "invalid_tree_depth";
        case CommitViolation::MissingCompactTable:
            return "missing_compact_table";
        case CommitViolation::MissingQsaStash:
            return "missing_qsa_stash";
    }
    return "unknown";
}

struct CommitConfig {
    bool validate_commit_path = true;   ///< Host O(n) pre-commit path & tree-edge guard (zero GPU sync).
    bool qsa_f16_uniform = true;        ///< Forward uniform_committed to CUDA FP16 QSA scorer on tree verify.
    ConvFmaMode conv_fma = ConvFmaMode::Tree;  ///< Explicit left-to-right FMA order for GDN conv4.
    bool trace = false;                 ///< Low-overhead per-branched-round commit telemetry (default OFF).
    int trace_max = 64;                 ///< Max per-round commit trace lines emitted per request.
    bool audit = false;                 ///< Opt-in diagnostic pre-vs-post GPU slot readback audit (default OFF).
    bool audit_all = false;             ///< When audit=1, also audit spine-only (non-compacted) tree commits.
    bool audit_fail_fast = false;       ///< When audit=1, throw on first detected slot mismatch.
    int audit_max = 8;                  ///< Max audited tree commits per request when audit=1.
    bool valid = true;                  ///< False iff env string was malformed (fail-closed to defaults).
};

struct CommitValidationInput {
    int n_keep = 0;
    int window_n = 0;
    bool tree_is_linear = false;
    bool has_kv_compact_table = false;
    bool has_qsa_ro_stash = false;
    std::array<std::int8_t, kMaxCommitNodes> path_idx{};
    std::array<std::int8_t, kMaxCommitNodes> tree_parent{};
    std::array<std::int8_t, kMaxCommitNodes> tree_depth{};
};

struct CommitValidationResult {
    bool ok = false;
    bool need_compact = false;
    CommitViolation violation = CommitViolation::None;
    int failing_step = -1;
};

struct CommitSlotAuditResult {
    std::int64_t pos0 = 0;
    int n_keep = 0;
    int window_n = 0;
    bool need_compact = false;
    std::array<std::int8_t, kMaxCommitNodes> path_idx{};

    int kv_layers_checked = 0;
    int qsa_layers_checked = 0;
    int gdn_layers_checked = 0;
    int idx_pool_blocks_checked = 0;

    std::uint64_t kv_mismatches = 0;
    std::uint64_t df2_mismatches = 0;
    std::uint64_t kraw_mismatches = 0;
    std::uint64_t idx_ring_mismatches = 0;
    std::uint64_t idx_pool_mismatches = 0;
    std::uint64_t gdn_conv_mismatches = 0;
    std::uint64_t gdn_rec_mismatches = 0;
    std::uint64_t ple_hist_mismatches = 0;
    std::uint64_t ple_ring_mismatches = 0;

    float idx_pool_max_abs_err = 0.0f;
    float gdn_rec_max_abs_err = 0.0f;
    std::uint32_t gdn_rec_max_ulp = 0;

    bool passed() const noexcept {
        return kv_mismatches == 0 && df2_mismatches == 0 && kraw_mismatches == 0 &&
               idx_ring_mismatches == 0 && idx_pool_mismatches == 0 && gdn_conv_mismatches == 0 &&
               gdn_rec_mismatches == 0 && ple_hist_mismatches == 0 && ple_ring_mismatches == 0;
    }
};

struct CommitRoundRecord {
    std::uint64_t round_idx = 0;
    std::int64_t pos0 = 0;
    int window_n = 0;
    int n_acc = 0;
    int idx_block = 4;
    bool branched = false;
    bool took_alt = false;
    bool need_compact = false;
    std::int32_t next_token = -1;
    std::array<std::int8_t, kMaxCommitNodes> cpath{};
    std::array<std::int32_t, kMaxCommitNodes> acc_tokens{};
};

struct CommitStats {
    std::uint64_t total_rounds = 0;
    std::uint64_t branched_rounds = 0;
    std::uint64_t alt_hit_rounds = 0;
    std::uint64_t compacted_commits = 0;
    std::uint64_t trace_lines_emitted = 0;
    std::uint64_t audits_run = 0;
    std::uint64_t audits_passed = 0;
    std::uint64_t audits_failed = 0;
    std::int64_t first_branched_pos = -1;
    std::int64_t first_alt_hit_pos = -1;
    std::int64_t first_audit_fail_pos = -1;
};

}  // namespace moe_turbo::speculation::commit
