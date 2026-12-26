#pragma once

// Domain POD types for opt-in Decode expert residency VRAM reclaim.
// Pure C++17 header: zero CUDA, OS, or engine dependencies.

#include <cstddef>
#include <cstdint>

namespace moe_turbo::residency::reclaim {

inline constexpr std::size_t kMiB = std::size_t(1) << 20;
inline constexpr std::size_t kAlign256 = 256u;
inline constexpr int kDefaultStageRows = 32;
inline constexpr std::size_t kDefaultArenaPiece = std::size_t(64) << 20;
inline constexpr std::size_t kQsaPartKMax = 512u;
inline constexpr std::size_t kQsaPartBlockSpan = 4096u;
inline constexpr std::size_t kQsaPartScratchCap = std::size_t(16) << 20;
inline constexpr int kRoVerifyMaxBurstRows = 15;
inline constexpr int kFdecOptimalSplitKeys = 256;
inline constexpr int kFdecRowsPerSplit = 32;

/// Operating mode selected by `MOE_TURBO_RESIDENCY_RECLAIM`.
enum class Mode : std::uint8_t {
    Off = 0,        ///< Default OFF: zero behavior or allocation change
    Audit = 1,      ///< Dry-run ledger only: estimates potential savings without changing allocations
    Workspace = 2,  ///< Pure lifecycle/workspace reclaim (0 change to reserve_mib, post_cache, or vpool slack)
    Full = 3,       ///< Workspace reclaim + already-owned vpool KV-step slack un-stranding (keeps kArenaPiece cushion)
};

/// Individual reclaim component flags (bitmask).
enum Feature : std::uint32_t {
    kNone = 0u,
    kSnapElide = 1u << 0,        ///< Elide unused recurrent snapshot slot under active RO verify (lazy fallback)
    kScoreSplit = 1u << 1,       ///< Split score_ into fixed decode score_few_ + VMM-lent prompt score_batch_
    kDenseTcPrompt = 1u << 2,    ///< Back DenseTc kept prompt scratch in VMM-lent prompt_map_
    kXqQ8Split = 1u << 3,        ///< Split xq_/q8_ into fixed decode *_few_ + VMM-lent prompt *_batch_
    kQsaSelectPrompt = 1u << 4,  ///< Back q4_qsa_select prefill partition scratch in VMM-lent prompt_map_
    kStageZeroFloor = 1u << 5,   ///< Unmap decode-lent stage_map_ to 0 bytes (vs 18 MiB floor) when unused in decode
    kPoolSlack = 1u << 6,        ///< Reduce already-owned vpool_ end_read slack from 2*kv_step to kArenaPiece when KV covers ahead
};

inline constexpr std::uint32_t kWorkspaceMask =
    kSnapElide | kScoreSplit | kDenseTcPrompt | kXqQ8Split | kQsaSelectPrompt | kStageZeroFloor;
inline constexpr std::uint32_t kFullMask = kWorkspaceMask | kPoolSlack;

/// Reason why a component stayed on the baseline path or triggered runtime fallback.
enum class BypassReason : std::uint8_t {
    None = 0,
    FeatureDisabled,
    AuditOnly,
    UnsupportedSplit,
    UnsupportedBatch,
    UnsupportedNoVmm,
    UnsupportedWindow,
    UnsupportedRows,
    UnsupportedNoGpuExperts,
    UnsupportedBasinKv,
    UnsupportedRoVerify,
    UnsupportedEmbeddedDraft,
    UnsupportedAllCached,
    UnsupportedFrozenExperts,
    UnsupportedStageActive,
    UnsupportedNonPool,
    InsufficientSavings,
    KvAheadUncovered,
    RuntimeFallbackMaterialized,
    Count,
};

struct Config {
    Mode mode = Mode::Off;
    std::uint32_t features = kNone;
    bool trace = false;
    bool parse_error = false;

    bool enabled() const noexcept { return mode != Mode::Off; }
    bool active() const noexcept { return mode == Mode::Workspace || mode == Mode::Full; }
    bool audit_only() const noexcept { return mode == Mode::Audit; }
    bool has(Feature f) const noexcept { return active() && (features & static_cast<std::uint32_t>(f)) != 0u; }
    bool audits(Feature f) const noexcept {
        return enabled() && (features & static_cast<std::uint32_t>(f)) != 0u;
    }
};

struct SnapElideInput {
    bool feature_on = false;
    bool audit_only = false;
    bool split = false;
    bool ro_verify_supported = false;
    bool has_embedded_draft = false;
    int batch = 0;
    int window = 0;
    int step_snap_slots = 0;
    std::size_t rec_dev_floats = 0;
    std::size_t snap_stride_floats = 0;
    std::size_t snap_elem_bytes = sizeof(float);
};

struct SnapElideDecision {
    bool eligible = false;
    bool apply = false;
    std::size_t baseline_bytes = 0;
    std::size_t reclaimable_bytes = 0;
    BypassReason bypass = BypassReason::None;
};

struct ScoreSplitInput {
    bool feature_on = false;
    bool audit_only = false;
    bool vmm = false;
    bool split = false;
    bool gpu_experts = false;
    bool basinkv_on = false;
    int max_dense_keys = 0;   // largest possible non-QSA span, including graph room()
    int batch = 0;
    int window = 0;
    int rows = 0;
    int stage_rows = kDefaultStageRows;
    int max_context = 0;
    int n_head = 0;
    int n_kv = 0;
    int head_dim = 0;
    int qsa_sel_cap = 0;
    int min_idx_block = 0;
    int chunk = 0;                // the backend's unchanged attend() launch width
    std::size_t score_floats = 0; // full layout computed by the backend
};

struct ScoreSplitPlan {
    bool eligible = false;
    bool apply = false;
    std::size_t batch_floats = 0;
    std::size_t few_floats = 0;
    int chunk_batch = 1;
    std::size_t baseline_bytes = 0;
    std::size_t few_bytes = 0;
    std::size_t batch_bytes = 0;
    std::size_t reclaimable_bytes = 0;
    BypassReason bypass = BypassReason::None;
};

struct XqQ8SplitInput {
    bool feature_on = false;
    bool audit_only = false;
    bool two_scratch = false;
    bool prompt_lends = false;
    int rows = 0;
    int cap_rows = 0;
    int stage_rows = kDefaultStageRows;
    int n_ff_exp = 0;
    int card_rows = 0;
    std::size_t xq_row_bytes = 0;
    std::size_t q8_qmax_row_bytes = 0;
    std::size_t q8_exp_row_bytes = 0;
};

struct XqQ8SplitPlan {
    bool eligible = false;
    bool apply = false;
    std::size_t xq_few_bytes = 0;
    std::size_t q8_few_bytes = 0;
    std::size_t xq_batch_bytes = 0;
    std::size_t q8_batch_bytes = 0;
    std::size_t baseline_bytes = 0;
    std::size_t few_total_bytes = 0;
    std::size_t reclaimable_bytes = 0;
    BypassReason bypass = BypassReason::None;
};

struct DenseTcPromptInput {
    bool feature_on = false;
    bool audit_only = false;
    bool prompt_lends = false;
    bool keep_scratch = false;
    int cap_rows = 0;
    std::size_t x_bf16_bytes = 0;
    std::size_t w_bf16_bytes = 0;
    std::size_t q8_act_bytes = 0;
    std::size_t q8_wscale_bytes = 0;
};

struct DenseTcPromptPlan {
    bool eligible = false;
    bool apply = false;
    std::size_t x_off = 0;
    std::size_t x_bytes = 0;
    std::size_t w_off = 0;
    std::size_t w_bytes = 0;
    std::size_t q8_act_off = 0;
    std::size_t q8_act_bytes = 0;
    std::size_t q8_wscale_off = 0;
    std::size_t q8_wscale_bytes = 0;
    std::size_t total_bytes = 0;
    std::size_t reclaimable_bytes = 0;
    BypassReason bypass = BypassReason::None;
};

struct QsaSelectPromptInput {
    bool feature_on = false;
    bool audit_only = false;
    bool prompt_lends = false;
    bool select_v2_on = false;
    int max_context = 0;
    int min_idx_block = 0;
    int max_rows = 0;
};

struct QsaSelectPromptPlan {
    bool eligible = false;
    bool apply = false;
    int parts = 0;
    std::size_t scratch_bytes = 0;
    std::size_t few_bytes = 0;
    std::size_t reclaimable_bytes = 0;
    BypassReason bypass = BypassReason::None;
};

struct StageZeroInput {
    bool feature_on = false;
    bool audit_only = false;
    bool pool_claimed = false;
    std::size_t stage_mapped = 0;
    std::size_t baseline_floor_mapped = 0;
};

struct StageZeroDecision {
    bool eligible = false;
    bool apply = false;
    std::size_t total_unmap_bytes = 0;
    std::size_t incremental_reclaim_bytes = 0;
    BypassReason bypass = BypassReason::None;
};

struct PoolSlackInput {
    bool feature_on = false;
    bool audit_only = false;
    bool pool_on = false;
    bool pool_claimed = false;
    std::int64_t pos = 0;
    std::int64_t kv_rows = 0;
    std::int64_t kv_ahead = 0;
    std::int64_t max_context = 0;
    std::size_t kv_step_bytes = 0;
    std::size_t arena_piece_bytes = kDefaultArenaPiece;
};

struct PoolSlackDecision {
    bool eligible = false;
    bool apply = false;
    std::size_t baseline_slack_bytes = 0;
    std::size_t effective_slack_bytes = 0;
    std::size_t reclaimable_bytes = 0;
    BypassReason bypass = BypassReason::None;
};

/// Logical device byte estimates. VMM page rounding and actual cache occupancy are separate.
struct VramLedger {
    std::size_t snap_baseline_bytes = 0;
    std::size_t snap_reclaimable_bytes = 0;
    std::size_t snap_applied_bytes = 0;

    std::size_t score_baseline_bytes = 0;
    std::size_t score_decode_bytes = 0;
    std::size_t score_reclaimable_bytes = 0;
    std::size_t score_applied_bytes = 0;

    std::size_t dense_tc_baseline_bytes = 0;
    std::size_t dense_tc_reclaimable_bytes = 0;
    std::size_t dense_tc_applied_bytes = 0;

    std::size_t xq_q8_baseline_bytes = 0;
    std::size_t xq_q8_decode_bytes = 0;
    std::size_t xq_q8_reclaimable_bytes = 0;
    std::size_t xq_q8_applied_bytes = 0;

    std::size_t qsa_select_baseline_bytes = 0;
    std::size_t qsa_select_decode_bytes = 0;
    std::size_t qsa_select_reclaimable_bytes = 0;
    std::size_t qsa_select_applied_bytes = 0;

    std::size_t stage_floor_baseline_bytes = 0;
    std::size_t stage_floor_reclaimable_bytes = 0;
    std::size_t stage_floor_applied_bytes = 0;

    std::size_t pool_slack_baseline_bytes = 0;
    std::size_t pool_slack_effective_bytes = 0;
    std::size_t pool_slack_reclaimable_bytes = 0;
    std::size_t pool_slack_applied_bytes = 0;

    // Documented non-reclaimable buffers kept intact to protect semantics/burst/margin.
    std::size_t kept_gdn_ro_bytes = 0;
    std::size_t kept_wlogits_bytes = 0;
    std::size_t kept_reserve_bytes = 0;
    std::size_t kept_post_cache_bytes = 0;
    std::size_t expert_slot_bytes = 0;

    std::size_t pre_cache_reclaimable_bytes() const noexcept {
        return snap_reclaimable_bytes + score_reclaimable_bytes + dense_tc_reclaimable_bytes +
               xq_q8_reclaimable_bytes + qsa_select_reclaimable_bytes;
    }

    std::size_t pre_cache_applied_bytes() const noexcept {
        return snap_applied_bytes + score_applied_bytes + dense_tc_applied_bytes +
               xq_q8_applied_bytes + qsa_select_applied_bytes;
    }

    std::size_t workspace_reclaimable_bytes() const noexcept {
        return pre_cache_reclaimable_bytes() + stage_floor_reclaimable_bytes;
    }

    std::size_t workspace_applied_bytes() const noexcept {
        return pre_cache_applied_bytes() + stage_floor_applied_bytes;
    }

    std::size_t total_reclaimable_bytes() const noexcept {
        return workspace_reclaimable_bytes() + pool_slack_reclaimable_bytes;
    }

    std::size_t total_applied_bytes() const noexcept {
        return workspace_applied_bytes() + pool_slack_applied_bytes;
    }

    std::size_t estimated_extra_experts(std::size_t bytes) const noexcept {
        return expert_slot_bytes > 0 ? (bytes / expert_slot_bytes) : 0u;
    }
};

struct Telemetry {
    std::uint64_t scratch_to_batch = 0;
    std::uint64_t scratch_to_few = 0;
    std::uint64_t snap_fallbacks = 0;
    std::uint64_t score_fallbacks = 0;
    std::uint64_t qsa_select_fallbacks = 0;
    std::uint64_t stage_zero_lends = 0;
    std::uint64_t stage_zero_restores = 0;
    std::uint64_t pool_slack_hits = 0;
    std::uint64_t pool_slack_bypasses = 0;
    std::uint64_t bypass_counts[static_cast<std::size_t>(BypassReason::Count)]{};
};

inline const char* mode_name(Mode m) noexcept {
    switch (m) {
        case Mode::Off: return "off";
        case Mode::Audit: return "audit";
        case Mode::Workspace: return "workspace";
        case Mode::Full: return "full";
    }
    return "off";
}

inline const char* bypass_name(BypassReason r) noexcept {
    switch (r) {
        case BypassReason::None: return "none";
        case BypassReason::FeatureDisabled: return "feature_disabled";
        case BypassReason::AuditOnly: return "audit_only";
        case BypassReason::UnsupportedSplit: return "split";
        case BypassReason::UnsupportedBatch: return "batch";
        case BypassReason::UnsupportedNoVmm: return "no_vmm";
        case BypassReason::UnsupportedWindow: return "window";
        case BypassReason::UnsupportedRows: return "rows";
        case BypassReason::UnsupportedNoGpuExperts: return "no_gpu_experts";
        case BypassReason::UnsupportedBasinKv: return "basinkv";
        case BypassReason::UnsupportedRoVerify: return "no_ro_verify";
        case BypassReason::UnsupportedEmbeddedDraft: return "embedded_draft";
        case BypassReason::UnsupportedAllCached: return "all_cached";
        case BypassReason::UnsupportedFrozenExperts: return "frozen_experts";
        case BypassReason::UnsupportedStageActive: return "stage_active";
        case BypassReason::UnsupportedNonPool: return "non_pool";
        case BypassReason::InsufficientSavings: return "insufficient_savings";
        case BypassReason::KvAheadUncovered: return "kv_ahead_uncovered";
        case BypassReason::RuntimeFallbackMaterialized: return "runtime_fallback";
        case BypassReason::Count: break;
    }
    return "unknown";
}

}  // namespace moe_turbo::residency::reclaim
