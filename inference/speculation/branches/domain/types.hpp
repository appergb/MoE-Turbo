#pragma once

#include <array>
#include <cstdint>

namespace moe_turbo::speculation::branches {

inline constexpr int kMaxTreeNodes = 8;
inline constexpr int kMaxTreeDrafts = kMaxTreeNodes - 1;
inline constexpr int kMaxQsaIdxBlock = 16;
inline constexpr int kQsaIdxRawRing = 32;
inline constexpr int kMaxQsaIdxDim = 256;

/// Immutable configuration parsed once from MOE_TURBO_BRANCH_VERIFY.
/// Default OFF (`enabled == false`, `valid == true`): zero behavior change unless opted in.
struct BranchConfig {
    bool enabled = false;
    bool valid = true;

    /// Hard upper bound on verify window nodes (anchor + drafts), strictly <= 8.
    int max_window = kMaxTreeNodes;
    /// Maximum number of branching parent nodes in the tree (1 = strict single-branch).
    int max_forks = 1;
    /// Maximum children per parent node (2 = binary fork at most).
    int max_width = 2;
    /// Maximum depth (0 = anchor) at which a fork may originate.
    int max_fork_depth = 2;
    /// Maximum number of nodes allocated to the secondary branch (replacing deep spine tail).
    int max_branch_nodes = 3;

    /// High-entropy gate: fork only when parent's top-1 conditional prob < parent_top1_cap.
    float parent_top1_cap = 0.68f;
    /// Minimum conditional probability for the runner-up token at the fork parent.
    float min_alt_prob = 0.16f;
    /// Discount applied to the fork-opening edge during GPU best-first candidate selection.
    float fork_select_penalty = 0.72f;
    /// Softmax temperature and depth decay used inside select_tree_kernel.
    float tree_temp = 1.0f;
    float tree_decay = 0.98f;

    /// Host-side multiplicative verify latency penalty for cold-expert divergence on branched rounds.
    double partial_branch_penalty = 0.08;
    double cached_branch_penalty = 0.03;
    /// Minimum relative tokens/ms improvement required over the best linear chain to keep a branch.
    double min_rate_gain = 1.02;
    /// Strictly replace deep spine tail without widening past the linear window budget.
    bool replace_tail_only = true;
    /// Stress-validation-only mode (`probe=1` / `stress=1`, default OFF):
    /// within the exact same safety/eligibility boundaries (never relaxing CUDA/single-seq/T=0/QSA/<=8),
    /// prioritizes constructing and verifying a valid non-linear single-branch candidate on eligible rounds
    /// so Gate B bit-exact state-probe tests can confirm `alt_hits > 0`.
    bool force_branch_probe = false;
    /// Emit per-request summary telemetry to stderr when true (never stdout, never when OFF).
    bool trace = false;

    constexpr bool active() const noexcept { return enabled && valid; }
};

/// Parameters forwarded by value to DFlash2's CUDA select_tree_kernel.
/// Stock defaults reproduce upstream Lattice-DDTree bit-for-bit when MOE_TURBO_BRANCH_VERIFY is OFF.
struct BranchSelectParams {
    int max_forks = 2;
    int max_fork_depth = 7;
    int max_branch_nodes = 7;
    float fork_parent_cap = 0.78f;
    float fork_min_cond = 0.14f;
    float fork_penalty = 0.65f;
    int emit_cond_prob = 0;      ///< 0 = stock (joint prob on trees), 1 = exact conditional edge prob
    int force_branch_probe = 0;  ///< 0 = normal/stock, 1 = stress-validation probe (guarantees a distinct fork)
};

inline constexpr BranchSelectParams make_select_params(const BranchConfig& cfg) noexcept {
    if (!cfg.active()) return BranchSelectParams{};
    if (cfg.force_branch_probe) {
        return BranchSelectParams{
            cfg.max_forks,
            cfg.max_fork_depth,
            cfg.max_branch_nodes,
            1.01f,
            0.0f,
            1.0f,
            1,
            1,
        };
    }
    return BranchSelectParams{
        cfg.max_forks,
        cfg.max_fork_depth,
        cfg.max_branch_nodes,
        cfg.parent_top1_cap,
        cfg.min_alt_prob,
        cfg.fork_select_penalty,
        1,
        0,
    };
}

/// Fail-closed reason codes for 4-stage diagnostics (eligibility / selector / gate+budget / cost).
enum class FallbackReason : std::uint8_t {
    None = 0,
    // Stage 1: Eligibility
    Disabled,
    NonCudaOrUnsupportedBackend,
    MultiRequestOrBatch,
    NonGreedySampling,
    WindowOutOfRange,
    MissingDrafterOrRoState,
    UnsupportedKvLayout,
    DenseOnlyAttnPastLimit,
    QsaNotReadyOrScratchSmall,
    ContextFull,
    PostPlanVerifyIneligible,
    // Stage 2: Drafter selection / main-loop guard
    DrafterTreeModeOff,
    LinearCandidateFromDrafter,
    InvalidTopologyOrDuplicateSibling,
    MainLoopGuardSkipped,
    // Stage 3: Entropy gate / window budget
    ForkDepthExceeded,
    ForkEntropyGateFiltered,
    LinearBudgetTooSmallForReplace,
    // Stage 4: Cost / throughput rate
    BranchBelowRateThreshold,
};

inline constexpr std::size_t kFallbackReasonCount = 20;

inline constexpr bool is_eligibility_reason(FallbackReason r) noexcept {
    const auto v = static_cast<std::uint8_t>(r);
    return v >= static_cast<std::uint8_t>(FallbackReason::Disabled) &&
           v <= static_cast<std::uint8_t>(FallbackReason::PostPlanVerifyIneligible);
}

inline constexpr const char* fallback_reason_name(FallbackReason r) noexcept {
    switch (r) {
        case FallbackReason::None: return "none";
        case FallbackReason::Disabled: return "disabled";
        case FallbackReason::NonCudaOrUnsupportedBackend: return "non_cuda";
        case FallbackReason::MultiRequestOrBatch: return "multi_req";
        case FallbackReason::NonGreedySampling: return "non_greedy";
        case FallbackReason::WindowOutOfRange: return "window_range";
        case FallbackReason::MissingDrafterOrRoState: return "no_ro_or_df2";
        case FallbackReason::UnsupportedKvLayout: return "kv_layout";
        case FallbackReason::DenseOnlyAttnPastLimit: return "dense_attn_limit";
        case FallbackReason::QsaNotReadyOrScratchSmall: return "qsa_not_ready";
        case FallbackReason::ContextFull: return "ctx_full";
        case FallbackReason::PostPlanVerifyIneligible: return "post_elig";
        case FallbackReason::DrafterTreeModeOff: return "df2_tree_off";
        case FallbackReason::LinearCandidateFromDrafter: return "sel_linear";
        case FallbackReason::InvalidTopologyOrDuplicateSibling: return "topo_err";
        case FallbackReason::MainLoopGuardSkipped: return "guard_skip";
        case FallbackReason::ForkDepthExceeded: return "gate_depth";
        case FallbackReason::ForkEntropyGateFiltered: return "gate_entropy";
        case FallbackReason::LinearBudgetTooSmallForReplace: return "budget_small";
        case FallbackReason::BranchBelowRateThreshold: return "cost_rate";
        default: return "unknown";
    }
}

/// Runtime snapshot evaluated by the fail-closed CUDA eligibility gate.
struct EligibilityInputs {
    bool is_cuda = false;
    bool is_single_request = false;      ///< batch == 0, !rows_of, !split, !next, !pass, !loop, !dump
    bool is_decode_step = false;         ///< !in_read, !in_keep_replay, images.empty(), valid bound
    bool is_greedy_t0 = false;           ///< temperature <= 0, no grammar, no leviathan, no follow
    bool has_dflash2_drafter = false;    ///< df2 != nullptr && block_size >= 3 (not DMTP)
    bool has_ro_verify = false;          ///< ro_verify_supported && d_gdn_ro && d_tree && d_kv_compact
    bool has_gpu_kv_only = false;        ///< !basinkv && kv_ring == 0 && cow_pfx_len == 0
    bool all_cached = false;             ///< informational: partial residency (!all_cached) is allowed
    bool tree_sparse_qsa_ready = false;  ///< qsa_ro_kraw && qsa_tree_spec_pool && d_tree_at && all QSA layers valid
    bool has_dense_only_attn = false;    ///< any trunk attention layer has idx_block == 0
    int window_t = 0;                    ///< requested verify window nodes (2..8)
    int opt_window = 0;                  ///< configured engine max window
    int max_ro_rows = 0;                 ///< min(gdn_ro_max_rows, rows, buf_rows, wlogits_rows, d_picks_rows)
    int qsa_sel_cap = 0;                 ///< QSA selection buffer capacity
    int idx_top_k = 0;                   ///< QSA top-k token budget
    int min_idx_block = 0;               ///< minimum idx_block across QSA layers (>0)
    std::int64_t pos = 0;                ///< current sequence position
    std::int64_t max_context = 0;        ///< configured max context
    std::int64_t dense_limit = 0;        ///< min(tree_dense_limit, qsa_sel_cap, idx_top_k)
    int room_t = 0;                      ///< Engine::room(t) for score buffer sizing
    std::size_t score_floats = 0;        ///< allocated score_ workspace floats
};

struct EligibilityDecision {
    bool eligible = false;
    bool uses_sparse_qsa = false;
    FallbackReason reason = FallbackReason::Disabled;
};

/// Decoupled host-side representation of a candidate B<=8 pre-order DFS tree (mirrors PolyTreeSpec).
struct CandidateTree {
    int n = 0;
    bool is_linear = true;
    std::array<std::int8_t, kMaxTreeNodes> parent{};
    std::array<std::int8_t, kMaxTreeNodes> depth{};
    std::array<std::int8_t, kMaxTreeNodes> branch_slot{};
    std::array<std::int32_t, kMaxTreeNodes> token{};
    /// Conditional edge probability p(node | parent[node]) for b >= 1; node 0 is 1.0f.
    std::array<float, kMaxTreeNodes> cond_prob{};
};

/// Canonical decomposition of a validated single-branch DFS tree:
///   - Spine nodes:  0, 1, ..., spine_len   (parent[b] == b - 1)
///   - Branch nodes: spine_len + 1, ..., n - 1
///     with parent[spine_len + 1] == fork_node (0 <= fork_node <= spine_len)
///     and parent[b] == b - 1 for b > spine_len + 1.
struct SingleBranchDecomposition {
    bool valid = false;
    int spine_len = 0;       ///< number of draft tokens on primary spine (spine nodes = 0..spine_len)
    int branch_len = 0;      ///< number of draft tokens on secondary branch (>= 1 when branched)
    int fork_node = -1;      ///< DFS index of the unique branching parent on spine
    int fork_depth = -1;     ///< depth of fork_node (equals fork_node on spine)
};

/// Output of TailReplacer::plan(). Either a pruned canonical single-branch tree (use_branch == true)
/// or an exact linear chain fallback (use_branch == false, nodes 0..selected_nodes-1).
struct BranchPlan {
    bool use_branch = false;
    bool probe_forced = false;
    FallbackReason fallback = FallbackReason::None;

    int selected_nodes = 1;       ///< total verified nodes t = 1 + drafts (strictly <= budget <= 8)
    int linear_budget_nodes = 1;  ///< optimal linear window width t_lin computed under identical cost model
    int spine_len = 0;            ///< kept primary spine drafts
    int branch_len = 0;           ///< kept secondary branch drafts (0 when linear)
    int fork_node = -1;           ///< DFS index of fork node in the output tree (-1 when linear)

    double linear_expected_tokens = 1.0;
    double linear_rate = 0.0;
    double selected_expected_tokens = 1.0;
    double selected_rate = 0.0;

    /// Canonical pre-order DFS output tree (valid for both linear and single-branch plans).
    std::array<std::int8_t, kMaxTreeNodes> out_parent{};
    std::array<std::int8_t, kMaxTreeNodes> out_depth{};
    std::array<std::int8_t, kMaxTreeNodes> out_branch_slot{};
    std::array<std::uint16_t, kMaxTreeNodes> out_mask{};
    std::array<std::array<std::int8_t, kMaxTreeNodes>, kMaxTreeNodes> out_anc{};
    std::array<std::array<std::int8_t, 3>, kMaxTreeNodes> out_gdn_anc{};
    std::array<std::array<std::int8_t, 3>, kMaxTreeNodes> out_ple_anc{};
    std::array<std::int32_t, kMaxTreeDrafts> out_draft_tokens{};
    std::array<float, kMaxTreeDrafts> out_draft_probs{};
};

/// Post-verification telemetry outcome for a single decode round.
struct BranchStepOutcome {
    bool branched = false;
    bool probe_forced = false;
    bool took_alt_branch = false;
    bool is_t1_round = false;
    bool is_lookup_round = false;
    bool had_branch_candidate = false;
    bool has_root_top1_p = false;
    float root_top1_p = 0.0f;
    bool has_alt_p = false;
    float alt_p = 0.0f;
    int window_nodes = 1;
    int linear_budget_nodes = 1;
    int committed_tokens = 1;
    int fork_depth = -1;
    FallbackReason fallback = FallbackReason::None;
    FallbackReason elig_reason = FallbackReason::None;
};

/// Accumulated per-request diagnostics (allocation-free).
struct BranchStats {
    std::uint64_t total_rounds = 0;
    std::uint64_t branched_rounds = 0;
    std::uint64_t collapsed_linear_rounds = 0;
    std::uint64_t t1_rounds = 0;
    std::uint64_t lookup_rounds = 0;
    std::uint64_t cand_branched_rounds = 0;
    std::uint64_t cand_linear_rounds = 0;
    std::uint64_t probe_forced_rounds = 0;
    std::uint64_t alt_branch_hits = 0;
    std::uint64_t alt_branch_tokens = 0;      ///< accepted draft tokens on secondary branch (beyond fork)
    std::uint64_t spine_tokens = 0;           ///< accepted draft tokens on primary spine during branched rounds
    std::uint64_t total_branch_nodes = 0;     ///< sum of window_nodes on branched rounds
    std::uint64_t total_linear_nodes = 0;     ///< sum of window_nodes on non-lookup linear rounds
    std::uint64_t total_budget_nodes = 0;     ///< sum of linear_budget_nodes on branched rounds
    std::uint64_t total_all_budget_nodes = 0; ///< sum of linear_budget_nodes across all non-lookup rounds
    std::uint64_t root_p1_samples = 0;
    double sum_root_p1 = 0.0;
    double min_root_p1 = 2.0;
    std::uint64_t alt_p_samples = 0;
    double sum_alt_p = 0.0;
    double max_alt_p = 0.0;
    FallbackReason first_elig_reject = FallbackReason::None;
    std::array<std::uint64_t, 24> fallback_counts{};
};

}  // namespace moe_turbo::speculation::branches
