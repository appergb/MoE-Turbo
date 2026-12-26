#pragma once

#include "../domain/types.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace moe_turbo::speculation::branches {

/// Validate and decompose a candidate pre-order DFS tree into a primary spine + single secondary branch.
/// Rejects malformed parent pointers, multi-fork trees, non-canonical DFS numbering, and duplicate sibling tokens.
inline SingleBranchDecomposition decompose_single_branch(const CandidateTree& cand) noexcept {
    SingleBranchDecomposition out{};
    if (cand.n < 3 || cand.n > kMaxTreeNodes || cand.is_linear) return out;
    if (cand.parent[0] != -1 || cand.depth[0] != 0) return out;

    int child_count[kMaxTreeNodes] = {};
    int first_child[kMaxTreeNodes] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int second_child[kMaxTreeNodes] = {-1, -1, -1, -1, -1, -1, -1, -1};

    for (int b = 1; b < cand.n; ++b) {
        const int p = static_cast<int>(cand.parent[b]);
        if (p < 0 || p >= b) return out;
        if (static_cast<int>(cand.depth[b]) != static_cast<int>(cand.depth[p]) + 1) return out;
        ++child_count[p];
        if (child_count[p] == 1) first_child[p] = b;
        else if (child_count[p] == 2) second_child[p] = b;
        else return out;  // width > 2 is not a single binary branch
    }

    int fork_node = -1;
    int fork_count = 0;
    for (int b = 0; b < cand.n; ++b) {
        if (child_count[b] >= 2) {
            fork_node = b;
            ++fork_count;
        }
    }
    if (fork_count != 1 || fork_node < 0) return out;

    // Require distinct sibling tokens at the fork node (zero duplicate hypothesis waste or ambiguous walk).
    const int c1 = first_child[fork_node];
    const int c2 = second_child[fork_node];
    if (c1 < 0 || c2 < 0 || cand.token[c1] == cand.token[c2]) return out;

    // Verify canonical spine-first pre-order DFS layout:
    //   0 -> 1 -> ... -> spine_len
    //   fork_node -> (spine_len + 1) -> (spine_len + 2) -> ... -> (n - 1)
    int spine_end = 0;
    while (spine_end + 1 < cand.n && static_cast<int>(cand.parent[spine_end + 1]) == spine_end) {
        ++spine_end;
    }
    if (fork_node > spine_end) return out;
    const int branch_start = spine_end + 1;
    if (branch_start >= cand.n) return out;
    if (static_cast<int>(cand.parent[branch_start]) != fork_node) return out;
    for (int b = branch_start + 1; b < cand.n; ++b) {
        if (static_cast<int>(cand.parent[b]) != b - 1) return out;
    }

    out.valid = true;
    out.spine_len = spine_end;
    out.branch_len = cand.n - branch_start;
    out.fork_node = fork_node;
    out.fork_depth = static_cast<int>(cand.depth[fork_node]);
    return out;
}

/// Populate canonical pre-order DFS topology fields in `plan` for either:
///   - pure linear chain: `spine_len` drafts, `branch_len == 0`
///   - single-branch tree: `spine_len` spine drafts (`0..spine_len`) + `branch_len` branch drafts
///     attached to `fork_node` (`0 <= fork_node <= spine_len`), total nodes = `1 + spine_len + branch_len <= 8`.
inline void build_canonical_topology(int spine_len,
                                     int branch_len,
                                     int fork_node,
                                     const std::int32_t* spine_tok,
                                     const float* spine_prob,
                                     const std::int32_t* branch_tok,
                                     const float* branch_prob,
                                     BranchPlan& plan) noexcept {
    const int s_len = std::clamp(spine_len, 0, kMaxTreeDrafts);
    const int b_len = (branch_len > 0 && fork_node >= 0 && fork_node <= s_len)
                          ? std::clamp(branch_len, 0, kMaxTreeDrafts - s_len)
                          : 0;
    const int n_nodes = 1 + s_len + b_len;
    const bool is_branched = (b_len > 0);

    plan.use_branch = is_branched;
    plan.selected_nodes = n_nodes;
    plan.spine_len = s_len;
    plan.branch_len = b_len;
    plan.fork_node = is_branched ? fork_node : -1;

    for (int b = 0; b < kMaxTreeNodes; ++b) {
        plan.out_parent[static_cast<std::size_t>(b)] = -1;
        plan.out_depth[static_cast<std::size_t>(b)] = 0;
        plan.out_branch_slot[static_cast<std::size_t>(b)] = -1;
        plan.out_mask[static_cast<std::size_t>(b)] = 0u;
        for (int d = 0; d < kMaxTreeNodes; ++d) {
            plan.out_anc[static_cast<std::size_t>(b)][static_cast<std::size_t>(d)] = 0;
        }
        for (int k = 0; k < 3; ++k) {
            plan.out_gdn_anc[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)] = -1;
            plan.out_ple_anc[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)] = -1;
        }
    }
    for (int i = 0; i < kMaxTreeDrafts; ++i) {
        plan.out_draft_tokens[static_cast<std::size_t>(i)] = 0;
        plan.out_draft_probs[static_cast<std::size_t>(i)] = 0.0f;
    }

    for (int b = 0; b < n_nodes; ++b) {
        const std::size_t bu = static_cast<std::size_t>(b);
        std::int8_t par = -1;
        if (b > 0) {
            if (b <= s_len) {
                par = static_cast<std::int8_t>(b - 1);
                plan.out_draft_tokens[static_cast<std::size_t>(b - 1)] = spine_tok[b - 1];
                plan.out_draft_probs[static_cast<std::size_t>(b - 1)] = spine_prob[b - 1];
            } else {
                const int bi = b - (s_len + 1);
                par = (bi == 0) ? static_cast<std::int8_t>(fork_node) : static_cast<std::int8_t>(b - 1);
                plan.out_draft_tokens[static_cast<std::size_t>(b - 1)] = branch_tok[bi];
                plan.out_draft_probs[static_cast<std::size_t>(b - 1)] = branch_prob[bi];
            }
        }
        const int dep = (b == 0) ? 0 : (static_cast<int>(plan.out_depth[static_cast<std::size_t>(par)]) + 1);
        plan.out_parent[bu] = par;
        plan.out_depth[bu] = static_cast<std::int8_t>(dep);
        plan.out_branch_slot[bu] = (is_branched && b == fork_node) ? static_cast<std::int8_t>(0)
                                                                   : static_cast<std::int8_t>(-1);
        if (b == 0) {
            plan.out_mask[0] = 1u;
            plan.out_anc[0][0] = 0;
        } else {
            const std::size_t pu = static_cast<std::size_t>(par);
            plan.out_mask[bu] = static_cast<std::uint16_t>(plan.out_mask[pu] | (1u << b));
            for (int d = 0; d < dep; ++d) {
                plan.out_anc[bu][static_cast<std::size_t>(d)] = plan.out_anc[pu][static_cast<std::size_t>(d)];
            }
            plan.out_anc[bu][static_cast<std::size_t>(dep)] = static_cast<std::int8_t>(b);
        }
        plan.out_gdn_anc[bu][0] = (dep >= 3) ? plan.out_anc[bu][static_cast<std::size_t>(dep - 3)]
                                             : static_cast<std::int8_t>(dep - 3);
        plan.out_gdn_anc[bu][1] = (dep >= 2) ? plan.out_anc[bu][static_cast<std::size_t>(dep - 2)]
                                             : static_cast<std::int8_t>(dep - 2);
        plan.out_gdn_anc[bu][2] = (dep >= 1) ? plan.out_anc[bu][static_cast<std::size_t>(dep - 1)]
                                             : static_cast<std::int8_t>(dep - 1);
        plan.out_ple_anc[bu][0] = (dep >= 9) ? plan.out_anc[bu][static_cast<std::size_t>(dep - 9)]
                                             : static_cast<std::int8_t>(dep - 9);
        plan.out_ple_anc[bu][1] = (dep >= 6) ? plan.out_anc[bu][static_cast<std::size_t>(dep - 6)]
                                             : static_cast<std::int8_t>(dep - 6);
        plan.out_ple_anc[bu][2] = (dep >= 3) ? plan.out_anc[bu][static_cast<std::size_t>(dep - 3)]
                                             : static_cast<std::int8_t>(dep - 3);
    }
}

/// Exact greedy acceptance walk over a canonical DFS tree `parent[0..n-1]`, `window_tok[0..n-1]`,
/// given target greedy argmax picks `target_pick[row]` for every verified tree row.
/// Guarantees strictly increasing `commit_idx[0..n_acc-1]` (`commit_idx[k] >= k`) for race-free in-place
/// KV / landing / QSA-indexer compaction, and exact rollback boundary `new_pos = pos0 + n_acc`.
struct WalkResult {
    int n_acc = 1;                             ///< committed rows (anchor + accepted drafts; >= 1)
    int accepted_drafts = 0;                   ///< n_acc - 1
    int last_row = 0;                          ///< DFS row index of last committed token
    std::int32_t next_token = 0;               ///< target greedy token following last_row
    bool took_alt_branch = false;              ///< true iff accepted path entered branch (index > spine_len)
    bool hit_stop_limit = false;               ///< true iff max_emit stopped before feeding final accepted token
    std::array<std::int8_t, kMaxTreeNodes> commit_idx{};
    std::array<std::int32_t, kMaxTreeNodes> committed_tokens{};
};

inline WalkResult walk_tree_greedy(const std::int8_t* parent,
                                   const std::int32_t* window_tok,
                                   const std::int32_t* target_pick,
                                   int n_nodes,
                                   int spine_len,
                                   int max_emit = 1000000,
                                   std::int32_t eos_token = -1) noexcept {
    WalkResult r{};
    if (!parent || !window_tok || !target_pick || n_nodes < 1) return r;
    const int lim = std::clamp(n_nodes, 1, kMaxTreeNodes);
    r.commit_idx[0] = 0;
    r.committed_tokens[0] = window_tok[0];
    int cur = 0;
    int emitted = 0;
    std::int32_t next_t = target_pick[0];

    while (true) {
        int matched = -1;
        for (int b = cur + 1; b < lim; ++b) {
            if (static_cast<int>(parent[b]) == cur && window_tok[b] == next_t) {
                matched = b;
                break;
            }
        }
        if (matched < 0) break;
        ++emitted;
        if ((eos_token >= 0 && next_t == eos_token) || emitted >= max_emit) {
            r.hit_stop_limit = true;
            break;
        }
        r.commit_idx[static_cast<std::size_t>(r.n_acc)] = static_cast<std::int8_t>(matched);
        r.committed_tokens[static_cast<std::size_t>(r.n_acc)] = window_tok[matched];
        ++r.n_acc;
        cur = matched;
        next_t = target_pick[cur];
    }

    r.accepted_drafts = r.n_acc - 1;
    r.last_row = cur;
    r.next_token = next_t;
    r.took_alt_branch = (r.n_acc >= 2 && static_cast<int>(r.commit_idx[static_cast<std::size_t>(r.n_acc - 1)]) > spine_len);
    return r;
}

/// Reference check for race-free in-place compaction invariant:
/// `idx[0] == 0`, `idx[k] >= k`, strictly increasing, and `parent[idx[k]] == idx[k-1]`.
inline bool verify_commit_path_invariants(const std::int8_t* parent,
                                          int n_nodes,
                                          const std::int8_t* commit_idx,
                                          int n_acc) noexcept {
    if (!parent || !commit_idx || n_nodes < 1 || n_nodes > kMaxTreeNodes || n_acc < 1 || n_acc > n_nodes) {
        return false;
    }
    if (commit_idx[0] != 0) return false;
    for (int k = 1; k < n_acc; ++k) {
        const int prev = static_cast<int>(commit_idx[k - 1]);
        const int cur = static_cast<int>(commit_idx[k]);
        if (cur <= prev || cur < k || cur >= n_nodes) return false;
        if (static_cast<int>(parent[cur]) != prev) return false;
    }
    return true;
}

/// Shared mathematical specification for sparse QSA speculative block span and remapping.
/// Matches `q4_tree_idx_stash_pool`, `q4_tree_qsa_score_spec`, and `q4_tree_remap_sel_ids` bit-for-bit.
struct QsaTreeSpecRange {
    std::int64_t n_comm = 0;   ///< committed complete blocks: pos0 / idx_block
    std::int64_t nv_cap = 0;   ///< upper bound over window: min(max_blocks, (pos0 + rows) / idx_block)
    int n_span = 0;            ///< speculative block slots to score/mask: max(0, nv_cap - n_comm)
};

inline constexpr QsaTreeSpecRange compute_qsa_spec_range(std::int64_t pos0,
                                                         int rows,
                                                         int idx_block,
                                                         int max_blocks) noexcept {
    QsaTreeSpecRange r{};
    if (pos0 < 0 || rows <= 0 || idx_block <= 0 || max_blocks <= 0) return r;
    r.n_comm = pos0 / static_cast<std::int64_t>(idx_block);
    const std::int64_t nv_rows = (pos0 + static_cast<std::int64_t>(rows)) / static_cast<std::int64_t>(idx_block);
    r.nv_cap = (nv_rows < static_cast<std::int64_t>(max_blocks)) ? nv_rows : static_cast<std::int64_t>(max_blocks);
    r.n_span = (r.nv_cap > r.n_comm) ? static_cast<int>(r.nv_cap - r.n_comm) : 0;
    return r;
}

/// Remap a single logical KV index `logical_id` selected by `q4_qsa_topk_seg` for tree node `u`
/// into its physical KV cache row (`pos0 + anc[u][logical_id - pos0]` for speculative cells, unchanged
/// for committed cells `< pos0`, or `-1` if out of node `u`'s causal depth).
inline std::int32_t remap_tree_kv_id(std::int32_t logical_id,
                                     std::int64_t pos0,
                                     int node_depth,
                                     const std::int8_t* node_anc) noexcept {
    if (logical_id < 0) return -1;
    const std::int64_t c = static_cast<std::int64_t>(logical_id);
    if (c < pos0) return logical_id;
    const std::int64_t d = c - pos0;
    if (d <= static_cast<std::int64_t>(node_depth) && d < kMaxTreeNodes) {
        return static_cast<std::int32_t>(pos0 + static_cast<std::int64_t>(node_anc[d]));
    }
    return -1;
}

}  // namespace moe_turbo::speculation::branches
