#pragma once

#include "../domain/ports.hpp"

namespace moe_turbo::speculation::commit {

/// Deterministic validator enforcing pre-order DFS tree commit & race-free in-place compaction invariants.
class CommitValidator final : public ICommitValidator {
public:
    CommitValidationResult validate(const CommitValidationInput& in) const noexcept override {
        CommitValidationResult res{};
        if (in.window_n < 1 || in.window_n > kMaxCommitNodes) {
            res.violation = CommitViolation::InvalidWindowSize;
            return res;
        }
        if (in.n_keep < 1 || in.n_keep > in.window_n) {
            res.violation = CommitViolation::InvalidKeepCount;
            return res;
        }
        if (static_cast<int>(in.path_idx[0]) != 0) {
            res.violation = CommitViolation::RootNotZero;
            res.failing_step = 0;
            return res;
        }
        if (!in.tree_is_linear &&
            (static_cast<int>(in.tree_parent[0]) != -1 || static_cast<int>(in.tree_depth[0]) != 0)) {
            res.violation = CommitViolation::InvalidTreeDepth;
            res.failing_step = 0;
            return res;
        }

        bool need_compact = false;
        int prev = 0;
        for (int step = 1; step < in.n_keep; ++step) {
            const int idx = static_cast<int>(in.path_idx[static_cast<std::size_t>(step)]);
            if (idx <= prev) {
                res.violation = CommitViolation::PathNotStrictlyIncreasing;
                res.failing_step = step;
                return res;
            }
            if (idx >= in.window_n) {
                res.violation = CommitViolation::PathExceedsWindow;
                res.failing_step = step;
                return res;
            }
            // Strict monotonicity from path[0]==0 guarantees idx >= step, which makes forward
            // in-place copy (`dst[step] = src[idx]`) race-free across KV / DF2 / QSA kraw buffers.
            if (idx != step) {
                need_compact = true;
            }
            if (!in.tree_is_linear) {
                const int par = static_cast<int>(in.tree_parent[static_cast<std::size_t>(idx)]);
                const int dep = static_cast<int>(in.tree_depth[static_cast<std::size_t>(idx)]);
                if (par != prev) {
                    res.violation = CommitViolation::InvalidTreeParentEdge;
                    res.failing_step = step;
                    return res;
                }
                if (dep != step) {
                    res.violation = CommitViolation::InvalidTreeDepth;
                    res.failing_step = step;
                    return res;
                }
            }
            prev = idx;
        }

        if (need_compact && !in.has_kv_compact_table) {
            res.violation = CommitViolation::MissingCompactTable;
            res.failing_step = 1;
            return res;
        }
        if (need_compact && !in.has_qsa_ro_stash) {
            res.violation = CommitViolation::MissingQsaStash;
            res.failing_step = 1;
            return res;
        }

        res.ok = true;
        res.need_compact = need_compact;
        res.violation = CommitViolation::None;
        return res;
    }
};

}  // namespace moe_turbo::speculation::commit
