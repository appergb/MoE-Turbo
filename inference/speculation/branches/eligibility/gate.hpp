#pragma once

#include "../domain/ports.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace moe_turbo::speculation::branches {

/// Strict fail-closed eligibility gate for 16K CUDA single-request high-entropy sparse single-branch.
///
/// Any unsupported regime (non-CUDA, batch/multi-seq, stochastic sampling, grammar, BasinKV/HostKV/CoW,
/// dense-only attention past QSA selection capacity, missing sparse QSA buffers, or undersized score
/// scratch) returns `eligible = false` so the engine transparently executes the original linear path.
class EligibilityGate final : public IBranchEligibilityGate {
public:
    EligibilityDecision evaluate(const BranchConfig& cfg,
                                 const EligibilityInputs& in) const noexcept override {
        EligibilityDecision out{};
        if (!cfg.active()) {
            out.reason = FallbackReason::Disabled;
            return out;
        }
        if (!in.is_cuda) {
            out.reason = FallbackReason::NonCudaOrUnsupportedBackend;
            return out;
        }
        if (!in.is_single_request || !in.is_decode_step) {
            out.reason = FallbackReason::MultiRequestOrBatch;
            return out;
        }
        if (!in.is_greedy_t0) {
            out.reason = FallbackReason::NonGreedySampling;
            return out;
        }
        if (!in.has_dflash2_drafter || !in.has_ro_verify) {
            out.reason = FallbackReason::MissingDrafterOrRoState;
            return out;
        }
        if (!in.has_gpu_kv_only) {
            out.reason = FallbackReason::UnsupportedKvLayout;
            return out;
        }
        const int max_w = (std::min)(cfg.max_window, (std::min)(in.opt_window, kMaxTreeNodes));
        if (in.window_t < 2 || in.window_t > max_w || in.window_t > in.max_ro_rows || max_w < 3) {
            out.reason = FallbackReason::WindowOutOfRange;
            return out;
        }
        if (in.pos < 0 || in.max_context <= 0 || in.pos + in.window_t > in.max_context) {
            out.reason = FallbackReason::ContextFull;
            return out;
        }
        if (in.qsa_sel_cap <= 0) {
            out.reason = FallbackReason::QsaNotReadyOrScratchSmall;
            return out;
        }

        // Determine whether any attention layer will take the sparse QSA path for this window.
        // Because `at` is non-null during tree_verify_, Qwen4::attn() checks `room(t) > idx_top_k`.
        const bool enters_sparse =
            (in.idx_top_k > 0 && in.room_t > in.idx_top_k) || (in.dense_limit > 0 && in.pos + in.window_t > in.dense_limit);

        if (!enters_sparse) {
            if (in.dense_limit > 0 && in.pos + in.window_t <= in.dense_limit) {
                out.eligible = true;
                out.uses_sparse_qsa = false;
                out.reason = FallbackReason::None;
                return out;
            }
            out.reason = FallbackReason::QsaNotReadyOrScratchSmall;
            return out;
        }

        // Sparse QSA regime (e.g. 16K context): enforce full QSA readiness and fail closed on
        // dense-only attention layers that would overflow qsa_sel_cap.
        if (in.has_dense_only_attn && in.pos + in.window_t > in.qsa_sel_cap) {
            out.reason = FallbackReason::DenseOnlyAttnPastLimit;
            return out;
        }
        if (!in.tree_sparse_qsa_ready || in.idx_top_k <= 0 || in.min_idx_block <= 0 ||
            in.min_idx_block > kMaxQsaIdxBlock || in.room_t <= 0) {
            out.reason = FallbackReason::QsaNotReadyOrScratchSmall;
            return out;
        }
        const std::size_t max_blocks = static_cast<std::size_t>(in.room_t / in.min_idx_block);
        const std::size_t need_floats = static_cast<std::size_t>(in.window_t) * max_blocks;
        if (max_blocks == 0 || need_floats > in.score_floats) {
            out.reason = FallbackReason::QsaNotReadyOrScratchSmall;
            return out;
        }

        out.eligible = true;
        out.uses_sparse_qsa = true;
        out.reason = FallbackReason::None;
        return out;
    }
};

}  // namespace moe_turbo::speculation::branches
