#pragma once

#include "../domain/ports.hpp"
#include "../topology/single_branch.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace moe_turbo::speculation::branches {

/// High-entropy sparse single-branch planner that replaces the low-value deep spine tail
/// rather than widening the verification window.
///
/// Key properties:
///   1. Strictly lossless greedy T=0 verification: only chooses which draft tokens (<= 8)
///      to hand to the target model for real routing and KV/GDN/QSA verification.
///   2. Evaluates all valid linear prefixes `0..s` and all single-branch subtrees `(s, b)`
///      within `budget`:
///        - When `cfg.replace_tail_only` is true (default), `budget <= min(linear_budget_nodes, max_allowed_nodes)`,
///          so a branch MUST drop at least `b` tail nodes from the linear spine rather than widening.
///   3. Enforces high-entropy gating at the fork parent (`top1_p < parent_top1_cap`), minimum runner-up
///      probability (`alt_p >= min_alt_prob`), maximum fork depth (`fork_depth <= max_fork_depth`),
///      cold-expert divergence penalty (`1 + branch_penalty`), and minimum net rate gain (`min_rate_gain`).
///   4. Any non-winning or unsafe round collapses cleanly to the exact optimal linear spine.
class TailReplacer final : public IBranchPlanner {
public:
    BranchPlan plan(const BranchConfig& cfg,
                    const CandidateTree& cand,
                    int linear_budget_nodes,
                    int max_allowed_nodes,
                    bool all_cached,
                    const IBranchCostEstimator& estimator) const noexcept override {
        BranchPlan out{};
        const int cap = std::clamp(max_allowed_nodes, 1, (std::min)(cfg.max_window, kMaxTreeNodes));

        // Extract primary spine tokens and conditional probabilities (valid for both linear and branched candidates).
        int raw_spine_len = 0;
        std::array<std::int32_t, kMaxTreeDrafts> spine_tok{};
        std::array<float, kMaxTreeDrafts> spine_prob{};
        if (cand.n >= 2 && cand.parent[0] == -1) {
            for (int b = 1; b < cand.n && b <= kMaxTreeDrafts; ++b) {
                if (static_cast<int>(cand.parent[static_cast<std::size_t>(b)]) != b - 1) break;
                spine_tok[static_cast<std::size_t>(raw_spine_len)] = cand.token[static_cast<std::size_t>(b)];
                spine_prob[static_cast<std::size_t>(raw_spine_len)] = sanitize_prob(cand.cond_prob[static_cast<std::size_t>(b)]);
                ++raw_spine_len;
            }
        }

        const int max_lin_s = (std::min)(raw_spine_len, cap - 1);
        // Compute calibrated joint probabilities along the primary spine.
        std::array<double, kMaxTreeNodes> spine_joint{};
        std::array<double, kMaxTreeNodes> spine_etok{};
        spine_joint[0] = 1.0;
        spine_etok[0] = 1.0;
        for (int d = 1; d <= max_lin_s; ++d) {
            const double p_cal = calibrated_edge(estimator, d - 1, spine_prob[static_cast<std::size_t>(d - 1)]);
            spine_joint[static_cast<std::size_t>(d)] = spine_joint[static_cast<std::size_t>(d - 1)] * p_cal;
            spine_etok[static_cast<std::size_t>(d)] =
                spine_etok[static_cast<std::size_t>(d - 1)] + spine_joint[static_cast<std::size_t>(d)];
        }

        // Determine the best linear baseline width and rate under the identical cost model.
        int best_lin_s = 0;
        double best_lin_rate = 1.0 / safe_ms(estimator.estimate_window_ms(1));
        for (int s = 1; s <= max_lin_s; ++s) {
            const int t = 1 + s;
            const double rate = spine_etok[static_cast<std::size_t>(s)] / safe_ms(estimator.estimate_window_ms(t));
            if (rate > best_lin_rate) {
                best_lin_rate = rate;
                best_lin_s = s;
            }
        }

        // Respect caller's linear budget hint (e.g. from Guesses::choose_block + df2_conf_cut) when provided.
        const int caller_lin = (linear_budget_nodes >= 1) ? std::clamp(linear_budget_nodes, 1, cap) : (1 + best_lin_s);
        const int fallback_lin_s = (std::min)(max_lin_s, caller_lin - 1);
        const double ref_lin_etok = spine_etok[static_cast<std::size_t>(fallback_lin_s)];
        const double ref_lin_rate = (std::max)(
            best_lin_rate, ref_lin_etok / safe_ms(estimator.estimate_window_ms(1 + fallback_lin_s)));

        auto make_linear_fallback = [&](FallbackReason why) noexcept -> BranchPlan {
            BranchPlan lp{};
            lp.fallback = why;
            lp.linear_budget_nodes = caller_lin;
            lp.linear_expected_tokens = spine_etok[static_cast<std::size_t>(fallback_lin_s)];
            lp.linear_rate = ref_lin_rate;
            lp.selected_expected_tokens = lp.linear_expected_tokens;
            lp.selected_rate = lp.linear_expected_tokens / safe_ms(estimator.estimate_window_ms(1 + fallback_lin_s));
            build_canonical_topology(fallback_lin_s, 0, -1, spine_tok.data(), spine_prob.data(), nullptr, nullptr, lp);
            return lp;
        };

        if (!cfg.active()) return make_linear_fallback(FallbackReason::Disabled);
        if (cand.is_linear || cand.n < 3) return make_linear_fallback(FallbackReason::LinearCandidateFromDrafter);

        const SingleBranchDecomposition dec = decompose_single_branch(cand);
        if (!dec.valid) return make_linear_fallback(FallbackReason::InvalidTopologyOrDuplicateSibling);

        if (dec.fork_depth > cfg.max_fork_depth || dec.fork_node >= raw_spine_len) {
            return make_linear_fallback(FallbackReason::ForkDepthExceeded);
        }

        // High-entropy gate at the fork parent: require primary child top1_p < parent_top1_cap
        // and secondary child conditional prob >= min_alt_prob (bypassed only in stress-probe mode).
        const int branch_start = dec.spine_len + 1;
        const float primary_at_fork = spine_prob[static_cast<std::size_t>(dec.fork_node)];
        const float alt_at_fork = sanitize_prob(cand.cond_prob[static_cast<std::size_t>(branch_start)]);
        const bool entropy_ok = (primary_at_fork < cfg.parent_top1_cap && alt_at_fork >= cfg.min_alt_prob);
        if (!entropy_ok && !cfg.force_branch_probe) {
            return make_linear_fallback(FallbackReason::ForkEntropyGateFiltered);
        }

        // Budget enforcement: strictly replace deep tail rather than widening when replace_tail_only == true.
        const int budget = cfg.replace_tail_only ? (std::min)(caller_lin, cap) : cap;
        const int min_nodes_for_fork = dec.fork_depth + 3;
        if (budget < min_nodes_for_fork && !cfg.force_branch_probe) {
            return make_linear_fallback(FallbackReason::LinearBudgetTooSmallForReplace);
        }
        if (cap < min_nodes_for_fork) {
            return make_linear_fallback(FallbackReason::LinearBudgetTooSmallForReplace);
        }

        // Extract secondary branch tokens & calibrated cumulative probabilities from fork_node.
        const int effective_budget = cfg.force_branch_probe ? (std::max)(budget, min_nodes_for_fork) : budget;
        const int max_b_len = (std::min)({dec.branch_len, cfg.max_branch_nodes, effective_budget - (dec.fork_depth + 2)});
        if (max_b_len < 1) {
            return make_linear_fallback(FallbackReason::LinearBudgetTooSmallForReplace);
        }

        std::array<std::int32_t, kMaxTreeDrafts> branch_tok{};
        std::array<float, kMaxTreeDrafts> branch_prob{};
        std::array<double, kMaxTreeNodes> branch_cum_etok{};
        branch_cum_etok[0] = 0.0;
        double b_joint = spine_joint[static_cast<std::size_t>(dec.fork_node)];
        for (int j = 0; j < max_b_len; ++j) {
            const std::size_t src = static_cast<std::size_t>(branch_start + j);
            branch_tok[static_cast<std::size_t>(j)] = cand.token[src];
            const float raw_p = sanitize_prob(cand.cond_prob[src]);
            branch_prob[static_cast<std::size_t>(j)] = raw_p;
            const int edge_depth = dec.fork_depth + j;  // 0-based depth index for calibrator
            b_joint *= calibrated_edge(estimator, edge_depth, raw_p);
            branch_cum_etok[static_cast<std::size_t>(j + 1)] = branch_cum_etok[static_cast<std::size_t>(j)] + b_joint;
        }

        const double pen = all_cached ? cfg.cached_branch_penalty : cfg.partial_branch_penalty;
        const double cost_mult = 1.0 + std::clamp(pen, 0.0, 0.50);
        const double required_rate = ref_lin_rate * std::clamp(cfg.min_rate_gain, 1.0, 1.50);

        int best_s = -1;
        int best_b = 0;
        double best_etok = 0.0;
        double best_rate = required_rate;

        // Evaluate every valid single-branch subtree (s, b) within normal budget when entropy gate passed.
        const int min_s = dec.fork_depth + 1;
        if (entropy_ok && budget >= min_nodes_for_fork) {
            const int norm_max_b = (std::min)({dec.branch_len, cfg.max_branch_nodes, budget - (dec.fork_depth + 2)});
            for (int b = 1; b <= norm_max_b; ++b) {
                const int s_hi = (std::min)(max_lin_s, budget - 1 - b);
                for (int s = min_s; s <= s_hi; ++s) {
                    const int total = 1 + s + b;
                    const double etok =
                        spine_etok[static_cast<std::size_t>(s)] + branch_cum_etok[static_cast<std::size_t>(b)];
                    const double cost = safe_ms(estimator.estimate_window_ms(total)) * cost_mult;
                    const double rate = etok / cost;
                    if (rate > best_rate) {
                        best_rate = rate;
                        best_s = s;
                        best_b = b;
                        best_etok = etok;
                    }
                }
            }
        }

        bool probe_forced = false;
        if ((best_s < 0 || best_b <= 0) && cfg.force_branch_probe) {
            // Stress-validation-only mode (`probe=1`): construct a canonical single-branch subtree strictly within
            // `cap <= min(cfg.max_window, 8)` so target verification executes real non-linear alt-branch paths
            // without relaxing any safety/eligibility boundary or altering final adjudication.
            const int target_nodes = std::clamp(effective_budget, min_nodes_for_fork, cap);
            const int b_take =
                std::clamp((std::min)(dec.branch_len, cfg.max_branch_nodes), 1, target_nodes - (dec.fork_depth + 2));
            const int s_take = std::clamp(target_nodes - 1 - b_take, min_s, max_lin_s);
            const int total = 1 + s_take + b_take;
            if (total >= 3 && total <= cap) {
                best_s = s_take;
                best_b = b_take;
                best_etok =
                    spine_etok[static_cast<std::size_t>(s_take)] + branch_cum_etok[static_cast<std::size_t>(b_take)];
                best_rate = best_etok / (safe_ms(estimator.estimate_window_ms(total)) * cost_mult);
                probe_forced = true;
            }
        }

        if (best_s < 0 || best_b <= 0) {
            return make_linear_fallback(FallbackReason::BranchBelowRateThreshold);
        }

        out.fallback = FallbackReason::None;
        out.probe_forced = probe_forced;
        out.linear_budget_nodes = caller_lin;
        out.linear_expected_tokens = spine_etok[static_cast<std::size_t>(fallback_lin_s)];
        out.linear_rate = ref_lin_rate;
        out.selected_expected_tokens = best_etok;
        out.selected_rate = best_rate;
        build_canonical_topology(best_s, best_b, dec.fork_node,
                                 spine_tok.data(), spine_prob.data(),
                                 branch_tok.data(), branch_prob.data(), out);
        return out;
    }

private:
    static float sanitize_prob(float p) noexcept {
        if (!std::isfinite(p) || p <= 0.0f) return 0.0f;
        return std::clamp(p, 0.0f, 1.0f);
    }

    static double safe_ms(double ms) noexcept {
        return (std::isfinite(ms) && ms > 1e-6) ? ms : 1e-6;
    }

    static double calibrated_edge(const IBranchCostEstimator& est, int depth, float raw_p) noexcept {
        const double p = static_cast<double>(sanitize_prob(raw_p));
        const double m = est.depth_calibration(depth);
        const double mult = (std::isfinite(m) && m > 0.0) ? m : 1.0;
        return std::clamp(p * mult, 0.0, 0.995);
    }
};

}  // namespace moe_turbo::speculation::branches
