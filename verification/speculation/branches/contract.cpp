// Standalone C++20 offline contract & bit-exact QSA/GDN/PLE/KV parent-child parity suite
// for inference/speculation/branches/ (zero GPU required, zero upstream mutation).
//
// Build & run:
//   c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -I. \
//       verification/speculation/branches/contract.cpp -o /tmp/branch_contract && /tmp/branch_contract

#include "inference/speculation/branches/runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace moe_turbo::speculation::branches;

int g_checks = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        throw std::runtime_error(msg);
    }
}

void check_near(double got, double want, double tol, const char* msg) {
    ++g_checks;
    if (!std::isfinite(got) || std::fabs(got - want) > tol) {
        std::fprintf(stderr, "FAIL: %s (got=%.8f, want=%.8f, tol=%.8f)\n", msg, got, want, tol);
        throw std::runtime_error(msg);
    }
}

// ============================================================================
// 1. Environment parser & fail-closed default-OFF contract
// ============================================================================

void test_env_parser() {
    for (const char* raw : {static_cast<const char*>(nullptr), "", "  ", "\t\n", "0", "off", "OFF", "false", "none"}) {
        const BranchConfig c = parse_branch_config(raw);
        check(!c.active() && !c.enabled && c.valid, "default/off config must be inactive + valid");
        const BranchSelectParams sp = make_select_params(c);
        check(sp.max_forks == 2 && sp.max_fork_depth == 7 && sp.max_branch_nodes == 7 &&
                  sp.emit_cond_prob == 0 && sp.force_branch_probe == 0 &&
                  std::fabs(sp.fork_parent_cap - 0.78f) < 1e-6f &&
                  std::fabs(sp.fork_min_cond - 0.14f) < 1e-6f && std::fabs(sp.fork_penalty - 0.65f) < 1e-6f,
              "default-OFF select params preserve stock constants bit-for-bit");
    }

    {
        const BranchConfig c = parse_branch_config("1");
        check(c.active() && c.valid, "MOE_TURBO_BRANCH_VERIFY=1 enables candidate");
        check(c.max_window == 8 && c.max_forks == 1 && c.max_width == 2, "strict single-branch defaults");
        check(c.max_fork_depth == 2 && c.max_branch_nodes == 3 && c.replace_tail_only, "tail-replace defaults");
        check(!c.force_branch_probe && !c.trace, "probe and trace disabled by default");
        const BranchSelectParams sp = make_select_params(c);
        check(sp.max_forks == 1 && sp.max_fork_depth == 2 && sp.max_branch_nodes == 3 &&
                  sp.emit_cond_prob == 1 && sp.force_branch_probe == 0,
              "opt-in select params enforce single-branch + conditional prob output");
    }

    {
        const BranchConfig c = parse_branch_config("1,probe=1,trace=1");
        check(c.active() && c.valid && c.force_branch_probe && c.trace, "probe=1 enables stress probe");
        const BranchSelectParams sp = make_select_params(c);
        check(sp.force_branch_probe == 1 && sp.emit_cond_prob == 1 && sp.max_forks == 1 &&
                  sp.fork_parent_cap > 1.0f && sp.fork_min_cond == 0.0f && std::fabs(sp.fork_penalty - 1.0f) < 1e-6f,
              "probe=1 sets force_branch_probe select params without relaxing max_forks/max_depth");
        const BranchConfig alias = parse_branch_config("1,stress=1");
        check(alias.active() && alias.force_branch_probe, "stress=1 alias works");
        const BranchConfig off_probe = parse_branch_config("1,probe=0");
        check(off_probe.active() && !off_probe.force_branch_probe, "probe=0 keeps stress probe off");
    }

    {
        const BranchConfig c = parse_branch_config(
            "sparse,max_w=6,max_depth=1,max_branch=2,parent_cap=0.62,min_alt=0.20,sel_pen=0.75,"
            "penalty=0.10,cached_penalty=0.02,min_gain=1.05,temp=0.9,decay=0.95,replace_only=0,trace=1");
        check(c.active() && c.valid, "custom key=value overrides");
        check(c.max_window == 6 && c.max_fork_depth == 1 && c.max_branch_nodes == 2, "int overrides");
        check_near(c.parent_top1_cap, 0.62, 1e-5, "parent_cap");
        check_near(c.min_alt_prob, 0.20, 1e-5, "min_alt");
        check_near(c.fork_select_penalty, 0.75, 1e-5, "sel_pen");
        check_near(c.partial_branch_penalty, 0.10, 1e-6, "penalty");
        check_near(c.cached_branch_penalty, 0.02, 1e-6, "cached_penalty");
        check_near(c.min_rate_gain, 1.05, 1e-6, "min_gain");
        check(!c.replace_tail_only && c.trace, "bool overrides");
    }

    const char* bad_inputs[] = {
        "2", "yes", "1,", "1,,trace=1", "1,unknown=1", "1,max_w=2", "1,max_w=9",
        "1,max_depth=5", "1,max_branch=0", "1,max_branch=5", "1,parent_cap=0.05",
        "1,parent_cap=0.99", "1,min_alt=0.01", "1,min_alt=0.60", "1,penalty=-0.1",
        "1,penalty=0.8", "1,min_gain=0.95", "1,min_gain=2.0", "1,temp=nan",
        "1,decay=inf", "1,replace_only=maybe", "1,probe=maybe", "1,stress=2", "1,noequals",
    };
    for (const char* bad : bad_inputs) {
        const BranchConfig c = parse_branch_config(bad);
        check(!c.active() && !c.enabled && !c.valid, "malformed config fails closed");
    }
    std::string huge(300, 'x');
    check(!parse_branch_config(huge.c_str()).active(), "oversized config fails closed");
}

// ============================================================================
// 2. Fail-closed 16K CUDA Eligibility Gate
// ============================================================================

EligibilityInputs make_16k_rtx4070_inputs() {
    EligibilityInputs in{};
    in.is_cuda = true;
    in.is_single_request = true;
    in.is_decode_step = true;
    in.is_greedy_t0 = true;
    in.has_dflash2_drafter = true;
    in.has_ro_verify = true;
    in.has_gpu_kv_only = true;
    in.all_cached = false;  // RTX 4070 Laptop 8GB partial residency!
    in.tree_sparse_qsa_ready = true;
    in.has_dense_only_attn = false;
    in.window_t = 8;
    in.opt_window = 8;
    in.max_ro_rows = 8;
    in.qsa_sel_cap = 2051;
    in.idx_top_k = 2048;
    in.min_idx_block = 4;
    in.pos = 16384;
    in.max_context = 32768;
    in.dense_limit = 2048;
    in.room_t = 32768;
    in.score_floats = 8u * (32768u / 4u);
    return in;
}

void test_eligibility_gate() {
    EligibilityGate gate;
    const BranchConfig off = parse_branch_config("0");
    const BranchConfig on = parse_branch_config("1");

    const EligibilityInputs base = make_16k_rtx4070_inputs();
    {
        const auto d = gate.evaluate(off, base);
        check(!d.eligible && d.reason == FallbackReason::Disabled, "disabled gate fails closed");
    }
    {
        const auto d = gate.evaluate(on, base);
        check(d.eligible && d.uses_sparse_qsa && d.reason == FallbackReason::None,
              "16K CUDA partial-residency full-QSA greedy single-request is eligible");
    }
    {
        auto in = base;
        in.pos = 512;
        in.room_t = 1024;
        in.tree_sparse_qsa_ready = false;
        const auto d = gate.evaluate(on, in);
        check(d.eligible && !d.uses_sparse_qsa, "short context <= 2048 uses dense tree path");
    }

    // Fail-closed matrix: every single unsupported flag must reject.
    auto expect_reject = [&](auto mutator, FallbackReason want, const char* label) {
        auto in = base;
        mutator(in);
        const auto d = gate.evaluate(on, in);
        check(!d.eligible && d.reason == want, label);
    };

    expect_reject([](auto& x) { x.is_cuda = false; }, FallbackReason::NonCudaOrUnsupportedBackend, "non-CUDA rejected");
    expect_reject([](auto& x) { x.is_single_request = false; }, FallbackReason::MultiRequestOrBatch, "batch rejected");
    expect_reject([](auto& x) { x.is_decode_step = false; }, FallbackReason::MultiRequestOrBatch, "prefill/image rejected");
    expect_reject([](auto& x) { x.is_greedy_t0 = false; }, FallbackReason::NonGreedySampling, "T>0 rejected");
    expect_reject([](auto& x) { x.has_dflash2_drafter = false; }, FallbackReason::MissingDrafterOrRoState, "non-DFlash2 rejected");
    expect_reject([](auto& x) { x.has_ro_verify = false; }, FallbackReason::MissingDrafterOrRoState, "missing GDN-RO rejected");
    expect_reject([](auto& x) { x.has_gpu_kv_only = false; }, FallbackReason::UnsupportedKvLayout, "hostkv/basinkv/cow rejected");
    expect_reject([](auto& x) { x.window_t = 1; }, FallbackReason::WindowOutOfRange, "t=1 rejected");
    expect_reject([](auto& x) { x.window_t = 9; }, FallbackReason::WindowOutOfRange, "t>8 rejected");
    expect_reject([](auto& x) { x.max_ro_rows = 6; x.window_t = 8; }, FallbackReason::WindowOutOfRange, "t>max_ro_rows rejected");
    expect_reject([](auto& x) { x.pos = 32762; x.window_t = 8; }, FallbackReason::ContextFull, "pos+t>max_context rejected");
    expect_reject([](auto& x) { x.has_dense_only_attn = true; }, FallbackReason::DenseOnlyAttnPastLimit, "dense-only attn at 16K rejected");
    expect_reject([](auto& x) { x.tree_sparse_qsa_ready = false; }, FallbackReason::QsaNotReadyOrScratchSmall, "missing sparse QSA buffers rejected");
    expect_reject([](auto& x) { x.min_idx_block = 32; }, FallbackReason::QsaNotReadyOrScratchSmall, "idx_block>16 rejected");
    expect_reject([](auto& x) { x.score_floats = 100; }, FallbackReason::QsaNotReadyOrScratchSmall, "undersized score_ rejected");
}

// ============================================================================
// 3. Single-Branch Topology & TailReplacer (Non-Widening)
// ============================================================================

struct LinearMockCost final : IBranchCostEstimator {
    double v1 = 20.0;
    double slope = 2.7;
    double ask = 2.05;
    double cal_val = 1.0;
    double estimate_window_ms(int t) const noexcept override {
        return ask + v1 + slope * static_cast<double>(std::max(0, t - 1));
    }
    double depth_calibration(int) const noexcept override { return cal_val; }
};

CandidateTree make_single_branch_cand(int spine_len, int fork_node, int branch_len,
                                      const std::vector<std::int32_t>& s_tok,
                                      const std::vector<float>& s_p,
                                      const std::vector<std::int32_t>& b_tok,
                                      const std::vector<float>& b_p) {
    CandidateTree c{};
    c.n = 1 + spine_len + branch_len;
    c.is_linear = (branch_len == 0);
    c.parent[0] = -1;
    c.depth[0] = 0;
    c.token[0] = 100;
    c.cond_prob[0] = 1.0f;
    for (int i = 0; i < spine_len; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i + 1);
        c.parent[idx] = static_cast<std::int8_t>(i);
        c.depth[idx] = static_cast<std::int8_t>(i + 1);
        c.token[idx] = s_tok[static_cast<std::size_t>(i)];
        c.cond_prob[idx] = s_p[static_cast<std::size_t>(i)];
    }
    for (int j = 0; j < branch_len; ++j) {
        const std::size_t idx = static_cast<std::size_t>(spine_len + 1 + j);
        const int par = (j == 0) ? fork_node : (spine_len + j);
        c.parent[idx] = static_cast<std::int8_t>(par);
        c.depth[idx] = static_cast<std::int8_t>(c.depth[static_cast<std::size_t>(par)] + 1);
        c.token[idx] = b_tok[static_cast<std::size_t>(j)];
        c.cond_prob[idx] = b_p[static_cast<std::size_t>(j)];
    }
    return c;
}

void test_topology_and_tail_replacer() {
    // Reject duplicate sibling token at fork node.
    {
        auto bad = make_single_branch_cand(3, 0, 2, {10, 11, 12}, {0.45f, 0.8f, 0.7f}, {10, 22}, {0.35f, 0.8f});
        check(!decompose_single_branch(bad).valid, "duplicate sibling token rejected");
    }
    // Reject multi-fork tree (2 forks).
    {
        CandidateTree mf{};
        mf.n = 5;
        mf.is_linear = false;
        mf.parent = {-1, 0, 1, 0, 1, -1, -1, -1};
        mf.depth = {0, 1, 2, 1, 2, 0, 0, 0};
        mf.token = {100, 10, 11, 20, 21, 0, 0, 0};
        mf.cond_prob = {1.0f, 0.45f, 0.45f, 0.35f, 0.35f, 0, 0, 0};
        check(!decompose_single_branch(mf).valid, "multi-fork tree rejected by single-branch validator");
    }

    const BranchConfig cfg = parse_branch_config("1");
    TailReplacer planner;
    LinearMockCost cost;

    // Case A: High-entropy root (p1=0.44, p2=0.38) with strong alt continuations -> replaces deep tail within budget!
    {
        auto cand = make_single_branch_cand(
            4, 0, 3,
            {10, 11, 12, 13}, {0.44f, 0.78f, 0.70f, 0.50f},
            {20, 21, 22}, {0.38f, 0.82f, 0.75f});
        const BranchPlan p = planner.plan(cfg, cand, /*linear_budget=*/6, /*max_allowed=*/8,
                                          /*all_cached=*/false, cost);
        check(p.use_branch, "high-entropy fork with strong alt wins over linear");
        check(p.selected_nodes <= 6, "replace_tail_only strictly obeys selected_nodes <= linear_budget (6)");
        check(p.selected_rate > p.linear_rate * cfg.min_rate_gain, "selected rate exceeds min_rate_gain");
        check(p.fork_node == 0 && p.out_branch_slot[0] == 0, "fork node 0 assigned single GDN branch slot 0");
        for (int b = 1; b < p.selected_nodes; ++b) {
            check(p.out_branch_slot[static_cast<std::size_t>(b)] == -1, "only 1 branch slot used");
        }
    }

    // Case B: High-confidence parent (top1_p=0.80 >= parent_cap 0.68) -> collapses cleanly to linear (gate_entropy)!
    {
        auto cand = make_single_branch_cand(
            4, 0, 2,
            {10, 11, 12, 13}, {0.80f, 0.78f, 0.70f, 0.50f},
            {20, 21}, {0.18f, 0.85f});
        const BranchPlan p = planner.plan(cfg, cand, 6, 8, false, cost);
        check(!p.use_branch && p.branch_len == 0 && p.fallback == FallbackReason::ForkEntropyGateFiltered,
              "confident parent reports ForkEntropyGateFiltered");
    }

    // Case C: Weak runner-up (alt_p=0.10 < min_alt 0.16) -> collapses to linear (gate_entropy)!
    {
        auto cand = make_single_branch_cand(
            4, 0, 2,
            {10, 11, 12, 13}, {0.50f, 0.75f, 0.65f, 0.50f},
            {20, 21}, {0.10f, 0.85f});
        const BranchPlan p = planner.plan(cfg, cand, 6, 8, false, cost);
        check(!p.use_branch && p.fallback == FallbackReason::ForkEntropyGateFiltered,
              "weak runner-up reports ForkEntropyGateFiltered");
    }

    // Case C2: Fork depth > max_fork_depth -> reports ForkDepthExceeded (even under probe=1)!
    {
        auto cand = make_single_branch_cand(
            5, 3, 2,
            {10, 11, 12, 13, 14}, {0.80f, 0.80f, 0.80f, 0.50f, 0.40f},
            {20, 21}, {0.35f, 0.80f});
        const BranchPlan p = planner.plan(cfg, cand, 7, 8, false, cost);
        check(!p.use_branch && p.fallback == FallbackReason::ForkDepthExceeded,
              "fork past max_fork_depth reports ForkDepthExceeded");
        const BranchConfig pcfg = parse_branch_config("1,probe=1");
        const BranchPlan pp = planner.plan(pcfg, cand, 7, 8, false, cost);
        check(!pp.use_branch && pp.fallback == FallbackReason::ForkDepthExceeded,
              "probe=1 still enforces max_fork_depth");
    }

    // Case D: Small linear budget (t_lin = 2) with replace_only=1 -> MUST NOT widen to t=3!
    {
        auto cand = make_single_branch_cand(
            4, 0, 2,
            {10, 11, 12, 13}, {0.42f, 0.30f, 0.20f, 0.10f},
            {20, 21}, {0.38f, 0.80f});
        const BranchPlan p = planner.plan(cfg, cand, /*linear_budget=*/2, /*max_allowed=*/8, false, cost);
        check(!p.use_branch && p.selected_nodes <= 2 && p.fallback == FallbackReason::LinearBudgetTooSmallForReplace,
              "replace_tail_only never widens a t=2 linear budget");
    }

    // Case D2: Reproduce fixed_costs=true (0.25x/tok synthetic slope) pincer vs stress-probe mode (`probe=1`).
    {
        struct FixedCostEstimator final : public IBranchCostEstimator {
            double estimate_window_ms(int t) const noexcept override { return 1.0 + 0.25 * (t - 1); }
            double depth_calibration(int) const noexcept override { return 1.0; }
        } fixed_cost;

        auto cand = make_single_branch_cand(
            5, 0, 2,
            {10, 11, 12, 13, 14}, {0.72f, 0.78f, 0.60f, 0.40f, 0.30f},
            {20, 21}, {0.22f, 0.80f});
        const BranchConfig stress_no_probe =
            parse_branch_config("1,parent_cap=0.90,min_alt=0.05,penalty=0,min_gain=1");
        // Under fixed_costs=true, choose_block picks t=3 (p0*p1=0.562 > 0.344); replacing slot 2 (0.562)
        // with alt_0 (0.22) cannot beat linear rate -> BranchBelowRateThreshold.
        const BranchPlan p_norm = planner.plan(stress_no_probe, cand, /*linear_budget=*/3, /*max_allowed=*/8,
                                               /*all_cached=*/false, fixed_cost);
        check(!p_norm.use_branch && p_norm.fallback == FallbackReason::BranchBelowRateThreshold,
              "fixed_costs=true + replace_only=1 reports BranchBelowRateThreshold when alt < p0*p1");

        // Under probe=1, within identical max_allowed<=8 and valid topology, stress mode constructs a real branch!
        const BranchConfig probe_cfg =
            parse_branch_config("1,parent_cap=0.90,min_alt=0.05,penalty=0,min_gain=1,probe=1");
        const BranchPlan p_probe = planner.plan(probe_cfg, cand, /*linear_budget=*/2, /*max_allowed=*/8,
                                                /*all_cached=*/false, fixed_cost);
        check(p_probe.use_branch && p_probe.probe_forced && p_probe.selected_nodes == 3 &&
                  p_probe.spine_len == 1 && p_probe.branch_len == 1 && p_probe.fork_node == 0,
              "probe=1 forces a valid minimal single-branch tree within cap even when caller_lin=2");
        check(p_probe.out_draft_tokens[0] != p_probe.out_draft_tokens[1],
              "probe=1 keeps distinct sibling tokens");

        // Even under probe=1, max_allowed < fork_depth + 3 MUST still fail closed!
        const BranchPlan p_tight = planner.plan(probe_cfg, cand, /*linear_budget=*/2, /*max_allowed=*/2,
                                                /*all_cached=*/false, fixed_cost);
        check(!p_tight.use_branch && p_tight.selected_nodes <= 2 &&
                  p_tight.fallback == FallbackReason::LinearBudgetTooSmallForReplace,
              "probe=1 never exceeds max_allowed context/window bound");

        // Even under probe=1, malformed duplicate sibling MUST still fail closed!
        auto dup_cand = cand;
        dup_cand.token[6] = dup_cand.token[1];  // duplicate sibling at fork node 0
        const BranchPlan p_dup = planner.plan(probe_cfg, dup_cand, /*linear_budget=*/6, /*max_allowed=*/8,
                                              /*all_cached=*/false, fixed_cost);
        check(!p_dup.use_branch && p_dup.fallback == FallbackReason::InvalidTopologyOrDuplicateSibling,
              "probe=1 still rejects duplicate sibling topology");
    }

    // Case D3: Reference simulation of select_tree_kernel force_branch_probe across rows=2..7 and sharp logits.
    {
        for (int rows = 2; rows <= 7; ++rows) {
            for (int max_d = 0; max_d <= 2; ++max_d) {
                for (int max_b = 1; max_b <= 3; ++max_b) {
                    const int force_step = (rows >= 4 && max_b >= 2) ? (rows - 2) : (rows - 1);
                    std::array<std::int8_t, 8> r_par{};
                    std::array<std::int8_t, 8> r_dep{};
                    std::array<std::int8_t, 8> r_nch{};
                    std::array<std::uint8_t, 8> on_b{};
                    std::array<std::int32_t, 8> r_tok{};
                    std::array<std::int32_t, 8> first_ch{};
                    first_ch.fill(-1);
                    std::array<float, 8> r_prob{};
                    std::array<std::array<float, 4>, 8> cp{};
                    std::array<std::array<bool, 4>, 8> cu{};
                    r_par[0] = -1;
                    r_tok[0] = 42;
                    r_prob[0] = 1.0f;
                    int forks = 0, bnodes = 0, exp_u = 0;
                    for (int step = 0; step < rows; ++step) {
                        if (exp_u >= 0) {
                            // Super-sharp softmax: top1=0.995, alt=0.004, 0.0005, 0.0005
                            const float base = r_prob[static_cast<std::size_t>(exp_u)] * 0.98f;
                            cp[static_cast<std::size_t>(exp_u)] = {base * 0.995f, base * 0.004f, base * 0.0005f, base * 0.0005f};
                            cu[static_cast<std::size_t>(exp_u)] = {false, false, false, false};
                        }
                        const bool force_now = (forks == 0 && step == force_step);
                        int bu = 0, bc = 0;
                        float bsc = -2.0f, bp_val = 0.0f;
                        if (force_now) {
                            for (int ui = 0; ui <= step; ++ui) {
                                const auto u = static_cast<std::size_t>(ui);
                                if (r_dep[u] >= rows || r_nch[u] != 1 || on_b[u] != 0 || r_dep[u] > max_d) continue;
                                for (int j = 0; j < 4; ++j) {
                                    if (cu[u][static_cast<std::size_t>(j)]) continue;
                                    const std::int32_t ctok = 100 + r_dep[u] * 10 + j;
                                    if (ctok == first_ch[u]) continue;
                                    const float p = cp[u][static_cast<std::size_t>(j)];
                                    if (p > bsc) { bsc = p; bp_val = p; bu = ui; bc = j; }
                                }
                            }
                        }
                        if (bsc < -1.5f) {
                            for (int ui = 0; ui <= step; ++ui) {
                                const auto u = static_cast<std::size_t>(ui);
                                if (r_dep[u] >= rows || r_nch[u] >= 2) continue;
                                const bool is_f = (r_nch[u] > 0);
                                if (((on_b[u] != 0) || is_f) && bnodes >= max_b) continue;
                                if (is_f && (forks >= 1 || r_dep[u] > max_d)) continue;
                                for (int j = 0; j < 4; ++j) {
                                    if (cu[u][static_cast<std::size_t>(j)]) continue;
                                    const std::int32_t ctok = 100 + r_dep[u] * 10 + j;
                                    if (is_f && ctok == first_ch[u]) continue;
                                    const float p = cp[u][static_cast<std::size_t>(j)];
                                    if (p > bsc) { bsc = p; bp_val = p; bu = ui; bc = j; }
                                }
                            }
                        }
                        const auto v = static_cast<std::size_t>(step + 1);
                        const auto bu_u = static_cast<std::size_t>(bu);
                        cu[bu_u][static_cast<std::size_t>(bc)] = true;
                        const bool opened = (r_nch[bu_u] > 0);
                        if (opened) ++forks;
                        const bool vb = (on_b[bu_u] != 0) || opened;
                        on_b[v] = vb ? 1 : 0;
                        if (vb) ++bnodes;
                        ++r_nch[bu_u];
                        const std::int32_t tk = 100 + r_dep[bu_u] * 10 + bc;
                        if (!opened) first_ch[bu_u] = tk;
                        r_tok[v] = tk;
                        r_par[v] = static_cast<std::int8_t>(bu);
                        r_dep[v] = static_cast<std::int8_t>(r_dep[bu_u] + 1);
                        r_prob[v] = bp_val;
                        exp_u = (r_dep[v] < rows && step + 1 < rows) ? (step + 1) : -1;
                    }
                    check(forks == 1 && bnodes >= 1 && bnodes <= max_b,
                          "select_tree_kernel probe mode guarantees exactly 1 fork within max_branch");
                }
            }
        }
    }

    // Case E: Randomized fuzz across 5,000 profiles -> verify strict non-widening, canonical DFS, and speed.
    std::mt19937 rng(20261226);
    std::uniform_real_distribution<float> pu(0.05f, 0.98f);
    std::uniform_int_distribution<int> bud_dist(1, 8);
    int branched_cnt = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 5000; ++it) {
        const int fork_d = it % 3;
        const int s_len = 4 + (it % 2);
        const int b_len = 8 - 1 - s_len;
        std::vector<std::int32_t> st(static_cast<std::size_t>(s_len));
        std::vector<float> sp(static_cast<std::size_t>(s_len));
        std::vector<std::int32_t> bt(static_cast<std::size_t>(b_len));
        std::vector<float> bp(static_cast<std::size_t>(b_len));
        for (int i = 0; i < s_len; ++i) {
            st[static_cast<std::size_t>(i)] = 1000 + i;
            sp[static_cast<std::size_t>(i)] = pu(rng);
        }
        for (int j = 0; j < b_len; ++j) {
            bt[static_cast<std::size_t>(j)] = 2000 + j;
            bp[static_cast<std::size_t>(j)] = pu(rng);
        }
        if (sp[static_cast<std::size_t>(fork_d)] + bp[0] > 0.99f) {
            bp[0] = std::max(0.0f, 0.99f - sp[static_cast<std::size_t>(fork_d)]);
        }
        const auto cand = make_single_branch_cand(s_len, fork_d, b_len, st, sp, bt, bp);
        const int budget = bud_dist(rng);
        const BranchPlan p = planner.plan(cfg, cand, budget, 8, (it & 1) != 0, cost);
        check(p.selected_nodes >= 1 && p.selected_nodes <= budget, "fuzz: never widens beyond linear budget");
        if (p.use_branch) {
            ++branched_cnt;
            check(p.selected_nodes >= 3 && p.selected_nodes <= 8, "fuzz: branched size in [3, 8]");
            check(p.selected_rate >= p.linear_rate * cfg.min_rate_gain - 1e-12, "fuzz: rate gate holds");
            check(p.out_parent[0] == -1 && p.out_depth[0] == 0, "fuzz: root invariant");
            for (int b = 1; b < p.selected_nodes; ++b) {
                const int par = p.out_parent[static_cast<std::size_t>(b)];
                check(par >= 0 && par < b, "fuzz: DFS parent < child");
                check(p.out_depth[static_cast<std::size_t>(b)] == p.out_depth[static_cast<std::size_t>(par)] + 1,
                      "fuzz: depth consistency");
                check(p.out_anc[static_cast<std::size_t>(b)][static_cast<std::size_t>(p.out_depth[static_cast<std::size_t>(b)])] == b,
                      "fuzz: anc self");
            }
        }
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 5000.0;
    std::printf("  planner fuzz: 5000 rounds, branched=%d, avg=%.3f us/round\n", branched_cnt, us);
    check(branched_cnt > 100 && us < 10.0, "planner activates selectively and runs < 10 us/round");
}

// ============================================================================
// 4. Bit-Exact CPU Reference Parity for CUDA QSA Sparse Tree + GDN + PLE + KV Commit/Rollback
// ============================================================================

constexpr int kIdxDim = 32;
constexpr int kIdxHeads = 2;
constexpr int kIdxRot = 16;
constexpr int kKvDim = 16;
constexpr int kGdnDim = 8;
constexpr int kPleDim = 8;
constexpr int kPleK = 4;
constexpr int kPleDil = 3;
constexpr int kPleHlen = (kPleK - 1) * kPleDil;  // 9

inline float fp16_round(float x) {
    // IEEE-754 binary16 round-to-nearest-even software emulation for FP16 idx_pool parity test.
    if (std::isnan(x)) return x;
    constexpr float kF16Max = 65504.0f;
    if (x < -kF16Max) x = -kF16Max;
    else if (x > kF16Max) x = kF16Max;
    const uint32_t bits = [&] {
        uint32_t u;
        std::memcpy(&u, &x, sizeof(u));
        return u;
    }();
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x007fffffu;
    uint16_t h = 0;
    if (exp <= 0) {
        h = static_cast<uint16_t>(sign);
    } else if (exp >= 31) {
        h = static_cast<uint16_t>(sign | 0x7c00u);
    } else {
        uint32_t half_m = mant >> 13;
        const uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
            ++half_m;
            if (half_m == 0x400u) {
                half_m = 0;
                ++exp;
            }
        }
        h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_m);
    }
    const uint32_t hs = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t he = (h >> 10) & 0x1fu;
    const uint32_t hm = h & 0x03ffu;
    uint32_t fbits = 0;
    if (he == 0) fbits = hs;
    else if (he == 31) fbits = hs | 0x7f800000u;
    else fbits = hs | ((he + 127u - 15u) << 23) | (hm << 13);
    float out;
    std::memcpy(&out, &fbits, sizeof(out));
    return out;
}

struct SimWeights {
    std::array<float, kIdxDim> idx_k_norm{};
    std::array<float, kGdnDim * 4> gdn_conv_w{};
    std::array<float, kPleDim * kPleK> ple_conv_w{};
    float theta_scale = 0.85f;
    float eps = 1e-6f;
};

struct SimTokenFeatures {
    std::array<float, kKvDim> k{};
    std::array<float, kKvDim> v{};
    std::array<float, kIdxHeads * kIdxDim> idx_q{};
    std::array<float, kIdxDim> idx_kraw{};
    std::array<float, kGdnDim> gdn_raw_k{};
    std::array<float, kGdnDim> gdn_raw_q{};
    std::array<float, kGdnDim> gdn_raw_v{};
    float gdn_alpha = 0.9f;
    float gdn_beta = 0.25f;
    std::array<float, kPleDim> ple_in{};
};

SimTokenFeatures synth_features(std::int32_t tok, std::int64_t logical_pos) {
    SimTokenFeatures f{};
    auto val = [&](int salt) -> float {
        std::uint64_t h = static_cast<std::uint64_t>(tok) * 0x9e3779b97f4a7c15ULL ^
                          static_cast<std::uint64_t>(logical_pos + 17) * 0xbf58476d1ce4e5b9ULL ^
                          static_cast<std::uint64_t>(salt) * 0x94d049bb133111ebULL;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        return (static_cast<float>(h & 0xffffu) / 32768.0f) - 1.0f;
    };
    for (int i = 0; i < kKvDim; ++i) {
        f.k[static_cast<std::size_t>(i)] = val(100 + i) * 0.5f;
        f.v[static_cast<std::size_t>(i)] = val(200 + i) * 0.5f;
    }
    for (int i = 0; i < kIdxHeads * kIdxDim; ++i) f.idx_q[static_cast<std::size_t>(i)] = val(300 + i) * 0.4f;
    for (int i = 0; i < kIdxDim; ++i) f.idx_kraw[static_cast<std::size_t>(i)] = val(500 + i) * 0.4f;
    for (int i = 0; i < kGdnDim; ++i) {
        f.gdn_raw_k[static_cast<std::size_t>(i)] = val(700 + i) * 0.3f;
        f.gdn_raw_q[static_cast<std::size_t>(i)] = val(800 + i) * 0.3f;
        f.gdn_raw_v[static_cast<std::size_t>(i)] = val(900 + i) * 0.3f;
    }
    f.gdn_alpha = 0.80f + 0.15f * std::fabs(val(1000));
    f.gdn_beta = 0.10f + 0.20f * std::fabs(val(1001));
    for (int i = 0; i < kPleDim; ++i) f.ple_in[static_cast<std::size_t>(i)] = val(1100 + i) * 0.3f;
    return f;
}

void pool_norm_rope(const std::array<float, kIdxDim>& mean_vec,
                    const SimWeights& W,
                    std::int64_t turn_first,
                    bool quant_f16,
                    std::array<float, kIdxDim>& out) {
    float ss = 0.0f;
    for (int d = 0; d < kIdxDim; ++d) ss += mean_vec[static_cast<std::size_t>(d)] * mean_vec[static_cast<std::size_t>(d)];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(kIdxDim) + W.eps);
    std::array<float, kIdxDim> sv{};
    for (int d = 0; d < kIdxDim; ++d) {
        sv[static_cast<std::size_t>(d)] = mean_vec[static_cast<std::size_t>(d)] * inv * W.idx_k_norm[static_cast<std::size_t>(d)];
    }
    const int half = kIdxRot / 2;
    for (int d = 0; d < half; ++d) {
        const float theta = static_cast<float>(turn_first) * std::pow(W.theta_scale, static_cast<float>(d));
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const float x0 = sv[static_cast<std::size_t>(d)];
        const float x1 = sv[static_cast<std::size_t>(d + half)];
        float v0 = x0 * c - x1 * s;
        float v1 = x0 * s + x1 * c;
        if (quant_f16) {
            v0 = fp16_round(v0);
            v1 = fp16_round(v1);
        }
        out[static_cast<std::size_t>(d)] = v0;
        out[static_cast<std::size_t>(d + half)] = v1;
    }
    for (int d = kIdxRot; d < kIdxDim; ++d) {
        const float v = sv[static_cast<std::size_t>(d)];
        out[static_cast<std::size_t>(d)] = quant_f16 ? fp16_round(v) : v;
    }
}

float score_qsa_block(const std::array<float, kIdxHeads * kIdxDim>& q,
                      const std::array<float, kIdxDim>& kb) {
    float total = 0.0f;
    for (int h = 0; h < kIdxHeads; ++h) {
        float d = 0.0f;
        for (int i = 0; i < kIdxDim; ++i) {
            d += kb[static_cast<std::size_t>(i)] * q[static_cast<std::size_t>(h * kIdxDim + i)];
        }
        if (d > 0.0f) total += d;
    }
    return total / std::sqrt(static_cast<float>(kIdxDim));
}

std::vector<std::int32_t> qsa_topk_select(const std::vector<float>& scores, int nv, int top_blocks,
                                          int idx_block, int n_kv) {
    const int n_tail = n_kv - nv * idx_block;
    std::vector<std::int32_t> out;
    if (nv <= top_blocks) {
        out.resize(static_cast<std::size_t>(n_kv));
        std::iota(out.begin(), out.end(), 0);
        return out;
    }
    std::vector<int> blks(static_cast<std::size_t>(nv));
    std::iota(blks.begin(), blks.end(), 0);
    std::stable_sort(blks.begin(), blks.end(), [&](int a, int b) {
        if (scores[static_cast<std::size_t>(a)] != scores[static_cast<std::size_t>(b)]) {
            return scores[static_cast<std::size_t>(a)] > scores[static_cast<std::size_t>(b)];
        }
        return a < b;
    });
    blks.resize(static_cast<std::size_t>(top_blocks));
    std::sort(blks.begin(), blks.end());
    out.reserve(static_cast<std::size_t>(top_blocks * idx_block + n_tail));
    for (int b : blks) {
        for (int c = 0; c < idx_block; ++c) out.push_back(b * idx_block + c);
    }
    for (int c = 0; c < n_tail; ++c) out.push_back(nv * idx_block + c);
    return out;
}

struct SimModelState {
    std::int64_t pos = 0;
    int idx_block = 4;
    int top_blocks = 8;
    bool quant_f16 = false;
    std::vector<std::array<float, kKvDim>> kv_k;
    std::vector<std::array<float, kKvDim>> kv_v;
    std::array<std::array<float, kIdxDim>, kQsaIdxRawRing> idx_raw_ring{};
    std::vector<std::array<float, kIdxDim>> idx_pool;
    // GDN conv4 past [3][kGdnDim] + recurrent state matrix S [kGdnDim][kGdnDim]
    std::array<std::array<float, kGdnDim>, 3> gdn_past{};
    std::array<std::array<float, kGdnDim>, kGdnDim> gdn_S{};
    // PLE dilated conv history [kPleHlen][kPleDim] + token ring [32]
    std::array<std::array<float, kPleDim>, kPleHlen> ple_hist{};
    std::array<std::int32_t, 32> ple_ring{};

    void ensure_cap(std::int64_t cap) {
        if (static_cast<std::int64_t>(kv_k.size()) < cap) {
            kv_k.resize(static_cast<std::size_t>(cap));
            kv_v.resize(static_cast<std::size_t>(cap));
        }
        const std::size_t blk_cap = static_cast<std::size_t>((cap + idx_block - 1) / idx_block + 4);
        if (idx_pool.size() < blk_cap) idx_pool.resize(blk_cap);
    }

    struct StepOut {
        std::vector<std::int32_t> sel_ids;
        std::array<float, kKvDim> attn_out{};
        std::array<float, kGdnDim> gdn_out{};
        std::array<float, kPleDim> ple_out{};
    };

    // Exact 1-token sequential execution (ground-truth oracle).
    StepOut step_linear_one(const SimWeights& W, std::int32_t tok) {
        const std::int64_t p = pos;
        ensure_cap(p + 1);
        const SimTokenFeatures f = synth_features(tok, p);
        kv_k[static_cast<std::size_t>(p)] = f.k;
        kv_v[static_cast<std::size_t>(p)] = f.v;

        // QSA indexer store + pool
        if (p >= idx_block - 1 && (p % idx_block) == idx_block - 1) {
            std::array<float, kIdxDim> mean{};
            for (int k = 0; k < idx_block; ++k) {
                const std::int64_t pk = p - (idx_block - 1 - k);
                const auto& src = (pk == p) ? f.idx_kraw : idx_raw_ring[static_cast<std::size_t>(pk & (kQsaIdxRawRing - 1))];
                for (int d = 0; d < kIdxDim; ++d) mean[static_cast<std::size_t>(d)] += src[static_cast<std::size_t>(d)];
            }
            for (int d = 0; d < kIdxDim; ++d) mean[static_cast<std::size_t>(d)] /= static_cast<float>(idx_block);
            pool_norm_rope(mean, W, p - (idx_block - 1), quant_f16, idx_pool[static_cast<std::size_t>(p / idx_block)]);
        }
        idx_raw_ring[static_cast<std::size_t>(p & (kQsaIdxRawRing - 1))] = f.idx_kraw;

        const int n_kv = static_cast<int>(p + 1);
        const int nv = n_kv / idx_block;
        std::vector<float> scores(static_cast<std::size_t>(nv), -std::numeric_limits<float>::infinity());
        for (int b = 0; b < nv; ++b) {
            scores[static_cast<std::size_t>(b)] = score_qsa_block(f.idx_q, idx_pool[static_cast<std::size_t>(b)]);
        }
        StepOut out{};
        out.sel_ids = qsa_topk_select(scores, nv, top_blocks, idx_block, n_kv);
        // Simple exact attention over selected KV rows
        float max_s = -1e30f;
        std::vector<float> att_s(out.sel_ids.size());
        for (std::size_t j = 0; j < out.sel_ids.size(); ++j) {
            const auto& kj = kv_k[static_cast<std::size_t>(out.sel_ids[j])];
            float dot = 0.0f;
            for (int d = 0; d < kKvDim; ++d) dot += f.k[static_cast<std::size_t>(d)] * kj[static_cast<std::size_t>(d)];
            att_s[j] = dot;
            if (dot > max_s) max_s = dot;
        }
        float z = 0.0f;
        for (float& s : att_s) {
            s = std::exp(s - max_s);
            z += s;
        }
        for (std::size_t j = 0; j < out.sel_ids.size(); ++j) {
            const float w = att_s[j] / z;
            const auto& vj = kv_v[static_cast<std::size_t>(out.sel_ids[j])];
            for (int d = 0; d < kKvDim; ++d) out.attn_out[static_cast<std::size_t>(d)] += w * vj[static_cast<std::size_t>(d)];
        }

        // GDN conv4 + delta rule
        std::array<float, kGdnDim> k_act{};
        for (int c = 0; c < kGdnDim; ++c) {
            const float* wc = &W.gdn_conv_w[static_cast<std::size_t>(c * 4)];
            const float sum = gdn_past[0][static_cast<std::size_t>(c)] * wc[0] +
                              gdn_past[1][static_cast<std::size_t>(c)] * wc[1] +
                              gdn_past[2][static_cast<std::size_t>(c)] * wc[2] +
                              f.gdn_raw_k[static_cast<std::size_t>(c)] * wc[3];
            k_act[static_cast<std::size_t>(c)] = sum / (1.0f + std::exp(-sum));
            gdn_past[0][static_cast<std::size_t>(c)] = gdn_past[1][static_cast<std::size_t>(c)];
            gdn_past[1][static_cast<std::size_t>(c)] = gdn_past[2][static_cast<std::size_t>(c)];
            gdn_past[2][static_cast<std::size_t>(c)] = f.gdn_raw_k[static_cast<std::size_t>(c)];
        }
        for (int j = 0; j < kGdnDim; ++j) {
            float sk = 0.0f;
            for (int k = 0; k < kGdnDim; ++k) {
                sk += (f.gdn_alpha * gdn_S[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)]) *
                      k_act[static_cast<std::size_t>(k)];
            }
            const float delta = (f.gdn_raw_v[static_cast<std::size_t>(j)] - sk) * f.gdn_beta;
            float o = 0.0f;
            for (int k = 0; k < kGdnDim; ++k) {
                const float nv_s = f.gdn_alpha * gdn_S[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] +
                                   k_act[static_cast<std::size_t>(k)] * delta;
                gdn_S[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] = nv_s;
                o += nv_s * f.gdn_raw_q[static_cast<std::size_t>(k)];
            }
            out.gdn_out[static_cast<std::size_t>(j)] = o;
        }

        // PLE dilated conv4 (dil=3, hlen=9)
        for (int c = 0; c < kPleDim; ++c) {
            const float* wc = &W.ple_conv_w[static_cast<std::size_t>(c * kPleK)];
            const float sum = ple_hist[0][static_cast<std::size_t>(c)] * wc[0] +
                              ple_hist[3][static_cast<std::size_t>(c)] * wc[1] +
                              ple_hist[6][static_cast<std::size_t>(c)] * wc[2] +
                              f.ple_in[static_cast<std::size_t>(c)] * wc[3];
            out.ple_out[static_cast<std::size_t>(c)] = sum / (1.0f + std::exp(-sum));
            for (int r = 0; r + 1 < kPleHlen; ++r) {
                ple_hist[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] =
                    ple_hist[static_cast<std::size_t>(r + 1)][static_cast<std::size_t>(c)];
            }
            ple_hist[static_cast<std::size_t>(kPleHlen - 1)][static_cast<std::size_t>(c)] =
                f.ple_in[static_cast<std::size_t>(c)];
        }
        ple_ring[static_cast<std::size_t>(p & 31)] = tok;
        ++pos;
        return out;
    }

    // Exact simulation of our CUDA sparse-QSA tree verify + parent-child commit_ro_verify_tree().
    std::vector<StepOut> verify_and_commit_tree(const SimWeights& W,
                                                const BranchPlan& plan,
                                                const std::array<std::int32_t, kMaxTreeNodes>& win_tok,
                                                const std::int8_t* commit_idx,
                                                int n_keep) {
        const int rows = plan.selected_nodes;
        const std::int64_t p0 = pos;
        ensure_cap(p0 + rows);

        // 1. Per-node features computed at node's logical depth position p0 + depth[u] (matching at[2*u+1] RoPE!).
        std::vector<SimTokenFeatures> feat(static_cast<std::size_t>(rows));
        for (int u = 0; u < rows; ++u) {
            const int dep = static_cast<int>(plan.out_depth[static_cast<std::size_t>(u)]);
            feat[static_cast<std::size_t>(u)] = synth_features(win_tok[static_cast<std::size_t>(u)], p0 + dep);
            // attn_store writes K/V to physical row p0 + u (at[2*u] = p0 + u).
            kv_k[static_cast<std::size_t>(p0 + u)] = feat[static_cast<std::size_t>(u)].k;
            kv_v[static_cast<std::size_t>(p0 + u)] = feat[static_cast<std::size_t>(u)].v;
        }

        // 2. q4_tree_idx_stash_pool: stash ro_kraw, write d_tree_at, compute spec_pool[u] without mutating idx_raw_ring!
        std::array<std::array<float, kIdxDim>, kMaxTreeNodes> ro_kraw{};
        std::array<std::array<float, kIdxDim>, kMaxTreeNodes> spec_pool{};
        std::array<std::int64_t, kMaxTreeNodes> tree_at_pos{};
        for (int u = 0; u < rows; ++u) {
            const std::size_t uu = static_cast<std::size_t>(u);
            ro_kraw[uu] = feat[uu].idx_kraw;
            const int dep = static_cast<int>(plan.out_depth[uu]);
            const std::int64_t p_u = p0 + dep;
            tree_at_pos[uu] = p_u;
            if (p_u >= idx_block - 1 && (p_u % idx_block) == idx_block - 1) {
                std::array<float, kIdxDim> mean{};
                for (int k = 0; k < idx_block; ++k) {
                    const std::int64_t pk = p_u - (idx_block - 1 - k);
                    const auto& src = (pk >= p0)
                        ? feat[static_cast<std::size_t>(plan.out_anc[uu][static_cast<std::size_t>(pk - p0)])].idx_kraw
                        : idx_raw_ring[static_cast<std::size_t>(pk & (kQsaIdxRawRing - 1))];
                    for (int d = 0; d < kIdxDim; ++d) mean[static_cast<std::size_t>(d)] += src[static_cast<std::size_t>(d)];
                }
                for (int d = 0; d < kIdxDim; ++d) mean[static_cast<std::size_t>(d)] /= static_cast<float>(idx_block);
                pool_norm_rope(mean, W, p_u - (idx_block - 1), quant_f16, spec_pool[uu]);
            }
        }

        // 3. qsa_score_pool (committed) + q4_tree_qsa_score_spec (speculative) + q4_qsa_topk_seg + q4_tree_remap_sel_ids
        const int max_blocks = static_cast<int>((p0 + rows + idx_block) / idx_block);
        const QsaTreeSpecRange rng = compute_qsa_spec_range(p0, rows, idx_block, max_blocks);
        std::vector<StepOut> outs(static_cast<std::size_t>(rows));
        for (int u = 0; u < rows; ++u) {
            const std::size_t uu = static_cast<std::size_t>(u);
            const int dep = static_cast<int>(plan.out_depth[uu]);
            const std::int64_t nv_u = (p0 + dep + 1) / idx_block;
            std::vector<float> scores(static_cast<std::size_t>(max_blocks), -std::numeric_limits<float>::infinity());
            // Committed blocks [0, n_comm) — also deliberately write poison into [n_comm, nv_cap) to prove overwrite!
            for (std::int64_t b = 0; b < rng.n_comm; ++b) {
                scores[static_cast<std::size_t>(b)] = score_qsa_block(feat[uu].idx_q, idx_pool[static_cast<std::size_t>(b)]);
            }
            for (std::int64_t b = rng.n_comm; b < rng.nv_cap; ++b) {
                scores[static_cast<std::size_t>(b)] = 123456.0f;  // stale poison before q4_tree_qsa_score_spec
            }
            // q4_tree_qsa_score_spec overwrites every blk in [n_comm, nv_cap)
            for (int s = 0; s < rng.n_span; ++s) {
                const std::int64_t blk = rng.n_comm + s;
                const int d_end = static_cast<int>((blk + 1) * idx_block - 1 - p0);
                if (blk >= nv_u || d_end < 0 || d_end > dep) {
                    scores[static_cast<std::size_t>(blk)] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                const int v = static_cast<int>(plan.out_anc[uu][static_cast<std::size_t>(d_end)]);
                scores[static_cast<std::size_t>(blk)] = score_qsa_block(feat[uu].idx_q, spec_pool[static_cast<std::size_t>(v)]);
            }
            // q4_qsa_topk_seg using per-row logical position tree_at_pos[u]
            const int n_kv_u = static_cast<int>(tree_at_pos[uu] + 1);
            auto sel = qsa_topk_select(scores, static_cast<int>(nv_u), top_blocks, idx_block, n_kv_u);
            // q4_tree_remap_sel_ids
            for (std::int32_t& id : sel) {
                id = remap_tree_kv_id(id, p0, dep, plan.out_anc[uu].data());
                check(id >= 0, "remapped tree sel_id must always be valid");
            }
            outs[uu].sel_ids = sel;

            // Attention over remapped physical KV rows
            float max_s = -1e30f;
            std::vector<float> att_s(sel.size());
            for (std::size_t j = 0; j < sel.size(); ++j) {
                const auto& kj = kv_k[static_cast<std::size_t>(sel[j])];
                float dot = 0.0f;
                for (int d = 0; d < kKvDim; ++d) dot += feat[uu].k[static_cast<std::size_t>(d)] * kj[static_cast<std::size_t>(d)];
                att_s[j] = dot;
                if (dot > max_s) max_s = dot;
            }
            float z = 0.0f;
            for (float& s : att_s) {
                s = std::exp(s - max_s);
                z += s;
            }
            for (std::size_t j = 0; j < sel.size(); ++j) {
                const float w = att_s[j] / z;
                const auto& vj = kv_v[static_cast<std::size_t>(sel[j])];
                for (int d = 0; d < kKvDim; ++d) outs[uu].attn_out[static_cast<std::size_t>(d)] += w * vj[static_cast<std::size_t>(d)];
            }
        }

        // 4. q4_gdn_decode_fused_ro_tree (read-only GDN with single SMEM checkpoint slot!)
        std::array<std::array<float, kGdnDim>, kMaxTreeNodes> ro_k_act{};
        for (int u = 0; u < rows; ++u) {
            const std::size_t uu = static_cast<std::size_t>(u);
            for (int c = 0; c < kGdnDim; ++c) {
                const float* wc = &W.gdn_conv_w[static_cast<std::size_t>(c * 4)];
                auto tap = [&](int8_t a) -> float {
                    if (a >= 0) return feat[static_cast<std::size_t>(a)].gdn_raw_k[static_cast<std::size_t>(c)];
                    return gdn_past[static_cast<std::size_t>(3 + a)][static_cast<std::size_t>(c)];
                };
                const float sum = tap(plan.out_gdn_anc[uu][0]) * wc[0] +
                                  tap(plan.out_gdn_anc[uu][1]) * wc[1] +
                                  tap(plan.out_gdn_anc[uu][2]) * wc[2] +
                                  feat[uu].gdn_raw_k[static_cast<std::size_t>(c)] * wc[3];
                ro_k_act[uu][static_cast<std::size_t>(c)] = sum / (1.0f + std::exp(-sum));
            }
        }
        auto cur_S = gdn_S;
        std::array<std::array<float, kGdnDim>, kGdnDim> branch_S{};
        bool has_branch_ckpt = false;
        for (int u = 0; u < rows; ++u) {
            const std::size_t uu = static_cast<std::size_t>(u);
            if (u > 0 && static_cast<int>(plan.out_parent[uu]) != u - 1) {
                check(has_branch_ckpt && plan.out_branch_slot[static_cast<std::size_t>(plan.out_parent[uu])] == 0,
                      "branch checkpoint slot 0 valid on backtrack");
                cur_S = branch_S;
            }
            for (int j = 0; j < kGdnDim; ++j) {
                float sk = 0.0f;
                for (int k = 0; k < kGdnDim; ++k) {
                    sk += (feat[uu].gdn_alpha * cur_S[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)]) *
                          ro_k_act[uu][static_cast<std::size_t>(k)];
                }
                const float delta = (feat[uu].gdn_raw_v[static_cast<std::size_t>(j)] - sk) * feat[uu].gdn_beta;
                float o = 0.0f;
                for (int k = 0; k < kGdnDim; ++k) {
                    const float nv_s = feat[uu].gdn_alpha * cur_S[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] +
                                       ro_k_act[uu][static_cast<std::size_t>(k)] * delta;
                    cur_S[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] = nv_s;
                    o += nv_s * feat[uu].gdn_raw_q[static_cast<std::size_t>(k)];
                }
                outs[uu].gdn_out[static_cast<std::size_t>(j)] = o;
            }
            if (plan.out_branch_slot[uu] == 0) {
                branch_S = cur_S;
                has_branch_ckpt = true;
            }
        }

        // 5. q4_ple_conv_res_ro_tree (read-only PLE dilated conv)
        for (int u = 0; u < rows; ++u) {
            const std::size_t uu = static_cast<std::size_t>(u);
            for (int c = 0; c < kPleDim; ++c) {
                const float* wc = &W.ple_conv_w[static_cast<std::size_t>(c * kPleK)];
                auto tap = [&](int8_t a) -> float {
                    if (a >= 0) return feat[static_cast<std::size_t>(a)].ple_in[static_cast<std::size_t>(c)];
                    return ple_hist[static_cast<std::size_t>(kPleHlen + a)][static_cast<std::size_t>(c)];
                };
                const float sum = tap(plan.out_ple_anc[uu][0]) * wc[0] +
                                  tap(plan.out_ple_anc[uu][1]) * wc[1] +
                                  tap(plan.out_ple_anc[uu][2]) * wc[2] +
                                  feat[uu].ple_in[static_cast<std::size_t>(c)] * wc[3];
                outs[uu].ple_out[static_cast<std::size_t>(c)] = sum / (1.0f + std::exp(-sum));
            }
        }

        // 6. commit_ro_verify_tree(n_keep, commit_idx): exact parent-child state commit + in-place KV compaction!
        check(verify_commit_path_invariants(plan.out_parent.data(), rows, commit_idx, n_keep),
              "commit path invariants hold before in-place compaction");

        // 6a. GDN commit along commit_idx[0..n_keep-1]
        for (int step = 0; step < n_keep; ++step) {
            const std::size_t r = static_cast<std::size_t>(commit_idx[step]);
            for (int c = 0; c < kGdnDim; ++c) {
                gdn_past[0][static_cast<std::size_t>(c)] = gdn_past[1][static_cast<std::size_t>(c)];
                gdn_past[1][static_cast<std::size_t>(c)] = gdn_past[2][static_cast<std::size_t>(c)];
                gdn_past[2][static_cast<std::size_t>(c)] = feat[r].gdn_raw_k[static_cast<std::size_t>(c)];
            }
            for (int j = 0; j < kGdnDim; ++j) {
                float sk = 0.0f;
                for (int k = 0; k < kGdnDim; ++k) {
                    sk += (feat[r].gdn_alpha * gdn_S[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)]) *
                          ro_k_act[r][static_cast<std::size_t>(k)];
                }
                const float delta = (feat[r].gdn_raw_v[static_cast<std::size_t>(j)] - sk) * feat[r].gdn_beta;
                for (int k = 0; k < kGdnDim; ++k) {
                    gdn_S[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] =
                        feat[r].gdn_alpha * gdn_S[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] +
                        ro_k_act[r][static_cast<std::size_t>(k)] * delta;
                }
            }
        }
        // 6b. PLE commit along commit_idx[0..n_keep-1]
        for (int step = 0; step < n_keep; ++step) {
            const std::size_t r = static_cast<std::size_t>(commit_idx[step]);
            for (int c = 0; c < kPleDim; ++c) {
                for (int k = 0; k + 1 < kPleHlen; ++k) {
                    ple_hist[static_cast<std::size_t>(k)][static_cast<std::size_t>(c)] =
                        ple_hist[static_cast<std::size_t>(k + 1)][static_cast<std::size_t>(c)];
                }
                ple_hist[static_cast<std::size_t>(kPleHlen - 1)][static_cast<std::size_t>(c)] =
                    feat[r].ple_in[static_cast<std::size_t>(c)];
            }
            ple_ring[static_cast<std::size_t>((p0 + step) & 31)] = win_tok[r];
        }
        // 6c. In-place race-free KV compaction (path.idx[step] >= step)
        for (int step = 1; step < n_keep; ++step) {
            const int src = static_cast<int>(commit_idx[step]);
            if (src == step) continue;
            kv_k[static_cast<std::size_t>(p0 + step)] = kv_k[static_cast<std::size_t>(p0 + src)];
            kv_v[static_cast<std::size_t>(p0 + step)] = kv_v[static_cast<std::size_t>(p0 + src)];
        }
        // 6d. QSA kraw compaction + idx_store_pool_raw
        for (int step = 1; step < n_keep; ++step) {
            const int src = static_cast<int>(commit_idx[step]);
            if (src == step) continue;
            ro_kraw[static_cast<std::size_t>(step)] = ro_kraw[static_cast<std::size_t>(src)];
        }
        for (int step = 0; step < n_keep; ++step) {
            const std::int64_t p = p0 + step;
            if (p >= idx_block - 1 && (p % idx_block) == idx_block - 1) {
                std::array<float, kIdxDim> mean{};
                for (int k = 0; k < idx_block; ++k) {
                    const std::int64_t pk = p - (idx_block - 1 - k);
                    const auto& src = (pk >= p0)
                        ? ro_kraw[static_cast<std::size_t>(pk - p0)]
                        : idx_raw_ring[static_cast<std::size_t>(pk & (kQsaIdxRawRing - 1))];
                    for (int d = 0; d < kIdxDim; ++d) mean[static_cast<std::size_t>(d)] += src[static_cast<std::size_t>(d)];
                }
                for (int d = 0; d < kIdxDim; ++d) mean[static_cast<std::size_t>(d)] /= static_cast<float>(idx_block);
                pool_norm_rope(mean, W, p - (idx_block - 1), quant_f16, idx_pool[static_cast<std::size_t>(p / idx_block)]);
            }
            idx_raw_ring[static_cast<std::size_t>(p & (kQsaIdxRawRing - 1))] = ro_kraw[static_cast<std::size_t>(step)];
        }
        pos = p0 + n_keep;
        return outs;
    }
};

void test_end_to_end_qsa_gdn_ple_kv_parity() {
    SimWeights W{};
    for (int i = 0; i < kIdxDim; ++i) W.idx_k_norm[static_cast<std::size_t>(i)] = 0.8f + 0.01f * static_cast<float>(i);
    for (int i = 0; i < kGdnDim * 4; ++i) W.gdn_conv_w[static_cast<std::size_t>(i)] = 0.15f * std::sin(static_cast<float>(i + 1));
    for (int i = 0; i < kPleDim * kPleK; ++i) W.ple_conv_w[static_cast<std::size_t>(i)] = 0.12f * std::cos(static_cast<float>(i + 1));

    // Test BOTH FP32 and FP16 idx_pool across EVERY phase offset (pos0 % idx_block) and idx_block in {4, 8}!
    for (bool qf16 : {false, true}) {
        for (int idx_blk : {4, 8}) {
            for (int phase = 0; phase < idx_blk; ++phase) {
                const int prefix_len = 64 + phase;  // well past top_blocks * idx_block so sparse QSA is active!
                SimModelState base{};
                base.idx_block = idx_blk;
                base.top_blocks = 6;
                base.quant_f16 = qf16;
                for (int p = 0; p < prefix_len; ++p) {
                    (void) base.step_linear_one(W, 50 + (p * 13) % 97);
                }

                // Test fork at depth 0, 1, 2 with spine + alt branch (total 8 nodes).
                for (int fork_node : {0, 1, 2}) {
                    const int s_len = 4;
                    const int b_len = 3;
                    const std::int32_t s_tok[4] = {301, 302, 303, 304};
                    const float s_p[4] = {0.45f, 0.78f, 0.72f, 0.60f};
                    const std::int32_t b_tok[3] = {401, 402, 403};
                    const float b_p[3] = {0.36f, 0.80f, 0.75f};

                    BranchPlan plan{};
                    build_canonical_topology(s_len, b_len, fork_node, s_tok, s_p, b_tok, b_p, plan);
                    std::array<std::int32_t, kMaxTreeNodes> win_tok{};
                    win_tok[0] = 299;
                    for (int i = 0; i < plan.selected_nodes - 1; ++i) {
                        win_tok[static_cast<std::size_t>(i + 1)] = plan.out_draft_tokens[static_cast<std::size_t>(i)];
                    }

                    // Build target greedy walk test cases:
                    //   0: reject all children (n_acc = 1, pure rollback)
                    //   1: partial spine accept
                    //   2: full alt-branch accept (exercises non-identity compaction!)
                    //   3: partial alt-branch accept (exercises both compaction AND rollback!)
                    for (int scenario = 0; scenario < 4; ++scenario) {
                        std::array<std::int32_t, kMaxTreeNodes> target_pick{};
                        target_pick.fill(999);  // default mismatch
                        if (scenario == 1) {
                            target_pick[0] = win_tok[1];
                            target_pick[1] = win_tok[2];
                        } else if (scenario == 2 || scenario == 3) {
                            for (int d = 0; d < fork_node; ++d) {
                                target_pick[static_cast<std::size_t>(d)] = win_tok[static_cast<std::size_t>(d + 1)];
                            }
                            const int b0 = s_len + 1;
                            target_pick[static_cast<std::size_t>(fork_node)] = win_tok[static_cast<std::size_t>(b0)];
                            if (scenario == 2) {
                                target_pick[static_cast<std::size_t>(b0)] = win_tok[static_cast<std::size_t>(b0 + 1)];
                                target_pick[static_cast<std::size_t>(b0 + 1)] = win_tok[static_cast<std::size_t>(b0 + 2)];
                            } else {
                                target_pick[static_cast<std::size_t>(b0)] = win_tok[static_cast<std::size_t>(b0 + 1)];
                            }
                        }
                        const WalkResult wk = walk_tree_greedy(
                            plan.out_parent.data(), win_tok.data(), target_pick.data(), plan.selected_nodes, s_len);
                        if (scenario == 0) check(wk.n_acc == 1 && !wk.took_alt_branch, "scenario 0: rollback to root");
                        if (scenario == 1) check(wk.n_acc == 3 && !wk.took_alt_branch, "scenario 1: spine accept");
                        if (scenario == 2) check(wk.n_acc == fork_node + 4 && wk.took_alt_branch, "scenario 2: full alt accept");
                        if (scenario == 3) check(wk.n_acc == fork_node + 3 && wk.took_alt_branch, "scenario 3: partial alt accept");

                        // Run tree verify + commit on a copy of `base`.
                        SimModelState tree_st = base;
                        const auto tree_outs = tree_st.verify_and_commit_tree(
                            W, plan, win_tok, wk.commit_idx.data(), wk.n_acc);

                        // Verify EVERY single node in the tree matches sequential execution along its ancestor path!
                        for (int u = 0; u < plan.selected_nodes; ++u) {
                            SimModelState oracle = base;
                            SimModelState::StepOut ref_out{};
                            const int dep = static_cast<int>(plan.out_depth[static_cast<std::size_t>(u)]);
                            for (int d = 0; d <= dep; ++d) {
                                const int anc = static_cast<int>(plan.out_anc[static_cast<std::size_t>(u)][static_cast<std::size_t>(d)]);
                                ref_out = oracle.step_linear_one(W, win_tok[static_cast<std::size_t>(anc)]);
                            }
                            const auto& got = tree_outs[static_cast<std::size_t>(u)];
                            // Exact attention/GDN/PLE parity on EVERY node (spine AND alt branch!).
                            check(got.sel_ids.size() == ref_out.sel_ids.size(), "QSA sel_count exact match");
                            for (int i = 0; i < kKvDim; ++i) {
                                check_near(got.attn_out[static_cast<std::size_t>(i)],
                                           ref_out.attn_out[static_cast<std::size_t>(i)], 1e-6, "QSA attn_out exact");
                            }
                            for (int i = 0; i < kGdnDim; ++i) {
                                check_near(got.gdn_out[static_cast<std::size_t>(i)],
                                           ref_out.gdn_out[static_cast<std::size_t>(i)], 1e-6, "GDN tree out exact");
                            }
                            for (int i = 0; i < kPleDim; ++i) {
                                check_near(got.ple_out[static_cast<std::size_t>(i)],
                                           ref_out.ple_out[static_cast<std::size_t>(i)], 1e-6, "PLE tree out exact");
                            }
                        }

                        // Run sequential oracle on the EXACT committed token path, then advance 3 more tokens
                        // to prove ZERO residual corruption in KV, GDN, PLE, or QSA idx_raw_ring / idx_pool!
                        SimModelState seq_st = base;
                        for (int k = 0; k < wk.n_acc; ++k) {
                            (void) seq_st.step_linear_one(W, wk.committed_tokens[static_cast<std::size_t>(k)]);
                        }
                        check(tree_st.pos == seq_st.pos, "committed pos exact match");

                        // Compare committed KV [0..pos-1], GDN past/S, PLE hist/ring, QSA idx_raw_ring & idx_pool!
                        for (std::int64_t r = 0; r < seq_st.pos; ++r) {
                            for (int d = 0; d < kKvDim; ++d) {
                                check(tree_st.kv_k[static_cast<std::size_t>(r)][static_cast<std::size_t>(d)] ==
                                          seq_st.kv_k[static_cast<std::size_t>(r)][static_cast<std::size_t>(d)],
                                      "committed KV K bit-exact");
                                check(tree_st.kv_v[static_cast<std::size_t>(r)][static_cast<std::size_t>(d)] ==
                                          seq_st.kv_v[static_cast<std::size_t>(r)][static_cast<std::size_t>(d)],
                                      "committed KV V bit-exact");
                            }
                        }
                        const std::int64_t comm_blks = seq_st.pos / idx_blk;
                        for (std::int64_t b = 0; b < comm_blks; ++b) {
                            for (int d = 0; d < kIdxDim; ++d) {
                                check(tree_st.idx_pool[static_cast<std::size_t>(b)][static_cast<std::size_t>(d)] ==
                                          seq_st.idx_pool[static_cast<std::size_t>(b)][static_cast<std::size_t>(d)],
                                      "committed QSA idx_pool bit-exact");
                            }
                        }
                        for (int r = 0; r < kQsaIdxRawRing; ++r) {
                            for (int d = 0; d < kIdxDim; ++d) {
                                check(tree_st.idx_raw_ring[static_cast<std::size_t>(r)][static_cast<std::size_t>(d)] ==
                                          seq_st.idx_raw_ring[static_cast<std::size_t>(r)][static_cast<std::size_t>(d)],
                                      "committed QSA idx_raw_ring bit-exact");
                            }
                        }
                        for (int k = 0; k < 3; ++k) {
                            for (int d = 0; d < kGdnDim; ++d) {
                                check_near(tree_st.gdn_past[static_cast<std::size_t>(k)][static_cast<std::size_t>(d)],
                                           seq_st.gdn_past[static_cast<std::size_t>(k)][static_cast<std::size_t>(d)],
                                           1e-6, "committed GDN past exact");
                            }
                        }
                        for (int j = 0; j < kGdnDim; ++j) {
                            for (int k = 0; k < kGdnDim; ++k) {
                                check_near(tree_st.gdn_S[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)],
                                           seq_st.gdn_S[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)],
                                           1e-6, "committed GDN state matrix exact");
                            }
                        }
                        for (int k = 0; k < kPleHlen; ++k) {
                            for (int d = 0; d < kPleDim; ++d) {
                                check(tree_st.ple_hist[static_cast<std::size_t>(k)][static_cast<std::size_t>(d)] ==
                                          seq_st.ple_hist[static_cast<std::size_t>(k)][static_cast<std::size_t>(d)],
                                      "committed PLE hist bit-exact");
                            }
                        }
                        check(tree_st.ple_ring == seq_st.ple_ring, "committed PLE token ring bit-exact");

                        // Advance 3 post-commit steps on BOTH states and verify exact parity!
                        for (int post = 0; post < 3; ++post) {
                            const std::int32_t next_tok = 700 + post;
                            const auto o_tree = tree_st.step_linear_one(W, next_tok);
                            const auto o_seq = seq_st.step_linear_one(W, next_tok);
                            check(o_tree.sel_ids == o_seq.sel_ids, "post-commit QSA sel_ids bit-exact");
                            for (int i = 0; i < kKvDim; ++i) {
                                check_near(o_tree.attn_out[static_cast<std::size_t>(i)],
                                           o_seq.attn_out[static_cast<std::size_t>(i)], 1e-6, "post-commit attn exact");
                            }
                            for (int i = 0; i < kGdnDim; ++i) {
                                check_near(o_tree.gdn_out[static_cast<std::size_t>(i)],
                                           o_seq.gdn_out[static_cast<std::size_t>(i)], 1e-6, "post-commit GDN exact");
                            }
                            for (int i = 0; i < kPleDim; ++i) {
                                check_near(o_tree.ple_out[static_cast<std::size_t>(i)],
                                           o_seq.ple_out[static_cast<std::size_t>(i)], 1e-6, "post-commit PLE exact");
                            }
                        }
                    }
                }
            }
        }
    }

    // EOS / max_new stop boundary check on tree walk.
    {
        const std::int8_t par[6] = {-1, 0, 1, 0, 3, 4};
        const std::int32_t wtok[6] = {10, 11, 12, 21, 22, 23};
        const std::int32_t pick[6] = {21, 99, 99, 22, 23, 24};
        // Hit EOS on token 22 (alt branch depth 2): token 22 is emitted but NOT fed back into commit_idx.
        const WalkResult eos_wk = walk_tree_greedy(par, wtok, pick, 6, 2, /*max_emit=*/10, /*eos=*/22);
        check(eos_wk.hit_stop_limit && eos_wk.n_acc == 2 && eos_wk.commit_idx[0] == 0 && eos_wk.commit_idx[1] == 3,
              "EOS on alt branch commits exact pre-EOS prefix [0, 3] without feeding EOS");
        // Hit max_emit=1 on token 21: emits 21, commits only anchor [0].
        const WalkResult lim_wk = walk_tree_greedy(par, wtok, pick, 6, 2, /*max_emit=*/1, /*eos=*/-1);
        check(lim_wk.hit_stop_limit && lim_wk.n_acc == 1 && lim_wk.commit_idx[0] == 0,
              "max_emit=1 stops cleanly without over-committing");
    }
}

// ============================================================================
// 5. Runtime Composition Root & Telemetry Accounting
// ============================================================================

void test_runtime_and_telemetry() {
    const BranchConfig cfg = parse_branch_config("1");
    Runtime rt(cfg);
    check(rt.active() && !rt.trace_enabled(), "Runtime active without trace");

    BranchStepOutcome b1{};
    b1.branched = true;
    b1.probe_forced = true;
    b1.had_branch_candidate = true;
    b1.has_root_top1_p = true;
    b1.root_top1_p = 0.60f;
    b1.has_alt_p = true;
    b1.alt_p = 0.28f;
    b1.took_alt_branch = true;
    b1.window_nodes = 6;
    b1.linear_budget_nodes = 6;
    b1.committed_tokens = 4;  // anchor + 1 spine prefix (fork_depth=1) + 2 alt tokens
    b1.fork_depth = 1;
    rt.observe_outcome(b1);

    BranchStepOutcome b2{};
    b2.branched = true;
    b2.had_branch_candidate = true;
    b2.has_root_top1_p = true;
    b2.root_top1_p = 0.50f;
    b2.has_alt_p = true;
    b2.alt_p = 0.32f;
    b2.took_alt_branch = false;
    b2.window_nodes = 5;
    b2.linear_budget_nodes = 6;
    b2.committed_tokens = 3;
    b2.fork_depth = 0;
    rt.observe_outcome(b2);

    BranchStepOutcome l1{};
    l1.branched = false;
    l1.had_branch_candidate = true;
    l1.has_root_top1_p = true;
    l1.root_top1_p = 0.85f;
    l1.has_alt_p = true;
    l1.alt_p = 0.10f;
    l1.window_nodes = 3;
    l1.linear_budget_nodes = 3;
    l1.fallback = FallbackReason::BranchBelowRateThreshold;
    rt.observe_outcome(l1);

    BranchStepOutcome l2{};
    l2.branched = false;
    l2.window_nodes = 2;
    l2.linear_budget_nodes = 2;
    l2.fallback = FallbackReason::QsaNotReadyOrScratchSmall;
    l2.elig_reason = FallbackReason::QsaNotReadyOrScratchSmall;
    rt.observe_outcome(l2);

    BranchStepOutcome t1{};
    t1.is_t1_round = true;
    t1.fallback = FallbackReason::LinearBudgetTooSmallForReplace;
    rt.observe_outcome(t1);

    BranchStepOutcome lk{};
    lk.is_lookup_round = true;
    rt.observe_outcome(lk);

    const BranchStats st = rt.stats();
    check(st.total_rounds == 4 && st.branched_rounds == 2 && st.collapsed_linear_rounds == 2, "round counts");
    check(st.t1_rounds == 1 && st.lookup_rounds == 1 && st.probe_forced_rounds == 1, "t1/lookup/probe counts");
    check(st.cand_branched_rounds == 3, "candidate branched count");
    check(st.alt_branch_hits == 1 && st.alt_branch_tokens == 2 && st.spine_tokens == 3, "alt vs spine token split");
    check(st.total_branch_nodes == 11 && st.total_linear_nodes == 5 && st.total_budget_nodes == 12 &&
              st.total_all_budget_nodes == 17,
          "window & budget totals across branched and linear rounds");
    check(st.first_elig_reject == FallbackReason::QsaNotReadyOrScratchSmall, "first eligibility reject captured");
    check(st.root_p1_samples == 3 && std::fabs(st.min_root_p1 - 0.50) < 1e-6, "root_p1 summary");
    check(st.alt_p_samples == 3 && std::fabs(st.max_alt_p - 0.32) < 1e-6, "alt_p summary");
    check(st.fallback_counts[static_cast<std::size_t>(FallbackReason::BranchBelowRateThreshold)] == 1,
          "cost_rate fallback histogram");
    check(st.fallback_counts[static_cast<std::size_t>(FallbackReason::LinearBudgetTooSmallForReplace)] == 1,
          "budget_small fallback histogram");

    rt.reset_request();
    check(rt.stats().total_rounds == 0 && rt.stats().first_elig_reject == FallbackReason::None,
          "reset_request clears stats");
}

}  // namespace

int main() {
    test_env_parser();
    test_eligibility_gate();
    test_topology_and_tail_replacer();
    test_end_to_end_qsa_gdn_ple_kv_parity();
    test_runtime_and_telemetry();
    std::printf("branch_verification_contract: ALL %d CHECKS PASSED\n", g_checks);
    return 0;
}
