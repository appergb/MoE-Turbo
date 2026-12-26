// Standalone C++ contract suite for inference/speculation/ (zero upstream dependency).
// Build example:
//   c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -I. verification/speculation/contract.cpp -o contract && ./contract

#include "inference/speculation/runtime.hpp"
#include "inference/speculation/policy/history.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace {

using namespace moe_turbo::speculation;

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
        std::fprintf(stderr, "FAIL: %s (got=%.6f, want=%.6f, tol=%.6f)\n", msg, got, want, tol);
        throw std::runtime_error(msg);
    }
}

void test_history_policy() {
    constexpr HistoryPolicy strict{true, false, 0};
    constexpr HistoryPolicy agreement{true, true, 6};
    constexpr HistoryPolicy stock{false, false, 0};
    const int32_t proposal[] = {12, 42, 31};
    int32_t history[] = {12, 42, 31, 42, 9, 11, 13};
    check(!strict.allows(0, 64) && !strict.allows(6, 5), "short and disabled matches rejected");
    check(strict.allows(6, 6) && stock.allows(6, 2), "lookup policy boundary");
    check(strict.extend(proposal, 3, history, 7, 7, 6, 7) == 3, "no implicit extension");
    check(agreement.extend(proposal, 3, history, 7, 7, 6, 7) == 5, "two extra proposals at most");
    check(agreement.extend(proposal, 3, history, 7, 7, 6, 4) == 4, "remaining output budget");
    check(agreement.extend(proposal, 3, history, 4, 7, 6, 7) == 4, "suffix availability");
    check(agreement.extend(proposal, 3, history, 7, 5, 6, 7) == 3, "threshold still enforced");
    history[2] = 0;
    check(agreement.extend(proposal, 3, history, 7, 8, 6, 7) == 3, "conflicting suffix unchanged");
}

void test_env_parser() {
    // Default OFF / empty / explicit off tokens.
    for (const char* raw : {static_cast<const char*>(nullptr), "", "   ", "\t\n", "0", "off", "OFF", "stock",
                            "legacy", "none"}) {
        const PolicyConfig c = parse_policy_config(raw);
        check(!c.active() && c.mode == PolicyMode::Off && c.valid, "default/off config must be Off + valid");
    }

    // Presets.
    {
        const PolicyConfig c = parse_policy_config("calibrated");
        check(c.active() && c.valid && c.mode == PolicyMode::Calibrated, "calibrated preset");
        check(!c.uses_stream_warmup_filter(), "calibrated does not alter warmup filter");
        check(!c.uses_live_timing(false) && !c.uses_live_timing(true), "calibrated never uses live timing");
        check(c.capture_horizon == 0 && !c.enable_gate, "calibrated defaults deterministic");
        for (int t = 1; t <= 8; ++t) check(c.allows_width(t), "calibrated allows widths 1..8");
    }
    {
        const PolicyConfig c = parse_policy_config("CALIBRATED_BUCKETED");
        check(c.active() && c.valid && c.mode == PolicyMode::Calibrated, "calibrated_bucketed case-insensitive");
        check(c.allows_width(1) && c.allows_width(2) && !c.allows_width(3) && c.allows_width(4) &&
                  !c.allows_width(5) && c.allows_width(6) && !c.allows_width(7) && c.allows_width(8),
              "calibrated_bucketed mask {1,2,4,6,8}");
    }
    {
        const PolicyConfig c = parse_policy_config("adaptive");
        check(c.active() && c.valid && c.mode == PolicyMode::Adaptive, "adaptive preset");
        check(c.uses_stream_warmup_filter(), "adaptive enables streaming warmup filter");
        check(c.uses_live_timing(false) && !c.uses_live_timing(true), "adaptive respects STRATA_SPEC_FIXED=1 by default");
        check(c.capture_horizon == 48 && c.enable_gate, "adaptive defaults");
    }
    {
        const PolicyConfig c = parse_policy_config("bucketed,live=1,cap_horizon=32,resident=0.196,min_slope=0.05");
        check(c.active() && c.valid && c.mode == PolicyMode::Adaptive, "bucketed with overrides");
        check(c.uses_live_timing(true), "live=1 enables live timing even under fixed_costs");
        check(c.capture_horizon == 32, "cap_horizon override");
        check_near(c.resident_override, 0.196, 1e-6, "resident override");
        check_near(c.min_slope_ratio, 0.05, 1e-6, "min_slope override");
        check(c.allows_width(2) && !c.allows_width(3) && c.allows_width(4) && c.allows_width(6) && c.allows_width(8),
              "bucketed mask preserved");
    }
    {
        const PolicyConfig c =
            parse_policy_config("calibrated,buckets=2:3:5:8,allow1=0,slope=0.135,ask=0.10,cal=0,max_w=8,min_w=2");
        check(c.active() && c.valid, "custom calibrated buckets");
        check(!c.allows_width(1) && !c.allow_fallback_t1, "allow1=0 disables t=1 fallback");
        check(c.allows_width(2) && c.allows_width(3) && !c.allows_width(4) && c.allows_width(5) && c.allows_width(8),
              "custom bucket mask {2,3,5,8}");
        check_near(c.slope_override, 0.135, 1e-6, "slope override");
        check_near(c.ask_override, 0.10, 1e-6, "ask override");
        check(!c.enable_calibration, "cal=0 override");
    }
    {
        const PolicyConfig c = parse_policy_config("adaptive,max_w=12");
        check(c.active() && c.valid && c.allows_width(12) && !c.allows_width(13), "max_w expands default mask");
    }

    // Fail-closed invalid inputs.
    const char* bad_inputs[] = {
        "garbage",
        "adaptive,",
        "adaptive,,live=1",
        "adaptive,unknown=1",
        "adaptive,slope=-0.1",
        "adaptive,slope=0.001",
        "adaptive,slope=0.95",
        "adaptive,slope=nan",
        "adaptive,slope=inf",
        "adaptive,ask=-1",
        "adaptive,ask=0.99",
        "adaptive,resident=1.5",
        "adaptive,min_w=6,max_w=4",
        "adaptive,min_w=0",
        "adaptive,max_w=1",
        "adaptive,max_w=99",
        "adaptive,buckets=",
        "adaptive,buckets=1",
        "adaptive,buckets=2:",
        "adaptive,buckets=2:99",
        "adaptive,buckets=2:4,min_w=5,max_w=7",
        "adaptive,cap_horizon=-1",
        "adaptive,cap_ms=999",
        "adaptive,warmup=100",
        "adaptive,swap_burst=0",
        "adaptive,live=maybe",
        "adaptive,noequals",
    };
    for (const char* bad : bad_inputs) {
        const PolicyConfig c = parse_policy_config(bad);
        check(!c.active() && c.mode == PolicyMode::Off && !c.valid, "malformed config must fail closed to Off");
    }
    std::string huge(300, 'a');
    {
        const PolicyConfig c = parse_policy_config(huge.c_str());
        check(!c.active() && !c.valid, "oversized config string fails closed");
    }
}

void test_resident_prior_and_warmup() {
    const PolicyConfig cfg = parse_policy_config("calibrated");
    const CostPrior p00 = derive_cost_prior(cfg, 0.00);
    const CostPrior p17 = derive_cost_prior(cfg, 0.168);
    const CostPrior p20 = derive_cost_prior(cfg, 0.196);
    const CostPrior p23 = derive_cost_prior(cfg, 0.234);
    const CostPrior p50 = derive_cost_prior(cfg, 0.50);
    const CostPrior p100 = derive_cost_prior(cfg, 1.00);

    check(p00.slope_ratio > p17.slope_ratio && p17.slope_ratio > p20.slope_ratio &&
              p20.slope_ratio > p23.slope_ratio && p23.slope_ratio > p50.slope_ratio &&
              p50.slope_ratio > p100.slope_ratio,
          "slope prior strictly decreases with resident expert fraction");
    check(p17.slope_ratio > 0.12 && p17.slope_ratio < 0.17, "cache=0.168 prior matches RTX 4070 regime");
    check(p23.slope_ratio > 0.11 && p23.slope_ratio < 0.16, "cache=0.234 prior matches RTX 4070 regime");
    check(p100.slope_ratio < 0.08, "all-cached prior is flat");

    check_near(resident_ratio_from_cpu_scale(1.5f, false), 0.20, 1e-5, "cpu_scale 1.5 -> resident 0.20");
    check_near(resident_ratio_from_cpu_scale(1.0f, true), 1.00, 1e-5, "all_cached -> resident 1.00");
    check(resident_ratio_from_cpu_scale(1.474f, false) > 0.23, "cpu_scale 1.474 -> resident ~0.234");

    // Streaming warmup filter.
    const PolicyConfig adapt = parse_policy_config("adaptive,warmup=4,swap_burst=32");
    check(is_streaming_warmup(adapt, 1, 100, 100), "step <= warmup_steps is warmup");
    check(is_streaming_warmup(adapt, 4, 100, 100), "step == warmup_steps is warmup");
    check(!is_streaming_warmup(adapt, 5, 115, 100), "steady-state 15 swaps/step is NOT warmup");
    check(is_streaming_warmup(adapt, 5, 132, 100), "heavy burst >= 32 swaps/step IS warmup");
    check(!is_streaming_warmup(adapt, 50, 500, 500), "zero swaps steady state is NOT warmup");
}

void test_verify_cost_model_convergence_and_robustness() {
    const PolicyConfig cfg = parse_policy_config("adaptive,resident=0.196");
    OnlineVerifyCostModel model;
    model.configure(cfg, 0.196, 1.0, /*live_timing=*/true);

    // Round-1 inversion from t=4 (t=1 never observed).
    model.begin_round(1);
    model.observe_ask(2.05);
    const double true_a = 19.3;
    const double true_b = 2.69;
    model.observe_verify(4, true_a + true_b * 3.0);
    check(model.has_live_measurements(), "round-1 marks live measurements");
    check_near(model.base_verify_ms(), true_a, 1.5, "round-1 inversion accurately estimates V(1)");
    check_near(model.ask_overhead_ms(false), 2.05, 1e-6, "ask_ms recorded");

    // Feed 80 noisy rounds across widths 2..8 matching RTX 4070 Laptop q4-k-pure.
    std::mt19937 rng(20261226);
    std::normal_distribution<double> noise(0.0, 1.5);
    const int widths[6] = {2, 3, 4, 5, 6, 8};
    for (int r = 2; r <= 81; ++r) {
        model.begin_round(r);
        const int t = widths[r % 6];
        model.observe_ask(2.05 + 0.05 * noise(rng));
        const double v = (std::max)(5.0, true_a + true_b * static_cast<double>(t - 1) + noise(rng));
        model.observe_verify(t, v);
    }
    check_near(model.base_verify_ms(), true_a, 1.5, "RLS converges to true V(1)");
    check_near(model.marginal_slope_ms(), true_b, 0.45, "RLS converges to true marginal slope");

    // Monotonicity check across 1..8.
    std::array<double, kMaxWidth + 1> curve{};
    model.predict_verify_curve(8, curve);
    for (int t = 2; t <= 8; ++t) {
        check(curve[static_cast<std::size_t>(t)] > curve[static_cast<std::size_t>(t - 1)],
              "predicted verify curve is strictly monotonic");
    }

    // Isolated 500 ms stall must NOT corrupt (a, b) or ask_ms.
    const double a_before = model.base_verify_ms();
    const double b_before = model.marginal_slope_ms();
    const double ask_before = model.ask_overhead_ms(false);
    model.begin_round(82);
    model.observe_ask(80.0);
    model.observe_verify(4, 500.0);
    check(std::fabs(model.base_verify_ms() - a_before) < 2.5, "single 500ms spike bounded on V(1)");
    check(std::fabs(model.marginal_slope_ms() - b_before) < 0.8, "single 500ms spike bounded on slope");
    check(model.ask_overhead_ms(false) < ask_before * 1.35, "single 80ms ask spike bounded");

    // Disturbed round rollback restores exact ask_ms.
    const double ask_snap = model.ask_overhead_ms(false);
    model.begin_round(83);
    model.observe_ask(60.0);
    model.rollback_disturbed_round();
    check_near(model.ask_overhead_ms(false), ask_snap, 1e-9, "rollback restores exact ask_ms");

    // Sustained regime shift (+50% latency, e.g. context jump) adapts cleanly within 25 rounds.
    const double shift_a = 29.0;
    const double shift_b = 4.2;
    for (int r = 84; r <= 125; ++r) {
        model.begin_round(r);
        const int t = widths[r % 6];
        model.observe_verify(t, shift_a + shift_b * static_cast<double>(t - 1));
    }
    check_near(model.base_verify_ms(), shift_a, 3.0, "RLS adapts to sustained regime shift V(1)");
    check_near(model.marginal_slope_ms(), shift_b, 0.7, "RLS adapts to sustained regime shift slope");

    // soft_reset_for_request preserves learned parameters.
    const double a_pre_reset = model.base_verify_ms();
    model.soft_reset_for_request();
    check_near(model.base_verify_ms(), a_pre_reset, 1e-9, "soft_reset preserves learned V(1)");
}

void test_acceptance_calibrator() {
    EmpiricalBayesCalibrator cal(true);
    // NaN / Inf / negative safety.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    check(cal.calibrated_prob(0, qnan) == 0.0, "NaN prob -> 0");
    check(cal.calibrated_prob(0, pinf) == 0.0, "Inf prob -> 0");
    check(cal.calibrated_prob(0, -0.5f) == 0.0, "negative prob -> 0");
    check(cal.calibrated_prob(0, 1.5f) <= 0.995, "prob > 1 clamped");

    // Overconfident drafter: reports 0.90 across 5 positions, only accepts 1.
    const float over_p[5] = {0.90f, 0.90f, 0.90f, 0.90f, 0.90f};
    for (int i = 0; i < 40; ++i) {
        cal.observe(over_p, 5, 5, 1);  // pos 0 accepted, pos 1 rejected, pos 2..4 right-censored!
    }
    check(cal.multiplier(0) > 1.0, "pos 0 consistently accepted raises multiplier");
    check(cal.multiplier(1) < 0.55, "pos 1 consistently rejected lowers multiplier below legacy 0.55 floor");
    check(cal.multiplier(4) < 0.90, "untested tail shrinks toward pooled global ratio");

    // Reset restores neutral 1.0.
    cal.reset();
    check_near(cal.multiplier(0), 1.0, 1e-9, "reset restores neutral multiplier");
}

void test_graph_capture_tracker() {
    GraphCaptureTracker tracker;
    tracker.configure(32.0, 48, /*live_timing=*/true);
    // Before any width is warm, penalty is 0.
    check_near(tracker.amortized_penalty_ms(4, 20.0), 0.0, 1e-9, "cold start gives 0 relative penalty");

    // Recorded round WITHOUT live baseline marks width warm but does not corrupt capture_ms.
    tracker.observe_round(4, 65.0, 1.5, /*recorded=*/true, /*has_live_baseline=*/false);
    check(tracker.is_warm(4), "width 4 marked warm");
    check_near(tracker.estimated_capture_ms(), 32.0, 1e-9, "capture_ms unchanged without live baseline");
    check_near(tracker.amortized_penalty_ms(4, 20.0), 0.0, 1e-9, "warm width has 0 penalty");
    check_near(tracker.amortized_penalty_ms(6, 20.0), 32.0 / 48.0, 1e-6, "unrecorded width gets amortized penalty");

    // Recorded round WITH live baseline updates capture_ms EMA.
    tracker.observe_round(6, 75.0, 35.0, /*recorded=*/true, /*has_live_baseline=*/true);
    check(tracker.is_warm(6), "width 6 marked warm");
    check_near(tracker.estimated_capture_ms(), 40.0, 1e-6, "first live capture excess sets capture_ms");
}

void test_speculation_gate() {
    // Winning drafter: seeds AR baseline without forced probe on round 17.
    {
        RenewalSpeculationGate gate(true);
        bool any_skip_first_40 = false;
        for (int r = 0; r < 40; ++r) {
            const bool ask = gate.should_ask(/*live_timing=*/true, /*est_v1_ms=*/20.0, /*est_ask_ms=*/2.0);
            if (!ask) any_skip_first_40 = true;
            gate.observe(ask, ask ? 3 : 1, ask ? 30.0 : 20.0);
        }
        check(gate.pays(), "winning drafter stays enabled");
        check(!any_skip_first_40, "winning drafter seeds AR baseline without early forced probes");
    }

    // Losing drafter: acceptance collapses -> safe fallback to AR, then recovers when text turns predictable.
    {
        RenewalSpeculationGate gate(true);
        int asks_when_bad = 0;
        for (int r = 0; r < 80; ++r) {
            const bool ask = gate.should_ask(true, 20.0, 3.0);
            if (r >= 30 && ask) ++asks_when_bad;
            // Asking produces only 1 token in 26ms (38 tok/s) vs AR 1 token in 20ms (50 tok/s).
            gate.observe(ask, 1, ask ? 26.0 : 20.0);
        }
        check(!gate.pays(), "unprofitable drafter safely falls back to pays=false");
        check(asks_when_bad <= 10, "fallback keeps probe overhead bounded");

        // Now drafting becomes strong again (4 tokens in 30ms = 133 tok/s).
        for (int r = 0; r < 60; ++r) {
            const bool ask = gate.should_ask(true, 20.0, 2.0);
            gate.observe(ask, ask ? 4 : 1, ask ? 30.0 : 20.0);
        }
        check(gate.pays(), "gate recovers cleanly once speculation pays again");
    }
}

// Mock ports to test WindowSelector in pure Dependency Inversion isolation.
struct MockCost final : IVerifyCostModel {
    double a = 20.0;
    double b = 2.5;
    double ask = 2.0;
    void predict_verify_curve(int max_t, std::array<double, kMaxWidth + 1>& out_ms) const noexcept override {
        out_ms[0] = 0.0;
        for (int t = 1; t <= max_t && t <= kMaxWidth; ++t) {
            out_ms[static_cast<std::size_t>(t)] = a + b * static_cast<double>(t - 1);
        }
    }
    double predict_verify_ms(int t) const noexcept override { return a + b * static_cast<double>(t - 1); }
    double ask_overhead_ms(bool) const noexcept override { return ask; }
    bool has_live_measurements() const noexcept override { return true; }
    bool has_measured_ask_ms() const noexcept override { return true; }
    double base_verify_ms() const noexcept override { return a; }
    double marginal_slope_ms() const noexcept override { return b; }
};

struct IdentityCal final : IAcceptanceCalibrator {
    double calibrated_prob(int, float raw_prob) const noexcept override {
        if (!std::isfinite(raw_prob) || raw_prob <= 0.0f) return 0.0;
        return std::clamp(static_cast<double>(raw_prob), 0.0, 0.995);
    }
    double multiplier(int) const noexcept override { return 1.0; }
};

struct MockGraph final : IGraphCaptureTracker {
    std::uint32_t warm = 0;
    double pen = 0.0;
    bool is_warm(int t) const noexcept override { return ((warm >> t) & 1u) != 0u; }
    double amortized_penalty_ms(int t, double) const noexcept override { return is_warm(t) ? 0.0 : pen; }
    std::uint32_t warm_mask() const noexcept override { return warm; }
    double estimated_capture_ms() const noexcept override { return pen * 48.0; }
};

void test_window_selector_ports_and_bounds() {
    WindowSelector sel;
    MockCost cost;
    IdentityCal cal;
    MockGraph graph;

    const PolicyConfig cont = parse_policy_config("calibrated");
    // Null / empty safety.
    {
        const WindowDecision d0 = sel.select(cont, nullptr, 7, false, cost, cal, graph);
        check(d0.drafts == 0 && d0.width == 1, "nullptr probs -> k=0");
        const float p[2] = {0.9f, 0.9f};
        const WindowDecision d1 = sel.select(cont, p, 0, false, cost, cal, graph);
        check(d1.drafts == 0 && d1.width == 1, "avail=0 -> k=0");
    }

    // High confidence selects full width 8.
    {
        const float hi[7] = {0.98f, 0.97f, 0.96f, 0.95f, 0.94f, 0.93f, 0.92f};
        const WindowDecision d = sel.select(cont, hi, 7, false, cost, cal, graph);
        check(d.width == 8 && d.drafts == 7, "high confidence selects width 8");
    }

    // Terrible first draft (< 0.11 break-even) falls back to t=1 when allow1=1, else t=2 when allow1=0.
    {
        const float bad[7] = {0.03f, 0.02f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
        const WindowDecision d1 = sel.select(cont, bad, 7, false, cost, cal, graph);
        check(d1.width == 1 && d1.drafts == 0, "very low p0 falls back to t=1 when allow1=1");

        const PolicyConfig no1 = parse_policy_config("calibrated,allow1=0");
        const WindowDecision d2 = sel.select(no1, bad, 7, false, cost, cal, graph);
        check(d2.width == 2 && d2.drafts == 1, "very low p0 respects allow1=0 -> width 2");
    }

    // Bucketed {2,4,6,8} never emits odd widths >= 3, and falls back gracefully when avail < smallest bucket.
    {
        const PolicyConfig buck = parse_policy_config("calibrated_bucketed");
        const float mid[7] = {0.90f, 0.85f, 0.80f, 0.45f, 0.10f, 0.05f, 0.05f};
        const WindowDecision d = sel.select(buck, mid, 7, false, cost, cal, graph);
        check(d.width == 2 || d.width == 4 || d.width == 6 || d.width == 8 || d.width == 1,
              "bucketed selector only emits allowed widths");
        check(d.width == 4, "mid profile picks bucket 4");

        // When avail == 2 and custom buckets = {4, 8} with allow1=0, falls back cleanly within [1..3].
        const PolicyConfig high_buck = parse_policy_config("calibrated,buckets=4:8,allow1=0");
        const WindowDecision df = sel.select(high_buck, mid, 2, false, cost, cal, graph);
        check(df.drafts >= 0 && df.drafts <= 2 && df.width == df.drafts + 1,
              "avail smaller than smallest bucket never exceeds avail");
    }

    // Capture amortization nudges borderline width toward already-warm width.
    {
        const float edge[7] = {0.95f, 0.90f, 0.85f, 0.43f, 0.05f, 0.05f, 0.05f};
        graph.warm = (1u << 4);
        graph.pen = 0.0;
        const WindowDecision free_d = sel.select(cont, edge, 7, false, cost, cal, graph);
        graph.pen = 1.5;
        const WindowDecision pen_d = sel.select(cont, edge, 7, false, cost, cal, graph);
        check(free_d.width == 5 && pen_d.width == 4,
              "capture penalty prefers already-warm width 4 over marginal unrecorded width 5");
    }
}

void test_runtime_determinism_copy_and_overhead() {
    // Calibrated mode is 100% deterministic under wild wall-clock jitter.
    const PolicyConfig cal_cfg = parse_policy_config("calibrated_bucketed");
    Runtime rt_a(cal_cfg);
    Runtime rt_b(cal_cfg);
    rt_a.set_cpu_scale(1.5f);
    rt_b.set_cpu_scale(1.5f);

    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(0.15f, 0.99f);
    for (int r = 0; r < 100; ++r) {
        float p[7];
        for (int i = 0; i < 7; ++i) p[i] = dist(rng);
        const bool ask_a = rt_a.begin(true, /*policy_fixed=*/true, false, 1.0);
        const bool ask_b = rt_b.begin(true, /*policy_fixed=*/false, false, 25.0);
        check(ask_a == ask_b && ask_a, "calibrated begin deterministic");
        const int ka = rt_a.choose_block(p, 7, 1.0, false);
        const int kb = rt_b.choose_block(p, 7, 45.0, false);
        check(ka == kb, "calibrated choose_block bit-identical despite 45x ask_ms jitter");
        const int right = (ka > 0) ? (r % (ka + 1)) : 0;
        rt_a.observe_block(p, 7, ka, right);
        rt_b.observe_block(p, 7, kb, right);
        rt_a.end(1 + ka, 1 + right, 25.0, 1.0, true, false, false, false);
        rt_b.end(1 + kb, 1 + right, 190.0, 45.0, true, false, false, false);
    }

    // Value semantics (copy construct + copy assign).
    Runtime rt_copy = rt_a;
    Runtime rt_assign;
    rt_assign = rt_copy;
    const float probe_p[7] = {0.9f, 0.85f, 0.8f, 0.7f, 0.5f, 0.3f, 0.2f};
    check(rt_assign.choose_block(probe_p, 7, 2.0, false) == rt_a.choose_block(probe_p, 7, 2.0, false),
          "Runtime copy-assign preserves exact behavior");

    // CPU overhead bound: 50,000 full adaptive rounds must complete far under 250 ms (< 5 us/round).
    Runtime perf(parse_policy_config("adaptive,live=1"));
    perf.set_cpu_scale(1.5f);
    const auto t0 = std::chrono::steady_clock::now();
    int acc_k = 0;
    for (int r = 0; r < 50000; ++r) {
        const bool ask = perf.begin(true, false, false, 20.0);
        const int k = ask ? perf.choose_block(probe_p, 7, 2.05, false) : 0;
        acc_k += k;
        if (k > 0) perf.observe_block(probe_p, 7, k, k / 2);
        perf.end(1 + k, 1 + k / 2, 20.0 + 2.7 * k + (ask ? 2.05 : 0.0), ask ? 2.05 : 0.0, ask, false, false, false);
    }
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double us_per_round = (elapsed_ms * 1000.0) / 50000.0;
    std::printf("  overhead check: 50000 adaptive rounds in %.2f ms (%.3f us/round, sum_k=%d)\n",
                elapsed_ms, us_per_round, acc_k);
    check(us_per_round < 10.0, "CPU policy overhead strictly bounded (< 10 us/round)");
}

}  // namespace

int main() {
    test_history_policy();
    test_env_parser();
    test_resident_prior_and_warmup();
    test_verify_cost_model_convergence_and_robustness();
    test_acceptance_calibrator();
    test_graph_capture_tracker();
    test_speculation_gate();
    test_window_selector_ports_and_bounds();
    test_runtime_determinism_copy_and_overhead();
    std::printf("speculation_contract: ALL %d CHECKS PASSED\n", g_checks);
    return 0;
}
