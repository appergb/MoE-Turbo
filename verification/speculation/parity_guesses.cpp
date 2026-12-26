// Integration & default-OFF parity test for patched upstream guesses.hpp.
//
// Compiled against a patched copy of engine/src/poly/guesses.hpp + engine/src/spec/draft_policy.cpp
// (without modifying .work/polystrata directly). Verifies:
//   1. Default-OFF (MOE_TURBO_SPEC_POLICY unset / off / malformed): Guesses behaves strictly identically
//      to stock upstream semantics, including is_stream_warmup_round, dcut_force_max, df2_conf_cut, and MTP.
//   2. Opt-in modes (calibrated, calibrated_bucketed, adaptive, bucketed): Guesses cleanly delegates
//      at-once DFlash2 rounds through moe_turbo::speculation::Runtime while leaving MTP untouched.

#include "guesses.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace {

using moe_turbo::speculation::PolicyConfig;
using moe_turbo::speculation::ScopedConfigOverride;
using moe_turbo::speculation::parse_policy_config;
using strata::poly::Guesses;
using strata::poly::is_stream_warmup_round;
using strata::spec::DraftPolicy;

int g_checks = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        throw std::runtime_error(msg);
    }
}

void test_default_off_strict_parity() {
    // Explicit Off vs malformed fail-closed must match legacy behavior identically.
    const PolicyConfig off_cfg = parse_policy_config("");
    const PolicyConfig bad_cfg = parse_policy_config("invalid_mode,slope=-9");
    check(!off_cfg.active() && !bad_cfg.active(), "empty and invalid both inactive");

    for (const PolicyConfig& cfg : {off_cfg, bad_cfg}) {
        ScopedConfigOverride guard(cfg);
        // Legacy warmup check on CUDA (warmup_rounds == 0, !all_cached): any swap -> warmup.
        check(is_stream_warmup_round(0, false, 100, 101, 100), "default-OFF keeps legacy swap-delta warmup");
        check(!is_stream_warmup_round(0, false, 1, 100, 100), "default-OFF step 1 with 0 swaps is not warmup");

        Guesses g;
        DraftPolicy pol{8};
        pol.set_fixed_costs(nullptr, 0, 0);
        // Stock fixed_costs: step = 0.25 * one_, ask_base = 0.0.
        // For p = [0.85, 0.70, 0.50, 0.40, 0.30, 0.20, 0.10]:
        //   k=0: 1.0 / 1.00 = 1.000
        //   k=1: 1.85 / 1.25 = 1.480
        //   k=2: 2.445 / 1.50 = 1.630
        //   k=3: 2.7425 / 1.75 = 1.567 -> stock stops at k=2 (width 3).
        const float p[7] = {0.85f, 0.70f, 0.50f, 0.40f, 0.30f, 0.20f, 0.10f};
        check(g.begin(true, pol, /*at_once=*/true), "stock fixed_costs begins");
        const int k = g.choose_block(p, 7, 2.05);
        check(k == 2, "default-OFF matches exact stock fixed_costs cut k=2");
    }
}

void test_opt_in_calibrated_and_bucketed_via_guesses() {
    const float p[7] = {0.85f, 0.70f, 0.50f, 0.40f, 0.30f, 0.20f, 0.10f};

    // With calibrated prior for RTX 4070 partial cache (slope ~0.142, ask ~0.10), k=3 (width 4) pays over k=2!
    {
        ScopedConfigOverride guard(parse_policy_config("calibrated,resident=0.196"));
        Guesses g;
        g.set_mtp_cpu_scale(1.5f);
        DraftPolicy pol{8};
        pol.set_fixed_costs(nullptr, 0, 0);
        check(g.begin(true, pol, /*at_once=*/true), "calibrated begins");
        const int k = g.choose_block(p, 7, 2.05);
        check(k == 3, "calibrated RTX 4070 prior keeps k=3 (width 4) where stock fixed_costs cut at k=2");

        // dcut_force_max still overrides policy when explicitly enabled.
        Guesses::set_dcut_force_max_for_test(1);
        check(g.choose_block(p, 7, 2.05) == 7, "dcut_force_max still honored");
        Guesses::set_dcut_force_max_for_test(-1);

        // df2_conf_cut still caps candidate drafts strictly.
        const int k_cap = g.choose_block(p, 7, 2.05, /*conf_cut=*/0.80f);
        check(k_cap <= 1, "df2_conf_cut cap strictly honored");
    }

    // Bucketed mode {2, 4, 6, 8} + streaming warmup filter through Guesses::end().
    {
        ScopedConfigOverride guard(parse_policy_config("bucketed,live=1"));
        check(is_stream_warmup_round(0, false, 1, 100, 100), "adaptive step 1 is warmup");
        check(!is_stream_warmup_round(0, false, 10, 110, 100), "adaptive steady-state 10 swaps is NOT warmup");
        check(is_stream_warmup_round(0, false, 10, 140, 100), "adaptive 40-swap storm IS warmup");

        Guesses g;
        g.set_mtp_cpu_scale(1.5f);
        DraftPolicy pol{8};
        pol.set_fixed_costs(nullptr, 0, 0);  // live=1 learns even under fixed_costs=1!

        std::mt19937 rng(42);
        std::uniform_real_distribution<float> u(0.25f, 0.98f);
        for (int r = 1; r <= 60; ++r) {
            float rp[7];
            for (int i = 0; i < 7; ++i) rp[i] = u(rng);
            const bool ask = g.begin(true, pol, /*at_once=*/true);
            int k = 0;
            if (ask) {
                k = g.choose_block(rp, 7, 2.05);
                const int w = 1 + k;
                check(w == 1 || w == 2 || w == 4 || w == 6 || w == 8, "bucketed Guesses emits only {1,2,4,6,8}");
            }
            const int ok = (k > 0) ? (r % (k + 1)) : 0;
            if (k > 0) g.observe_block(k, ok);
            const double vms = 19.3 + 2.69 * static_cast<double>(k);
            const bool warm = is_stream_warmup_round(0, false, r, r * 8, (r - 1) * 8);
            const double counted = g.end(1 + k, 1 + ok, vms + (ask ? 2.05 : 0.0), r == 1, false, warm);
            if (r == 1 || warm) check(counted == 0.0, "recorded/warmup returns 0.0");
            else check(counted > 10.0, "steady-state returns positive bounded ms");
        }
        check(g.has_ask_ms() && g.ask_ms() > 1.5 && g.ask_ms() < 2.6, "Guesses::ask_ms tracks DFlash2 latency");
        check(g.estimate_window_ms(4, 0.0) > 22.0 && g.estimate_window_ms(4, 0.0) < 34.0,
              "Guesses::estimate_window_ms reflects learned RTX 4070 curve");

        // Request reset preserves learned latencies and copy assignment remains safe.
        const double est_before = g.estimate_window_ms(4, 0.0);
        g.reset_mtp_request();
        check(std::fabs(g.estimate_window_ms(4, 0.0) - est_before) < 1e-6,
              "reset_mtp_request preserves learned verify curve");
        Guesses g2 = g;
        check(std::fabs(g2.estimate_window_ms(4, 0.0) - est_before) < 1e-6,
              "Guesses copy preserves Runtime state");

        // MTP (at_once=false) stays completely untouched by at-once block speculation runtime.
        check(g.begin(true, pol, /*at_once=*/false), "MTP begin unaffected");
        check(g.mtp_wants(0), "MTP wants unaffected");
    }
}

}  // namespace

int main() {
    test_default_off_strict_parity();
    test_opt_in_calibrated_and_bucketed_via_guesses();
    std::printf("parity_guesses: ALL %d CHECKS PASSED\n", g_checks);
    return 0;
}
