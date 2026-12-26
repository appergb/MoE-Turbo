// Standalone C++20 offline contract, conservation, activation-sensitivity, safety,
// edge-case, and multi-threaded concurrency tests for inference/experts/lens/**.
#include "inference/experts/lens/runtime.hpp"
#include "inference/experts/runahead/execution/channel.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

using namespace moe_turbo::lens;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

struct MockExpertBacking {
    bool hot = false;
    bool pinned = true;
    bool mapped = true;
    bool tmac = false;
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
    std::size_t gate_bytes = 0;
    std::size_t up_bytes = 0;
    std::size_t down_bytes = 0;
};

struct MockResolver {
    int n_layers = 0;
    int n_experts = 0;
    std::vector<MockExpertBacking> table;

    BackingView resolve(int layer, int expert) const noexcept {
        BackingView v{};
        if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_experts) return v;
        const MockExpertBacking& m = table[static_cast<std::size_t>(layer) * static_cast<std::size_t>(n_experts) +
                                           static_cast<std::size_t>(expert)];
        if (m.hot) return v;
        v.cold = true;
        v.pinned = m.pinned;
        v.physically_mapped = m.mapped;
        v.tmac_lut = m.tmac;
        v.gate = m.gate;
        v.gate_bytes = m.gate_bytes;
        v.up = m.up;
        v.up_bytes = m.up_bytes;
        v.down = m.down;
        v.down_bytes = m.down_bytes;
        return v;
    }
};

struct AtomicBoundsSink {
    const uint8_t* base = nullptr;
    std::size_t bytes = 0;
    mutable std::atomic<uint64_t> touches{0};
    mutable std::atomic<bool> oob{false};

    void prefetch(const uint8_t* ptr, moe_turbo::runahead::HintLevel) const noexcept {
        if (!ptr || ptr < base || ptr >= base + bytes) {
            oob.store(true, std::memory_order_relaxed);
            return;
        }
        touches.fetch_add(1, std::memory_order_relaxed);
    }
};

std::vector<float> make_f32_ref_scores(const std::vector<float>& w, const std::vector<float>& x,
                                       int rows, int n_expert, int n_embd,
                                       const std::vector<float>* bias = nullptr) {
    std::vector<float> out(static_cast<std::size_t>(rows) * static_cast<std::size_t>(n_expert), 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int e = 0; e < n_expert; ++e) {
            double acc = 0.0;
            for (int k = 0; k < n_embd; ++k) {
                acc += static_cast<double>(w[static_cast<std::size_t>(e) * n_embd + k]) *
                       static_cast<double>(x[static_cast<std::size_t>(r) * n_embd + k]);
            }
            if (bias) acc += static_cast<double>((*bias)[static_cast<std::size_t>(e)]);
            out[static_cast<std::size_t>(r) * n_expert + e] = static_cast<float>(acc);
        }
    }
    return out;
}

void test_env_parser() {
    {
        const Config c = parse_config(nullptr);
        check(c.valid && !c.active() && c.mode == Mode::off, "null env must default OFF");
    }
    for (const char* off_v : {"", "0", "off", "OFF", "false", "mode=off"}) {
        const Config c = parse_config(off_v);
        check(c.valid && !c.active() && c.mode == Mode::off, "explicit off must disable");
    }
    {
        const Config c1 = parse_config("diag");
        check(c1.valid && c1.active() && c1.is_diag() && !c1.publishes_plans(), "diag mode");
        const Config c2 = parse_config("shadow,trace=1");
        check(c2.valid && c2.is_diag() && c2.trace, "shadow alias");
        const Config c3 = parse_config("1");
        check(c3.valid && c3.active() && c3.publishes_plans() && c3.mode == Mode::cpu, "1 -> cpu");
        const Config c4 = parse_config("lens");
        check(c4.valid && c4.mode == Mode::cpu, "lens -> cpu");
        const Config c5 = parse_config("hybrid,k=6,min_rows=2,max_rows=8,margin_milli=250");
        check(c5.valid && c5.hybrid_fallback() && c5.publishes_plans() &&
                  c5.max_candidates == 6 && c5.min_rows == 2 && c5.max_rows == 8 && c5.margin_milli == 250,
              "hybrid kv overrides");
    }
    {
        const Config c = parse_config(
            "cpu,k=5,top_m=6,margin_milli=300,min_rows=2,max_rows=6,budget_kib=2048,"
            "expert_kib=1024,readers=4,hint=t1,down=1,pinned_only=1,min_hit=30,isa=vnni,trace=1");
        check(c.valid && c.mode == Mode::cpu && c.max_candidates == 5 && c.top_m == 6 &&
                  c.margin_milli == 300 && c.min_rows == 2 && c.max_rows == 6 &&
                  c.layer_budget_bytes == 2048u * 1024u && c.expert_budget_bytes == 1024u * 1024u &&
                  c.max_readers == 4 && c.hint == moe_turbo::runahead::HintLevel::t1 &&
                  c.include_down && c.pinned_only && c.breaker_min_hit_pct == 30 &&
                  c.isa == IsaPreference::vnni && c.trace,
              "all bounded kv overrides");
    }
    // Fail-closed malformed values.
    for (const char* bad : {"2", "gpu", "bogus", "k=0", "k=9", "top_m=0", "top_m=17",
                            "margin_milli=4001", "min_rows=0", "max_rows=9", "min_rows=4,max_rows=2",
                            "budget_kib=32", "budget_kib=99999", "expert_kib=16", "readers=0",
                            "readers=64", "hint=l9", "min_hit=101", "isa=avx512", "unknown=1",
                            "k=", "=1"}) {
        const Config c = parse_config(bad);
        check(!c.valid && !c.active(), "malformed config must fail closed");
    }
    // RAII override isolation.
    {
        const bool base = router_lens_enabled();
        const Config ov = parse_config("diag,k=3,trace=1");
        {
            ScopedConfigOverride g(ov);
            check(router_lens_enabled() && active_config().is_diag() && active_config().max_candidates == 3,
                  "scoped override active");
        }
        check(router_lens_enabled() == base, "scoped override restored");
    }
}

void test_q8_accuracy_and_outliers() {
    std::mt19937 rng(0x13E5001u);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    const int n_embd = 2048;
    const int n_expert = 256;
    const int rows = 6;

    std::vector<float> w(static_cast<std::size_t>(n_expert) * n_embd);
    std::vector<float> x(static_cast<std::size_t>(rows) * n_embd);
    std::vector<float> bias(static_cast<std::size_t>(n_expert));
    for (float& v : w) v = dist(rng);
    for (float& v : x) v = dist(rng);
    for (float& v : bias) v = 0.05f * dist(rng);

    // Inject extreme LLM-style activation outliers (35x magnitude) in specific channels.
    for (int r = 0; r < rows; ++r) {
        x[static_cast<std::size_t>(r) * n_embd + 17] = 12.5f * ((r & 1) ? 1.0f : -1.0f);
        x[static_cast<std::size_t>(r) * n_embd + 1025] = -18.0f;
    }

    RouterWeightTable table;
    check(table.ingest_f32_matrix(1, n_expert, n_embd, w.data(), bias.data()), "ingest layer 1");
    check(table.loaded_layers() == 1, "loaded_layers == 1");
    check(table.total_bytes() == static_cast<std::size_t>(64) * 64 * sizeof(QuadBlock) + 256 * sizeof(float),
          "exact packed weight byte footprint");

    const std::vector<float> ref = make_f32_ref_scores(w, x, rows, n_expert, n_embd, &bias);

    ActivationSnapshot snap;
    const int n_blocks = n_embd / kBlockSize;
    quantize_rows_scalar(x.data(), rows, n_blocks, snap.x_s8.data(), snap.x_abs.data(), snap.x_scale.data());

    std::vector<float> got(static_cast<std::size_t>(rows) * n_expert, 0.0f);
    const LayerWeightView view = table.layer_view(1);
    check(score_q8_32_scalar(view.quads, view.n_expert, view.n_blocks,
                             snap.x_s8.data(), snap.x_abs.data(), snap.x_scale.data(),
                             rows, view.bias, got.data(), nullptr, nullptr),
          "score_q8_32_scalar ok");

    // Verify cosine similarity > 0.999 and Top-8 agreement across all rows.
    int total_top8_hits = 0;
    for (int r = 0; r < rows; ++r) {
        double dot = 0.0, nr = 0.0, ng = 0.0;
        std::vector<int> ref_ord(n_expert), got_ord(n_expert);
        for (int e = 0; e < n_expert; ++e) {
            const double rv = ref[static_cast<std::size_t>(r) * n_expert + e];
            const double gv = got[static_cast<std::size_t>(r) * n_expert + e];
            dot += rv * gv;
            nr += rv * rv;
            ng += gv * gv;
            ref_ord[static_cast<std::size_t>(e)] = e;
            got_ord[static_cast<std::size_t>(e)] = e;
        }
        const double cos_sim = dot / (std::sqrt(nr) * std::sqrt(ng));
        check(cos_sim > 0.999, "Q8_32 cosine similarity must exceed 0.999 even with 35x outliers");

        std::partial_sort(ref_ord.begin(), ref_ord.begin() + 8, ref_ord.end(), [&](int a, int b) {
            return ref[static_cast<std::size_t>(r) * n_expert + a] >
                   ref[static_cast<std::size_t>(r) * n_expert + b];
        });
        std::partial_sort(got_ord.begin(), got_ord.begin() + 8, got_ord.end(), [&](int a, int b) {
            return got[static_cast<std::size_t>(r) * n_expert + a] >
                   got[static_cast<std::size_t>(r) * n_expert + b];
        });
        for (int i = 0; i < 8; ++i) {
            if (std::find(got_ord.begin(), got_ord.begin() + 8, ref_ord[static_cast<std::size_t>(i)]) !=
                got_ord.begin() + 8) {
                ++total_top8_hits;
            }
        }
    }
    check(total_top8_hits >= rows * 7, "Q8_32 Top-8 agreement must be >= 7/8 per row under outliers");

    // Non-multiple-of-4 expert count + NaN/Inf activation sanitization + in_scale folding.
    {
        const int ne_odd = 13;
        const int embd_small = 64;
        std::vector<float> wo(static_cast<std::size_t>(ne_odd) * embd_small, 0.5f);
        std::vector<float> rscale(static_cast<std::size_t>(embd_small), 2.0f);
        std::vector<float> xo(static_cast<std::size_t>(embd_small), 1.0f);
        xo[5] = std::numeric_limits<float>::quiet_NaN();  // Block 0 contains NaN -> zeroed cleanly
        RouterWeightTable t2;
        check(t2.ingest_f32_matrix(0, ne_odd, embd_small, wo.data(), nullptr, rscale.data()), "ingest odd experts");
        ActivationSnapshot s2;
        quantize_rows_scalar(xo.data(), 1, embd_small / kBlockSize, s2.x_s8.data(), s2.x_abs.data(), s2.x_scale.data());
        check(s2.x_scale[0] == 0.0f && s2.x_scale[1] > 0.0f, "NaN block zeroed, finite block preserved");
        std::vector<float> out2(static_cast<std::size_t>(ne_odd), -1.0f);
        const LayerWeightView v2 = t2.layer_view(0);
        check(score_q8_32_scalar(v2.quads, v2.n_expert, v2.n_blocks,
                                 s2.x_s8.data(), s2.x_abs.data(), s2.x_scale.data(),
                                 1, nullptr, out2.data(), nullptr, nullptr),
              "odd expert score ok");
        for (float f : out2) {
            check(std::isfinite(f) && std::fabs(f - 32.0f) < 0.25f, "folded in_scale + finite block sum == 32");
        }
    }
}

void test_genuine_activation_dependence_not_history() {
    // Construct deterministic orthogonal router weights for layer 1 (n_embd=64, n_expert=16):
    // Expert e activates strongly on hidden coordinates [4*e .. 4*e+3].
    const int n_layers = 4;
    const int n_embd = 64;
    const int n_expert = 16;
    const int n_used = 4;
    std::vector<float> w1(static_cast<std::size_t>(n_expert) * n_embd, 0.0f);
    for (int e = 0; e < n_expert; ++e) {
        for (int d = 0; d < 4; ++d) {
            w1[static_cast<std::size_t>(e) * n_embd + e * 4 + d] = 1.0f;
        }
    }

    std::vector<uint8_t> arena(static_cast<std::size_t>(n_expert) * 16384u, 0x5Au);
    MockResolver res{n_layers, n_expert,
                     std::vector<MockExpertBacking>(static_cast<std::size_t>(n_layers) * n_expert)};
    for (int l = 0; l < n_layers; ++l) {
        for (int e = 0; e < n_expert; ++e) {
            auto& b = res.table[static_cast<std::size_t>(l) * n_expert + e];
            b.hot = (e < 2);  // Experts 0, 1 are hot in VRAM; 2..15 are cold.
            b.pinned = true;
            b.mapped = true;
            const uint8_t* base = arena.data() + static_cast<std::size_t>(e) * 16384u;
            b.gate = base;
            b.gate_bytes = 4096u;
            b.up = base + 4096u;
            b.up_bytes = 4096u;
            b.down = base + 8192u;
            b.down_bytes = 4096u;
        }
    }

    const MappedRange views[1] = {{arena.data(), arena.size()}};
    const auto never_preempt = []() noexcept { return false; };

    // Two runs with IDENTICAL layer-0 cold history {3, 4}, ZERO prior steps,
    // but DIFFERENT same-token activations hx_a vs hx_b!
    const int32_t same_layer0_cold[2] = {3, 4};

    std::vector<float> hx_a(static_cast<std::size_t>(n_embd), 0.0f);
    for (int d = 0; d < 4; ++d) {
        hx_a[5 * 4 + d] = 4.0f;  // Selects cold expert 5
        hx_a[9 * 4 + d] = 3.0f;  // Selects cold expert 9
    }
    std::vector<float> hx_b(static_cast<std::size_t>(n_embd), 0.0f);
    for (int d = 0; d < 4; ++d) {
        hx_b[12 * 4 + d] = 4.0f;  // Selects cold expert 12
        hx_b[14 * 4 + d] = 3.0f;  // Selects cold expert 14
    }

    Config cfg = parse_config("cpu,k=2,min_hit=0");
    RouterLensRuntime rt_a(cfg), rt_b(cfg);
    check(rt_a.weights().ingest_f32_matrix(1, n_expert, n_embd, w1.data()), "ingest rt_a");
    check(rt_b.weights().ingest_f32_matrix(1, n_expert, n_embd, w1.data()), "ingest rt_b");

    Plan plan_a{}, plan_b{};
    rt_a.capture_snapshot(0, n_layers, n_embd, n_expert, n_used, 1, hx_a.data());
    rt_a.observe_and_plan(0, n_layers, same_layer0_cold, 2, res, views, 1, never_preempt, plan_a);

    rt_b.capture_snapshot(0, n_layers, n_embd, n_expert, n_used, 1, hx_b.data());
    rt_b.observe_and_plan(0, n_layers, same_layer0_cold, 2, res, views, 1, never_preempt, plan_b);

    check(plan_a.n_candidates == 2 && plan_a.candidates[0] == 5 && plan_a.candidates[1] == 9,
          "hx_a must predict cold experts {5, 9} on cold start (zero history)");
    check(plan_b.n_candidates == 2 && plan_b.candidates[0] == 12 && plan_b.candidates[1] == 14,
          "hx_b with identical cold history must predict completely different cold experts {12, 14}");

    // Now test ALL-HOT suppression: hx_hot activates only VRAM-resident hot experts {0, 1} + weak tie.
    // Make experts 0, 1, 2, 3 hot and activate {0, 1, 2, 3} strongly.
    for (int e = 0; e < 4; ++e) res.table[static_cast<std::size_t>(1) * n_expert + e].hot = true;
    std::vector<float> hx_hot(static_cast<std::size_t>(n_embd), 0.0f);
    for (int e = 0; e < 4; ++e) {
        for (int d = 0; d < 4; ++d) hx_hot[e * 4 + d] = 5.0f - static_cast<float>(e) * 0.5f;
    }
    rt_a.reset_all();
    Plan plan_hot{};
    rt_a.capture_snapshot(0, n_layers, n_embd, n_expert, n_used, 1, hx_hot.data());
    rt_a.observe_and_plan(0, n_layers, same_layer0_cold, 2, res, views, 1, never_preempt, plan_hot);
    check(plan_hot.empty() && rt_a.stats().degraded_all_hot == 1 && rt_a.stats().proposed == 0,
          "all-hot Top-n_used must suppress prefetch and increment degraded_all_hot");
}

void test_conservation_edge_cases_and_modes() {
    const int n_layers = 6;
    const int n_embd = 64;
    const int n_expert = 16;
    const int n_used = 4;

    std::vector<float> w_eye(static_cast<std::size_t>(n_expert) * n_embd, 0.0f);
    for (int e = 0; e < n_expert; ++e) {
        for (int d = 0; d < 4; ++d) w_eye[static_cast<std::size_t>(e) * n_embd + e * 4 + d] = 1.0f;
    }

    std::vector<uint8_t> arena(static_cast<std::size_t>(n_expert) * 16384u, 0x33u);
    std::vector<uint8_t> unmapped_buf(16384u, 0x11u);
    MockResolver res{n_layers, n_expert,
                     std::vector<MockExpertBacking>(static_cast<std::size_t>(n_layers) * n_expert)};
    for (int l = 0; l < n_layers; ++l) {
        for (int e = 0; e < n_expert; ++e) {
            auto& b = res.table[static_cast<std::size_t>(l) * n_expert + e];
            b.hot = (e == 0);
            b.pinned = true;
            b.mapped = true;
            const uint8_t* base = arena.data() + static_cast<std::size_t>(e) * 16384u;
            b.gate = base;
            b.gate_bytes = 4096u;
            b.up = base + 4096u;
            b.up_bytes = 4096u;
            b.down = base + 8192u;
            b.down_bytes = 4096u;
        }
    }
    // Make expert 10 T-MAC LUT and expert 11 mmap-outside-FileView on layer 2 to test PlanValidator rejection!
    res.table[static_cast<std::size_t>(2) * n_expert + 10].tmac = true;
    res.table[static_cast<std::size_t>(2) * n_expert + 11].pinned = false;
    res.table[static_cast<std::size_t>(2) * n_expert + 11].gate = unmapped_buf.data();
    res.table[static_cast<std::size_t>(2) * n_expert + 11].up = unmapped_buf.data() + 4096u;

    const MappedRange views[1] = {{arena.data(), arena.size()}};
    const auto never_preempt = []() noexcept { return false; };
    const auto always_preempt = []() noexcept { return true; };

    auto make_x = [&](std::initializer_list<std::pair<int, float>> picks) {
        std::vector<float> x(static_cast<std::size_t>(n_embd), 0.0f);
        for (auto [e, val] : picks) {
            for (int d = 0; d < 4; ++d) x[static_cast<std::size_t>(e) * 4 + d] = val;
        }
        return x;
    };

    // 1. CPU mode: hit, mismatch, validator rejection, skipped bell, duplicate chunk, preemption, reset/unwind.
    {
        Config cfg = parse_config("cpu,k=3,min_hit=0,trace=1");
        RouterLensRuntime rt(cfg);
        for (int l = 1; l < n_layers; ++l) {
            check(rt.weights().ingest_f32_matrix(l, n_expert, n_embd, w_eye.data()), "ingest all layers");
        }
        Plan plan{};

        // Layer 0 -> predicts {4, 5, 6} for layer 1.
        auto x0 = make_x({{4, 5.0f}, {5, 4.0f}, {6, 3.0f}});
        const int32_t c0[2] = {2, 3};
        rt.capture_snapshot(0, n_layers, n_embd, n_expert, n_used, 1, x0.data());
        rt.observe_and_plan(0, n_layers, c0, 2, res, views, 1, never_preempt, plan);
        check(plan.n_candidates == 3 && plan.target_layer == 1, "layer 0 planned 3 candidates for layer 1");
        rt.record_publish_result(plan, true);
        check(rt.stats().conserved() && rt.stats().proposed == 3 && rt.stats().issued == 3 &&
                  rt.stats().proposed_pending == 3 && rt.stats().issued_pending == 3,
              "pending conserved after layer 0 publish");

        // Duplicate split-bell chunk on layer 0 -> must NOT falsely resolve layer 1 pending!
        rt.observe_and_plan(0, n_layers, c0, 2, res, views, 1, never_preempt, plan);
        check(plan.empty() && rt.stats().degraded_layer_order == 1 && rt.stats().proposed_pending == 3,
              "duplicate split-bell chunk preserves pending and logs degraded_layer_order");

        // Layer 1 arrives with cold misses {4, 6, 4} (duplicates in cold_ids!) -> 2 matches, 1 mismatch!
        // Meanwhile layer 1 activates {10 (T-MAC), 11 (OOB mmap), 7 (valid)} for layer 2!
        auto x1 = make_x({{10, 5.0f}, {11, 4.0f}, {7, 3.0f}});
        const int32_t c1[3] = {4, 6, 4};
        rt.capture_snapshot(1, n_layers, n_embd, n_expert, n_used, 1, x1.data());
        rt.observe_and_plan(1, n_layers, c1, 3, res, views, 1, never_preempt, plan);
        check(rt.stats().proposed_matched == 2 && rt.stats().proposed_mismatched == 1 &&
                  rt.stats().issued_matched == 2 && rt.stats().issued_mismatched == 1,
              "exact deduped match/mismatch scoring on layer 1");
        check(plan.n_candidates == 1 && plan.candidates[0] == 7,
              "PlanValidator must reject T-MAC(10) and OOB-mmap(11), leaving only valid cold expert 7");
        check(rt.stats().degraded_validator == 2, "2 rejected candidates accounted in degraded_validator");
        rt.record_publish_result(plan, true);
        check(rt.stats().conserved(), "conserved after validator filter");

        // SKIPPED BELL on layer 2! Next bell arrives directly at layer 3!
        // Pending for layer 2 (proposed=3, issued=1) must resolve as mismatched + degraded_skipped_bell!
        auto x3 = make_x({{8, 5.0f}, {9, 4.0f}});
        const int32_t c3[1] = {7};
        rt.capture_snapshot(3, n_layers, n_embd, n_expert, n_used, 1, x3.data());
        rt.observe_and_plan(3, n_layers, c3, 1, res, views, 1, always_preempt, plan);
        check(rt.stats().degraded_skipped_bell == 1, "skipped bell detected when layer jumps 1 -> 3");
        check(rt.stats().degraded_preempted == 1 && plan.empty(), "preempt signal aborts GEMV cleanly");
        check(rt.stats().proposed == 6 && rt.stats().proposed_matched == 2 &&
                  rt.stats().proposed_mismatched == 4 && rt.stats().proposed_pending == 0,
              "exact proposed conservation after skipped bell");
        check(rt.stats().issued == 4 && rt.stats().issued_matched == 2 &&
                  rt.stats().issued_mismatched == 2 && rt.stats().issued_pending == 0,
              "exact issued conservation after skipped bell");

        // Test channel busy (publish returns false): proposed still tracked, issued stays 0, degraded_channel_busy++.
        // With n_used=4 and only expert 0 hot, k=3 picks top-3 cold candidates starting with {8, 9}.
        rt.capture_snapshot(4, n_layers, n_embd, n_expert, n_used, 1, x3.data());
        rt.observe_and_plan(4, n_layers, c3, 1, res, views, 1, never_preempt, plan);
        check(plan.n_candidates == 3 && plan.candidates[0] == 8 && plan.candidates[1] == 9,
              "layer 4 planned 3 candidates for layer 5 starting with {8, 9}");
        rt.record_publish_result(plan, false);
        check(rt.stats().degraded_channel_busy == 1 && rt.stats().issued_pending == 0 &&
                  rt.stats().proposed_pending == 3,
              "channel busy leaves issued untouched while conserving proposed");

        // Cross-request reset_sequence() flushes pending cleanly as degraded_cancelled and keeps weights!
        rt.reset_sequence();
        check(rt.stats().conserved() && rt.stats().proposed_pending == 0 && rt.stats().issued_pending == 0 &&
                  rt.stats().degraded_cancelled == 1,
              "reset_sequence flushes pending cleanly");
        check(rt.weights().loaded_layers() == n_layers - 1, "reset_sequence preserves immutable router weights");

        // Shape gating: rows=9 (> max_rows=8) degrades with degraded_shape, never crashes.
        std::vector<float> big_x(static_cast<std::size_t>(9) * n_embd, 1.0f);
        rt.capture_snapshot(0, n_layers, n_embd, n_expert, n_used, 9, big_x.data());
        rt.observe_and_plan(0, n_layers, c0, 2, res, views, 1, never_preempt, plan);
        check(plan.empty() && rt.stats().degraded_shape == 1 && rt.stats().conserved(),
              "rows > max_rows degrades with degraded_shape");

        // Draft/MTP block il == n_layers degrades with degraded_shape cleanly.
        rt.observe_and_plan(n_layers, n_layers, c0, 2, res, views, 1, never_preempt, plan);
        check(plan.empty() && rt.stats().degraded_shape == 2 && rt.stats().conserved(),
              "il == n_layers rejected cleanly");
    }

    // 2. Diag mode: tracks proposed route-match accurately, NEVER publishes plans (issued == 0).
    {
        Config cfg = parse_config("diag,k=2,trace=1");
        RouterLensRuntime rt(cfg);
        check(rt.weights().ingest_f32_matrix(1, n_expert, n_embd, w_eye.data()), "diag ingest");
        Plan plan{};
        auto x0 = make_x({{4, 5.0f}, {5, 4.0f}});
        const int32_t c0[1] = {2};
        const int32_t c1[2] = {4, 5};
        rt.capture_snapshot(0, n_layers, n_embd, n_expert, n_used, 1, x0.data());
        rt.observe_and_plan(0, n_layers, c0, 1, res, views, 1, never_preempt, plan);
        check(plan.empty(), "diag mode must NEVER emit a prefetch plan");
        rt.observe_and_plan(1, n_layers, c1, 2, res, views, 1, never_preempt, plan);
        rt.flush_pending(FlushReason::step_end);
        check(rt.stats().proposed == 2 && rt.stats().proposed_matched == 2 &&
                  rt.stats().issued == 0 && rt.stats().plans_published == 0 && rt.stats().conserved(),
              "diag mode measures exact proposed route-match with 0 issued");
    }

    // 3. Hybrid mode: uses Router Lens when weights exist, falls back to MultiRowHistory when missing weights.
    {
        Config cfg = parse_config("hybrid,k=2,min_hit=0");
        RouterLensRuntime rt(cfg);
        // Deliberately DO NOT load weights for layer 1!
        Plan plan{};
        const int32_t c0[2] = {3, 4};
        const int32_t c1[2] = {8, 9};
        for (int step = 0; step < 5; ++step) {
            auto x0 = make_x({{5, 3.0f}});
            rt.capture_snapshot(0, n_layers, n_embd, n_expert, n_used, 1, x0.data());
            rt.observe_and_plan(0, n_layers, c0, 2, res, views, 1, never_preempt, plan);
            if (!plan.empty()) rt.record_publish_result(plan, true);
            rt.observe_and_plan(1, n_layers, c1, 2, res, views, 1, never_preempt, plan);
            rt.flush_pending(FlushReason::step_end);
        }
        check(rt.stats().degraded_no_weights >= 5 && rt.stats().fallback_history >= 1 &&
                  rt.stats().issued_matched >= 1 && rt.stats().conserved(),
              "hybrid mode falls back cleanly to MultiRowHistory when weights are absent");
    }

    // 4. Margin and multi-row consensus gates (DFlash2 rows = 6).
    {
        Config cfg = parse_config("cpu,k=4,margin_milli=1000,min_rows=2,min_hit=0");
        RouterLensRuntime rt(cfg);
        check(rt.weights().ingest_f32_matrix(1, n_expert, n_embd, w_eye.data()), "ingest margin test");
        // 6 rows: expert 6 appears in 3 rows with large margin; expert 7 appears in only 1 row.
        std::vector<float> x6(static_cast<std::size_t>(6) * n_embd, 0.0f);
        for (int r = 0; r < 6; ++r) {
            for (int d = 0; d < 4; ++d) {
                x6[static_cast<std::size_t>(r) * n_embd + 0 * 4 + d] = 2.0f;  // hot expert 0
                if (r < 3) x6[static_cast<std::size_t>(r) * n_embd + 6 * 4 + d] = 4.0f;  // consensus cold 6
                if (r == 0) x6[static_cast<std::size_t>(r) * n_embd + 7 * 4 + d] = 4.0f; // single-row cold 7
            }
        }
        Plan plan{};
        const int32_t c0[1] = {2};
        rt.capture_snapshot(0, n_layers, n_embd, n_expert, n_used, 6, x6.data());
        rt.observe_and_plan(0, n_layers, c0, 1, res, views, 1, never_preempt, plan);
        check(plan.n_candidates == 1 && plan.candidates[0] == 6,
              "min_rows=2 + margin_milli=1000 selects only multi-row high-margin cold expert 6");
    }

    // 5. Circuit breaker trips Open -> skips pre-ack quantization during cooldown -> probes HalfOpen -> recovers.
    {
        Config cfg = parse_config("cpu,k=1,min_hit=50");
        cfg.breaker_window = 4;
        cfg.breaker_max_bad_windows = 1;
        cfg.breaker_cooldown_layers = 4;
        cfg.breaker_probe_candidates = 4;
        RouterLensRuntime rt(cfg);
        for (int l = 1; l < n_layers; ++l) {
            check(rt.weights().ingest_f32_matrix(l, n_expert, n_embd, w_eye.data()), "ingest breaker layers");
        }
        auto x_pred5 = make_x({{5, 6.0f}});
        const int32_t c_miss[1] = {9};  // Always misses expert 5!
        const int32_t c_hit[1] = {5};   // Matches expert 5!
        Plan plan{};

        // 4 consecutive misses trip breaker Open (0% < 50%/2 = 25% severe threshold -> immediate trip!).
        for (int s = 0; s < 4; ++s) {
            rt.capture_snapshot(0, n_layers, n_embd, n_expert, n_used, 1, x_pred5.data());
            rt.observe_and_plan(0, n_layers, c_miss, 1, res, views, 1, never_preempt, plan);
            check(!plan.empty(), "closed breaker emits plan");
            rt.record_publish_result(plan, true);
            rt.observe_and_plan(1, n_layers, c_miss, 1, res, views, 1, never_preempt, plan);
            rt.flush_pending(FlushReason::step_end);
        }
        check(rt.stats().breaker_state == moe_turbo::runahead::BreakerState::open &&
                  rt.stats().breaker_trips == 1,
              "breaker must trip Open after severe miss window");
        // While Open with cooldown > 1, needs_snapshot() must return false (0 quantization cost!).
        check(!rt.needs_snapshot(0, n_layers, 1), "Open breaker skips pre-ack quantization");

        // Tick through cooldown (layer 0 -> Open ticks down until HalfOpen).
        bool reached_half_open = false;
        for (int t = 0; t < 10; ++t) {
            rt.capture_snapshot(0, n_layers, n_embd, n_expert, n_used, 1, x_pred5.data());
            rt.observe_and_plan(0, n_layers, c_hit, 1, res, views, 1, never_preempt, plan);
            if (!plan.empty()) {
                check(plan.is_probe, "recovery plan must be marked is_probe");
                reached_half_open = true;
                rt.record_publish_result(plan, true);
                rt.observe_and_plan(1, n_layers, c_hit, 1, res, views, 1, never_preempt, plan);
                rt.flush_pending(FlushReason::step_end);
                if (rt.stats().breaker_state == moe_turbo::runahead::BreakerState::closed) break;
            } else {
                rt.flush_pending(FlushReason::step_end);
            }
        }
        check(reached_half_open && rt.stats().breaker_probes >= 1 &&
                  rt.stats().breaker_recoveries == 1 &&
                  rt.stats().breaker_state == moe_turbo::runahead::BreakerState::closed &&
                  rt.stats().conserved(),
              "breaker recovers HalfOpen -> Closed after accurate probes");
    }
}

void test_multithreaded_channel_and_hx_overwrite_safety() {
    // End-to-end race-freedom test under ThreadSanitizer:
    // Simulates Bell thread capturing hx before ack, GPU thread IMMEDIATELY clobbering shared
    // h_x_ after ack, RouterLens scoring post-ack from private snapshot, and 4 worker threads
    // consuming published plans from RunaheadChannel with preemption & quiescence!
    const int n_layers = 8;
    const int n_embd = 128;
    const int n_expert = 32;
    const int n_used = 4;

    std::vector<float> w(static_cast<std::size_t>(n_expert) * n_embd, 0.0f);
    for (int e = 0; e < n_expert; ++e) {
        for (int d = 0; d < 4; ++d) w[static_cast<std::size_t>(e) * n_embd + e * 4 + d] = 1.0f;
    }

    std::vector<uint8_t> arena(static_cast<std::size_t>(n_expert) * 16384u, 0x77u);
    MockResolver res{n_layers, n_expert,
                     std::vector<MockExpertBacking>(static_cast<std::size_t>(n_layers) * n_expert)};
    for (int l = 0; l < n_layers; ++l) {
        for (int e = 0; e < n_expert; ++e) {
            auto& b = res.table[static_cast<std::size_t>(l) * n_expert + e];
            b.hot = (e < 2);
            b.pinned = true;
            b.mapped = true;
            const uint8_t* base = arena.data() + static_cast<std::size_t>(e) * 16384u;
            b.gate = base;
            b.gate_bytes = 8192u;
            b.up = base + 8192u;
            b.up_bytes = 8192u;
            b.down = base;
            b.down_bytes = 0u;
        }
    }
    const MappedRange views[1] = {{arena.data(), arena.size()}};

    Config cfg = parse_config("cpu,k=3,min_hit=0");
    RouterLensRuntime rt(cfg);
    for (int l = 1; l < n_layers; ++l) {
        check(rt.weights().ingest_f32_matrix(l, n_expert, n_embd, w.data()), "mt ingest");
    }

    moe_turbo::runahead::RunaheadChannel channel;
    AtomicBoundsSink sink{arena.data(), arena.size()};
    std::atomic<bool> quit{false};
    std::atomic<uint32_t> fg_epoch{0};

    std::vector<std::thread> workers;
    for (int tid = 0; tid < 4; ++tid) {
        workers.emplace_back([&, tid]() {
            uint64_t last_gen = 0;
            const bool is_eff = (tid >= 2);
            while (!quit.load(std::memory_order_acquire)) {
                if (channel.has_work(last_gen)) {
                    const uint32_t cur_ep = fg_epoch.load(std::memory_order_relaxed);
                    auto preempt = [&]() noexcept {
                        return quit.load(std::memory_order_relaxed) ||
                               fg_epoch.load(std::memory_order_relaxed) != cur_ep;
                    };
                    (void) channel.worker_help(last_gen, is_eff, sink, preempt);
                } else {
                    std::this_thread::yield();
                }
            }
        });
    }

    // Shared GPU-host pinned buffer simulation (explicitly clobbered right after capture!).
    std::vector<float> shared_hx(static_cast<std::size_t>(4) * n_embd, 0.0f);
    std::atomic<bool> clobber_go{false};
    std::atomic<bool> clobber_done{false};
    std::atomic<bool> clobber_quit{false};
    std::thread gpu_clobber([&]() {
        while (!clobber_quit.load(std::memory_order_acquire)) {
            if (clobber_go.exchange(false, std::memory_order_acq_rel)) {
                std::fill(shared_hx.begin(), shared_hx.end(), std::numeric_limits<float>::quiet_NaN());
                clobber_done.store(true, std::memory_order_release);
            } else {
                std::this_thread::yield();
            }
        }
    });

    const auto never_preempt = []() noexcept { return false; };
    for (int step = 0; step < 8; ++step) {
        for (int il = 0; il < n_layers; ++il) {
            // 1. Cancel prior layer runahead before foreground compute.
            fg_epoch.fetch_add(1, std::memory_order_relaxed);
            channel.cancel();

            // 2. Prepare shared_hx (simulating GPU bell_ring delivery for layer il).
            std::fill(shared_hx.begin(), shared_hx.end(), 0.0f);
            const int target_e = 4 + ((step + il) % 20);
            for (int r = 0; r < 4; ++r) {
                for (int d = 0; d < 4; ++d) {
                    shared_hx[static_cast<std::size_t>(r) * n_embd + target_e * 4 + d] = 5.0f;
                }
            }

            // 3. Pre-ack capture!
            rt.capture_snapshot(il, n_layers, n_embd, n_expert, n_used, 4, shared_hx.data());

            // 4. Release ack -> GPU thread IMMEDIATELY overwrites shared_hx with NaN concurrently!
            clobber_done.store(false, std::memory_order_release);
            clobber_go.store(true, std::memory_order_release);

            // 5. Post-ack Router Lens scoring & plan publishing (reads ONLY private snapshot!).
            const int32_t actual_cold[1] = {4 + ((step + (il > 0 ? il - 1 : 0)) % 20)};
            Plan plan{};
            rt.observe_and_plan(il, n_layers, actual_cold, 1, res, views, 1, never_preempt, plan);
            if (!plan.empty()) {
                check(plan.candidates[0] == target_e,
                      "post-ack prediction must remain uncorrupted despite concurrent h_x_ overwrite");
                const bool pub = channel.publish(plan);
                rt.record_publish_result(plan, pub);
            }

            // Wait for GPU clobber before reusing shared_hx in next iteration.
            while (!clobber_done.load(std::memory_order_acquire)) std::this_thread::yield();
        }
        channel.quiesce();
        rt.flush_pending(FlushReason::step_end);
        rt.absorb_worker_telemetry(channel.drain_bytes_issued(), channel.drain_preemptions());
    }

    clobber_quit.store(true, std::memory_order_release);
    gpu_clobber.join();

    channel.quiesce();
    quit.store(true, std::memory_order_release);
    for (auto& t : workers) t.join();

    check(!sink.oob.load(std::memory_order_relaxed), "zero out-of-bounds prefetches across all worker threads");
    check(rt.stats().conserved() && rt.stats().proposed_pending == 0 && rt.stats().issued_pending == 0,
          "exact conservation at multithreaded shutdown");
    check(rt.stats().issued_matched > 0, "real route matches recorded across multi-layer replay");
}

}  // namespace

int main() {
    test_env_parser();
    test_q8_accuracy_and_outliers();
    test_genuine_activation_dependence_not_history();
    test_conservation_edge_cases_and_modes();
    test_multithreaded_channel_and_hx_overwrite_safety();
    std::puts("router_lens_contract: PASS");
    return 0;
}
