// Hardware-free C++20 contract, policy, DI, thread-safety, and 0-ULP reference
// verification suite for inference/experts/early_dispatch.

#include "inference/experts/early_dispatch/adapters/env_config.hpp"
#include "inference/experts/early_dispatch/adapters/telemetry.hpp"
#include "inference/experts/early_dispatch/cuda/api.hpp"
#include "inference/experts/early_dispatch/domain/ports.hpp"
#include "inference/experts/early_dispatch/domain/types.hpp"
#include "inference/experts/early_dispatch/policy/gate.hpp"
#include "inference/experts/early_dispatch/reference/cpu_reference.hpp"
#include "inference/experts/early_dispatch/runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace ed = moe_turbo::experts::early_dispatch;
namespace ref = moe_turbo::experts::early_dispatch::reference;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

struct MockConfigSource final : ed::ConfigSource {
    ed::PolicyConfig cfg;
    explicit MockConfigSource(ed::PolicyConfig c) : cfg(c) {}
    ed::PolicyConfig load() const noexcept override { return cfg; }
};

alignas(64) std::uint8_t g_buf_gate[64]{};
alignas(64) std::uint8_t g_buf_sh[64]{};
alignas(64) std::uint8_t g_buf_xn[64]{};
alignas(64) std::uint8_t g_buf_hx[64]{};
alignas(64) std::uint8_t g_buf_rl[64]{};
alignas(64) std::uint8_t g_buf_sg[64]{};
alignas(64) std::uint8_t g_buf_ids[64]{};
alignas(64) std::uint8_t g_buf_wts[64]{};
alignas(64) std::uint8_t g_buf_slots[64]{};
alignas(64) std::uint8_t g_buf_bell[64]{};
alignas(64) std::uint8_t g_buf_seq[64]{};
alignas(64) std::uint8_t g_buf_cnt[64]{};
alignas(64) std::uint8_t g_buf_grp[64]{};
alignas(64) std::uint8_t g_buf_hy[64]{};
alignas(64) std::uint8_t g_buf_acc[64]{};

ed::PreBellGateInput valid_pre_bell_input(int rows = 8) {
    ed::PreBellGateInput in{};
    in.whole_rec = true;
    in.recording = true;
    in.bell_active = true;
    in.bell_early_ring = true;
    in.bell_defer = false;
    in.block_pass = false;
    in.dump = false;
    in.has_ecard = false;
    in.layer_moe = true;
    in.batched = false;
    in.layer_card_disabled = false;
    in.mmvq_ids_supported = true;
    in.card_moe_ready = true;
    in.router_rows_to_host = false;
    in.ahead_active = false;
    in.tail_skip_or_renorm = false;
    in.route_bias_or_consensus = false;
    in.bf16_tc_or_wide_override = false;

    in.rows = rows;
    in.stage_rows = 16;
    in.bell_jobs_cap = 128;
    in.bell_chunk_rows = 0;
    in.n_expert = ed::kExperts;
    in.n_used = ed::kUsedExperts;
    in.n_embd = ed::kEmbd;

    in.gate_type = ed::kTypeBf16;
    in.gate_scale = 1.0f;
    in.gate_n_in = ed::kEmbd;
    in.gate_n_out = ed::kExperts;
    in.gate_ptr = g_buf_gate;

    in.fuse_sh_gate = true;
    in.sh_gate_type = ed::kTypeBf16;
    in.sh_gate_scale = 1.0f;
    in.sh_gate_n_in = ed::kEmbd;
    in.sh_gate_n_out = 1;
    in.sh_gate_ptr = g_buf_sh;

    in.xn_ptr = g_buf_xn;
    in.hx_ptr = g_buf_hx;
    in.rl_ptr = g_buf_rl;
    in.sg_ptr = g_buf_sg;
    in.ids_ptr = g_buf_ids;
    in.wts_ptr = g_buf_wts;
    in.slots_ptr = g_buf_slots;
    in.bell_ptr = g_buf_bell;
    in.bell_seq_ptr = g_buf_seq;
    in.done_cnt_ptr = g_buf_cnt;

    in.want_group = true;
    in.grp_ptr = g_buf_grp;
    return in;
}

ed::ReturnGateInput valid_return_input(int elements = 16384) {
    ed::ReturnGateInput in{};
    in.is_profile_mode = false;
    in.verify_q8_taking = false;
    in.elements = elements;
    in.bell_ptr = g_buf_bell;
    in.seq_ptr = g_buf_seq;
    in.hy_ptr = g_buf_hy;
    in.acc_ptr = g_buf_acc;
    return in;
}

void test_env_parsing() {
    check(ed::parse_mode(nullptr) == ed::Mode::Off, "null env -> Off");
    check(ed::parse_mode("") == ed::Mode::Off, "empty env -> Off");
    check(ed::parse_mode("0") == ed::Mode::Off, "0 -> Off");
    check(ed::parse_mode("off") == ed::Mode::Off, "off -> Off");
    check(ed::parse_mode("1") == ed::Mode::Bell, "1 -> Bell");
    check(ed::parse_mode("bell") == ed::Mode::Bell, "bell -> Bell");
    check(ed::parse_mode("bell_defer_shgate") == ed::Mode::BellDeferShgate, "bell_defer_shgate");
    check(ed::parse_mode("return") == ed::Mode::Return, "return -> Return");
    check(ed::parse_mode("all") == ed::Mode::All, "all -> All");
    check(ed::parse_mode("all_defer_shgate") == ed::Mode::AllDeferShgate, "all_defer_shgate");
    check(ed::parse_mode("true") == ed::Mode::Off, "unknown token -> Off");
    check(ed::parse_mode("BELL") == ed::Mode::Off, "uppercase token -> Off");
    check(ed::parse_mode("10") == ed::Mode::Off, "10 -> Off");

    check(!ed::parse_trace(nullptr), "trace null -> false");
    check(!ed::parse_trace(""), "trace empty -> false");
    check(!ed::parse_trace("0"), "trace 0 -> false");
    check(ed::parse_trace("1"), "trace 1 -> true");
    check(!ed::parse_trace("11"), "trace 11 -> false");
    check(!ed::parse_trace("true"), "trace true -> false");
}

void test_pre_bell_gate_matrix() {
    ed::PreBellPlan plan{};

    // Default OFF never activates.
    {
        ed::PolicyConfig off{};
        check(ed::evaluate_pre_bell(off, valid_pre_bell_input(8), plan) == ed::BypassReason::Disabled,
              "Off mode disabled");
        ed::PolicyConfig ret{ed::Mode::Return, false};
        check(ed::evaluate_pre_bell(ret, valid_pre_bell_input(8), plan) == ed::BypassReason::Disabled,
              "Return-only mode disables pre-bell");
    }

    const ed::PolicyConfig bell_cfg{ed::Mode::Bell, false};
    const ed::PolicyConfig defer_cfg{ed::Mode::BellDeferShgate, false};

    // Valid rows 1..8 and CTA counts.
    for (int r = 1; r <= 8; ++r) {
        const auto in = valid_pre_bell_input(r);
        check(ed::evaluate_pre_bell(bell_cfg, in, plan) == ed::BypassReason::None, "valid bell rows 1..8");
        check(plan.valid(), "plan valid");
        check(plan.rows == r, "plan rows");
        check(plan.copy_ctas == (r == 1 ? 1 : (r <= 3 ? 2 : 4)), "copy_ctas scaling");
        check(plan.run_sh_gate_cta && !plan.defer_sh_gate, "sh_gate uncounted CTA in bell mode");
        check(plan.total_ctas() == 64 + plan.copy_ctas + 1, "total CTAs with sh_gate");
        check(plan.total_ctas() <= 69, "fits single wave on 36-SM RTX 4070 Laptop");
        check(plan.build_groups == (r > 1), "build_groups only for rows > 1");

        check(ed::evaluate_pre_bell(defer_cfg, in, plan) == ed::BypassReason::None, "valid defer_shgate");
        check(!plan.run_sh_gate_cta && plan.defer_sh_gate, "sh_gate deferred in defer mode");
        check(plan.total_ctas() == 64 + plan.copy_ctas, "total CTAs without sh_gate");
    }

    // Whole-pass run_direct() fallback (whole_rec=true, recording=false) is valid.
    {
        auto in = valid_pre_bell_input(4);
        in.recording = false;
        in.whole_rec = true;
        check(ed::evaluate_pre_bell(bell_cfg, in, plan) == ed::BypassReason::None, "whole run_direct valid");
    }

    // Both standalone L.heads capture (recording && !whole_rec) and non-whole
    // up()/on_card() (!recording && !whole_rec) skip moe_card_ring() and MUST be rejected.
    {
        auto in = valid_pre_bell_input(4);
        in.recording = true;
        in.whole_rec = false;
        check(ed::evaluate_pre_bell(bell_cfg, in, plan) == ed::BypassReason::NotWholeOrDirect,
              "reject standalone L.heads capture");
        in.recording = false;
        in.whole_rec = false;
        check(ed::evaluate_pre_bell(bell_cfg, in, plan) == ed::BypassReason::NotWholeOrDirect,
              "reject non-whole unrecorded path without moe_card_ring");
    }

    // Check every individual bypass condition.
    auto expect_bypass = [&](auto mutator, ed::BypassReason expected, const char* label) {
        auto in = valid_pre_bell_input(4);
        mutator(in);
        const auto got = ed::evaluate_pre_bell(bell_cfg, in, plan);
        check(got == expected && !plan.valid(), label);
    };

    expect_bypass([](auto& x) { x.bell_active = false; }, ed::BypassReason::BellInactive, "bell_active=false");
    expect_bypass([](auto& x) { x.bell_early_ring = false; }, ed::BypassReason::BellInactive, "bell_early_ring=false");
    expect_bypass([](auto& x) { x.bell_defer = true; }, ed::BypassReason::DeferredBell, "bell_defer=true");
    expect_bypass([](auto& x) { x.block_pass = true; }, ed::BypassReason::BlockPass, "block_pass=true");
    expect_bypass([](auto& x) { x.dump = true; }, ed::BypassReason::DumpActive, "dump=true");
    expect_bypass([](auto& x) { x.has_ecard = true; }, ed::BypassReason::ExternalCard, "ecard=true");
    expect_bypass([](auto& x) { x.tail_skip_or_renorm = true; }, ed::BypassReason::TailFilterActive, "tail_skip");
    expect_bypass([](auto& x) { x.route_bias_or_consensus = true; }, ed::BypassReason::RouteBiasActive, "cache_bias");
    expect_bypass([](auto& x) { x.bf16_tc_or_wide_override = true; }, ed::BypassReason::WideOrTcBf16Override, "bf16_override");
    expect_bypass([](auto& x) { x.layer_moe = false; }, ed::BypassReason::LayerUnsupported, "layer_moe=false");
    expect_bypass([](auto& x) { x.batched = true; }, ed::BypassReason::LayerUnsupported, "batched=true");
    expect_bypass([](auto& x) { x.layer_card_disabled = true; }, ed::BypassReason::LayerUnsupported, "card==0");
    expect_bypass([](auto& x) { x.mmvq_ids_supported = false; }, ed::BypassReason::LayerUnsupported, "mmvq unsupported");
    expect_bypass([](auto& x) { x.card_moe_ready = false; }, ed::BypassReason::LayerUnsupported, "card_moe=false");
    expect_bypass([](auto& x) { x.router_rows_to_host = true; }, ed::BypassReason::LayerUnsupported, "rows_to_host");
    expect_bypass([](auto& x) { x.ahead_active = true; }, ed::BypassReason::LayerUnsupported, "ahead_active");
    expect_bypass([](auto& x) { x.rows = 0; }, ed::BypassReason::RowsOutOfRange, "rows=0");
    expect_bypass([](auto& x) { x.rows = 9; }, ed::BypassReason::RowsOutOfRange, "rows=9");
    expect_bypass([](auto& x) { x.stage_rows = 4; }, ed::BypassReason::RowsOutOfRange, "rows>=stage_rows");
    expect_bypass([](auto& x) { x.bell_jobs_cap = 24; }, ed::BypassReason::RowsOutOfRange, "bell_jobs_cap small");
    expect_bypass([](auto& x) { x.bell_chunk_rows = 2; }, ed::BypassReason::DualBell, "dual bell chunk");
    expect_bypass([](auto& x) { x.n_expert = 128; }, ed::BypassReason::GeometryMismatch, "n_expert!=256");
    expect_bypass([](auto& x) { x.n_used = 4; }, ed::BypassReason::GeometryMismatch, "n_used!=8");
    expect_bypass([](auto& x) { x.n_embd = 4096; }, ed::BypassReason::GeometryMismatch, "n_embd!=2048");
    expect_bypass([](auto& x) { x.gate_type = 0; }, ed::BypassReason::WeightTypeOrScale, "gate not bf16");
    expect_bypass([](auto& x) { x.gate_scale = 0.5f; }, ed::BypassReason::WeightTypeOrScale, "gate scale!=1");
    expect_bypass([](auto& x) { x.sh_gate_type = 0; }, ed::BypassReason::WeightTypeOrScale, "sh_gate not bf16");
    expect_bypass([](auto& x) { x.xn_ptr = g_buf_xn + 4; }, ed::BypassReason::PointerNullOrUnaligned, "unaligned xn");
    expect_bypass([](auto& x) { x.hx_ptr = g_buf_hx + 8; }, ed::BypassReason::PointerNullOrUnaligned, "unaligned hx");
    expect_bypass([](auto& x) { x.gate_ptr = g_buf_gate + 2; }, ed::BypassReason::PointerNullOrUnaligned, "unaligned w_gate");
    expect_bypass([](auto& x) { x.done_cnt_ptr = nullptr; }, ed::BypassReason::PointerNullOrUnaligned, "null done_cnt");
    expect_bypass([](auto& x) { x.sg_ptr = nullptr; }, ed::BypassReason::PointerNullOrUnaligned, "null sg with fuse_sh");

    // When fuse_sh_gate == false, null sh_gate/sg is permitted and CTA is skipped.
    {
        auto in = valid_pre_bell_input(4);
        in.fuse_sh_gate = false;
        in.sh_gate_ptr = nullptr;
        in.sg_ptr = nullptr;
        check(ed::evaluate_pre_bell(bell_cfg, in, plan) == ed::BypassReason::None, "fuse_sh_gate=false allowed");
        check(!plan.run_sh_gate_cta && !plan.defer_sh_gate, "no sh_gate CTA or defer flag");
    }
}

void test_return_gate_matrix() {
    ed::ReturnPlan plan{};
    const ed::PolicyConfig off_cfg{ed::Mode::Off, false};
    const ed::PolicyConfig bell_cfg{ed::Mode::Bell, false};
    const ed::PolicyConfig ret_cfg{ed::Mode::Return, false};
    const ed::PolicyConfig all_cfg{ed::Mode::All, false};

    check(ed::evaluate_return(off_cfg, valid_return_input(), plan) == ed::BypassReason::Disabled, "Off disables return");
    check(ed::evaluate_return(bell_cfg, valid_return_input(), plan) == ed::BypassReason::Disabled, "Bell-only disables return");

    check(ed::evaluate_return(ret_cfg, valid_return_input(2048), plan) == ed::BypassReason::None && plan.blocks == 1,
          "rows=1 -> 1 block");
    check(ed::evaluate_return(ret_cfg, valid_return_input(4096), plan) == ed::BypassReason::None && plan.blocks == 2,
          "rows=2 -> 2 blocks");
    check(ed::evaluate_return(ret_cfg, valid_return_input(6144), plan) == ed::BypassReason::None && plan.blocks == 2,
          "rows=3 -> 2 blocks");
    check(ed::evaluate_return(all_cfg, valid_return_input(8192), plan) == ed::BypassReason::None && plan.blocks == 4,
          "rows=4 -> 4 blocks");
    check(ed::evaluate_return(all_cfg, valid_return_input(16384), plan) == ed::BypassReason::None && plan.blocks == 4,
          "rows=8 -> 4 blocks");

    {
        auto in = valid_return_input(16384);
        in.is_profile_mode = true;
        check(ed::evaluate_return(ret_cfg, in, plan) == ed::BypassReason::ReturnProfileOrVerifyQ8, "yields to profile");
    }
    {
        auto in = valid_return_input(16384);
        in.verify_q8_taking = true;
        check(ed::evaluate_return(ret_cfg, in, plan) == ed::BypassReason::ReturnProfileOrVerifyQ8, "yields to verify_q8");
    }
    {
        auto in = valid_return_input(16382);
        check(ed::evaluate_return(ret_cfg, in, plan) == ed::BypassReason::ReturnAlignmentOrSize, "non-multiple-of-4");
    }
    {
        auto in = valid_return_input(16384);
        in.hy_ptr = g_buf_hy + 4;
        check(ed::evaluate_return(ret_cfg, in, plan) == ed::BypassReason::ReturnAlignmentOrSize, "unaligned hy");
    }
    {
        auto in = valid_return_input(16384);
        in.acc_ptr = g_buf_acc + 8;
        check(ed::evaluate_return(ret_cfg, in, plan) == ed::BypassReason::ReturnAlignmentOrSize, "unaligned acc");
    }
}

void test_di_runtime_and_thread_safety() {
    MockConfigSource src{ed::PolicyConfig{ed::Mode::AllDeferShgate, true}};
    ed::AtomicTelemetryAdapter tel{};
    ed::EarlyDispatchRuntime rt{src, tel};

    check(rt.enabled() && rt.uses_pre_bell() && rt.defers_shgate() && rt.uses_vec4_return() && rt.trace_enabled(),
          "DI runtime reflects injected config");

    constexpr int kThreads = 4;
    constexpr int kIters = 500;
    std::vector<std::thread> pool;
    for (int t = 0; t < kThreads; ++t) {
        pool.emplace_back([&, t]() {
            for (int i = 0; i < kIters; ++i) {
                ed::PreBellPlan bp{};
                auto in = valid_pre_bell_input((i % 8) + 1);
                if (t == 0 && (i % 5) == 0) in.bell_defer = true;
                (void) rt.plan_pre_bell(in, bp);

                ed::ReturnPlan rp{};
                auto rin = valid_return_input(((i % 8) + 1) * 2048);
                if (t == 1 && (i % 4) == 0) rin.is_profile_mode = true;
                (void) rt.plan_return(rin, rp);
            }
        });
    }
    for (auto& th : pool) th.join();

    const ed::TelemetrySnapshot snap = rt.snapshot();
    check(snap.pre_bell_hits + snap.pre_bell_fallbacks == static_cast<std::uint64_t>(kThreads * kIters),
          "exact pre-bell total accounting under concurrency");
    check(snap.pre_bell_fallbacks == 100u, "exact pre-bell fallback count");
    check(snap.pre_bell_deferred_shgate == snap.pre_bell_hits, "all pre-bell hits deferred sh_gate");
    check(snap.return_hits + snap.return_fallbacks == static_cast<std::uint64_t>(kThreads * kIters),
          "exact return total accounting under concurrency");
    check(snap.return_fallbacks == 125u, "exact return fallback count");

    char line[1024]{};
    ed::render_telemetry_line(line, sizeof(line), rt.config(), snap);
    check(std::strstr(line, "mode=all_defer_shgate") != nullptr, "report contains mode");
    check(std::strstr(line, "pre_bell_hits=1900") != nullptr, "report contains pre_bell_hits");
    check(std::strstr(line, "deferred_bell:100") != nullptr, "report contains deferred_bell fallback");
    check(std::strstr(line, "return_profile_or_vq8:125") != nullptr, "report contains return fallback");

    rt.reset_telemetry();
    const auto cleared = rt.snapshot();
    check(cleared.pre_bell_hits == 0 && cleared.return_hits == 0, "reset clears all telemetry");
}

void test_bit_exact_reference_parity() {
    std::mt19937 rng(0xE412D15Cu);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<std::uint16_t> w_gate(static_cast<std::size_t>(ed::kExperts) * ed::kEmbd);
    std::vector<std::uint16_t> w_sh(ed::kEmbd);
    for (auto& v : w_gate) v = ref::f32_to_bf16_rne(dist(rng));
    for (auto& v : w_sh) v = ref::f32_to_bf16_rne(dist(rng));

    // Inject intentional exact-tie experts (copy expert 19 weight into expert 7 and expert 140).
    for (int d = 0; d < ed::kEmbd; ++d) {
        w_gate[7u * ed::kEmbd + static_cast<std::size_t>(d)] =
            w_gate[19u * ed::kEmbd + static_cast<std::size_t>(d)];
        w_gate[140u * ed::kEmbd + static_cast<std::size_t>(d)] =
            w_gate[19u * ed::kEmbd + static_cast<std::size_t>(d)];
    }

    enum class ResidencyCase { Mixed, AllHot, AllCold };
    for (ResidencyCase rcase : {ResidencyCase::Mixed, ResidencyCase::AllHot, ResidencyCase::AllCold}) {
        std::array<bool, 256> resident{};
        for (std::size_t e = 0; e < 256; ++e) {
            if (rcase == ResidencyCase::AllHot) resident[e] = true;
            else if (rcase == ResidencyCase::AllCold) resident[e] = false;
            else resident[e] = ((e * 17u + 3u) % 10u) < 7u;  // ~70% hit rate
        }

        for (int rows = 1; rows <= 8; ++rows) {
            std::vector<float> x(static_cast<std::size_t>(rows) * ed::kEmbd);
            for (auto& v : x) v = dist(rng);

            // Baseline sequential path.
            std::vector<float> rl_base(static_cast<std::size_t>(rows) * ed::kExperts, -999.0f);
            std::vector<float> sg_base(static_cast<std::size_t>(rows), -999.0f);
            std::vector<std::int32_t> ids_base(static_cast<std::size_t>(rows) * ed::kUsedExperts, -1);
            std::vector<float> wts_base(static_cast<std::size_t>(rows) * ed::kUsedExperts, -1.0f);
            std::vector<float> hx_base(static_cast<std::size_t>(rows) * ed::kEmbd, -777.0f);
            std::array<std::int32_t, 256> uses_base{};
            ref::SimBellState bell_base{};
            std::uint32_t seq_base[2] = {0xfffffffeu, 0u};  // test wrap-around near 0xffffffff!
            ref::SimGroups grp_base{};

            for (int t = 0; t < rows; ++t) {
                const float* xt = x.data() + static_cast<std::size_t>(t) * ed::kEmbd;
                sg_base[static_cast<std::size_t>(t)] = ref::sim_bf16_vec8_row(w_sh.data(), xt);
                for (int o = 0; o < ed::kExperts; ++o) {
                    rl_base[static_cast<std::size_t>(t) * ed::kExperts + static_cast<std::size_t>(o)] =
                        ref::sim_bf16_vec8_row(w_gate.data() + static_cast<std::size_t>(o) * ed::kEmbd, xt);
                }
                ref::sim_route_kernel_8_row(
                    rl_base.data() + static_cast<std::size_t>(t) * ed::kExperts,
                    ids_base.data() + static_cast<std::size_t>(t) * ed::kUsedExperts,
                    wts_base.data() + static_cast<std::size_t>(t) * ed::kUsedExperts);
            }
            ref::sim_publish_cold_jobs(resident, ids_base.data(), wts_base.data(), 17, rows,
                                       x.data(), hx_base.data(), bell_base, seq_base, uses_base.data());
            if (rows > 1) ref::sim_poly_moe_group_64(ids_base.data(), rows * ed::kUsedExperts, grp_base);

            // Fused early_dispatch path.
            std::vector<float> rl_ed(rl_base.size(), -888.0f);
            std::vector<float> sg_ed(sg_base.size(), -888.0f);
            std::vector<std::int32_t> ids_ed(ids_base.size(), -2);
            std::vector<float> wts_ed(wts_base.size(), -2.0f);
            std::vector<float> hx_ed(hx_base.size(), -666.0f);
            std::array<std::int32_t, 256> uses_ed{};
            ref::SimBellState bell_ed{};
            std::uint32_t seq_ed[2] = {0xfffffffeu, 0u};
            ref::SimGroups grp_ed{};

            ref::sim_early_router_bell(w_gate.data(), w_sh.data(), x.data(), hx_ed.data(),
                                       rl_ed.data(), sg_ed.data(), resident, ids_ed.data(), wts_ed.data(),
                                       bell_ed, seq_ed, uses_ed.data(),
                                       rows > 1 ? &grp_ed : nullptr, 17, rows);

            check(std::memcmp(rl_base.data(), rl_ed.data(), rl_base.size() * sizeof(float)) == 0,
                  "rl_ bit-exact 0-ULP");
            check(std::memcmp(sg_base.data(), sg_ed.data(), sg_base.size() * sizeof(float)) == 0,
                  "sg_ bit-exact 0-ULP");
            check(std::memcmp(ids_base.data(), ids_ed.data(), ids_base.size() * sizeof(std::int32_t)) == 0,
                  "d_ids_ bit-exact");
            check(std::memcmp(wts_base.data(), wts_ed.data(), wts_base.size() * sizeof(float)) == 0,
                  "d_wts_ bit-exact 0-ULP");
            check(uses_base == uses_ed, "d_use_ bit-exact");
            check(seq_base[0] == seq_ed[0] && seq_base[1] == seq_ed[1], "seq bit-exact");
            check(bell_base.ring == bell_ed.ring && bell_base.layer == bell_ed.layer &&
                      bell_base.n == bell_ed.n && bell_base.rows == bell_ed.rows,
                  "bell header bit-exact");
            if (bell_base.n > 0) {
                check(std::memcmp(hx_base.data(), hx_ed.data(), hx_base.size() * sizeof(float)) == 0,
                      "h_x_ bit-exact when bell rang");
                for (int j = 0; j < bell_base.n; ++j) {
                    const auto uj = static_cast<std::size_t>(j);
                    check(bell_base.e[uj] == bell_ed.e[uj] && bell_base.row[uj] == bell_ed.row[uj] &&
                              std::memcmp(&bell_base.w[uj], &bell_ed.w[uj], sizeof(float)) == 0,
                          "bell job entry bit-exact");
                }
            }
            if (rows > 1) {
                // Critically verifies groups are populated even when rcase == AllHot (bell.n == 0)!
                check(grp_base.n_groups == grp_ed.n_groups && grp_ed.n_groups > 0, "PolyMoeGroups n_groups exact");
                check(std::memcmp(&grp_base, &grp_ed, sizeof(grp_base)) == 0, "PolyMoeGroups bit-exact");
            }
        }
    }

    // Test sequence wrap across 0xffffffff -> 1 and abort suppression.
    {
        std::array<bool, 256> all_cold{};
        std::vector<float> x(ed::kEmbd, 0.25f);
        std::vector<float> rl(ed::kExperts, 0.0f), sg(1, 0.0f), hx(ed::kEmbd, 0.0f), wts(8, 0.0f);
        std::vector<std::int32_t> ids(8, 0);
        ref::SimBellState bell{};
        std::uint32_t seq[2] = {0xffffffffu, 0u};
        ref::sim_early_router_bell(w_gate.data(), w_sh.data(), x.data(), hx.data(), rl.data(), sg.data(),
                                   all_cold, ids.data(), wts.data(), bell, seq, nullptr, nullptr, 3, 1);
        check(seq[0] == 1u && seq[1] == 1u && bell.ring == 1u, "seq wraps 0xffffffff -> 1 (skips 0)");

        bell.abort = 1u;
        ref::sim_early_router_bell(w_gate.data(), w_sh.data(), x.data(), hx.data(), rl.data(), sg.data(),
                                   all_cold, ids.data(), wts.data(), bell, seq, nullptr, nullptr, 4, 1);
        check(seq[1] == 0u && bell.ring == 1u, "abort suppresses ring and sets seq[1]=0");
    }

    // Test degenerate NaN / -inf logits tie-break and non-finite guard parity.
    {
        std::array<float, 256> deg{};
        deg.fill(-std::numeric_limits<float>::infinity());
        deg[10] = std::numeric_limits<float>::quiet_NaN();
        std::int32_t ids[8]{};
        float wts[8]{};
        ref::sim_route_kernel_8_row(deg.data(), ids, wts);
        for (int j = 0; j < 8; ++j) {
            check(ids[j] == j && wts[j] == 0.0f, "degenerate all -inf/NaN picks 0..7 with zero weights");
        }
    }

    // Test vec4 return bit-exact parity.
    {
        std::vector<float> acc_a(16384), acc_b(16384), hy(16384);
        for (std::size_t i = 0; i < acc_a.size(); ++i) {
            acc_a[i] = acc_b[i] = dist(rng);
            hy[i] = dist(rng);
        }
        for (std::size_t i = 0; i < acc_a.size(); ++i) acc_a[i] += hy[i];
        ref::sim_bell_return_vec4(hy.data(), acc_b.data(), 16384, 1u);
        check(std::memcmp(acc_a.data(), acc_b.data(), acc_a.size() * sizeof(float)) == 0,
              "vec4 return bit-exact");

        // seq == 0 leaves accumulator untouched.
        const auto before = acc_b;
        ref::sim_bell_return_vec4(hy.data(), acc_b.data(), 16384, 0u);
        check(before == acc_b, "vec4 return no-op on seq==0");
    }
}

}  // namespace

int main() {
    test_env_parsing();
    test_pre_bell_gate_matrix();
    test_return_gate_matrix();
    test_di_runtime_and_thread_safety();
    test_bit_exact_reference_parity();

    if (g_failures != 0) {
        std::fprintf(stderr, "early_dispatch offline_contract_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("early_dispatch offline_contract_test: ALL PASS\n");
    return 0;
}
