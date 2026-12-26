#include "inference/experts/gr_bell_bridge/adapters/env_config.hpp"
#include "inference/experts/gr_bell_bridge/adapters/telemetry.hpp"
#include "inference/experts/gr_bell_bridge/domain/ports.hpp"
#include "inference/experts/gr_bell_bridge/domain/types.hpp"
#include "inference/experts/gr_bell_bridge/policy/gate.hpp"
#include "inference/experts/gr_bell_bridge/reference/cpu_reference.hpp"
#include "inference/experts/gr_bell_bridge/runtime.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

#if defined(MOE_BRIDGE_LOCKED_GEOMETRY)
#include "strata/poly/kernels.hpp"
#endif

namespace gbb = moe_turbo::experts::gr_bell_bridge;
namespace ref = moe_turbo::experts::gr_bell_bridge::ref;

namespace {

struct FixedConfigSource final : gbb::ConfigSource {
    gbb::Config cfg;
    explicit FixedConfigSource(gbb::Config c) : cfg(c) {}
    gbb::Config load() const noexcept override { return cfg; }
};

void fail_msg(const char* what, int line) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
    std::exit(1);
}

#define CHECK(cond) do { if (!(cond)) fail_msg(#cond, __LINE__); } while (0)

alignas(64) uint8_t g_buf[16][64];

gbb::BridgeGateInput make_valid_input(int rows) {
    gbb::BridgeGateInput in{};
    in.whole_rec = true;
    in.recording = true;
    in.graphs_enabled = true;
    in.bell_active = true;
    in.bell_early_ring = true;
    in.bell_defer = false;
    in.block_pass = false;
    in.dump = false;
    in.diverge_capture = false;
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
    in.bf16_wide_override = false;
    in.hc_fp8_active = false;
    in.gr_planes_mma_active = false;
    in.q_first = true;
    in.gr_down_mma_enabled = true;
    in.has_side_stream = true;
    in.side_shgate_pending = false;

    in.rows = rows;
    in.stage_rows = 32;
#if defined(MOE_BRIDGE_LOCKED_GEOMETRY)
    static_assert(strata::poly::kBellJobs == gbb::kMaxBellJobs);
    in.bell_jobs_cap = strata::poly::kBellJobs;
#else
    in.bell_jobs_cap = 128;
#endif
    in.bell_chunk_rows = rows * gbb::kUsed > in.bell_jobs_cap ? in.bell_jobs_cap / gbb::kUsed : 0;
    in.n_expert = 256;
    in.n_used = 8;
    in.n_embd = 2048;
    in.hc = 4;
    in.hc_dim = 8192;
    in.hc_lr = 256;

    in.gr_has_merged_down_inject = true;
    in.gr_has_split_inject = false;
    in.gr_down_type = gbb::kTypeQ8_0;
    in.gr_down_scale = 1.0f;
    in.gr_down_n_in = 8192;
    in.gr_down_n_out = 260;
    in.gr_down_ptr = g_buf[0];

    in.gr_up_type = gbb::kTypeQ8_0;
    in.gr_up_scale = 1.0f;
    in.gr_up_n_in = 256;
    in.gr_up_n_out = 8192;
    in.gr_up_ptr = g_buf[1];
    in.gr_norm_ptr = g_buf[2];

    in.gate_type = gbb::kTypeBf16;
    in.gate_scale = 1.0f;
    in.gate_n_in = 2048;
    in.gate_n_out = 256;
    in.gate_ptr = g_buf[3];

    in.fuse_sh_gate = true;
    in.sh_gate_type = gbb::kTypeBf16;
    in.sh_gate_scale = 1.0f;
    in.sh_gate_n_in = 2048;
    in.sh_gate_n_out = 1;
    in.sh_gate_ptr = g_buf[4];

    in.r_ptr = g_buf[5];
    in.ao_ptr = g_buf[6];
    in.prev_inj_ptr = g_buf[7];
    in.gr_xn_ptr = g_buf[8];
    in.q8_ptr = g_buf[9];
    in.gr_lo_ptr = g_buf[10];
    in.gr_lo_q8_ptr = g_buf[11];
    in.gr_gate_ptr = g_buf[12];
    in.out_inj_ptr = g_buf[13];
    in.xn_ptr = g_buf[14];
    in.xq_ptr = g_buf[15];
    in.hx_ptr = g_buf[0];
    in.rl_ptr = g_buf[1];
    in.sg_ptr = g_buf[2];
    in.ids_ptr = g_buf[3];
    in.wts_ptr = g_buf[4];
    in.slots_ptr = g_buf[5];
    in.bell_ptr = g_buf[6];
    in.bell_seq_ptr = g_buf[7];
    in.cnt_ptr = g_buf[10];
    in.gr_q8_cnt_ptr = g_buf[11];

    in.want_group = true;
    in.grp_ptr = g_buf[12];
    return in;
}

void test_config_parser() {
    CHECK(gbb::parse_mode_string(nullptr) == gbb::Mode::Off);
    CHECK(gbb::parse_mode_string("") == gbb::Mode::Off);
    CHECK(gbb::parse_mode_string("0") == gbb::Mode::Off);
    CHECK(gbb::parse_mode_string("off") == gbb::Mode::Off);
    CHECK(gbb::parse_mode_string("FALSE") == gbb::Mode::Off);
    CHECK(gbb::parse_mode_string("none") == gbb::Mode::Off);
    CHECK(gbb::parse_mode_string("unknown_mode") == gbb::Mode::Off);

    CHECK(gbb::parse_mode_string("short") == gbb::Mode::ShortRows);
    CHECK(gbb::parse_mode_string(" short ") == gbb::Mode::ShortRows);

    CHECK(gbb::parse_mode_string("1") == gbb::Mode::Fused);
    CHECK(gbb::parse_mode_string("on") == gbb::Mode::Fused);
    CHECK(gbb::parse_mode_string("true") == gbb::Mode::Fused);
    CHECK(gbb::parse_mode_string("  FUSED\t") == gbb::Mode::Fused);

    CHECK(gbb::parse_mode_string("2") == gbb::Mode::FusedAsync);
    CHECK(gbb::parse_mode_string("fused_async") == gbb::Mode::FusedAsync);
    CHECK(gbb::parse_mode_string("ASYNC") == gbb::Mode::FusedAsync);

    CHECK(!gbb::parse_trace_string(nullptr));
    CHECK(!gbb::parse_trace_string(""));
    CHECK(!gbb::parse_trace_string("0"));
    CHECK(gbb::parse_trace_string("1"));
    CHECK(gbb::parse_trace_string(" true "));
    CHECK(gbb::parse_trace_string("YES"));
    CHECK(gbb::parse_trace_string("on"));
}

void test_policy_gate_exhaustive() {
    const gbb::Config cfg_off{gbb::Mode::Off, false};
    const gbb::Config cfg_short{gbb::Mode::ShortRows, false};
    const gbb::Config cfg_fused{gbb::Mode::Fused, true};
    const gbb::Config cfg_async{gbb::Mode::FusedAsync, true};

    // Default OFF records zero hits and zero fallbacks.
    {
        FixedConfigSource src(cfg_off);
        gbb::AtomicTelemetrySink sink;
        gbb::Runtime rt(src, sink);
        gbb::BridgePlan plan{};
        const auto in = make_valid_input(4);
        CHECK(rt.plan_bridge(in, plan) == gbb::BypassReason::Disabled);
        CHECK(!plan.valid());
        const auto snap = rt.snapshot();
        CHECK(snap.hits == 0 && snap.fallbacks == 0);
    }

    {
        FixedConfigSource src(cfg_fused);
        gbb::AtomicTelemetrySink sink;
        gbb::Runtime rt(src, sink);
        gbb::BridgePlan plan{};
        CHECK(rt.plan_bridge(make_valid_input(4), plan) == gbb::BypassReason::None);
        rt.note_bridge_launch_failed();
        CHECK(rt.snapshot().hits == 0 && rt.snapshot().fallbacks == 1);
    }

    // Valid short rows 1..8 across ShortRows, Fused, FusedAsync
    for (int r = 1; r <= 8; ++r) {
        gbb::BridgePlan plan{};
        const auto in = make_valid_input(r);
        CHECK(gbb::evaluate_bridge_gate(cfg_short, in, plan) == gbb::BypassReason::None);
        CHECK(plan.valid() && plan.rows == r && plan.inline_lo_quant && !plan.use_down_mma);
        CHECK(plan.defer_xq && plan.defer_sh_gate && !plan.async_side_shgate);
        CHECK(plan.build_groups == (r >= 2));

        CHECK(gbb::evaluate_bridge_gate(cfg_async, in, plan) == gbb::BypassReason::None);
        CHECK(plan.async_side_shgate && !plan.defer_sh_gate);
    }

    // Valid wide rows 9..16 under Fused & FusedAsync, rejected under ShortRows
    for (int r = 9; r <= gbb::kMaxRows; ++r) {
        gbb::BridgePlan plan{};
        const auto in = make_valid_input(r);
        CHECK(gbb::evaluate_bridge_gate(cfg_short, in, plan) == gbb::BypassReason::RowsOutOfRange);
        CHECK(gbb::evaluate_bridge_gate(cfg_fused, in, plan) == gbb::BypassReason::None);
        CHECK(plan.valid() && plan.use_down_mma && !plan.inline_lo_quant);
        CHECK(plan.max_rows_bucket == 16 && plan.build_groups);

        CHECK(gbb::evaluate_bridge_gate(cfg_async, in, plan) == gbb::BypassReason::None);
        CHECK(plan.async_side_shgate && !plan.defer_sh_gate);
    }

    // Non-graph direct execution (!whole_rec && !recording && !graphs_enabled) eligible
    {
        auto in = make_valid_input(1);
        in.whole_rec = false;
        in.recording = false;
        in.graphs_enabled = false;
        gbb::BridgePlan plan{};
        CHECK(gbb::evaluate_bridge_gate(cfg_fused, in, plan) == gbb::BypassReason::None);
        CHECK(plan.rows == 1 && !plan.build_groups);
    }

    // Graceful downgrade of FusedAsync when side_st_ absent or sh_gate_inp not BF16
    {
        auto in = make_valid_input(4);
        in.has_side_stream = false;
        gbb::BridgePlan plan{};
        CHECK(gbb::evaluate_bridge_gate(cfg_async, in, plan) == gbb::BypassReason::None);
        CHECK(!plan.async_side_shgate && plan.defer_sh_gate);
    }
    {
        auto in = make_valid_input(4);
        in.sh_gate_type = 0;  // F32
        gbb::BridgePlan plan{};
        CHECK(gbb::evaluate_bridge_gate(cfg_async, in, plan) == gbb::BypassReason::None);
        CHECK(!plan.async_side_shgate && plan.defer_sh_gate);
    }
    // Optional xq_ptr == nullptr disables defer_xq cleanly
    {
        auto in = make_valid_input(4);
        in.xq_ptr = nullptr;
        gbb::BridgePlan plan{};
        CHECK(gbb::evaluate_bridge_gate(cfg_fused, in, plan) == gbb::BypassReason::None);
        CHECK(!plan.defer_xq);
    }
    // Non-merged down (no inject) is accepted when down_n_out == 256 and out_inj_ptr == nullptr
    {
        auto in = make_valid_input(4);
        in.gr_has_merged_down_inject = false;
        in.gr_down_n_out = 256;
        in.out_inj_ptr = nullptr;
        gbb::BridgePlan plan{};
        CHECK(gbb::evaluate_bridge_gate(cfg_fused, in, plan) == gbb::BypassReason::None);
    }

    // Every negative bypass reason
    auto check_bypass = [&](auto mutate, gbb::BypassReason expected, int rows = 4) {
        auto in = make_valid_input(rows);
        mutate(in);
        gbb::BridgePlan plan{};
        const auto got = gbb::evaluate_bridge_gate(cfg_fused, in, plan);
        if (got != expected) {
            std::fprintf(stderr, "Expected bypass %s, got %s\n",
                         gbb::bypass_name(expected), gbb::bypass_name(got));
            std::exit(1);
        }
        CHECK(!plan.valid());
    };

    check_bypass([](auto& i) { i.whole_rec = false; i.recording = true; i.graphs_enabled = true; }, gbb::BypassReason::ContextIneligible);
    check_bypass([](auto& i) { i.whole_rec = false; i.recording = false; i.graphs_enabled = true; }, gbb::BypassReason::ContextIneligible);
    check_bypass([](auto& i) { i.dump = true; }, gbb::BypassReason::ContextIneligible);
    check_bypass([](auto& i) { i.diverge_capture = true; }, gbb::BypassReason::ContextIneligible);
    check_bypass([](auto& i) { i.block_pass = true; }, gbb::BypassReason::ContextIneligible);
    check_bypass([](auto& i) { i.side_shgate_pending = true; }, gbb::BypassReason::ContextIneligible);

    check_bypass([](auto& i) { i.bell_active = false; }, gbb::BypassReason::BellIneligible);
    check_bypass([](auto& i) { i.bell_early_ring = false; }, gbb::BypassReason::BellIneligible);
    check_bypass([](auto& i) { i.bell_defer = true; }, gbb::BypassReason::BellIneligible);
    check_bypass([](auto& i) { i.has_ecard = true; }, gbb::BypassReason::BellIneligible);
    check_bypass([](auto& i) { i.router_rows_to_host = true; }, gbb::BypassReason::BellIneligible);

    check_bypass([](auto& i) { i.layer_moe = false; }, gbb::BypassReason::LayerIneligible);
    check_bypass([](auto& i) { i.batched = true; }, gbb::BypassReason::LayerIneligible);
    check_bypass([](auto& i) { i.layer_card_disabled = true; }, gbb::BypassReason::LayerIneligible);
    check_bypass([](auto& i) { i.mmvq_ids_supported = false; }, gbb::BypassReason::LayerIneligible);
    check_bypass([](auto& i) { i.card_moe_ready = false; }, gbb::BypassReason::LayerIneligible);

    check_bypass([](auto& i) { i.tail_skip_or_renorm = true; }, gbb::BypassReason::RoutingOptionMismatch);
    check_bypass([](auto& i) { i.route_bias_or_consensus = true; }, gbb::BypassReason::RoutingOptionMismatch);
    check_bypass([](auto& i) { i.ahead_active = true; }, gbb::BypassReason::RoutingOptionMismatch);
    check_bypass([](auto& i) { i.bf16_wide_override = true; }, gbb::BypassReason::RoutingOptionMismatch);

    check_bypass([](auto& i) { i.n_expert = 128; }, gbb::BypassReason::ShapeMismatch);
    check_bypass([](auto& i) { i.n_used = 4; }, gbb::BypassReason::ShapeMismatch);
    check_bypass([](auto& i) { i.n_embd = 4096; }, gbb::BypassReason::ShapeMismatch);
    check_bypass([](auto& i) { i.hc = 2; }, gbb::BypassReason::ShapeMismatch);
    check_bypass([](auto& i) { i.hc_lr = 128; }, gbb::BypassReason::ShapeMismatch);
    check_bypass([](auto& i) { i.bell_jobs_cap = 32; }, gbb::BypassReason::ShapeMismatch);

    check_bypass([](auto& i) { i.rows = 0; }, gbb::BypassReason::RowsOutOfRange);
    check_bypass([](auto& i) { i.rows = i.stage_rows = 16; }, gbb::BypassReason::RowsOutOfRange);
    check_bypass([](auto& i) { i.rows = 17; i.stage_rows = 32; }, gbb::BypassReason::RowsOutOfRange);

    check_bypass([](auto& i) { i.bell_chunk_rows = 8; }, gbb::BypassReason::BellIneligible, 12);
    check_bypass([](auto& i) { i.gr_lo_q8_ptr = nullptr; }, gbb::BypassReason::MissingBuffer, 12);
    check_bypass([](auto& i) { i.bell_chunk_rows = 4; }, gbb::BypassReason::BellIneligible, 8);
    check_bypass([](auto& i) { i.gr_down_mma_enabled = false; }, gbb::BypassReason::DownMmaUnavailable, 12);
    for (int r = 3; r <= gbb::kShortRows; ++r)
        check_bypass([](auto& i) { i.force_short_down_mma = true; }, gbb::BypassReason::GrPathMismatch, r);

    check_bypass([](auto& i) { i.hc_fp8_active = true; }, gbb::BypassReason::GrPathMismatch);
    check_bypass([](auto& i) { i.gr_planes_mma_active = true; }, gbb::BypassReason::GrPathMismatch);
    check_bypass([](auto& i) { i.q_first = false; }, gbb::BypassReason::GrPathMismatch);
    check_bypass([](auto& i) { i.gr_has_split_inject = true; }, gbb::BypassReason::GrPathMismatch);
    check_bypass([](auto& i) { i.gr_down_type = 14; }, gbb::BypassReason::GrPathMismatch);
    check_bypass([](auto& i) { i.gr_up_type = 14; }, gbb::BypassReason::GrPathMismatch);
    check_bypass([](auto& i) { i.gr_up_scale = 2.0f; }, gbb::BypassReason::GrPathMismatch);
    check_bypass([](auto& i) { i.gr_norm_ptr = nullptr; }, gbb::BypassReason::GrPathMismatch);

    check_bypass([](auto& i) { i.gate_type = 0; }, gbb::BypassReason::RouterWeightMismatch);
    check_bypass([](auto& i) { i.gate_scale = 0.5f; }, gbb::BypassReason::RouterWeightMismatch);
    check_bypass([](auto& i) { i.gate_n_out = 128; }, gbb::BypassReason::RouterWeightMismatch);

    check_bypass([](auto& i) { i.out_inj_ptr = nullptr; }, gbb::BypassReason::MissingBuffer);
    check_bypass([](auto& i) { i.gr_gate_ptr = nullptr; }, gbb::BypassReason::MissingBuffer);
    check_bypass([](auto& i) { i.cnt_ptr = nullptr; }, gbb::BypassReason::MissingBuffer);
    check_bypass([](auto& i) { i.gr_q8_cnt_ptr = nullptr; }, gbb::BypassReason::MissingBuffer, 4);

    check_bypass([](auto& i) { i.gate_ptr = g_buf[3] + 8; }, gbb::BypassReason::MisalignedPointer);
    check_bypass([](auto& i) { i.xn_ptr = g_buf[14] + 4; }, gbb::BypassReason::MisalignedPointer);
    check_bypass([](auto& i) { i.hx_ptr = g_buf[0] + 8; }, gbb::BypassReason::MisalignedPointer);
    check_bypass([](auto& i) { i.gr_gate_ptr = g_buf[12] + 8; }, gbb::BypassReason::MisalignedPointer);
    check_bypass([](auto& i) { i.rl_ptr = g_buf[1] + 2; }, gbb::BypassReason::MisalignedPointer);
    check_bypass([](auto& i) { i.xq_ptr = g_buf[15] + 2; }, gbb::BypassReason::MisalignedPointer);
}

bool bell_equal(const ref::BellState& a, const ref::BellState& b) noexcept {
    if (a.layer != b.layer || a.n != b.n || a.rows != b.rows || a.ring != b.ring ||
        a.seq[0] != b.seq[0] || a.seq[1] != b.seq[1]) {
        return false;
    }
    for (int i = 0; i < a.n; ++i) {
        if (a.e[i] != b.e[i] || a.row[i] != b.row[i] ||
            ref::f32_to_u32(a.w[i]) != ref::f32_to_u32(b.w[i])) {
            return false;
        }
    }
    return true;
}

bool groups_equal(const ref::GroupsState& a, const ref::GroupsState& b, int count) noexcept {
    if (a.n_groups != b.n_groups) return false;
    for (int g = 0; g < a.n_groups; ++g) {
        if (a.grp_expert[g] != b.grp_expert[g] || a.grp_start[g] != b.grp_start[g]) return false;
    }
    if (a.grp_start[a.n_groups] != b.grp_start[a.n_groups]) return false;
    for (int i = 0; i < count; ++i) {
        if (a.ent_slot[i] != b.ent_slot[i] || a.ent_tok[i] != b.ent_tok[i]) return false;
    }
    return true;
}

void test_zero_ulp_equivalence() {
    std::mt19937 rng(0xC0FFEE16u);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    std::uniform_int_distribution<int> qdist(-127, 127);

    // Allocate shared weights once across all row tests (Q8_0 w_up [8192, 8], BF16 w_gate [256, 2048], w_sh [1, 2048])
    std::vector<ref::Q80Block> w_up(static_cast<size_t>(gbb::kHcDim) * (gbb::kHcLr / 32));
    for (auto& blk : w_up) {
        blk.d = ref::f32_to_f16_rne(0.02f * dist(rng));
        for (int i = 0; i < 32; ++i) blk.qs[i] = static_cast<int8_t>(qdist(rng));
    }
    std::vector<uint16_t> w_gate(static_cast<size_t>(gbb::kExperts) * gbb::kEmbd);
    for (auto& h : w_gate) h = ref::f32_to_bf16_rne(0.25f * dist(rng));
    std::vector<uint16_t> w_sh(gbb::kEmbd);
    for (auto& h : w_sh) h = ref::f32_to_bf16_rne(0.25f * dist(rng));

    for (int rows = 1; rows <= gbb::kMaxRows; ++rows) {
        const bool wide = rows > gbb::kShortRows;
        std::vector<float> lo_f32(static_cast<size_t>(rows) * gbb::kHcLr);
        for (float& v : lo_f32) v = dist(rng);
        // Inject exact edge values (-0.0f, 0.0f, massive activation > 65504.0f) in row 0
        lo_f32[0] = -0.0f;
        lo_f32[1] = 0.0f;
        lo_f32[32] = 90000.0f;

        std::vector<float> gr_xn(static_cast<size_t>(rows) * gbb::kHcDim);
        for (float& v : gr_xn) v = dist(rng);
        gr_xn[7] = -0.0f;

        std::vector<ref::Q81Block> lo_xq(static_cast<size_t>(rows) * (gbb::kHcLr / 32));
        for (int t = 0; t < rows; ++t) {
            for (int b = 0; b < gbb::kHcLr / 32; ++b) {
                lo_xq[static_cast<size_t>(t) * 8 + b] =
                    ref::quantize_q8_1_block(lo_f32.data() + static_cast<size_t>(t) * gbb::kHcLr + b * 32);
            }
        }

        // Baseline GR-up (q4_gr_up_q8_fast for rows <= 8, poly_q80_mma_wide + q4_gr_gate_mean for rows > 8)
        std::vector<float> base_xn;
        std::vector<ref::Q81Block> base_xq;
        if (!wide) {
            ref::baseline_gr_up_q8_fast(w_up.data(), lo_f32.data(), gr_xn.data(), rows, base_xn, base_xq);
        } else {
            ref::baseline_gr_up_wide_mma_and_mean(w_up.data(), lo_xq.data(), gr_xn.data(), rows, base_xn, base_xq);
        }

        // Baseline router + sh_gate + route + count + bell(s) + groups
        std::vector<float> base_rl, base_sg, base_wts;
        std::vector<int32_t> base_ids;
        ref::baseline_gemv_bf16_vec8(w_gate.data(), base_xn.data(), gbb::kExperts, rows, base_rl);
        ref::baseline_gemv_bf16_vec8(w_sh.data(), base_xn.data(), 1, rows, base_sg);
        ref::route_rows_exact(base_rl.data(), rows, base_ids, base_wts);

        std::vector<int32_t> base_uses(gbb::kExperts, 0);
        for (int i = 0; i < rows * gbb::kUsed; ++i) ++base_uses[base_ids[i]];

        // Test 4 residency/control patterns per width:
        //   pat 0: mixed (about 70% hot)
        //   pat 1: all-hot (0 cold jobs -> empty ring)
        //   pat 2: all-cold (max cold jobs + seq wraparound 0xFFFFFFFF -> 1)
        //   pat 3: abort == 1
        for (int pat = 0; pat < 4; ++pat) {
            uint8_t hot_mask[gbb::kExperts] = {};
            for (int e = 0; e < gbb::kExperts; ++e) {
                if (pat == 0) hot_mask[e] = ((e % 10) < 7) ? 1 : 0;
                else if (pat == 1) hot_mask[e] = 1;
                else if (pat == 2) hot_mask[e] = 0;
                else hot_mask[e] = (e & 1) ? 1 : 0;
            }
            ref::BellState expected_bell{};
            ref::FusedOutput fused{};
            if (pat == 2) {
                expected_bell.seq[0] = 0xffffffffu;
                fused.bell.seq[0] = 0xffffffffu;
            }
            if (pat == 3) {
                expected_bell.abort = 1;
                fused.bell.abort = 1;
            }

            const int layer = 7 + rows;
            ref::publish_bell_chunk(hot_mask, base_ids.data(), base_wts.data(), layer, 0, rows, expected_bell);

            ref::GroupsState base_grp{};
            if (rows >= 2) ref::build_groups_exact(base_ids.data(), rows * gbb::kUsed, base_grp);

            ref::fused_bridge_model(w_up.data(),
                                    wide ? lo_xq.data() : nullptr,
                                    lo_f32.data(),
                                    gr_xn.data(),
                                    w_gate.data(),
                                    w_sh.data(),
                                    hot_mask,
                                    layer,
                                    rows,
                                    rows >= 2,
                                    fused);

            // Strict 0-ULP memcmp across EVERY output!
            CHECK(std::memcmp(base_xn.data(), fused.xn.data(), base_xn.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(base_xn.data(), fused.hx.data(), base_xn.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(base_xq.data(), fused.xq.data(), base_xq.size() * sizeof(ref::Q81Block)) == 0);
            CHECK(std::memcmp(base_rl.data(), fused.rl.data(), base_rl.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(base_sg.data(), fused.sg.data(), base_sg.size() * sizeof(float)) == 0);
            CHECK(base_ids == fused.ids);
            CHECK(std::memcmp(base_wts.data(), fused.wts.data(), base_wts.size() * sizeof(float)) == 0);
            CHECK(base_uses == fused.uses);
            CHECK(bell_equal(expected_bell, fused.bell));
            if (rows >= 2) CHECK(groups_equal(base_grp, fused.groups, rows * gbb::kUsed));
            if (pat == 2) {
                CHECK(fused.bell.n == rows * gbb::kUsed);
                CHECK(fused.bell.rows == rows);
                CHECK(fused.bell.ring == 1u && fused.bell.seq[1] == 1u);
            }
            if (pat == 3) {
                CHECK(fused.bell.ring == 0u && fused.bell.seq[1] == 0u);
            }
        }
    }

    // Explicit exact tie & NaN sanitation verification in route_rows_exact
    {
        std::vector<float> rl(2 * gbb::kExperts, 1.0f);
        rl[gbb::kExperts + 3] = std::numeric_limits<float>::quiet_NaN();
        rl[gbb::kExperts + 5] = -std::numeric_limits<float>::infinity();
        std::vector<int32_t> ids;
        std::vector<float> wts;
        ref::route_rows_exact(rl.data(), 2, ids, wts);
        // Exact tie on row 0 picks lowest indices 0..7 with uniform weight 1/8
        for (int j = 0; j < 8; ++j) {
            CHECK(ids[j] == j);
            CHECK(std::fabs(wts[j] - 0.125f) < 1e-6f);
        }
        // Row 1 with NaN in logits stays finite and produces valid expert IDs in [0, 255]
        for (int j = 0; j < 8; ++j) {
            CHECK(ids[8 + j] >= 0 && ids[8 + j] < gbb::kExperts);
            CHECK(std::isfinite(wts[8 + j]));
        }
    }
}

void test_concurrent_telemetry_tsan() {
    FixedConfigSource src(gbb::Config{gbb::Mode::FusedAsync, true});
    gbb::AtomicTelemetrySink sink;
    gbb::Runtime rt(src, sink);

    constexpr int kThreads = 8;
    constexpr int kIters = 500;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            const int rows = (t % 2 == 0) ? ((t % 8) + 1) : 12;
            const auto valid_in = make_valid_input(rows);
            auto invalid_in = valid_in;
            invalid_in.tail_skip_or_renorm = true;
            for (int i = 0; i < kIters; ++i) {
                gbb::BridgePlan plan{};
                CHECK(rt.plan_bridge(valid_in, plan) == gbb::BypassReason::None);
                if (i == 0) rt.note_down_launch_failed();
                else if (i == 1) rt.note_bridge_launch_failed();
                else rt.note_launched(plan);
                CHECK(rt.plan_bridge(invalid_in, plan) == gbb::BypassReason::RoutingOptionMismatch);
            }
        });
    }
    for (auto& th : threads) th.join();

    const auto snap = rt.snapshot();
    constexpr uint64_t launched = kThreads * (kIters - 2);
    CHECK(snap.hits == launched);
    CHECK(snap.short_hits == launched / 2);
    CHECK(snap.wide_hits == launched / 2);
    CHECK(snap.inline_lo_quant_hits == launched / 2);
    CHECK(snap.deferred_xq_hits == launched);
    CHECK(snap.async_side_shgate_hits == launched);
    CHECK(snap.fallbacks == static_cast<uint64_t>(kThreads * (kIters + 2)));
    CHECK(snap.bypass_counts[static_cast<size_t>(gbb::BypassReason::RoutingOptionMismatch)] ==
          static_cast<uint64_t>(kThreads * kIters));
    CHECK(snap.bypass_counts[static_cast<size_t>(gbb::BypassReason::DownLaunchFailed)] ==
          static_cast<uint64_t>(kThreads));
    CHECK(snap.bypass_counts[static_cast<size_t>(gbb::BypassReason::BridgeLaunchFailed)] ==
          static_cast<uint64_t>(kThreads));

    // Verify report formatting emits cleanly to a temporary FILE* without UB.
    std::FILE* tmp = std::tmpfile();
    CHECK(tmp != nullptr);
    gbb::format_report_line(tmp, rt.config(), snap, true, 4000, 2000, 2000, 1, 0, 3500, 4000, 4000);
    std::fflush(tmp);
    const long sz = std::ftell(tmp);
    CHECK(sz > 80);
    std::fclose(tmp);
}

}  // namespace

int main() {
    test_config_parser();
    std::printf("[PASS] config parser (default OFF + mode/trace strings)\n");
    test_policy_gate_exhaustive();
    std::printf("[PASS] policy gate exhaustive (all modes, rows 1..16, all bypass reasons)\n");
    test_zero_ulp_equivalence();
    std::printf("[PASS] 0-ULP bit-exact equivalence across rows=1..16 + single 128-job bell + wrap + abort + ties/NaN\n");
    test_concurrent_telemetry_tsan();
    std::printf("[PASS] concurrent runtime & telemetry thread-safety\n");
    return 0;
}
