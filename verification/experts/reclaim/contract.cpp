// Offline C++17 contract tests for Decode expert residency VRAM reclaim.
// Synthetic sizing, overflow checks, borrowed ownership, rollback, and diagnostic output.

#include "buffer_trace.hpp"
#include "inference/experts/residency/reclaim/runtime.hpp"
#include "inference/experts/residency/reclaim/domain/borrowed_buffer.hpp"

#include <array>
#include <stdexcept>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

using namespace moe_turbo::residency::reclaim;

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(x) check(static_cast<bool>(x), #x, __LINE__)

constexpr std::size_t q8_1_row_bytes(int cols) noexcept {
    // 32 values -> 32 int8 + 2 fp16 (d, s) = 36 bytes per 32-element Q8_1 block.
    return static_cast<std::size_t>(cols / 32) * 36u;
}

void test_env_parser_fail_closed() {
    // Default OFF cases
    for (const char* v : {static_cast<const char*>(nullptr), "", "0", "off", "OFF", "false", "no", "  0  "}) {
        const Config c = parse_config(v);
        CHECK(!c.enabled());
        CHECK(!c.active());
        CHECK(!c.parse_error);
        CHECK(c.mode == Mode::Off);
        CHECK(c.features == kNone);
    }

    // Audit mode (dry-run ledger, trace default ON)
    {
        const Config c = parse_config("audit");
        CHECK(c.enabled());
        CHECK(!c.active());
        CHECK(c.audit_only());
        CHECK(c.trace);
        CHECK(!c.parse_error);
        CHECK(c.features == kFullMask);
        CHECK(!c.has(kSnapElide));
        CHECK(c.audits(kSnapElide));
        CHECK(c.audits(kPoolSlack));
    }

    // Workspace mode ("1" / "on" / "workspace"): all 6 pure lifecycle components ON, pool_slack OFF
    for (const char* v : {"1", "on", "workspace", "mode=workspace"}) {
        const Config c = parse_config(v);
        CHECK(c.enabled());
        CHECK(c.active());
        CHECK(c.mode == Mode::Workspace);
        CHECK(c.features == kWorkspaceMask);
        CHECK(c.has(kSnapElide));
        CHECK(c.has(kScoreSplit));
        CHECK(c.has(kDenseTcPrompt));
        CHECK(c.has(kXqQ8Split));
        CHECK(c.has(kQsaSelectPrompt));
        CHECK(c.has(kStageZeroFloor));
        CHECK(!c.has(kPoolSlack));
        CHECK(!c.trace);
        CHECK(!c.parse_error);
    }

    // Full mode: workspace + pool_slack
    {
        const Config c = parse_config("full,trace=1");
        CHECK(c.mode == Mode::Full);
        CHECK(c.features == kFullMask);
        CHECK(c.has(kPoolSlack));
        CHECK(c.trace);
        CHECK(!c.parse_error);
    }

    // Selective component A/B overrides
    {
        const Config c = parse_config("workspace,snap=0,pool_slack=1,trace=1");
        CHECK(c.mode == Mode::Full);
        CHECK(!c.has(kSnapElide));
        CHECK(c.has(kScoreSplit));
        CHECK(c.has(kPoolSlack));
        CHECK(c.trace);
        CHECK(!c.parse_error);
    }
    {
        const Config c = parse_config("score=1,xq_q8=1");
        CHECK(c.mode == Mode::Workspace);
        CHECK(c.features == (kScoreSplit | kXqQ8Split));
        CHECK(!c.parse_error);
    }
    {
        // Turning off all bits in workspace collapses to Off without parse_error
        const Config c = parse_config("workspace,snap=0,score=0,dense_tc=0,xq_q8=0,qsa_select=0,stage_zero=0");
        CHECK(c.mode == Mode::Off);
        CHECK(!c.enabled());
        CHECK(!c.parse_error);
    }

    // Malformed / unknown tokens MUST fail closed to Off with parse_error=true
    for (const char* bad : {"bogus", "workspace,", ",workspace", "workspace,unknown=1", "snap=2",
                            "mode=turbo", "workspace,full", "trace=maybe", "score=", "=1", "off,snap=1"}) {
        const Config c = parse_config(bad);
        CHECK(c.mode == Mode::Off);
        CHECK(!c.enabled());
        CHECK(c.features == kNone);
        CHECK(c.parse_error);
    }
}

void test_qwen4_35b_a3b_cold14d_formal_ledger() {
    // Synthetic Qwen4-35B-A3B and DFlash2 sizing case:
    //   n_layer=40 (30 GDN + 10 QSA), n_embd=2048, hc=4 (hc_dim=8192), n_head=16, n_kv=2,
    //   head_dim=256, idx_block=4, idx_top_k=2048 -> qsa_sel_cap=2051, n_ff_exp=512, n_used=8,
    //   rows=1024, max_context=32768, window=8, kv=fp16, vram_pool=true, reserve=384 MiB,
    //   post_cache=80 MiB, expert_slot_bytes ~= 2,369,792 B (2.26 MiB).
    constexpr std::size_t kRecDevFloats = 16543490u;      // sample FP32 allocation (66,173,960 B / 4)
    constexpr std::size_t kDenseTcKeptBytes = 14260633u;  // sample kept DenseTc allocation, ~13.60 MiB
    constexpr std::size_t kExpertSlotBytes = 2369792u;    // ~2.26 MiB/expert (Q4_K_XL avg)
    constexpr std::size_t kStageNarrowMapped = 130u * kMiB;
    constexpr std::size_t kStageFloorMapped = 18u * kMiB;
    constexpr std::size_t kKvStepBytes = 100u * kMiB;     // 10 * (4 MiB K + 4 MiB V + 2 MiB idx_pool)

    // Workspace mode keeps reserve_mib, post_cache and vpool slack.
    {
        auto sink = std::make_unique<BufferTraceSink>();
        auto* sink_ptr = sink.get();
        ResidencyReclaimRuntime rt(parse_config("workspace,trace=1"), std::move(sink));

        SnapElideInput sn{};
        sn.ro_verify_supported = true;
        sn.window = 8;
        sn.rec_dev_floats = kRecDevFloats;
        sn.snap_stride_floats = kRecDevFloats;
        sn.snap_elem_bytes = sizeof(float);
        const auto sd = rt.evaluate_snap_elide(sn);
        CHECK(sd.eligible && sd.apply);
        CHECK(sd.reclaimable_bytes == 66173960u);

        ScoreSplitInput sc{};
        sc.vmm = true;
        sc.gpu_experts = true;
        sc.window = 8;
        sc.rows = 1024;
        sc.max_context = 32768;
        sc.n_head = 16;
        sc.n_kv = 2;
        sc.head_dim = 256;
        sc.qsa_sel_cap = 2051;
        sc.min_idx_block = 4;
        sc.chunk = 32;
        sc.max_dense_keys = 2051;
        sc.score_floats = 16u * kMiB;
        const auto sp = rt.evaluate_score_split(sc);
        CHECK(sp.eligible && sp.apply);
        CHECK(sp.batch_bytes == 64u * kMiB);
        // Verify exact fdec keys=256 optimal split fits inside score_few_ (128 * 2 * 32 * 258 = 2,113,536 floats)
        CHECK(sp.few_floats >= 128u * 2u * 32u * 258u);
        // Verify exact QSA 16-row split-K fits (16 * 16 * 33 * 258 = 2,179,584 floats = 8.31 MiB)
        CHECK(sp.few_floats == 16u * 16u * 33u * 258u);
        CHECK(sp.chunk_batch == sc.chunk);
        CHECK(static_cast<std::size_t>(sc.chunk) * 16u * sc.max_dense_keys <= sp.few_floats);
        CHECK(31u * (32768u / 4u) <= sp.few_floats);
        CHECK(sp.reclaimable_bytes > 55u * kMiB);

        XqQ8SplitInput xi{};
        xi.two_scratch = true;
        xi.prompt_lends = true;
        xi.rows = 1024;
        xi.cap_rows = 1024;
        xi.n_ff_exp = 512;
        xi.card_rows = 256;
        xi.xq_row_bytes = q8_1_row_bytes(2048);
        xi.q8_qmax_row_bytes = q8_1_row_bytes(8192);
        xi.q8_exp_row_bytes = q8_1_row_bytes(512);
        const auto xp = rt.evaluate_xq_q8_split(xi);
        CHECK(xp.eligible && xp.apply);
        CHECK(xp.baseline_bytes == 1024u * 2304u + 1024u * 9216u);
        CHECK(xp.few_total_bytes == 31u * 2304u + 31u * 9216u);
        CHECK(xp.reclaimable_bytes > 10u * kMiB);

        DenseTcPromptInput di{};
        di.prompt_lends = true;
        di.keep_scratch = true;
        di.cap_rows = 1024;
        di.x_bf16_bytes = kDenseTcKeptBytes;
        const auto dp = rt.evaluate_dense_tc_prompt(di);
        CHECK(dp.eligible && dp.apply);
        CHECK(dp.reclaimable_bytes >= kDenseTcKeptBytes);

        QsaSelectPromptInput qi{};
        qi.prompt_lends = true;
        qi.select_v2_on = true;
        qi.max_context = 32768;
        qi.min_idx_block = 4;
        qi.max_rows = 1024;
        const auto qp = rt.evaluate_qsa_select_prompt(qi);
        CHECK(qp.eligible && qp.apply);
        CHECK(qp.parts == 2);
        CHECK(qp.scratch_bytes == 8u * kMiB);
        CHECK(qp.few_bytes == 31u * 8192u);
        CHECK(qp.reclaimable_bytes == qp.scratch_bytes - qp.few_bytes);

        StageZeroInput szi{};
        szi.pool_claimed = true;
        szi.stage_mapped = kStageNarrowMapped;
        szi.baseline_floor_mapped = kStageFloorMapped;
        const auto szd = rt.evaluate_stage_zero(szi);
        CHECK(szd.eligible && szd.apply);
        CHECK(szd.total_unmap_bytes == 130u * kMiB);
        CHECK(szd.incremental_reclaim_bytes == 18u * kMiB);
        CHECK(rt.ledger().stage_floor_applied_bytes == 0);
        rt.on_stage_zero_lend(szd.incremental_reclaim_bytes);
        CHECK(rt.ledger().stage_floor_applied_bytes == 18u * kMiB);

        // Pool slack MUST stay untouched in workspace mode
        PoolSlackInput psi{};
        psi.pool_on = true;
        psi.pool_claimed = true;
        psi.pos = 16384;
        psi.kv_rows = 20480;
        psi.kv_ahead = 1024;
        psi.max_context = 32768;
        psi.kv_step_bytes = kKvStepBytes;
        const auto psd = rt.evaluate_pool_slack(psi);
        CHECK(!psd.eligible && !psd.apply);
        CHECK(psd.effective_slack_bytes == 200u * kMiB);

        rt.record_kept_context(29614080u, 8u * 248320u * 4u, 384u * kMiB, 80u * kMiB, kExpertSlotBytes);
        rt.emit_ledger();
        rt.emit_summary();

        // Must clearly exceed the 128 MiB target on pure workspace reclaim alone!
        const auto selected = sd.reclaimable_bytes + sp.reclaimable_bytes + xp.reclaimable_bytes +
                              kDenseTcKeptBytes + qp.reclaimable_bytes;
        CHECK(rt.ledger().pre_cache_applied_bytes() == selected);
        CHECK(rt.ledger().workspace_applied_bytes() == selected + kStageFloorMapped);
        CHECK(rt.ledger().workspace_applied_bytes() >= 128u * kMiB);
        CHECK(rt.ledger().pool_slack_applied_bytes == 0u);
        CHECK(rt.ledger().estimated_extra_experts(rt.ledger().workspace_applied_bytes()) >= 74u);
        CHECK(sink_ptr->str().find("residency_reclaim ledger mode=workspace") != std::string::npos);
        CHECK(sink_ptr->str().find("residency_reclaim summary mode=workspace") != std::string::npos);
        rt.on_stage_zero_restore();
        CHECK(rt.ledger().stage_floor_applied_bytes == 0);
    }

    // 2. Full mode: workspace + pool_slack (keeps 64 MiB kArenaPiece cushion + full reserve_mib/post_cache)
    {
        auto sink = std::make_unique<BufferTraceSink>();
        ResidencyReclaimRuntime rt(parse_config("full,trace=1"), std::move(sink));

        PoolSlackInput psi{};
        psi.pool_on = true;
        psi.pool_claimed = true;
        psi.pos = 16384;
        psi.kv_rows = 20480;
        psi.kv_ahead = 1024;
        psi.max_context = 32768;
        psi.kv_step_bytes = kKvStepBytes;
        const auto psd = rt.evaluate_pool_slack(psi);
        CHECK(psd.eligible && psd.apply);
        CHECK(psd.baseline_slack_bytes == 200u * kMiB);
        CHECK(psd.effective_slack_bytes == 64u * kMiB);
        CHECK(psd.reclaimable_bytes == 136u * kMiB);

        // If kv_rows does NOT cover pos + kv_ahead, pool_slack MUST bypass automatically!
        PoolSlackInput psi_uncov = psi;
        psi_uncov.pos = 20000;
        psi_uncov.kv_rows = 20480;  // 20000 + 1024 = 21024 > 20480
        const auto psd_uncov = rt.evaluate_pool_slack(psi_uncov);
        CHECK(!psd_uncov.eligible && !psd_uncov.apply);
        CHECK(psd_uncov.bypass == BypassReason::KvAheadUncovered);
        CHECK(psd_uncov.effective_slack_bytes == 200u * kMiB);
        CHECK(rt.telemetry().pool_slack_hits == 1u);
        CHECK(rt.telemetry().pool_slack_bypasses == 1u);
    }

    // Audit mode only estimates potential savings.
    {
        auto sink = std::make_unique<BufferTraceSink>();
        ResidencyReclaimRuntime rt(parse_config("audit"), std::move(sink));

        SnapElideInput sn{};
        sn.ro_verify_supported = true;
        sn.window = 8;
        sn.rec_dev_floats = kRecDevFloats;
        sn.snap_stride_floats = kRecDevFloats;
        const auto sd = rt.evaluate_snap_elide(sn);
        CHECK(sd.eligible && !sd.apply);
        CHECK(sd.bypass == BypassReason::AuditOnly);
        CHECK(rt.ledger().snap_reclaimable_bytes == 66173960u);
        CHECK(rt.ledger().snap_applied_bytes == 0u);
    }

    // 4. 64K / 128K context QSA select scratch scales to 16 MiB cap cleanly
    {
        QsaSelectPromptInput qi{};
        qi.feature_on = true;
        qi.prompt_lends = true;
        qi.select_v2_on = true;
        qi.max_context = 65536;
        qi.min_idx_block = 4;
        qi.max_rows = 1024;
        const auto qp = plan_qsa_select_prompt(qi);
        CHECK(qp.eligible && qp.apply);
        CHECK(qp.parts == 4);
        CHECK(qp.scratch_bytes == 16u * kMiB);
    }
}

void test_eligibility_and_automatic_fallbacks() {
    // snap_ must bypass on split, batch > 0, embedded draft, window > 15, or !ro_verify_supported
    {
        SnapElideInput base{};
        base.feature_on = true;
        base.ro_verify_supported = true;
        base.window = 8;
        base.rec_dev_floats = 1000u;
        base.snap_stride_floats = 1000u;

        SnapElideInput s1 = base; s1.split = true;
        CHECK(!plan_snap_elide(s1).apply && plan_snap_elide(s1).bypass == BypassReason::UnsupportedSplit);
        SnapElideInput s2 = base; s2.batch = 2;
        CHECK(!plan_snap_elide(s2).apply && plan_snap_elide(s2).bypass == BypassReason::UnsupportedBatch);
        SnapElideInput s3 = base; s3.has_embedded_draft = true;
        CHECK(!plan_snap_elide(s3).apply && plan_snap_elide(s3).bypass == BypassReason::UnsupportedEmbeddedDraft);
        SnapElideInput s4 = base; s4.ro_verify_supported = false;
        CHECK(!plan_snap_elide(s4).apply && plan_snap_elide(s4).bypass == BypassReason::UnsupportedRoVerify);
        SnapElideInput s5 = base; s5.window = 16;
        CHECK(!plan_snap_elide(s5).apply && plan_snap_elide(s5).bypass == BypassReason::UnsupportedWindow);
    }

    // score_ split must bypass on !vmm, split, basinkv, batch > 0, window >= 32, or rows < 32
    {
        ScoreSplitInput base{};
        base.feature_on = true;
        base.vmm = true;
        base.gpu_experts = true;
        base.window = 8;
        base.rows = 1024;
        base.max_context = 32768;
        base.n_head = 16;
        base.n_kv = 2;
        base.head_dim = 256;
        base.qsa_sel_cap = 2051;
        base.min_idx_block = 4;
        base.chunk = 32;
        base.max_dense_keys = 2051;
        base.score_floats = 16u * kMiB;

        ScoreSplitInput c1 = base; c1.vmm = false;
        CHECK(!plan_score_split(c1).apply && plan_score_split(c1).bypass == BypassReason::UnsupportedNoVmm);
        ScoreSplitInput c2 = base; c2.basinkv_on = true;
        CHECK(!plan_score_split(c2).apply && plan_score_split(c2).bypass == BypassReason::UnsupportedBasinKv);
        ScoreSplitInput c3 = base; c3.window = 32;
        CHECK(!plan_score_split(c3).apply && plan_score_split(c3).bypass == BypassReason::UnsupportedWindow);
        ScoreSplitInput c4 = base; c4.batch = 1;
        CHECK(!plan_score_split(c4).apply && plan_score_split(c4).bypass == BypassReason::UnsupportedBatch);
        ScoreSplitInput dense = base;
        dense.max_dense_keys = dense.max_context;
        CHECK(!plan_score_split(dense).apply);
        dense.max_dense_keys = 0;
        CHECK(!plan_score_split(dense).apply);
        ScoreSplitInput short_ctx = base;
        short_ctx.max_context = 4096;
        short_ctx.qsa_sel_cap = 128;
        short_ctx.max_dense_keys = 131;
        short_ctx.chunk = 256;
        CHECK(plan_score_split(short_ctx).few_floats >= 64u * 2u * 32u * 258u);
        ScoreSplitInput c5 = base; c5.rows = 16;
        CHECK(!plan_score_split(c5).apply && plan_score_split(c5).bypass == BypassReason::UnsupportedRows);
    }

    {
        StageZeroInput z{};
        z.feature_on = true;
        z.stage_mapped = 130u * kMiB;
        z.baseline_floor_mapped = 18u * kMiB;
        CHECK(!plan_stage_zero_floor(z).apply);
        z.pool_claimed = true;
        CHECK(plan_stage_zero_floor(z).apply);
        z.audit_only = true;
        CHECK(!plan_stage_zero_floor(z).apply);
        z.audit_only = false;
        z.stage_mapped = z.baseline_floor_mapped;
        CHECK(!plan_stage_zero_floor(z).apply);
        z.baseline_floor_mapped = 0;
        CHECK(!plan_stage_zero_floor(z).apply);
    }

    // pool_slack must bypass when !pool_on or !pool_claimed
    {
        PoolSlackInput p{};
        p.feature_on = true;
        p.pool_on = false;
        p.pool_claimed = false;
        p.pos = 16384;
        p.kv_rows = 20480;
        p.kv_ahead = 1024;
        p.max_context = 32768;
        p.kv_step_bytes = 100u * kMiB;
        const auto d = plan_pool_slack(p);
        CHECK(!d.apply && d.bypass == BypassReason::UnsupportedNonPool);
        CHECK(d.effective_slack_bytes == 200u * kMiB);
    }

    // Runtime fallback accounting clears applied bytes cleanly
    {
        auto sink = std::make_unique<BufferTraceSink>();
        auto* sp = sink.get();
        ResidencyReclaimRuntime rt(parse_config("workspace,trace=1"), std::move(sink));
        SnapElideInput sn{};
        sn.ro_verify_supported = true;
        sn.window = 8;
        sn.rec_dev_floats = 1000u;
        sn.snap_stride_floats = 1000u;
        CHECK(rt.evaluate_snap_elide(sn).apply);
        CHECK(rt.ledger().snap_applied_bytes == 4000u);
        rt.on_snap_fallback("window_non_ro");
        CHECK(rt.ledger().snap_applied_bytes == 0u);
        CHECK(rt.telemetry().snap_fallbacks == 1u);
        CHECK(sp->str().find("fallback component=snap reason=window_non_ro") != std::string::npos);
    }
}

void test_borrowed_dense_buffers() {
    alignas(256) std::array<unsigned char, 1536> a{}, b{};
    BorrowedBuffer first, second;
    void* x = nullptr;
    std::uint16_t* y = nullptr;
    std::size_t nx = 0, ny = 0;
    for (int cycle = 0; cycle < 8; ++cycle) {
        auto* base = cycle % 2 ? a.data() : b.data();
        first.bind(x, nx, base, 256, 256);
        second.bind(y, ny, base, 512, 512);
        CHECK(first.contains(x) && !second.contains(x));
        CHECK(second.contains(y) && !first.contains(y));
        CHECK(x == base + 256 && nx == 256 && ny == 512);
        first.bind(x, nx, nullptr, 0, 0);
        CHECK(!x && nx == 0 && second.contains(y));
        second.bind(y, ny, nullptr, 0, 0);
        CHECK(!y && ny == 0);
    }
    first.bind(x, nx, a.data(), 256, 512);
    x = b.data();  // owned replacement after a successful grow
    nx = b.size();
    first.bind(x, nx, nullptr, 0, 0);
    CHECK(x == b.data() && nx == b.size() && !first.contains(x));
    CHECK(!first.contains(a.data() + 256));
}

void test_snapshot_rollback() {
    std::size_t idle = 12;
    int calls = 0;
    int rollbacks = 0;
    auto available = [&] { return idle; };
    auto shrink = [&](std::size_t n) { ++calls; idle += n; };
    auto map = [&] { ++calls; return idle; };
    auto rollback = [&] { ++rollbacks; };
    CHECK(!materialize_snapshot(64, false, true, available, shrink, map, rollback));
    CHECK(!materialize_snapshot(64, true, false, available, shrink, map, rollback));
    CHECK(calls == 0 && idle == 12);
    CHECK(!materialize_snapshot(64, true, true, available, [](std::size_t) {}, map, rollback));
    CHECK(calls == 0 && rollbacks == 0);
    CHECK(materialize_snapshot(64, true, true, available, shrink, map, rollback));
    CHECK(calls == 2 && idle == 64 && rollbacks == 0);
    CHECK(!materialize_snapshot(64, true, false, available, shrink, [] { return 63u; }, rollback));
    CHECK(rollbacks == 1);
    try {
        materialize_snapshot(64, true, false, available, shrink,
                             []() -> std::size_t { throw std::runtime_error("map failed"); }, rollback);
        CHECK(false);
    } catch (const std::runtime_error&) {
        CHECK(rollbacks == 2);
    }
}

void test_overflow_limits() {
    DenseTcPromptInput d{};
    d.feature_on = d.keep_scratch = d.prompt_lends = true;
    d.cap_rows = 1024;
    d.x_bf16_bytes = SIZE_MAX;
    CHECK(!plan_dense_tc_prompt(d).apply);
    d.x_bf16_bytes = SIZE_MAX - 255;
    d.w_bf16_bytes = 1;
    CHECK(!plan_dense_tc_prompt(d).apply);

    XqQ8SplitInput q{};
    q.feature_on = q.prompt_lends = q.two_scratch = true;
    q.rows = 1024;
    q.xq_row_bytes = SIZE_MAX - 3;
    q.q8_qmax_row_bytes = 4096;
    CHECK(!plan_xq_q8_split(q).apply);
    q.xq_row_bytes = 2304;
    q.cap_rows = 31;
    CHECK(!plan_xq_q8_split(q).apply);
    q.cap_rows = 32;
    q.n_ff_exp = 512;
    q.card_rows = 256;
    q.q8_exp_row_bytes = 576;
    CHECK(plan_xq_q8_split(q).q8_few_bytes == 256u * 576u);

    PoolSlackInput p{};
    p.feature_on = p.pool_on = p.pool_claimed = true;
    p.kv_step_bytes = 100u * kMiB;
    p.pos = INT64_MAX - 1;
    p.kv_ahead = 1024;
    p.kv_rows = p.max_context = INT64_MAX;
    CHECK(plan_pool_slack(p).apply);
    --p.kv_rows;
    CHECK(!plan_pool_slack(p).apply);
    p.kv_step_bytes = SIZE_MAX;
    CHECK(!plan_pool_slack(p).apply);
}

}  // namespace

int main() {
    test_env_parser_fail_closed();
    test_qwen4_35b_a3b_cold14d_formal_ledger();
    test_eligibility_and_automatic_fallbacks();
    test_borrowed_dense_buffers();
    test_snapshot_rollback();
    test_overflow_limits();
    if (g_failures != 0) {
        std::fprintf(stderr, "contract FAILED: %d checks failed\n", g_failures);
        return 1;
    }
    std::printf("residency_reclaim_contract: ALL CHECKS PASSED\n");
    return 0;
}
