// Offline C++20 contract, 0-ULP FP32 reduction-order parity, and multi-threaded
// concurrency/fault-injection test suite for Exact-Order Async Sub-Batch Ring Staging
// (inference/prefill/aggregate/).

#include "inference/prefill/aggregate/eligibility/headroom.hpp"
#include "inference/prefill/aggregate/runtime.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace moe_turbo::prefill::aggregate;

static_assert(!decline_frozen_loan(true, false, 100, 80, 20));
static_assert(decline_frozen_loan(true, false, 99, 80, 20));
static_assert(decline_frozen_loan(true, false, 99, 100, 0));
static_assert(decline_frozen_loan(true, false, SIZE_MAX, SIZE_MAX, 1));
static_assert(!decline_frozen_loan(true, false, 0, 0, 1));
static_assert(!decline_frozen_loan(false, false, 100, 110, 20));
static_assert(!decline_frozen_loan(true, true, 100, 110, 20));

int g_passed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

// Mirror of strata::poly::plan_cuda_agg_subbatches for standalone simulation tests
// (exact ABI parity with polyv12's cuda_moe_agg.hpp is tested separately in pytest).
struct SimEntry {
    std::int32_t expert_id = 0;
    int count = 0;
};

std::vector<SubbatchSpec> plan_sim_subbatches(const std::vector<SimEntry>& entries, int rr_cap) {
    std::vector<SubbatchSpec> out;
    if (entries.empty() || rr_cap <= 0) return out;
    std::vector<SimEntry> sorted;
    sorted.reserve(entries.size());
    for (const SimEntry& e : entries) {
        if (e.count > 0) sorted.push_back(e);
    }
    std::sort(sorted.begin(), sorted.end(), [](const SimEntry& a, const SimEntry& b) {
        return a.count != b.count ? a.count > b.count : a.expert_id < b.expert_id;
    });
    for (const SimEntry& e : sorted) {
        if (e.count > rr_cap) {
            for (int off = 0; off < e.count; off += rr_cap) {
                const int len = std::min(rr_cap, e.count - off);
                SubbatchSpec sb{};
                sb.total_rows = len;
                sb.max_rows = len;
                sb.slices.push_back({e.expert_id, off, len});
                out.push_back(std::move(sb));
            }
            continue;
        }
        const bool can_pack =
            !out.empty() &&
            !(out.back().slices.size() == 1 && out.back().slices[0].row_offset > 0) &&
            out.back().total_rows + e.count <= rr_cap &&
            !(out.back().max_rows > 128 && static_cast<std::int64_t>(out.back().max_rows) > 2LL * e.count);
        if (can_pack) {
            SubbatchSpec& cur = out.back();
            cur.slices.push_back({e.expert_id, 0, e.count});
            cur.total_rows += e.count;
            cur.max_rows = std::max(cur.max_rows, e.count);
        } else {
            SubbatchSpec sb{};
            sb.total_rows = e.count;
            sb.max_rows = e.count;
            sb.slices.push_back({e.expert_id, 0, e.count});
            out.push_back(std::move(sb));
        }
    }
    return out;
}

void test_env_config_parser() {
    // Default OFF values
    for (const char* raw : {static_cast<const char*>(nullptr), "", "0", "off", "OFF", "false", "False", "no"}) {
        const Config c = parse_env_config(raw);
        check(!c.enabled && !c.malformed, "default OFF value must disable cleanly without malformed flag");
    }

    // Valid ON defaults
    for (const char* raw : {"1", "on", "ON", "true", "yes"}) {
        const Config c = parse_env_config(raw);
        check(c.enabled && !c.malformed, "valid ON token must enable");
        check(c.slots == 0 && c.cap_mib == 0 && c.cap_stage && c.ramp_chunks == kDefaultRampChunks &&
                  c.first_experts == 0 && c.wddm_kick && !c.trace,
              "default config parameters");
    }

    // Full override syntax
    {
        const Config c = parse_env_config(
            "1,slots=4,cap_mib=256,cap_stage=1,ramp_chunks=3,first_experts=16,wddm_kick=0,trace=1");
        check(c.enabled && !c.malformed, "full override must parse");
        check(c.slots == 4 && c.cap_mib == 256 && c.cap_stage && c.ramp_chunks == 3 && c.first_experts == 16 &&
                  !c.wddm_kick && c.trace,
              "full override values");
    }
    {
        const Config c = parse_env_config("1,cap_mib=auto,first_experts=auto");
        check(c.enabled && !c.malformed && c.cap_mib == kDefaultCapMib && c.cap_stage && c.first_experts == 0,
              "auto option parsing");
    }
    {
        const Config c = parse_env_config("1,cap_mib=off");
        check(c.enabled && !c.malformed && c.cap_mib == 0 && !c.cap_stage, "cap_mib=off disables stage cap");
    }

    // Strict fail-closed on malformed inputs
    const char* bad_inputs[] = {
        "2",
        "0,trace=1",
        "off,slots=3",
        "1,",
        "1,,trace=1",
        "1,unknown=1",
        "1,slots=1",
        "1,slots=5",
        "1,slots=3abc",
        "1,cap_mib=32",
        "1,cap_mib=2048",
        "1,ramp_chunks=4",
        "1,first_experts=65",
        "1,wddm_kick=2",
        "1,trace=",
        "1,=1",
        " 1",
        "1 ",
        "-1",
    };
    for (const char* bad : bad_inputs) {
        const Config c = parse_env_config(bad);
        check(!c.enabled && c.malformed, "malformed env must fail closed");
    }
    ++g_passed;
}

void test_eligibility_gate_and_vram_cap() {
    EligibilityGate gate;
    const Config off = parse_env_config("0");
    const Config mal = parse_env_config("1,slots=9");
    const Config on = parse_env_config("1");

    // RTX 4070 Laptop 8GB Qwen4-35B-A3B UD-Q4_K_XL parameters:
    // 256 experts/layer, ~2,301,952 B/expert -> natural_wide = 562 MiB, narrow = 128 MiB, cap = 192 MiB.
    constexpr std::size_t kMiB = std::size_t(1) << 20;
    constexpr std::size_t kExpertBytes = 2301952u;
    StageCapRequest sreq{};
    sreq.cuda_backend = true;
    sreq.cuda_agg_plan_ok = true;
    sreq.all_cached = false;
    sreq.has_upload_stream = true;
    sreq.nonblocking_mirror_active = false;
    sreq.win_outer_or_single = true;
    sreq.engine_ring_stage = 3;
    sreq.engine_ring_cap_mib = 192;
    sreq.natural_wide_bytes = 562u * kMiB;
    sreq.narrow_bytes = 128u * kMiB;
    sreq.max_expert_bytes = kExpertBytes;
    sreq.tail_bytes = 256u;

    check(!gate.resolve_stage_cap(off, sreq).applied &&
              gate.resolve_stage_cap(off, sreq).reason == FallbackReason::Disabled,
          "OFF stage cap disabled");
    check(!gate.resolve_stage_cap(mal, sreq).applied &&
              gate.resolve_stage_cap(mal, sreq).reason == FallbackReason::MalformedEnv,
          "malformed stage cap fail-closed");

    {
        const StageCapResult r = gate.resolve_stage_cap(on, sreq);
        check(r.applied && r.reason == FallbackReason::Eligible, "stage cap applies on RTX 4070 profile");
        check(r.ring_slots == 3, "ring slots inherited as 3");
        check(r.target_stage_bytes == 192u * kMiB, "stage capped to 192 MiB");
        check(r.saved_bytes == 370u * kMiB, "saves exactly 370 MiB VRAM peak");
    }

    // Must not cap when bulk_pin or mirror is already active.
    {
        StageCapRequest r2 = sreq;
        r2.nonblocking_mirror_active = true;
        const StageCapResult res = gate.resolve_stage_cap(on, r2);
        check(!res.applied && res.reason == FallbackReason::NonblockingMirrorActive,
              "defers when nonblocking mirror active");
    }
    // Must not cap in Case B (!win_outer_or_single) to preserve cross-window already_staged reuse.
    {
        StageCapRequest r2 = sreq;
        r2.win_outer_or_single = false;
        const StageCapResult res = gate.resolve_stage_cap(on, r2);
        check(!res.applied && res.reason == FallbackReason::NotWindowOuter, "defers in Case B");
    }
    // Must honor min_ring_bytes floor when experts are huge.
    {
        StageCapRequest r2 = sreq;
        r2.narrow_bytes = 32u * kMiB;
        r2.max_expert_bytes = 30u * kMiB;
        const Config c64 = parse_env_config("1,slots=3,cap_mib=64");
        const StageCapResult res = gate.resolve_stage_cap(c64, r2);
        const std::size_t min_slot = align_up_256(30u * kMiB + 512u);
        check(res.applied && res.target_stage_bytes == 3u * min_slot,
              "stage cap never drops below K * (max_expert + pad) floor");
    }

    // Window eligibility checks
    WindowEligibilityRequest wreq{};
    wreq.cuda_backend = true;
    wreq.win_outer = true;
    wreq.win_is_agg = true;
    wreq.all_cached = false;
    wreq.nonblocking_mirror_active = false;
    wreq.has_stage = true;
    wreq.has_upload_stream = true;
    wreq.has_host_pins = true;
    wreq.engine_ring_stage = 3;
    wreq.stage_addr = 0x100000u;
    wreq.stage_bytes = 192u * kMiB;

    {
        const EligibilityDecision d = gate.evaluate_window(on, wreq);
        check(d.eligible && d.reason == FallbackReason::Eligible && d.ring_slots == 3 &&
                  d.slot_stride == 64u * kMiB,
              "window eligible with 64 MiB slot stride");
    }
    // Tight-VRAM fallback: stage_ stays at 128 MiB narrow -> STILL eligible with 42.6 MiB slot stride!
    {
        WindowEligibilityRequest tight = wreq;
        tight.stage_bytes = 128u * kMiB;
        const EligibilityDecision d = gate.evaluate_window(on, tight);
        check(d.eligible && d.slot_stride == compute_slot_stride(128u * kMiB, 3),
              "128 MiB narrow stage remains eligible");
        check(compute_per_slot(d.slot_stride, 1536000u, 765952u, 256u) >= 19,
              "128 MiB / 3 fits >= 19 Qwen4 experts per slot");
    }
    // Fail-closed window checks
    {
        WindowEligibilityRequest bad = wreq;
        bad.cuda_backend = false;
        check(gate.evaluate_window(on, bad).reason == FallbackReason::UnsupportedBackend, "non-CUDA blocked");
    }
    {
        WindowEligibilityRequest bad = wreq;
        bad.all_cached = true;
        check(gate.evaluate_window(on, bad).reason == FallbackReason::AllCached, "all_cached blocked");
    }
    {
        WindowEligibilityRequest bad = wreq;
        bad.win_outer = false;
        check(gate.evaluate_window(on, bad).reason == FallbackReason::NotWindowOuter, "non-win-outer blocked");
    }
    {
        WindowEligibilityRequest bad = wreq;
        bad.win_is_agg = false;
        check(gate.evaluate_window(on, bad).reason == FallbackReason::WindowNotAggregated, "non-agg window blocked");
    }
    {
        WindowEligibilityRequest bad = wreq;
        bad.has_host_pins = false;
        check(gate.evaluate_window(on, bad).reason == FallbackReason::MissingStageOrStream, "missing pins blocked");
    }
    {
        WindowEligibilityRequest bad = wreq;
        bad.stage_addr = 0x100004u;
        check(gate.evaluate_window(on, bad).reason == FallbackReason::UnalignedStage, "unaligned stage blocked");
    }

    // Layer eligibility checks
    LayerEligibilityRequest lreq{};
    lreq.is_moe = true;
    lreq.has_mmq = true;
    lreq.use_nvfp4_scatter = false;
    lreq.ring_slots = 3;
    lreq.slot_stride = 64u * kMiB;
    lreq.gu_step = 1536000u;
    lreq.d_bytes = 765952u;
    lreq.chunk_bytes = 64u * kMiB;
    lreq.tail_bytes = 256u;

    {
        const EligibilityDecision d = gate.evaluate_layer(on, lreq);
        check(d.eligible && d.per_slot == 29 && d.per_pin == 29, "Qwen4 layer fits 29 experts/slot and 29/pin");
    }
    {
        LayerEligibilityRequest bad = lreq;
        bad.use_nvfp4_scatter = true;
        check(gate.evaluate_layer(on, bad).reason == FallbackReason::Nvfp4ScatterActive,
              "NVFP4 scatter fails closed to preserve exactness");
    }
    {
        LayerEligibilityRequest bad = lreq;
        bad.slot_stride = 1024u;
        check(gate.evaluate_layer(on, bad).reason == FallbackReason::SlotTooSmall, "too-small slot blocked");
    }
    {
        LayerEligibilityRequest bad = lreq;
        bad.chunk_bytes = 1024u;
        check(gate.evaluate_layer(on, bad).reason == FallbackReason::PinBufferTooSmall, "too-small pin blocked");
    }
    ++g_passed;
}

void test_exact_chunk_planner_invariants() {
    ExactOrderChunkPlanner planner;

    // Case 1: Heavy sliced expert (3 consecutive slices) + normal subbatches + oversized tail subbatch (45 > 13).
    std::vector<SimEntry> entries;
    entries.push_back({7, 20000});   // heavy sliced into 8192 + 8192 + 3616 (same expert!)
    entries.push_back({19, 10000});  // sliced into 8192 + 1808
    for (int e = 20; e < 40; ++e) entries.push_back({e, 900 - (e - 20) * 10});
    for (int e = 100; e < 145; ++e) entries.push_back({e, 40});  // 45 tail experts packed into 1 subbatch (45*40=1800 <= 8192)

    const std::vector<SubbatchSpec> sbs = plan_sim_subbatches(entries, 8192);
    const RingPlan p = planner.plan(sbs, /*per_slot=*/13, /*first_chunk_cap=*/6, /*ramp_chunks=*/2);

    std::string err;
    check(verify_plan_exactness(sbs, 13, p, &err), err.c_str());
    check(p.heavy_dedup_saved == 3, "must deduplicate 2 slices of expert 7 + 1 slice of expert 19");
    check(p.segmented_subbatches >= 1, "must segment 45-expert tail subbatch across multiple ring slots");
    check(p.segmented_chunks >= 4, "45 experts / 13 per slot requires >= 4 segmented chunks");
    check(static_cast<int>(p.chunks[0].experts.size()) <= 6, "ramp chunk 0 respects first_chunk_cap");

    // Case 2: Extreme per_slot = 1 (every multi-expert subbatch segmented!).
    const RingPlan p1 = planner.plan(sbs, /*per_slot=*/1, /*first_chunk_cap=*/1, /*ramp_chunks=*/0);
    check(verify_plan_exactness(sbs, 1, p1, &err), err.c_str());
    check(p1.chunks.size() >= 60u, "per_slot=1 splits into individual expert chunks");
    ++g_passed;
}

// Full IEEE-754 float32 MoE Phase B simulator comparing:
//   (A) Monolithic OFF (plan_cuda_agg_subbatches -> gu -> swiglu -> dn -> dx_ -> moe_gather_add -> fo_)
//   (B) Exact-Order Async Ring ON (ExactOrderChunkPlanner + real worker thread AsyncRingScheduler
//       + segmented dx_ -> single moe_gather_add -> fo_)
//   (C) Unordered chunking baseline (to verify test sensitivity to FP32 reduction order!)
struct SimProblem {
    int win_tokens = 0;
    int n_expert = 0;
    int n_used = 0;
    int n_embd = 0;
    int n_ff = 0;
    int rr_cap = 0;
    std::vector<std::uint8_t> is_cached;
    std::vector<std::int32_t> h_ids;
    std::vector<float> h_wts;
    std::vector<float> x_in;       // [win_tokens, n_embd]
    std::vector<float> fo_shared;  // [win_tokens, n_embd]
    std::vector<float> w_gate;     // [n_expert, n_ff, n_embd]
    std::vector<float> w_up;       // [n_expert, n_ff, n_embd]
    std::vector<float> w_down;     // [n_expert, n_embd, n_ff]
};

SimProblem make_sim_problem(int win_tokens, int n_expert, int n_used, int n_embd, int n_ff, int rr_cap,
                            std::uint32_t seed, bool force_heavy_and_tail) {
    SimProblem prob{};
    prob.win_tokens = win_tokens;
    prob.n_expert = n_expert;
    prob.n_used = n_used;
    prob.n_embd = n_embd;
    prob.n_ff = n_ff;
    prob.rr_cap = rr_cap;
    prob.is_cached.assign(static_cast<std::size_t>(n_expert), 0u);
    for (int e = 0; e < n_expert / 5; ++e) prob.is_cached[static_cast<std::size_t>(e)] = 1u;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.13f, 1.17f);
    prob.x_in.resize(static_cast<std::size_t>(win_tokens) * n_embd);
    prob.fo_shared.resize(static_cast<std::size_t>(win_tokens) * n_embd);
    for (float& v : prob.x_in) v = dist(rng);
    for (float& v : prob.fo_shared) v = dist(rng);

    prob.w_gate.resize(static_cast<std::size_t>(n_expert) * n_ff * n_embd);
    prob.w_up.resize(static_cast<std::size_t>(n_expert) * n_ff * n_embd);
    prob.w_down.resize(static_cast<std::size_t>(n_expert) * n_embd * n_ff);
    for (float& v : prob.w_gate) v = dist(rng) * 0.45f;
    for (float& v : prob.w_up) v = dist(rng) * 0.45f;
    for (float& v : prob.w_down) v = dist(rng) * 0.45f;

    prob.h_ids.resize(static_cast<std::size_t>(win_tokens) * n_used);
    prob.h_wts.resize(static_cast<std::size_t>(win_tokens) * n_used);
    std::uniform_real_distribution<float> wdist(0.05f, 0.95f);

    const int heavy_cold = n_expert / 5;  // guaranteed non-cached!
    for (int t = 0; t < win_tokens; ++t) {
        std::vector<int> chosen;
        chosen.reserve(static_cast<std::size_t>(n_used));
        if (force_heavy_and_tail && t < std::min(win_tokens, rr_cap + rr_cap / 2 + 13)) {
            chosen.push_back(heavy_cold);
        }
        while (static_cast<int>(chosen.size()) < n_used) {
            // Zipf-like skew so head experts are hot and tail experts are sparse (creating oversized tail subbatch).
            const double u = std::generate_canonical<double, 24>(rng);
            int e = static_cast<int>(std::floor(std::pow(u, 2.2) * n_expert));
            if (e >= n_expert) e = n_expert - 1;
            if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
                chosen.push_back(e);
            }
        }
        for (int k = 0; k < n_used; ++k) {
            prob.h_ids[static_cast<std::size_t>(t * n_used + k)] = chosen[static_cast<std::size_t>(k)];
            prob.h_wts[static_cast<std::size_t>(t * n_used + k)] = wdist(rng);
        }
    }
    return prob;
}

void compute_expert_row(const SimProblem& p, const float* wg, const float* wu, const float* wd, int tok,
                        float* dx_out) {
    std::vector<float> hid(static_cast<std::size_t>(p.n_ff), 0.0f);
    const float* x = p.x_in.data() + static_cast<std::size_t>(tok) * p.n_embd;
    for (int f = 0; f < p.n_ff; ++f) {
        float g = 0.0f;
        float u = 0.0f;
        const float* gr = wg + static_cast<std::size_t>(f) * p.n_embd;
        const float* ur = wu + static_cast<std::size_t>(f) * p.n_embd;
        for (int c = 0; c < p.n_embd; ++c) {
            g = std::fmaf(gr[c], x[c], g);
            u = std::fmaf(ur[c], x[c], u);
        }
        const float sig = 1.0f / (1.0f + std::exp(-g));
        hid[static_cast<std::size_t>(f)] = (g * sig) * u;
    }
    for (int c = 0; c < p.n_embd; ++c) {
        float sum = 0.0f;
        const float* dr = wd + static_cast<std::size_t>(c) * p.n_ff;
        for (int f = 0; f < p.n_ff; ++f) {
            sum = std::fmaf(dr[f], hid[static_cast<std::size_t>(f)], sum);
        }
        dx_out[c] = sum;
    }
}

void run_moe_gather_add_exact(const std::vector<float>& dx, const SubbatchSpec& sb,
                              const std::vector<int>& exp_off, const std::vector<int>& row_tok,
                              const std::vector<float>& row_w, int win_tokens, int n_embd,
                              std::vector<float>& fo) {
    // Mirrors Engine::cuda_moe_rows_agg CSR build + moe_gather_add_kernel bit-for-bit!
    std::vector<int> mark(static_cast<std::size_t>(win_tokens), 0);
    std::vector<int> tok_pos(static_cast<std::size_t>(win_tokens), 0);
    std::vector<int> tok_ids;
    std::vector<int> tok_cnt;
    for (const SliceSpec& sl : sb.slices) {
        const int off = exp_off[static_cast<std::size_t>(sl.expert_id)] + sl.row_offset;
        for (int k = 0; k < sl.len; ++k) {
            const int t = row_tok[static_cast<std::size_t>(off + k)];
            if (!mark[static_cast<std::size_t>(t)]) {
                mark[static_cast<std::size_t>(t)] = 1;
                tok_pos[static_cast<std::size_t>(t)] = static_cast<int>(tok_ids.size());
                tok_ids.push_back(t);
                tok_cnt.push_back(1);
            } else {
                ++tok_cnt[static_cast<std::size_t>(tok_pos[static_cast<std::size_t>(t)])];
            }
        }
    }
    const int n_tok = static_cast<int>(tok_ids.size());
    std::vector<int> tok_off(static_cast<std::size_t>(n_tok + 1), 0);
    std::vector<int> cur(static_cast<std::size_t>(n_tok), 0);
    int pos = 0;
    for (int i = 0; i < n_tok; ++i) {
        tok_off[static_cast<std::size_t>(i)] = pos;
        cur[static_cast<std::size_t>(i)] = pos;
        pos += tok_cnt[static_cast<std::size_t>(i)];
    }
    tok_off[static_cast<std::size_t>(n_tok)] = pos;

    std::vector<int> gather_row(static_cast<std::size_t>(sb.total_rows), 0);
    std::vector<float> gather_w(static_cast<std::size_t>(sb.total_rows), 0.0f);
    int row = 0;
    for (const SliceSpec& sl : sb.slices) {
        const int off = exp_off[static_cast<std::size_t>(sl.expert_id)] + sl.row_offset;
        for (int k = 0; k < sl.len; ++k, ++row) {
            const int t = row_tok[static_cast<std::size_t>(off + k)];
            const int ti = tok_pos[static_cast<std::size_t>(t)];
            const int p = cur[static_cast<std::size_t>(ti)]++;
            gather_row[static_cast<std::size_t>(p)] = row;
            gather_w[static_cast<std::size_t>(p)] = row_w[static_cast<std::size_t>(off + k)];
        }
    }

    for (int i = 0; i < n_tok; ++i) {
        const int p0 = tok_off[static_cast<std::size_t>(i)];
        const int p1 = tok_off[static_cast<std::size_t>(i + 1)];
        const int t = tok_ids[static_cast<std::size_t>(i)];
        for (int c = 0; c < n_embd; ++c) {
            float sum = 0.0f;
            for (int p = p0; p < p1; ++p) {
                const int r = gather_row[static_cast<std::size_t>(p)];
                const float w = gather_w[static_cast<std::size_t>(p)];
                sum = std::fmaf(dx[static_cast<std::size_t>(r) * n_embd + c], w, sum);
            }
            fo[static_cast<std::size_t>(t) * n_embd + c] += sum;
        }
    }
}

struct SimulatedSlotBackend final : ITransferBackend {
    const SimProblem& prob;
    int K = 0;
    int per_slot = 0;
    int per_pin = 0;
    bool inject_error_on_job = false;
    std::uint64_t error_job_id = 0;

    std::thread::id worker_tid{};
    std::atomic<int> start_calls{0};

    // Simulated VRAM ring slots holding copied expert weights [K][per_slot]
    struct SlotData {
        std::vector<float> gate;
        std::vector<float> up;
        std::vector<float> down;
        std::vector<std::int32_t> expert_ids;
        std::uint64_t last_ready_job = 0;
        std::atomic<bool> consumer_holding{false};
        std::atomic<bool> ready_recorded{false};
    };
    std::vector<SlotData> slots;

    SimulatedSlotBackend(const SimProblem& p, int k_slots, int ps, int pp)
        : prob(p), K(k_slots), per_slot(ps), per_pin(pp), slots(static_cast<std::size_t>(k_slots)) {
        for (int s = 0; s < K; ++s) {
            slots[static_cast<std::size_t>(s)].gate.resize(
                static_cast<std::size_t>(per_slot) * p.n_ff * p.n_embd);
            slots[static_cast<std::size_t>(s)].up.resize(
                static_cast<std::size_t>(per_slot) * p.n_ff * p.n_embd);
            slots[static_cast<std::size_t>(s)].down.resize(
                static_cast<std::size_t>(per_slot) * p.n_embd * p.n_ff);
        }
    }

    void on_worker_start() override {
        worker_tid = std::this_thread::get_id();
        start_calls.fetch_add(1, std::memory_order_relaxed);
    }

    TransferMetrics execute_transfer(const TransferJob& job) override {
        check(std::this_thread::get_id() == worker_tid, "execute_transfer must run on worker thread");
        if (inject_error_on_job && job.job_id == error_job_id) {
            throw std::runtime_error("injected producer H2D failure");
        }
        SlotData& sd = slots[static_cast<std::size_t>(job.slot)];
        check(!sd.consumer_holding.load(std::memory_order_acquire),
              "producer must NEVER overwrite slot while consumer is still reading it");
        sd.ready_recorded.store(false, std::memory_order_release);

        // Simulate sub-transfer ping-pong through bounded pinned buffer of capacity `per_pin`.
        const std::size_t g_sz = static_cast<std::size_t>(prob.n_ff) * prob.n_embd;
        const std::size_t d_sz = static_cast<std::size_t>(prob.n_embd) * prob.n_ff;
        sd.expert_ids.assign(job.experts, job.experts + job.expert_count);
        TransferMetrics m{};
        for (int j0 = 0; j0 < job.expert_count; j0 += per_pin) {
            const int c = std::min(per_pin, job.expert_count - j0);
            for (int j = 0; j < c; ++j) {
                const int ex = job.experts[j0 + j];
                const int dst_j = j0 + j;
                std::memcpy(sd.gate.data() + static_cast<std::size_t>(dst_j) * g_sz,
                            prob.w_gate.data() + static_cast<std::size_t>(ex) * g_sz, g_sz * sizeof(float));
                std::memcpy(sd.up.data() + static_cast<std::size_t>(dst_j) * g_sz,
                            prob.w_up.data() + static_cast<std::size_t>(ex) * g_sz, g_sz * sizeof(float));
                std::memcpy(sd.down.data() + static_cast<std::size_t>(dst_j) * d_sz,
                            prob.w_down.data() + static_cast<std::size_t>(ex) * d_sz, d_sz * sizeof(float));
            }
            m.htod_bytes += static_cast<std::int64_t>(c) * static_cast<std::int64_t>((2 * g_sz + d_sz) * sizeof(float));
            m.htod_count += 2;
        }
        sd.last_ready_job = job.job_id;
        sd.ready_recorded.store(true, std::memory_order_release);
        m.wddm_kicks = 1;
        return m;
    }

    void on_consumer_wait_ready(int slot) override {
        SlotData& sd = slots[static_cast<std::size_t>(slot)];
        check(sd.ready_recorded.load(std::memory_order_acquire),
              "consumer wait_ready must observe producer ready_recorded happens-before");
        sd.consumer_holding.store(true, std::memory_order_release);
    }

    bool on_consumer_record_free(int slot, bool wddm_kick) override {
        SlotData& sd = slots[static_cast<std::size_t>(slot)];
        sd.consumer_holding.store(false, std::memory_order_release);
        return wddm_kick;
    }
};

void verify_bit_exact_case(int win_tokens, int n_expert, int n_used, int n_embd, int n_ff, int rr_cap,
                           int K, int per_slot, int per_pin, int first_experts, int ramp_chunks,
                           std::uint32_t seed, bool force_heavy_and_tail, bool check_unordered_drifts) {
    const SimProblem prob =
        make_sim_problem(win_tokens, n_expert, n_used, n_embd, n_ff, rr_cap, seed, force_heavy_and_tail);

    // Build CSR source arrays identically to Engine::cuda_moe_rows_agg.
    std::vector<int> counts(static_cast<std::size_t>(n_expert), 0);
    int rg_all = 0;
    for (std::int32_t id : prob.h_ids) {
        ++counts[static_cast<std::size_t>(id)];
        ++rg_all;
    }
    std::vector<int> exp_off(static_cast<std::size_t>(n_expert), 0);
    std::vector<int> exp_cnt(static_cast<std::size_t>(n_expert), 0);
    int off = 0;
    for (int e = 0; e < n_expert; ++e) {
        exp_off[static_cast<std::size_t>(e)] = off;
        off += counts[static_cast<std::size_t>(e)];
    }
    std::vector<int> row_tok(static_cast<std::size_t>(rg_all), 0);
    std::vector<float> row_w(static_cast<std::size_t>(rg_all), 0.0f);
    for (int t = 0; t < win_tokens; ++t) {
        for (int k = 0; k < n_used; ++k) {
            const int id = prob.h_ids[static_cast<std::size_t>(t * n_used + k)];
            const int p = exp_off[static_cast<std::size_t>(id)] + exp_cnt[static_cast<std::size_t>(id)]++;
            row_tok[static_cast<std::size_t>(p)] = t;
            row_w[static_cast<std::size_t>(p)] = prob.h_wts[static_cast<std::size_t>(t * n_used + k)];
        }
    }

    std::vector<SimEntry> cached_entries;
    std::vector<SimEntry> cold_entries;
    for (int e = 0; e < n_expert; ++e) {
        if (counts[static_cast<std::size_t>(e)] <= 0) continue;
        if (prob.is_cached[static_cast<std::size_t>(e)]) cached_entries.push_back({e, counts[static_cast<std::size_t>(e)]});
        else cold_entries.push_back({e, counts[static_cast<std::size_t>(e)]});
    }

    const std::size_t g_sz = static_cast<std::size_t>(n_ff) * n_embd;
    const std::size_t d_sz = static_cast<std::size_t>(n_embd) * n_ff;

    auto run_cached = [&](std::vector<float>& fo) {
        const auto sbs = plan_sim_subbatches(cached_entries, rr_cap);
        std::vector<float> dx(static_cast<std::size_t>(rr_cap) * n_embd, 0.0f);
        for (const SubbatchSpec& sb : sbs) {
            int row = 0;
            for (const SliceSpec& sl : sb.slices) {
                const int e = sl.expert_id;
                const int eoff = exp_off[static_cast<std::size_t>(e)] + sl.row_offset;
                for (int k = 0; k < sl.len; ++k, ++row) {
                    compute_expert_row(prob, prob.w_gate.data() + static_cast<std::size_t>(e) * g_sz,
                                       prob.w_up.data() + static_cast<std::size_t>(e) * g_sz,
                                       prob.w_down.data() + static_cast<std::size_t>(e) * d_sz,
                                       row_tok[static_cast<std::size_t>(eoff + k)],
                                       dx.data() + static_cast<std::size_t>(row) * n_embd);
                }
            }
            run_moe_gather_add_exact(dx, sb, exp_off, row_tok, row_w, win_tokens, n_embd, fo);
        }
    };

    // (A) Monolithic OFF baseline
    std::vector<float> fo_mono = prob.fo_shared;
    run_cached(fo_mono);
    const std::vector<SubbatchSpec> cold_sbs = plan_sim_subbatches(cold_entries, rr_cap);
    {
        std::vector<float> dx(static_cast<std::size_t>(rr_cap) * n_embd, 0.0f);
        for (const SubbatchSpec& sb : cold_sbs) {
            int row = 0;
            for (const SliceSpec& sl : sb.slices) {
                const int e = sl.expert_id;
                const int eoff = exp_off[static_cast<std::size_t>(e)] + sl.row_offset;
                for (int k = 0; k < sl.len; ++k, ++row) {
                    compute_expert_row(prob, prob.w_gate.data() + static_cast<std::size_t>(e) * g_sz,
                                       prob.w_up.data() + static_cast<std::size_t>(e) * g_sz,
                                       prob.w_down.data() + static_cast<std::size_t>(e) * d_sz,
                                       row_tok[static_cast<std::size_t>(eoff + k)],
                                       dx.data() + static_cast<std::size_t>(row) * n_embd);
                }
            }
            run_moe_gather_add_exact(dx, sb, exp_off, row_tok, row_w, win_tokens, n_embd, fo_mono);
        }
    }

    // (B) Exact-Order Async Sub-Batch Ring ON (with real producer thread + segmented dx_!)
    std::vector<float> fo_ring = prob.fo_shared;
    Config cfg = parse_env_config("1");
    cfg.slots = K;
    cfg.first_experts = first_experts;
    cfg.ramp_chunks = ramp_chunks;
    Runtime rt(cfg);
    SimulatedSlotBackend backend(prob, K, per_slot, per_pin);
    auto sched = rt.create_scheduler(backend, K, 4096u);

    const RingPlan plan = rt.plan_layer(cold_sbs, per_slot);
    std::string err;
    check(verify_plan_exactness(cold_sbs, per_slot, plan, &err), err.c_str());

    {
        AsyncRingScheduler::LayerScope scope(*sched);
        const int num_chunks = static_cast<int>(plan.chunks.size());
        std::vector<ScheduledChunk> scheduled;
        scheduled.reserve(static_cast<std::size_t>(num_chunks));
        int next_submit = 0;
        auto fill = [&]() {
            while (next_submit < num_chunks && sched->can_submit()) {
                const RingChunk& ch = plan.chunks[static_cast<std::size_t>(next_submit)];
                scheduled.push_back(sched->submit_chunk(0, next_submit, ch.experts.data(),
                                                        static_cast<int>(ch.experts.size())));
                ++next_submit;
            }
        };

        fill();
        run_cached(fo_ring);

        std::vector<float> dx(static_cast<std::size_t>(rr_cap) * n_embd, -777.0f);
        for (int ci = 0; ci < num_chunks; ++ci) {
            fill();
            const ScheduledChunk sc = scheduled[static_cast<std::size_t>(ci)];
            sched->acquire_for_compute(sc);
            const auto& slot_data = backend.slots[static_cast<std::size_t>(sc.slot)];
            const RingChunk& ch = plan.chunks[static_cast<std::size_t>(ci)];

            for (const RingChunkOp& op : ch.ops) {
                const SubbatchSpec& sb = cold_sbs[static_cast<std::size_t>(op.subbatch_idx)];
                int row = op.dx_row_offset;
                for (int j = op.slice_begin; j < op.slice_end; ++j) {
                    const SliceSpec& sl = sb.slices[static_cast<std::size_t>(j)];
                    const int local_idx = op.local_slot_indices[static_cast<std::size_t>(j - op.slice_begin)];
                    check(slot_data.expert_ids[static_cast<std::size_t>(local_idx)] == sl.expert_id,
                          "staged slot expert matches slice expert_id");
                    const int eoff = exp_off[static_cast<std::size_t>(sl.expert_id)] + sl.row_offset;
                    for (int k = 0; k < sl.len; ++k, ++row) {
                        compute_expert_row(prob, slot_data.gate.data() + static_cast<std::size_t>(local_idx) * g_sz,
                                           slot_data.up.data() + static_cast<std::size_t>(local_idx) * g_sz,
                                           slot_data.down.data() + static_cast<std::size_t>(local_idx) * d_sz,
                                           row_tok[static_cast<std::size_t>(eoff + k)],
                                           dx.data() + static_cast<std::size_t>(row) * n_embd);
                    }
                }
                if (op.emit_gather_add) {
                    run_moe_gather_add_exact(dx, sb, exp_off, row_tok, row_w, win_tokens, n_embd, fo_ring);
                }
            }
            sched->release_after_compute(sc.slot);
            fill();
        }
        scope.commit();
        rt.telemetry().record_transfer_metrics(sched->drain_pending_metrics());
    }
    sched->shutdown();

    check(std::memcmp(fo_mono.data(), fo_ring.data(), fo_mono.size() * sizeof(float)) == 0,
          "Exact-Order Async Ring must be 0-ULP bit-for-bit identical to monolithic OFF!");

    // (C) Sensitivity check: confirm that naive ascending-ID chunking DOES alter FP32 bits!
    if (check_unordered_drifts && cold_entries.size() > static_cast<std::size_t>(per_slot)) {
        std::vector<float> fo_naive = prob.fo_shared;
        run_cached(fo_naive);
        std::vector<float> dx(static_cast<std::size_t>(rr_cap) * n_embd, 0.0f);
        for (std::size_t at = 0; at < cold_entries.size(); at += static_cast<std::size_t>(per_slot)) {
            const std::size_t end = std::min(cold_entries.size(), at + static_cast<std::size_t>(per_slot));
            std::vector<SimEntry> chunk_e(cold_entries.begin() + static_cast<std::ptrdiff_t>(at),
                                          cold_entries.begin() + static_cast<std::ptrdiff_t>(end));
            for (const SubbatchSpec& sb : plan_sim_subbatches(chunk_e, rr_cap)) {
                int row = 0;
                for (const SliceSpec& sl : sb.slices) {
                    const int e = sl.expert_id;
                    const int eoff = exp_off[static_cast<std::size_t>(e)] + sl.row_offset;
                    for (int k = 0; k < sl.len; ++k, ++row) {
                        compute_expert_row(prob, prob.w_gate.data() + static_cast<std::size_t>(e) * g_sz,
                                           prob.w_up.data() + static_cast<std::size_t>(e) * g_sz,
                                           prob.w_down.data() + static_cast<std::size_t>(e) * d_sz,
                                           row_tok[static_cast<std::size_t>(eoff + k)],
                                           dx.data() + static_cast<std::size_t>(row) * n_embd);
                    }
                }
                run_moe_gather_add_exact(dx, sb, exp_off, row_tok, row_w, win_tokens, n_embd, fo_naive);
            }
        }
        check(std::memcmp(fo_mono.data(), fo_naive.data(), fo_mono.size() * sizeof(float)) != 0,
              "sensitivity check: naive chunking must drift in FP32 to prove exactness test is non-trivial");
    }
}

void test_bit_exact_fp32_reduction_parity() {
    // 1. Realistic Zipf + heavy sliced + oversized tail (K=3, per_slot=11, per_pin=11)
    verify_bit_exact_case(/*win_tokens=*/256, /*n_expert=*/64, /*n_used=*/8, /*n_embd=*/16, /*n_ff=*/12,
                          /*rr_cap=*/160, /*K=*/3, /*per_slot=*/11, /*per_pin=*/11, /*first_experts=*/5,
                          /*ramp_chunks=*/2, /*seed=*/101u, /*force_heavy_and_tail=*/true,
                          /*check_unordered_drifts=*/true);

    // 2. Multi-sub-transfer per ring slot (per_slot=15 > per_pin=4 -> ping-pong within a single slot!)
    verify_bit_exact_case(/*win_tokens=*/192, /*n_expert=*/64, /*n_used=*/8, /*n_embd=*/16, /*n_ff=*/12,
                          /*rr_cap=*/256, /*K=*/3, /*per_slot=*/15, /*per_pin=*/4, /*first_experts=*/7,
                          /*ramp_chunks=*/2, /*seed=*/202u, /*force_heavy_and_tail=*/true,
                          /*check_unordered_drifts=*/true);

    // 3. Extreme tight-ring segmentation (K=2, per_slot=3, almost every subbatch segmented!)
    verify_bit_exact_case(/*win_tokens=*/128, /*n_expert=*/48, /*n_used=*/6, /*n_embd=*/12, /*n_ff=*/8,
                          /*rr_cap=*/192, /*K=*/2, /*per_slot=*/3, /*per_pin=*/2, /*first_experts=*/2,
                          /*ramp_chunks=*/1, /*seed=*/303u, /*force_heavy_and_tail=*/true,
                          /*check_unordered_drifts=*/false);

    // 4. Extreme per_slot=1, K=4 stress
    verify_bit_exact_case(/*win_tokens=*/96, /*n_expert=*/32, /*n_used=*/4, /*n_embd=*/8, /*n_ff=*/8,
                          /*rr_cap=*/128, /*K=*/4, /*per_slot=*/1, /*per_pin=*/1, /*first_experts=*/1,
                          /*ramp_chunks=*/0, /*seed=*/404u, /*force_heavy_and_tail=*/true,
                          /*check_unordered_drifts=*/false);

    // 5. All cold experts empty (100% cached hits)
    verify_bit_exact_case(/*win_tokens=*/64, /*n_expert=*/16, /*n_used=*/4, /*n_embd=*/8, /*n_ff=*/8,
                          /*rr_cap=*/64, /*K=*/3, /*per_slot=*/8, /*per_pin=*/8, /*first_experts=*/4,
                          /*ramp_chunks=*/2, /*seed=*/505u, /*force_heavy_and_tail=*/false,
                          /*check_unordered_drifts=*/false);
    ++g_passed;
}

void test_multithreaded_lifecycle_and_fault_injection() {
    struct StrictLifecycleBackend final : ITransferBackend {
        int K = 3;
        std::uint64_t fail_on_job = 0;
        std::atomic<int> starts{0};
        std::atomic<int> transfers{0};
        std::atomic<int> ev_free_waits{0};
        std::atomic<bool> slot_busy_by_consumer[kMaxRingSlots] = {};
        std::atomic<bool> slot_ready[kMaxRingSlots] = {};
        std::atomic<bool> slot_seen_free[kMaxRingSlots] = {};
        std::thread::id worker_tid{};

        void on_worker_start() override {
            worker_tid = std::this_thread::get_id();
            starts.fetch_add(1, std::memory_order_relaxed);
        }
        TransferMetrics execute_transfer(const TransferJob& job) override {
            check(std::this_thread::get_id() == worker_tid, "worker thread identity");
            check(job.experts != nullptr && job.expert_count > 0, "valid job payload");
            // Touch payload bytes to expose any use-after-free under ASan/TSan!
            volatile std::int32_t sink = 0;
            for (int i = 0; i < job.expert_count; ++i) sink = sink + job.experts[i];
            (void) sink;

            if (job.wait_slot_free) {
                check(slot_seen_free[job.slot].load(std::memory_order_acquire),
                      "wait_slot_free requires prior consumer record_free");
            }
            if (job.wait_ev_free) ev_free_waits.fetch_add(1, std::memory_order_relaxed);
            check(!slot_busy_by_consumer[job.slot].load(std::memory_order_acquire),
                  "no slot overwrite while consumer holds slot");

            if (fail_on_job != 0 && job.job_id == fail_on_job) {
                throw std::runtime_error("simulated CUDA transfer error");
            }
            if ((job.job_id & 3u) == 0u) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            slot_ready[job.slot].store(true, std::memory_order_release);
            transfers.fetch_add(1, std::memory_order_relaxed);
            TransferMetrics m{};
            m.htod_bytes = static_cast<std::int64_t>(job.expert_count) * 2301952LL;
            m.htod_count = 2;
            m.host_copy_ms = 0.25;
            m.stage_wait_ms = 0.05;
            m.wddm_kicks = 1;
            return m;
        }
        void on_consumer_wait_ready(int slot) override {
            check(slot_ready[slot].exchange(false, std::memory_order_acq_rel),
                  "consumer wait_ready saw completed producer ready");
            slot_busy_by_consumer[slot].store(true, std::memory_order_release);
        }
        bool on_consumer_record_free(int slot, bool wddm_kick) override {
            slot_busy_by_consumer[slot].store(false, std::memory_order_release);
            slot_seen_free[slot].store(true, std::memory_order_release);
            return wddm_kick;
        }
    };

    // (1) Multi-layer 40-layer x 9-chunk stress + interleaved reset_after_non_ring()
    {
        Config cfg = parse_env_config("1,slots=3,wddm_kick=1,trace=1");
        Runtime rt(cfg);
        StrictLifecycleBackend backend;
        auto sched = rt.create_scheduler(backend, 3, 64u << 20);

        for (int il = 0; il < 40; ++il) {
            if (il == 20) {
                sched->reset_after_non_ring();
            }
            std::vector<std::vector<std::int32_t>> chunks(9);
            for (int c = 0; c < 9; ++c) {
                chunks[static_cast<std::size_t>(c)] = {c * 10 + 1, c * 10 + 2, c * 10 + 3};
            }
            AsyncRingScheduler::LayerScope scope(*sched);
            std::vector<ScheduledChunk> scs;
            int next = 0;
            auto fill = [&]() {
                while (next < 9 && sched->can_submit()) {
                    const auto& ch = chunks[static_cast<std::size_t>(next)];
                    scs.push_back(sched->submit_chunk(il, next, ch.data(), static_cast<int>(ch.size())));
                    ++next;
                }
            };
            fill();
            for (int ci = 0; ci < 9; ++ci) {
                fill();
                sched->acquire_for_compute(scs[static_cast<std::size_t>(ci)]);
                sched->release_after_compute(scs[static_cast<std::size_t>(ci)].slot);
                fill();
            }
            scope.commit();
            rt.telemetry().record_transfer_metrics(sched->drain_pending_metrics());
        }
        sched->shutdown();

        check(backend.starts.load() == 1, "exactly one persistent worker thread started for whole window");
        check(backend.transfers.load() == 360, "all 40 * 9 = 360 chunks transferred");
        check(backend.ev_free_waits.load() == 1, "reset_after_non_ring triggers exactly one ev_free wait");
        const TelemetrySnapshot s = rt.telemetry().snapshot();
        check(s.htod_count == 720, "htod_count = 360 * 2");
        check(s.wddm_kicks == 720, "wddm_kicks = 360 producer + 360 consumer");
        check(s.max_in_flight == 3, "bounded max_in_flight == K");

        char buf[512];
        const int n = TelemetryTracker::format_summary(s, buf, sizeof(buf));
        check(n > 40 && std::strstr(buf, "moe-turbo: agg-async-ring:") != nullptr &&
                  std::strstr(buf, "kicks=720") != nullptr && std::strstr(buf, "max_q=3") != nullptr,
              "telemetry summary format check");
    }

    // (2) Producer error propagation + RAII LayerScope unwind safety
    {
        Config cfg = parse_env_config("1,slots=3");
        Runtime rt(cfg);
        StrictLifecycleBackend backend;
        backend.fail_on_job = 4;
        auto sched = rt.create_scheduler(backend, 3, 64u << 20);

        bool caught = false;
        try {
            std::vector<std::vector<std::int32_t>> chunks(8, std::vector<std::int32_t>{1, 2, 3, 4});
            AsyncRingScheduler::LayerScope scope(*sched);
            std::vector<ScheduledChunk> scs;
            int next = 0;
            auto fill = [&]() {
                while (next < 8 && sched->can_submit()) {
                    const auto& ch = chunks[static_cast<std::size_t>(next)];
                    scs.push_back(sched->submit_chunk(0, next, ch.data(), static_cast<int>(ch.size())));
                    ++next;
                }
            };
            fill();
            for (int ci = 0; ci < 8; ++ci) {
                fill();
                sched->acquire_for_compute(scs[static_cast<std::size_t>(ci)]);
                sched->release_after_compute(scs[static_cast<std::size_t>(ci)].slot);
                fill();
            }
            scope.commit();
        } catch (const std::runtime_error& ex) {
            caught = (std::strstr(ex.what(), "simulated CUDA transfer error") != nullptr);
        }
        check(caught, "producer exception must propagate cleanly to consumer");
        sched->shutdown();
    }

    // (3) Consumer exception mid-layer: LayerScope must drain worker BEFORE local chunk vectors unwind!
    {
        Config cfg = parse_env_config("1,slots=3");
        Runtime rt(cfg);
        StrictLifecycleBackend backend;
        auto sched = rt.create_scheduler(backend, 3, 64u << 20);

        bool caught = false;
        try {
            std::vector<std::vector<std::int32_t>> chunks(6, std::vector<std::int32_t>{11, 22, 33, 44});
            AsyncRingScheduler::LayerScope scope(*sched);
            std::vector<ScheduledChunk> scs;
            for (int c = 0; c < 3; ++c) {
                scs.push_back(sched->submit_chunk(0, c, chunks[static_cast<std::size_t>(c)].data(), 4));
            }
            sched->acquire_for_compute(scs[0]);
            throw std::runtime_error("simulated consumer kernel launch error");
        } catch (const std::runtime_error& ex) {
            caught = (std::strstr(ex.what(), "simulated consumer kernel launch error") != nullptr);
        }
        check(caught, "consumer exception caught after LayerScope drained worker");
        sched->shutdown();
    }
    ++g_passed;
}

}  // namespace

int main() {
    test_env_config_parser();
    test_eligibility_gate_and_vram_cap();
    test_exact_chunk_planner_invariants();
    test_bit_exact_fp32_reduction_parity();
    test_multithreaded_lifecycle_and_fault_injection();
    std::printf("ALL %d AGGREGATE TRANSFER CONTRACT SUITES PASSED\n", g_passed);
    return 0;
}
