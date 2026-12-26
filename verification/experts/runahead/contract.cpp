// Portable offline contract, safety, conservation, predictor, circuit-breaker,
// and multi-threaded concurrency tests for inference/experts/runahead/**.
#include "inference/experts/runahead/runtime.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace moe_turbo::runahead;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

struct RecordedTouch {
    const uint8_t* addr = nullptr;
    HintLevel hint = HintLevel::t2;
};

struct RecordingSink {
    mutable std::vector<RecordedTouch> touches;

    void prefetch(const uint8_t* ptr, HintLevel hint) const noexcept {
        touches.push_back({ptr, hint});
    }
};

struct AtomicCountSink {
    mutable std::atomic<uint64_t> count{0};
    const uint8_t* min_valid = nullptr;
    const uint8_t* max_valid = nullptr;
    mutable std::atomic<bool> oob{false};

    void prefetch(const uint8_t* ptr, HintLevel) const noexcept {
        if (!ptr || ptr < min_valid || ptr >= max_valid) {
            oob.store(true, std::memory_order_relaxed);
            return;
        }
        count.fetch_add(1, std::memory_order_relaxed);
    }
};

void test_env_parser() {
    // Default OFF.
    {
        const Config c = parse_config(nullptr);
        check(c.valid && !c.active() && c.mode == Mode::off, "null env must default OFF");
    }
    for (const char* off_val : {"", "0", "off", "OFF", "false", "mode=off"}) {
        const Config c = parse_config(off_val);
        check(c.valid && !c.active(), "explicit off must disable");
    }
    // Modes.
    {
        const Config c1 = parse_config("1");
        check(c1.valid && c1.active() && c1.next_enabled() && c1.same_enabled(), "1 must enable both");
        const Config c2 = parse_config("next");
        check(c2.valid && c2.next_enabled() && !c2.same_enabled(), "next must enable next only");
        const Config c3 = parse_config("same");
        check(c3.valid && !c3.next_enabled() && c3.same_enabled(), "same must enable same only");
    }
    // Rich key-value overrides.
    {
        const Config c = parse_config(
            "1,k=6,budget_kib=6144,expert_kib=1536,chunk_bytes=2048,readers=8,min_conf=3,"
            "hint=t1,same_hint=t0,down=1,pinned_only=1,p_priority=0,same_gu_kib=12,"
            "same_wave_kib=256,same_down_kib=16,min_hit=30,window=64,bad_windows=3,"
            "cooldown=120,probe=24,trace=1");
        check(c.valid && c.active() && c.mode == Mode::both, "kv override active");
        check(c.max_candidates == 6, "k=6");
        check(c.layer_budget_bytes == 6144u * 1024u, "budget_kib");
        check(c.expert_budget_bytes == 1536u * 1024u, "expert_kib");
        check(c.chunk_bytes == 2048u, "chunk_bytes");
        check(c.max_readers == 8, "readers");
        check(c.min_confidence == 3, "min_conf");
        check(c.next_hint == HintLevel::t1, "hint=t1");
        check(c.same_hint == HintLevel::t0, "same_hint=t0");
        check(c.include_down && c.pinned_only && !c.p_core_priority && c.trace, "bool flags");
        check(c.same_gu_budget_bytes == 12u * 1024u, "same_gu_kib");
        check(c.same_down_wave_bytes == 256u * 1024u, "same_wave_kib");
        check(c.same_down_next_bytes == 16u * 1024u, "same_down_kib");
        check(c.breaker_min_hit_pct == 30 && c.breaker_window == 64 && c.breaker_max_bad_windows == 3, "breaker");
        check(c.breaker_cooldown_layers == 120 && c.breaker_probe_candidates == 24, "cooldown/probe");
    }
    // Fail-closed malformed values.
    for (const char* bad : {"2", "bogus", "k=0", "k=9", "budget_kib=16", "budget_kib=99999",
                            "chunk_bytes=100", "readers=0", "readers=64", "hint=l9",
                            "min_hit=101", "window=2", "unknown_key=1", "k=", "=1"}) {
        const Config c = parse_config(bad);
        check(!c.valid && !c.active(), "malformed config must fail closed");
    }
    // RAII override isolation.
    {
        const bool baseline = cold_runahead_enabled();
        Config custom = parse_config("1,k=5");
        {
            ScopedConfigOverride guard(custom);
            check(cold_runahead_enabled() && active_config().max_candidates == 5, "scoped override active");
        }
        check(cold_runahead_enabled() == baseline, "scoped override restored");
    }
}

void test_physical_mapping_and_safety_bounds() {
    // Allocate a valid mapped region and an outside unmapped-to-views buffer.
    std::vector<uint8_t> mapped_file(512 * 1024, 0xA5);
    std::vector<uint8_t> pinned_slab(512 * 1024, 0x5A);
    std::vector<uint8_t> stray_buf(64 * 1024, 0xFF);
    const MappedRange views[1] = {{mapped_file.data(), mapped_file.size()}};

    // Track expert ownership table to prove runahead never mutates hot/cold status.
    std::array<bool, 16> is_hot{};
    is_hot[0] = true;   // Hot in VRAM -> must NEVER prefetch.
    const auto hot_before = is_hot;

    struct TestResolver {
        const std::array<bool, 16>* hot;
        const uint8_t* mapped;
        const uint8_t* pinned;
        const uint8_t* stray;
        std::size_t mapped_sz;

        BackingView resolve(int layer, int e) const noexcept {
            BackingView v{};
            if (layer != 1 || e < 0 || e >= 16) return v;
            if ((*hot)[static_cast<std::size_t>(e)]) return v;  // hot
            v.cold = true;
            switch (e) {
                case 1:  // T-MAC LUT -> must reject raw matrix prefetch.
                    v.tmac_lut = true;
                    v.physically_mapped = true;
                    v.pinned = true;
                    v.gate = pinned;
                    v.gate_bytes = 4096;
                    v.up = pinned + 4096;
                    v.up_bytes = 4096;
                    break;
                case 2:  // Dropped / not physically mapped -> must reject.
                    v.physically_mapped = false;
                    v.gate = mapped;
                    v.gate_bytes = 4096;
                    v.up = mapped + 4096;
                    v.up_bytes = 4096;
                    break;
                case 3:  // Mmap-backed but pointer outside views[] -> must reject.
                    v.physically_mapped = true;
                    v.pinned = false;
                    v.gate = stray;
                    v.gate_bytes = 4096;
                    v.up = stray + 4096;
                    v.up_bytes = 4096;
                    break;
                case 4:  // Mmap-backed straddling end of views[] -> must reject.
                    v.physically_mapped = true;
                    v.pinned = false;
                    v.gate = mapped + mapped_sz - 2048;
                    v.gate_bytes = 4096;
                    v.up = mapped;
                    v.up_bytes = 4096;
                    break;
                case 5:  // Valid contiguous pinned mirror (odd non-64B-aligned size 6723).
                    v.physically_mapped = true;
                    v.pinned = true;
                    v.gate = pinned + 8192;
                    v.gate_bytes = 6723;
                    v.up = v.gate + v.gate_bytes;
                    v.up_bytes = 6723;
                    v.down = v.up + v.up_bytes;
                    v.down_bytes = 4205;
                    break;
                case 6:  // Valid mmap-backed separate gate/up inside views[].
                    v.physically_mapped = true;
                    v.pinned = false;
                    v.gate = mapped + 16384;
                    v.gate_bytes = 8192;
                    v.up = mapped + 65536;
                    v.up_bytes = 8192;
                    v.down = mapped + 131072;
                    v.down_bytes = 8192;
                    break;
                default:
                    break;
            }
            return v;
        }
    };

    const TestResolver resolver{&is_hot, mapped_file.data(), pinned_slab.data(), stray_buf.data(), mapped_file.size()};
    std::array<RankedCandidate, kMaxRanked> ranked{};
    ranked[0] = {0, 900, 5};  // hot
    ranked[1] = {1, 850, 5};  // tmac
    ranked[2] = {2, 800, 5};  // dropped
    ranked[3] = {3, 750, 5};  // outside views
    ranked[4] = {4, 700, 5};  // straddling end
    ranked[5] = {5, 650, 5};  // valid pinned contiguous
    ranked[6] = {5, 640, 5};  // duplicate id -> dedup
    ranked[7] = {6, 600, 5};  // valid mmap separate

    Config cfg = parse_config("1,k=4,budget_kib=256,expert_kib=64,down=1,hint=t2");
    BreakerBudget b{true, false, 4, cfg.layer_budget_bytes, cfg.expert_budget_bytes};
    PlanValidator validator;
    Stats st{};
    Plan plan{};
    validator.build(1, 40, 1u, ranked, 8, cfg, b, resolver, views, 1, st, plan);

    check(is_hot == hot_before, "validator must never mutate hot/cold ownership");
    check(st.skipped_hot == 1, "expected 1 hot expert rejected");
    check(st.skipped_invalid == 4, "expected 4 invalid/unmapped/tmac experts rejected");
    check(st.skipped_dedup == 1, "expected 1 duplicate candidate rejected");
    check(plan.n_candidates == 2, "expected exactly 2 valid cold candidates (5 and 6)");
    check(plan.candidates[0] == 5 && plan.candidates[1] == 6, "wrong accepted candidates");
    // Candidate 5 coalesced gate|up|down into 1 contiguous segment; candidate 6 has 3 separate segments.
    check(plan.n_segments == 4, "expected coalesced segment count = 4");

    // Execute the plan through RunaheadChannel with RecordingSink and verify every single address.
    RunaheadChannel ch;
    check(ch.publish(plan), "channel publish failed");
    RecordingSink sink;
    uint64_t gen = 0;
    const uint64_t issued_bytes = ch.worker_help(gen, false, sink, []() noexcept { return false; });
    check(issued_bytes == plan.total_planned_bytes, "issued bytes must match exact planned bytes");
    check(!sink.touches.empty(), "must issue prefetch hints");

    std::unordered_set<uintptr_t> seen_addrs;
    for (const auto& t : sink.touches) {
        check(t.hint == HintLevel::t2, "expected LLC t2 hint");
        const uintptr_t p = reinterpret_cast<uintptr_t>(t.addr);
        check(seen_addrs.insert(p).second, "duplicate cache line prefetched");
        // Must NOT touch stray buffer or hot region; must lie strictly within valid segment bounds.
        bool inside_seg = false;
        for (uint8_t s = 0; s < plan.n_segments; ++s) {
            const Segment& seg = plan.segments[s];
            const uintptr_t sb = reinterpret_cast<uintptr_t>(seg.base);
            if (p >= sb && p < sb + seg.bytes) {
                inside_seg = true;
                break;
            }
        }
        check(inside_seg, "prefetched address outside validated segment bounds");
        const uintptr_t sb_stray = reinterpret_cast<uintptr_t>(stray_buf.data());
        check(p < sb_stray || p >= sb_stray + stray_buf.size(), "touched stray unmapped buffer");
    }

    // Re-running validator in same step epoch must deduplicate candidates 5 and 6.
    Plan plan2{};
    validator.build(1, 40, 1u, ranked, 8, cfg, b, resolver, views, 1, st, plan2);
    check(plan2.empty(), "same-step re-plan must deduplicate");
    check(st.skipped_dedup >= 3, "same-step dedup counter must increment");

    // With pinned_only=1, mmap-backed candidate 6 must be rejected.
    Config cfg_pin = parse_config("1,k=4,budget_kib=256,expert_kib=64,pinned_only=1");
    Plan plan3{};
    Stats st_pin{};
    validator.reset();
    validator.build(1, 40, 2u, ranked, 8, cfg_pin, b, resolver, views, 1, st_pin, plan3);
    check(plan3.n_candidates == 1 && plan3.candidates[0] == 5, "pinned_only must accept only pinned candidate 5");
}

void test_predictor_conservation_and_circuit_breaker() {
    // 40-layer x 256-expert pinned backing mock.
    constexpr int kLayers = 40;
    constexpr int kExperts = 256;
    std::vector<uint8_t> slab(256 * 1024, 0);
    struct MockResolver {
        const uint8_t* base;
        std::array<std::array<uint8_t, kExperts>, kLayers>* resident;
        BackingView resolve(int il, int e) const noexcept {
            BackingView v{};
            if (il < 0 || il >= kLayers || e < 0 || e >= kExperts) return v;
            if ((*resident)[static_cast<std::size_t>(il)][static_cast<std::size_t>(e)]) return v;
            v.cold = true;
            v.pinned = true;
            v.physically_mapped = true;
            v.gate = base + static_cast<std::size_t>(e & 15) * 8192u;
            v.gate_bytes = 4096u;
            v.up = v.gate + 4096u;
            v.up_bytes = 4096u;
            v.down = v.up + 4096u;
            v.down_bytes = 4096u;
            return v;
        }
    };

    std::array<std::array<uint8_t, kExperts>, kLayers> resident{};
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < 180; ++e) resident[static_cast<std::size_t>(l)][static_cast<std::size_t>(e)] = 1;
    }
    const auto resident_snapshot = resident;
    const MockResolver resolver{slab.data(), &resident};

    // Regime 1: Realistic persistent cold topic experts + cross-layer correlation (DFlash2 8-window).
    {
        Config cfg = parse_config("1,k=4,budget_kib=256,expert_kib=64,min_hit=25,window=32,cooldown=20,probe=8");
        ColdRunaheadRuntime rt(cfg);
        std::mt19937 rng(20261226);

        for (int step = 0; step < 30; ++step) {
            for (int l = 0; l < kLayers; ++l) {
                // Skip layer 17 on step 15 (simulates 100% VRAM hit layer -> tests skipped-layer waste flush).
                if (step == 15 && l == 17) continue;
                int32_t cold_ids[64];
                int n = 0;
                // 4 persistent cold experts per layer with multiplicity 2..4 across the 8-token window.
                for (int c = 0; c < 4; ++c) {
                    const int id = 180 + ((l * 7 + c * 3) % 40);
                    const int uses = 2 + static_cast<int>(rng() % 3);
                    for (int u = 0; u < uses && n < 64; ++u) cold_ids[n++] = id;
                }
                // Plus 4 noisy one-off cold misses.
                for (int r = 0; r < 4 && n < 64; ++r) {
                    cold_ids[n++] = 220 + static_cast<int>(rng() % 36);
                }
                Plan plan{};
                rt.observe_and_plan(l, kLayers, cold_ids, n, resolver, nullptr, 0, plan);
                rt.record_publish_result(plan, !plan.empty());
                const Stats& s = rt.stats();
                check(s.issued == s.hit + s.waste + s.pending, "conservation violated mid-step");
            }
            rt.flush_pending_as_waste();
            const Stats& s = rt.stats();
            check(s.pending == 0 && s.issued == s.hit + s.waste, "conservation violated at step boundary");
        }
        const Stats& s = rt.stats();
        check(resident == resident_snapshot, "residency table mutated");
        check(s.issued > 2000, "expected substantial multi-candidate issues");
        check(s.hit_rate() > 0.85, "expected high hit rate on persistent multi-row cold workload");
        check(s.breaker_trips == 0 && s.breaker_state == BreakerState::closed, "breaker must stay closed on high hit");
    }

    // Regime 2: Adversarial uniform random routing -> breaker trips, suppresses waste, then recovers when locality returns.
    {
        Config cfg = parse_config("1,k=4,budget_kib=256,expert_kib=64,min_conf=1,min_hit=30,window=16,bad_windows=2,cooldown=12,probe=8");
        ColdRunaheadRuntime rt(cfg);
        std::mt19937 rng(777);

        // Phase A: Pure uniform random misses across 76 cold experts -> hit rate ~5-8% -> MUST trip breaker.
        for (int step = 0; step < 12; ++step) {
            for (int l = 0; l < kLayers; ++l) {
                int32_t cold_ids[8];
                for (int r = 0; r < 8; ++r) cold_ids[r] = 180 + static_cast<int>(rng() % 76);
                Plan plan{};
                rt.observe_and_plan(l, kLayers, cold_ids, 8, resolver, nullptr, 0, plan);
                rt.record_publish_result(plan, !plan.empty());
            }
            rt.flush_pending_as_waste();
        }
        const Stats mid = rt.stats();
        check(mid.issued == mid.hit + mid.waste && mid.pending == 0, "phase A conservation");
        check(mid.breaker_trips >= 1, "breaker must trip on uniform random misses");
        check(mid.plans_skipped_breaker > 0, "breaker must actively suppress plans while open");

        // Phase B: Strong locality returns -> breaker must probe and recover back to Closed.
        for (int step = 0; step < 20; ++step) {
            for (int l = 0; l < kLayers; ++l) {
                int32_t cold_ids[16];
                int n = 0;
                for (int c = 0; c < 4; ++c) {
                    const int id = 184 + ((l * 5 + c) % 32);
                    cold_ids[n++] = id;
                    cold_ids[n++] = id;
                }
                Plan plan{};
                rt.observe_and_plan(l, kLayers, cold_ids, n, resolver, nullptr, 0, plan);
                rt.record_publish_result(plan, !plan.empty());
            }
            rt.flush_pending_as_waste();
        }
        const Stats fin = rt.stats();
        check(fin.issued == fin.hit + fin.waste && fin.pending == 0, "phase B conservation");
        check(fin.breaker_probes >= 1, "breaker must execute half-open recovery probes");
        check(fin.breaker_recoveries >= 1, "breaker must recover to closed once locality returns");
        check(fin.breaker_state == BreakerState::closed, "breaker should end closed after stable locality");
    }
}

void test_same_layer_bounds_and_disjointness() {
    struct FakeJob {
        const uint8_t* gate = nullptr;
        const uint8_t* up = nullptr;
        const uint8_t* down = nullptr;
        const uint8_t* tmac_gate = nullptr;
        const uint8_t* tmac_up = nullptr;
        const uint8_t* tmac_down = nullptr;
    };
    constexpr int n_embd = 2048;
    constexpr int n_ff = 512;
    constexpr std::size_t gu_row = 1152;   // Q4_K (2048/256 * 144)
    constexpr std::size_t d_row = 420;     // Q6_K (512/256 * 210)
    constexpr std::size_t gu_bytes = n_ff * gu_row;
    constexpr std::size_t d_bytes = n_embd * d_row;

    std::vector<std::vector<uint8_t>> gbuf(6, std::vector<uint8_t>(gu_bytes, 1));
    std::vector<std::vector<uint8_t>> ubuf(6, std::vector<uint8_t>(gu_bytes, 2));
    std::vector<std::vector<uint8_t>> dbuf(6, std::vector<uint8_t>(d_bytes, 3));
    std::vector<FakeJob> jobs(6);
    for (int i = 0; i < 6; ++i) {
        jobs[static_cast<std::size_t>(i)] = {gbuf[i].data(), ubuf[i].data(), dbuf[i].data(), nullptr, nullptr, nullptr};
    }
    // Mark expert 1 as late and expert 2 as T-MAC down.
    uint8_t tmac_dummy = 0;
    jobs[2].tmac_down = &tmac_dummy;
    const uint8_t late[6] = {0, 1, 0, 0, 0, 0};
    const int byp[6] = {0, 1, 2, 3, 4, 5};
    const int runp[7] = {0, 1, 2, 3, 4, 5, 6};

    // 1. Test GU-to-Down wave-0 disjoint partitioning across gu_tasks = 16.
    RecordingSink wave_sink;
    constexpr int gu_tasks = 16;
    uint64_t wave_total = 0;
    for (int t = 0; t < gu_tasks; ++t) {
        wave_total += SameLayerHider::warm_gu_to_down_wave(
            jobs.data(), byp, runp, 6, late, n_embd, d_row, 16, 16, t, gu_tasks, 131072u, HintLevel::t1, wave_sink);
    }
    check(wave_total > 0, "wave-0 warm-up must issue bytes");
    std::unordered_set<uintptr_t> wave_addrs;
    for (const auto& touch : wave_sink.touches) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(touch.addr);
        check(wave_addrs.insert(p).second, "wave-0 partition must have zero duplicate cache lines");
        // Must NEVER touch late expert 1 or T-MAC expert 2.
        const uintptr_t d1 = reinterpret_cast<uintptr_t>(dbuf[1].data());
        const uintptr_t d2 = reinterpret_cast<uintptr_t>(dbuf[2].data());
        check(p < d1 || p >= d1 + d_bytes, "wave-0 touched late expert");
        check(p < d2 || p >= d2 + d_bytes, "wave-0 touched T-MAC down expert");
        // Must lie strictly inside expert 0 or expert 3's wave-0 [0, 256 * d_row).
        const std::size_t wave_lim = 256u * d_row;
        const uintptr_t d0 = reinterpret_cast<uintptr_t>(dbuf[0].data());
        const uintptr_t d3 = reinterpret_cast<uintptr_t>(dbuf[3].data());
        const bool in0 = (p >= d0 && p < d0 + wave_lim);
        const bool in3 = (p >= d3 && p < d3 + wave_lim);
        check(in0 || in3, "wave-0 touched outside eligible experts' wave-0 range");
    }

    // 2. Test down paced 4-row tile prefetching respects bounds and budget.
    RecordingSink down_sink;
    uint32_t rem = 8192u;
    uint64_t paced = 0;
    for (int r = 16; r < 32; r += 4) {
        paced += SameLayerHider::warm_down_next_tile(dbuf[0].data(), r, 4, d_row, rem, HintLevel::t1, down_sink);
    }
    check(paced == 16u * d_row, "paced down tile must cover exact 16 * 420 = 6720 bytes");
    const uintptr_t d0_lo = reinterpret_cast<uintptr_t>(dbuf[0].data()) + 16u * d_row;
    const uintptr_t d0_hi = reinterpret_cast<uintptr_t>(dbuf[0].data()) + 32u * d_row;
    for (const auto& touch : down_sink.touches) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(touch.addr);
        check(p >= d0_lo && p < d0_hi, "down paced tile out of stripe bounds");
    }

    // 3. Test GU up jump & next expert bounds (including tiny budget < 64).
    RecordingSink gu_sink;
    const uint64_t up_b = SameLayerHider::warm_gu_up_jump(jobs[0], 32, 32, gu_row, 8192u, HintLevel::t1, gu_sink);
    const uint64_t nxt_b = SameLayerHider::warm_gu_next_expert(jobs[3], 32, 32, gu_row, gu_row, 32u, HintLevel::t1, gu_sink);
    check(up_b == 4096u && nxt_b == 32u, "GU jump/next byte counts");
    for (const auto& touch : gu_sink.touches) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(touch.addr);
        const uintptr_t u0_lo = reinterpret_cast<uintptr_t>(ubuf[0].data()) + 32u * gu_row;
        const uintptr_t u0_hi = u0_lo + 32u * gu_row;
        const uintptr_t g3_lo = reinterpret_cast<uintptr_t>(gbuf[3].data()) + 32u * gu_row;
        const uintptr_t g3_hi = g3_lo + 32u * gu_row;
        check((p >= u0_lo && p < u0_hi) || (p >= g3_lo && p < g3_hi), "GU hint out of stripe bounds");
    }
}

void test_channel_concurrency_hybrid_and_preemption() {
    // 1. Disjoint multi-threaded chunk execution + rapid publish/cancel/preempt/quiesce stress.
    constexpr std::size_t kBufSize = 2 * 1024 * 1024;
    std::vector<uint8_t> backing(kBufSize, 0xCC);
    RunaheadChannel channel;
    AtomicCountSink sink;
    sink.min_valid = backing.data();
    sink.max_valid = backing.data() + backing.size();

    std::atomic<bool> stop{false};
    std::atomic<uint32_t> fg_posted{0};
    constexpr int kWorkers = 8;
    std::vector<std::thread> workers;
    workers.reserve(kWorkers);

    for (int w = 0; w < kWorkers; ++w) {
        const bool is_eff = (w >= 4);  // 4 P-cores + 4 E-cores.
        workers.emplace_back([&, is_eff] {
            uint64_t last_gen = 0;
            uint32_t seen = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const uint32_t now = fg_posted.load(std::memory_order_acquire);
                if (now != seen) {
                    seen = now;
                    continue;
                }
                if (channel.has_work(last_gen)) {
                    channel.worker_help(last_gen, is_eff, sink, [&]() noexcept {
                        return stop.load(std::memory_order_relaxed) ||
                               fg_posted.load(std::memory_order_relaxed) != seen;
                    });
                } else {
                    std::this_thread::yield();
                }
            }
        });
    }

    uint64_t total_worker_bytes = 0;
    uint64_t total_preemptions = 0;
    for (int round = 0; round < 160; ++round) {
        Plan plan{};
        plan.target_layer = round % 40;
        plan.chunk_bytes = 4096u;
        plan.max_readers = 6;
        plan.p_core_priority = true;
        plan.hint = HintLevel::t2;
        plan.n_candidates = 2;
        plan.candidates[0] = 10;
        plan.candidates[1] = 20;
        plan.n_segments = 2;
        plan.segments[0] = {backing.data() + static_cast<std::size_t>((round & 7) * 4096), 262144u, 10, 0, 64};
        plan.segments[1] = {backing.data() + 524288u, 262144u, 20, 64, 64};
        plan.total_chunks = 128;
        plan.total_planned_bytes = 524288u;

        channel.publish(plan);
        if ((round % 3) == 0) {
            // Simulate immediate foreground arrival preempting idle-gap runahead.
            std::this_thread::sleep_for(std::chrono::microseconds(15));
            fg_posted.fetch_add(1, std::memory_order_release);
            channel.cancel();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(60));
            channel.cancel();
        }
        total_worker_bytes += channel.drain_bytes_issued();
        total_preemptions += channel.drain_preemptions();
    }

    channel.quiesce();
    stop.store(true, std::memory_order_release);
    for (auto& t : workers) t.join();
    total_worker_bytes += channel.drain_bytes_issued();
    total_preemptions += channel.drain_preemptions();

    check(!sink.oob.load(), "concurrent worker issued out-of-bounds prefetch");
    check(total_worker_bytes > 0 && sink.count.load() > 0, "workers failed to execute runahead chunks");
    (void) total_preemptions;

    // 2. Deterministic single-plan disjointness across multiple threads (every 64B line touched exactly once).
    {
        RunaheadChannel ch2;
        Plan plan{};
        plan.target_layer = 5;
        plan.chunk_bytes = 4096u;
        plan.max_readers = 8;
        plan.p_core_priority = false;
        plan.hint = HintLevel::t2;
        plan.n_candidates = 1;
        plan.candidates[0] = 7;
        plan.n_segments = 1;
        constexpr uint32_t kSegBytes = 1024u * 1024u;
        plan.segments[0] = {backing.data(), kSegBytes, 7, 0, kSegBytes / 4096u};
        plan.total_chunks = static_cast<uint16_t>(kSegBytes / 4096u);
        plan.total_planned_bytes = kSegBytes;
        check(ch2.publish(plan), "publish disjointness test failed");

        constexpr std::size_t kLines = kSegBytes / kCacheLine;
        std::vector<std::atomic<uint8_t>> hits(kLines);
        for (auto& h : hits) h.store(0, std::memory_order_relaxed);
        struct BitmapSink {
            const uint8_t* base;
            std::vector<std::atomic<uint8_t>>* hits;
            std::atomic<bool>* err;
            void prefetch(const uint8_t* p, HintLevel) const noexcept {
                const std::size_t off = static_cast<std::size_t>(p - base);
                if ((off % kCacheLine) != 0 || (off / kCacheLine) >= hits->size()) {
                    err->store(true, std::memory_order_relaxed);
                    return;
                }
                (*hits)[off / kCacheLine].fetch_add(1, std::memory_order_relaxed);
            }
        };
        std::atomic<bool> err{false};
        const BitmapSink b_sink{backing.data(), &hits, &err};
        std::vector<std::thread> team;
        for (int i = 0; i < 6; ++i) {
            team.emplace_back([&] {
                uint64_t g = 0;
                ch2.worker_help(g, false, b_sink, []() noexcept { return false; });
            });
        }
        for (auto& t : team) t.join();
        ch2.quiesce();
        check(!err.load(), "bitmap sink bounds error");
        for (std::size_t i = 0; i < kLines; ++i) {
            check(hits[i].load() == 1u, "each cache line must be prefetched exactly once across workers");
        }
        check(ch2.drain_bytes_issued() == kSegBytes, "exact byte accounting across parallel workers");
    }
}

}  // namespace

int main() {
    test_env_parser();
    test_physical_mapping_and_safety_bounds();
    test_predictor_conservation_and_circuit_breaker();
    test_same_layer_bounds_and_disjointness();
    test_channel_concurrency_hybrid_and_preemption();
    std::puts("cold-runahead contract: all env, safety, conservation, breaker, and concurrency checks passed");
    return 0;
}
