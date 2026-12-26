// Honest offline local benchmark & synthetic Qwen4-35B-A3B DFlash2 8-window trace replay.
//
// NOTE: Results emitted by this binary are strictly LOCAL host CPU offline simulations
// and synthetic trace replays (NOT Windows RTX 4070 Laptop / i9-13900HX measurements).
#include "inference/experts/pipeline.hpp"
#include "inference/experts/runahead/runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace moe_turbo::runahead;

namespace {

struct TraceResult {
    const char* name = "";
    uint64_t total_cold_unique = 0;
    uint64_t legacy_issued = 0;
    uint64_t legacy_hits = 0;
    Stats ra_stats{};
    double ra_plan_ns_per_layer = 0.0;
};

struct SyntheticBacking {
    const uint8_t* base = nullptr;
    const std::array<std::array<uint8_t, 256>, 40>* resident = nullptr;
    BackingView resolve(int il, int e) const noexcept {
        BackingView v{};
        if (il < 0 || il >= 40 || e < 0 || e >= 256) return v;
        if ((*resident)[static_cast<std::size_t>(il)][static_cast<std::size_t>(e)]) return v;
        v.cold = true;
        v.pinned = true;
        v.physically_mapped = true;
        v.gate = base + static_cast<std::size_t>(e & 7) * 65536u;
        v.gate_bytes = 589824u;  // Qwen4 Q4_K gate (512 x 2048)
        v.up = v.gate + v.gate_bytes;
        v.up_bytes = 589824u;    // Qwen4 Q4_K up   (512 x 2048)
        v.down = v.up + v.up_bytes;
        v.down_bytes = 860160u;  // Qwen4 Q6_K down (2048 x 512)
        return v;
    }
};

TraceResult run_regime(const char* name, int resident_per_layer, double topic_prob,
                       bool topic_shift_mid, int steps, const Config& cfg) {
    constexpr int kLayers = 40;
    constexpr int kExperts = 256;
    constexpr int kRows = 8;
    constexpr int kUsed = 8;

    std::array<std::array<uint8_t, kExperts>, kLayers> resident{};
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < resident_per_layer; ++e) {
            resident[static_cast<std::size_t>(l)][static_cast<std::size_t>(e)] = 1;
        }
    }

    // Topic working set per layer: 24 warm experts (some hot, some cold) with cross-layer chains.
    std::mt19937 rng(13900u + static_cast<uint32_t>(resident_per_layer));
    std::vector<uint8_t> dummy_slab(4 * 1024 * 1024, 0);
    const SyntheticBacking resolver{dummy_slab.data(), &resident};

    moe_turbo::ColdHistory legacy;
    int legacy_hint_layer = -1;
    int legacy_hint_expert = -1;

    ColdRunaheadRuntime rt(cfg);
    TraceResult res{};
    res.name = name;

    uint64_t layers_timed = 0;
    double plan_ns_total = 0.0;

    for (int step = 0; step < steps; ++step) {
        const int topic_offset = (topic_shift_mid && step >= steps / 2) ? 24 : 0;
        for (int l = 0; l < kLayers; ++l) {
            int32_t cold_ids[64];
            int n_cold = 0;
            std::array<uint8_t, kExperts> seen_cold{};
            for (int row = 0; row < kRows; ++row) {
                std::array<uint8_t, kExperts> row_used{};
                for (int k = 0; k < kUsed; ++k) {
                    int e = 0;
                    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    if (u < topic_prob) {
                        // Draw from a topic-persistent cluster spanning hot + warm-cold experts.
                        const int base_cold = std::max(0, resident_per_layer - 12);
                        const int pick = static_cast<int>(rng() % 24);
                        e = (base_cold + topic_offset + ((l * 5 + pick) % 48)) % kExperts;
                    } else {
                        e = static_cast<int>(rng() % kExperts);
                    }
                    while (row_used[static_cast<std::size_t>(e)]) e = (e + 1) % kExperts;
                    row_used[static_cast<std::size_t>(e)] = 1;
                    if (!resident[static_cast<std::size_t>(l)][static_cast<std::size_t>(e)]) {
                        cold_ids[n_cold++] = e;
                        seen_cold[static_cast<std::size_t>(e)] = 1;
                    }
                }
            }
            if (n_cold == 0) continue;
            for (int e = 0; e < kExperts; ++e) res.total_cold_unique += seen_cold[static_cast<std::size_t>(e)];

            // Legacy ColdHistory (single bell->e[0] observation, single prediction).
            if (legacy_hint_layer == l && legacy_hint_expert >= 0 &&
                seen_cold[static_cast<std::size_t>(legacy_hint_expert)]) {
                ++res.legacy_hits;
            }
            legacy_hint_layer = -1;
            const int lp = legacy.advance(l, cold_ids[0]);
            if (lp >= 0 && l + 1 < kLayers && !resident[static_cast<std::size_t>(l + 1)][static_cast<std::size_t>(lp)]) {
                ++res.legacy_issued;
                legacy_hint_layer = l + 1;
                legacy_hint_expert = lp;
            }

            // New ColdRunaheadRuntime.
            Plan plan{};
            const auto t0 = std::chrono::steady_clock::now();
            rt.observe_and_plan(l, kLayers, cold_ids, n_cold, resolver, nullptr, 0, plan);
            rt.record_publish_result(plan, !plan.empty());
            const auto t1 = std::chrono::steady_clock::now();
            plan_ns_total += std::chrono::duration<double, std::nano>(t1 - t0).count();
            ++layers_timed;
            if (!plan.empty()) rt.absorb_worker_telemetry(plan.total_planned_bytes, 0);
        }
        rt.flush_pending_as_waste();
    }
    res.ra_stats = rt.stats();
    res.ra_plan_ns_per_layer = layers_timed > 0 ? (plan_ns_total / static_cast<double>(layers_timed)) : 0.0;
    return res;
}

void run_local_control_plane_microbench() {
    // Measure pure local control-plane overhead (publish / cancel / quiesce / parallel
    // worker_help chunk dispatch) on this host CPU. Hardware DRAM/L3 latency hiding
    // for x86 _mm_prefetch(_MM_HINT_T2/_MM_HINT_T1) must be measured on the target
    // Windows i9-13900HX + RTX 4070 Laptop machine.
    constexpr std::size_t kPlanBytes = 4u * 1024u * 1024u;
    std::vector<uint8_t> slab(kPlanBytes, 0x2A);

    Plan plan{};
    plan.target_layer = 7;
    plan.chunk_bytes = 4096u;
    plan.max_readers = 6;
    plan.p_core_priority = true;
    plan.hint = HintLevel::t2;
    plan.n_candidates = 4;
    plan.n_segments = 4;
    uint16_t cc = 0;
    for (int i = 0; i < 4; ++i) {
        constexpr uint32_t kSeg = 1024u * 1024u;
        constexpr uint16_t kCnt = kSeg / 4096u;
        plan.segments[static_cast<std::size_t>(i)] = {slab.data() + static_cast<std::size_t>(i) * kSeg, kSeg,
                                                      static_cast<uint16_t>(200 + i), cc, kCnt};
        plan.candidates[static_cast<std::size_t>(i)] = static_cast<int16_t>(200 + i);
        cc = static_cast<uint16_t>(cc + kCnt);
        plan.total_planned_bytes += kSeg;
    }
    plan.total_chunks = cc;

    RunaheadChannel ch;
    constexpr int kPubIters = 10000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kPubIters; ++i) {
        (void) ch.publish(plan);
        ch.cancel();
    }
    ch.quiesce();
    const auto t1 = std::chrono::steady_clock::now();
    const double pub_cancel_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / kPubIters;

    // Single-plan full 4 MiB hardware prefetch issue time across 4 local threads.
    constexpr int kDispatchIters = 40;
    double dispatch_us = 0.0;
    uint64_t total_bytes = 0;
    for (int it = 0; it < kDispatchIters; ++it) {
        (void) ch.publish(plan);
        const auto d0 = std::chrono::steady_clock::now();
        std::vector<std::thread> th;
        th.reserve(4);
        for (int w = 0; w < 4; ++w) {
            th.emplace_back([&] {
                uint64_t g = 0;
                ch.worker_help(g, false, HardwarePrefetchSink{}, []() noexcept { return false; });
            });
        }
        for (auto& t : th) t.join();
        ch.quiesce();
        const auto d1 = std::chrono::steady_clock::now();
        dispatch_us += std::chrono::duration<double, std::micro>(d1 - d0).count();
        total_bytes += ch.drain_bytes_issued();
    }
    std::printf(
        "\n[Local host CPU control-plane microbench - NOT Windows RTX4070/i9-13900HX]\n"
        "  publish+cancel overhead: %.1f ns/round (zero locks, zero heap)\n"
        "  4 MiB plan issue (4 local threads + join): %.1f us/plan (bytes=%llu, exact=%s)\n",
        pub_cancel_ns, dispatch_us / kDispatchIters, static_cast<unsigned long long>(total_bytes),
        (total_bytes == static_cast<uint64_t>(kDispatchIters) * kPlanBytes) ? "yes" : "no");
}

}  // namespace

int main() {
    const Config cfg = parse_config("1,k=4,budget_kib=4096,expert_kib=1280,readers=6,hint=t2,min_hit=25,window=32,cooldown=80");
    std::puts("[Synthetic Qwen4 40x256 DFlash2-8w offline trace replay - NOT real model/Windows data]");
    std::printf("%-26s | %10s | %10s | %9s | %9s | %7s | %8s\n",
                "Regime", "LegHit/Iss", "RaHit/Iss", "RaHit%", "RaCov%", "Trips", "Plan ns");
    for (const auto& r : {
             run_regime("balanced-72pct-persistent", 184, 0.72, false, 40, cfg),
             run_regime("fixed1408-25pct-persistent", 64, 0.75, false, 40, cfg),
             run_regime("balanced-topic-shift", 184, 0.72, true, 40, cfg),
             run_regime("adversarial-uniform-rand", 184, 0.00, false, 40, cfg),
         }) {
        const double ra_cov = r.total_cold_unique > 0
                                  ? 100.0 * static_cast<double>(r.ra_stats.hit) / static_cast<double>(r.total_cold_unique)
                                  : 0.0;
        std::printf("%-26s | %4llu/%-5llu | %4llu/%-5llu | %8.1f%% | %8.1f%% | %7llu | %8.1f\n",
                    r.name,
                    static_cast<unsigned long long>(r.legacy_hits),
                    static_cast<unsigned long long>(r.legacy_issued),
                    static_cast<unsigned long long>(r.ra_stats.hit),
                    static_cast<unsigned long long>(r.ra_stats.issued),
                    100.0 * r.ra_stats.hit_rate(),
                    ra_cov,
                    static_cast<unsigned long long>(r.ra_stats.breaker_trips),
                    r.ra_plan_ns_per_layer);
    }
    run_local_control_plane_microbench();
    return 0;
}
