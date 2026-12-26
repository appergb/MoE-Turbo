// Offline synthetic DFlash2 1..8-row trace replay & local host microbenchmark for
// inference/experts/lens/**.
//
// DISCLAIMER: Uses synthetic correlated activations and router weights on the local build
// host (NOT real Windows RTX 4070 hardware or real GGUF weights). Route-match metrics
// report ROUTING MATCH ONLY (whether candidate ran as cold expert on L+1), NOT LLC hits.
#include "inference/experts/lens/runtime.hpp"
#include "inference/experts/runahead/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace moe_turbo::lens;

namespace {

struct SynthResolver {
    int n_layers = 40;
    int n_experts = 256;
    std::vector<uint8_t> hot;  // 1024 fixed VRAM-resident experts across 40 layers
    const uint8_t* base = nullptr;

    BackingView resolve(int l, int e) const noexcept {
        BackingView v{};
        if (l < 0 || l >= n_layers || e < 0 || e >= n_experts) return v;
        if (hot[static_cast<std::size_t>(l) * n_experts + e]) return v;
        v.cold = true;
        v.pinned = true;
        v.physically_mapped = true;
        const uint8_t* p = base + static_cast<std::size_t>(e) * 4096u;
        v.gate = p;
        v.gate_bytes = 2048u;
        v.up = p + 2048u;
        v.up_bytes = 2048u;
        v.down = p;
        v.down_bytes = 0u;
        return v;
    }
};

}  // namespace

int main() {
    constexpr int kLayers = 40;
    constexpr int kExperts = 256;
    constexpr int kEmbd = 2048;
    constexpr int kUsed = 8;
    constexpr int kRows = 6;   // Typical DFlash2 verify window
    constexpr int kSteps = 24;

    std::mt19937 rng(0xD51A5402u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<uint8_t> dummy_arena(static_cast<std::size_t>(kExperts) * 4096u, 0x22u);
    SynthResolver res{kLayers, kExperts, std::vector<uint8_t>(static_cast<std::size_t>(kLayers) * kExperts, 0),
                      dummy_arena.data()};
    // 1024 fixed hot experts (~25-26 per layer).
    for (int l = 0; l < kLayers; ++l) {
        const int hot_n = (l < 24) ? 26 : 25;
        for (int e = 0; e < hot_n; ++e) res.hot[static_cast<std::size_t>(l) * kExperts + e] = 1u;
    }
    const MappedRange views[1] = {{dummy_arena.data(), dummy_arena.size()}};

    // Synthetic router matrices for layers 0..39 + correlated residual drift sigma = 0.35.
    std::vector<std::vector<float>> routers(kLayers);
    Config lens_cfg = parse_config("cpu,k=4,min_hit=0,trace=1");
    Config lens_margin_cfg = parse_config("cpu,k=4,margin_milli=250,min_hit=0,trace=1");
    RouterLensRuntime rt_lens(lens_cfg), rt_margin(lens_margin_cfg);
    moe_turbo::runahead::ColdRunaheadRuntime rt_hist(moe_turbo::runahead::parse_config("next,k=4,min_hit=0"));

    for (int l = 0; l < kLayers; ++l) {
        routers[static_cast<std::size_t>(l)].resize(static_cast<std::size_t>(kExperts) * kEmbd);
        for (float& v : routers[static_cast<std::size_t>(l)]) v = nd(rng) * (1.0f / std::sqrt(static_cast<float>(kEmbd)));
        if (l > 0) {
            rt_lens.weights().ingest_f32_matrix(l, kExperts, kEmbd, routers[static_cast<std::size_t>(l)].data());
            rt_margin.weights().ingest_f32_matrix(l, kExperts, kEmbd, routers[static_cast<std::size_t>(l)].data());
        }
    }

    // Measure single-thread local host quantize + score latency for rows = {1, 6, 8}.
    std::vector<float> x_bench(static_cast<std::size_t>(8) * kEmbd);
    for (float& v : x_bench) v = nd(rng);
    ActivationSnapshot snap;
    std::vector<float> sbuf(static_cast<std::size_t>(8) * kExperts);
    const LayerWeightView lv1 = rt_lens.weights().layer_view(1);
    std::puts("=== Offline Synthetic Microbenchmark (Scalar Backend on Local Host) ===");
    for (int r : {1, 6, 8}) {
        constexpr int kIters = 40;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            quantize_rows_scalar(x_bench.data(), r, kEmbd / kBlockSize,
                                 snap.x_s8.data(), snap.x_abs.data(), snap.x_scale.data());
        }
        const auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            score_q8_32_scalar(lv1.quads, lv1.n_expert, lv1.n_blocks,
                               snap.x_s8.data(), snap.x_abs.data(), snap.x_scale.data(),
                               r, lv1.bias, sbuf.data(), nullptr, nullptr);
        }
        const auto t2 = std::chrono::steady_clock::now();
        const double q_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
        const double s_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / kIters;
        std::printf("  rows=%d (256x2048): quantize=%.1f us, scalar_score=%.1f us\n", r, q_us, s_us);
    }

    // Synthetic topic-shifting replay (independent token activations every step -> history struggles,
    // while same-token cross-layer Router Lens follows xn[L+1] = normalize(xn[L] + 0.35 * eps)).
    const auto never_preempt = []() noexcept { return false; };
    std::vector<float> x_cur(static_cast<std::size_t>(kRows) * kEmbd);
    std::vector<float> x_next(static_cast<std::size_t>(kRows) * kEmbd);
    std::vector<float> exact_logits(static_cast<std::size_t>(kRows) * kExperts);

    for (int step = 0; step < kSteps; ++step) {
        for (float& v : x_cur) v = nd(rng);
        for (int l = 0; l < kLayers; ++l) {
            // Compute exact layer-l routing over x_cur -> collect real cold misses.
            const auto& wl = routers[static_cast<std::size_t>(l)];
            std::vector<int32_t> cold_ids;
            for (int r = 0; r < kRows; ++r) {
                std::vector<std::pair<float, int>> sc(kExperts);
                for (int e = 0; e < kExperts; ++e) {
                    float acc = 0.0f;
                    const float* xr = x_cur.data() + static_cast<std::size_t>(r) * kEmbd;
                    const float* we = wl.data() + static_cast<std::size_t>(e) * kEmbd;
                    for (int k = 0; k < kEmbd; ++k) acc += xr[k] * we[k];
                    sc[static_cast<std::size_t>(e)] = {acc, e};
                }
                std::partial_sort(sc.begin(), sc.begin() + kUsed, sc.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                for (int u = 0; u < kUsed; ++u) {
                    const int e = sc[static_cast<std::size_t>(u)].second;
                    if (!res.hot[static_cast<std::size_t>(l) * kExperts + e]) cold_ids.push_back(e);
                }
            }

            if (!cold_ids.empty()) {
                Plan p_hist{}, p_lens{}, p_margin{};
                rt_hist.observe_and_plan(l, kLayers, cold_ids.data(), static_cast<int>(cold_ids.size()),
                                         res, views, 1, p_hist);
                if (!p_hist.empty()) rt_hist.record_publish_result(p_hist, true);

                rt_lens.capture_snapshot(l, kLayers, kEmbd, kExperts, kUsed, kRows, x_cur.data());
                rt_lens.observe_and_plan(l, kLayers, cold_ids.data(), static_cast<int>(cold_ids.size()),
                                         res, views, 1, never_preempt, p_lens);
                if (!p_lens.empty()) rt_lens.record_publish_result(p_lens, true);

                rt_margin.capture_snapshot(l, kLayers, kEmbd, kExperts, kUsed, kRows, x_cur.data());
                rt_margin.observe_and_plan(l, kLayers, cold_ids.data(), static_cast<int>(cold_ids.size()),
                                           res, views, 1, never_preempt, p_margin);
                if (!p_margin.empty()) rt_margin.record_publish_result(p_margin, true);
            }

            // Advance residual stream with small layer perturbation (simulating attn+FFN delta).
            for (std::size_t i = 0; i < x_cur.size(); ++i) {
                x_next[i] = x_cur[i] + 0.35f * nd(rng);
            }
            x_cur.swap(x_next);
        }
        rt_hist.flush_pending_as_waste();
        rt_lens.flush_pending(FlushReason::step_end);
        rt_margin.flush_pending(FlushReason::step_end);
    }

    std::puts("\n=== Synthetic Topic-Shift Replay (ROUTE MATCH ONLY, NOT LLC Hardware Hit) ===");
    std::printf("  multi_row_history: issued=%llu route_match=%llu route_miss=%llu (%.1f%%)\n",
                static_cast<unsigned long long>(rt_hist.stats().issued),
                static_cast<unsigned long long>(rt_hist.stats().hit),
                static_cast<unsigned long long>(rt_hist.stats().waste),
                100.0 * rt_hist.stats().hit_rate());
    rt_lens.emit_trace_summary(stdout);
    rt_margin.emit_trace_summary(stdout);
    return 0;
}
