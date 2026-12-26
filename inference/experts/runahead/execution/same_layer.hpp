#pragma once

#include "../domain/ports.hpp"
#include "../domain/types.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace moe_turbo::runahead {

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif

/// Stack-allocated context passed into `cpu_experts()` for deterministic same-layer
/// DRAM latency hiding. Zero dynamic allocation; zero mutations to routing or FP32 math.
struct SameLayerContext {
    bool enabled = false;
    HintLevel hint = HintLevel::t1;
    uint32_t gu_budget_bytes = 8192u;
    uint32_t down_wave_bytes = 131072u;
    uint32_t down_next_bytes = 8192u;
    alignas(64) std::atomic<uint64_t> bytes{0};
    alignas(64) std::atomic<uint64_t> hints{0};

    SameLayerContext() noexcept = default;
    explicit SameLayerContext(const Config& cfg) noexcept { configure(cfg); }
    SameLayerContext(const SameLayerContext&) = delete;
    SameLayerContext& operator=(const SameLayerContext&) = delete;

    void configure(const Config& cfg) noexcept {
        enabled = cfg.same_enabled();
        hint = cfg.same_hint;
        gu_budget_bytes = cfg.same_gu_budget_bytes;
        down_wave_bytes = cfg.same_down_wave_bytes;
        down_next_bytes = cfg.same_down_next_bytes;
        bytes.store(0, std::memory_order_relaxed);
        hints.store(0, std::memory_order_relaxed);
    }

    void add_task_stats(uint64_t issued_bytes, uint64_t issued_hints) noexcept {
        if (issued_bytes > 0) bytes.fetch_add(issued_bytes, std::memory_order_relaxed);
        if (issued_hints > 0) hints.fetch_add(issued_hints, std::memory_order_relaxed);
    }
};

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

/// Deterministic same-layer CPU-core DRAM latency hiding helpers.
///
/// Targets the four concrete inter-matrix / inter-expert jumps that inner SIMD
/// row prefetchers (`cpu_q4k_compute` / `cpu_q6k_compute`) do not cover:
///   1. `gu_task`: warm `e.up[r0..r1)` head before streaming `e.gate[r0..r1)` (hides 576 KiB jump).
///   2. `gu_task`: warm next expert's `gate` & `up` stripe `[r0..r1)` head (skipping late/T-MAC).
///   3. `gu_task` final run: disjointly warm `down` wave-0 rows `[0, threads * d_per)` across
///      the first `<= 4` ready experts right before `down_task` starts.
///   4. `down_task`: pace L2 prefetches of `experts[u+1].down[r..r+nr)` alongside 4-row tiles
///      of expert `u` (respects Golden Cove / Gracemont LFB depth) + 2-line LLC DTLB prime for `u+2`.
///
/// Strictly read-only, strictly in-bounds of the actual current-layer `CpuExpert` matrices.
struct SameLayerHider {
    template <PrefetchSink Sink>
    static uint64_t warm_span(const uint8_t* base, std::size_t length, std::size_t budget,
                              HintLevel hint, const Sink& sink) noexcept {
        if (!base || length == 0 || budget == 0) return 0;
        const std::size_t end = length < budget ? length : budget;
        uint64_t issued = 0;
        for (std::size_t off = 0; off < end; off += kCacheLine) {
            sink.prefetch(base + off, hint);
            const std::size_t rem = end - off;
            issued += rem < kCacheLine ? rem : kCacheLine;
        }
        return issued;
    }

    /// Disjoint cache-line partition of `[base, base + min(length, budget))` across `tasks`.
    template <PrefetchSink Sink>
    static uint64_t warm_partition(const uint8_t* base, std::size_t length, std::size_t budget,
                                   int task, int tasks, HintLevel hint, const Sink& sink) noexcept {
        if (!base || length == 0 || budget == 0 || tasks <= 0 || task < 0 || task >= tasks) return 0;
        const std::size_t n = length < budget ? length : budget;
        const std::size_t lines = (n + kCacheLine - 1u) / kCacheLine;
        const std::size_t per = lines / static_cast<std::size_t>(tasks);
        const std::size_t rem = lines % static_cast<std::size_t>(tasks);
        const std::size_t slot = static_cast<std::size_t>(task);
        const std::size_t start = (per * slot + (slot < rem ? slot : rem)) * kCacheLine;
        if (start >= n) return 0;
        const std::size_t span = (per + (slot < rem ? 1u : 0u)) * kCacheLine;
        const std::size_t clamped = span < (n - start) ? span : (n - start);
        return warm_span(base + start, clamped, clamped, hint, sink);
    }

    /// Hook 1: Hide the `gate -> up` jump within the current `gu_task` stripe `[r0, r0 + span)`.
    template <class Job, PrefetchSink Sink>
    static uint64_t warm_gu_up_jump(const Job& job, int r0, int span, std::size_t u_row,
                                    uint32_t budget, HintLevel hint, const Sink& sink) noexcept {
        if (job.tmac_gate || job.tmac_up || !job.up || r0 < 0 || span <= 0 || u_row == 0 || budget == 0) return 0;
        const std::size_t cap = (std::min<std::size_t>)(budget, 4096u);
        return warm_span(job.up + static_cast<std::size_t>(r0) * u_row,
                         static_cast<std::size_t>(span) * u_row, cap, hint, sink);
    }

    /// Hook 2: Warm the next expert's matching `[r0, r0 + span)` stripe in `gu_task`.
    template <class Job, PrefetchSink Sink>
    static uint64_t warm_gu_next_expert(const Job& next_job, int r0, int span,
                                        std::size_t gu_row, std::size_t u_row,
                                        uint32_t budget, HintLevel hint, const Sink& sink) noexcept {
        if (next_job.tmac_gate || next_job.tmac_up || !next_job.gate || !next_job.up ||
            r0 < 0 || span <= 0 || gu_row == 0 || u_row == 0 || budget == 0) {
            return 0;
        }
        const std::size_t g_cap = budget >= 2u * kCacheLine ? (budget / 2u) : static_cast<std::size_t>(budget);
        const std::size_t u_cap = static_cast<std::size_t>(budget) - g_cap;
        uint64_t total = 0;
        total += warm_span(next_job.gate + static_cast<std::size_t>(r0) * gu_row,
                           static_cast<std::size_t>(span) * gu_row, g_cap, hint, sink);
        if (u_cap > 0) {
            total += warm_span(next_job.up + static_cast<std::size_t>(r0) * u_row,
                               static_cast<std::size_t>(span) * u_row, u_cap, hint, sink);
        }
        return total;
    }

    /// Hook 3: During the final `gu_task` run, disjointly warm wave-0 of `down` across
    /// the first ready experts (`u = 0..min(n_run, 4)-1`, rows `[0, min(n_embd, threads * d_per))`).
    template <class Job, PrefetchSink Sink>
    static uint64_t warm_gu_to_down_wave(const Job* experts, const int* byp, const int* runp, int n_run,
                                         const uint8_t* late, int n_embd, std::size_t d_row,
                                         int threads, int d_per, int task_in_run, int gu_tasks,
                                         uint32_t total_wave_budget, HintLevel hint, const Sink& sink) noexcept {
        if (!experts || !byp || !runp || n_run <= 0 || n_embd <= 0 || d_row == 0 ||
            threads <= 0 || d_per <= 0 || gu_tasks <= 0 || total_wave_budget == 0) {
            return 0;
        }
        const int max_wave_rows = (std::min)(n_embd, threads * d_per);
        const std::size_t wave_bytes = static_cast<std::size_t>(max_wave_rows) * d_row;
        const int kWaveExperts = (std::min)(n_run, 4);
        int eligible[4] = {};
        int n_elig = 0;
        for (int u = 0; u < kWaveExperts; ++u) {
            const int j = byp[runp[u]];
            if (late && late[j]) continue;
            if (experts[j].tmac_down || !experts[j].down) continue;
            eligible[n_elig++] = j;
        }
        if (n_elig == 0) return 0;

        const std::size_t per_exp_budget = (std::max<std::size_t>)(
            kCacheLine, static_cast<std::size_t>(total_wave_budget) / static_cast<std::size_t>(n_elig));
        uint64_t total = 0;
        for (int i = 0; i < n_elig; ++i) {
            const uint8_t* down = experts[eligible[i]].down;
            total += warm_partition(down, wave_bytes, per_exp_budget, task_in_run, gu_tasks, hint, sink);
        }
        return total;
    }

    /// Hook 4a: Prime DTLB and DRAM row for `experts[u+2].down[r0..r1)` (2 cache lines to LLC).
    template <PrefetchSink Sink>
    static uint64_t warm_down_lookahead_head(const uint8_t* next2_down, int r0, int span,
                                             std::size_t d_row, const Sink& sink) noexcept {
        if (!next2_down || r0 < 0 || span <= 0 || d_row == 0) return 0;
        return warm_span(next2_down + static_cast<std::size_t>(r0) * d_row,
                         static_cast<std::size_t>(span) * d_row, 2u * kCacheLine, HintLevel::t2, sink);
    }

    /// Hook 4b: Paced per-tile L2 prefetch of `experts[u+1].down[r..r+nr)` alongside expert `u`.
    template <PrefetchSink Sink>
    static uint64_t warm_down_next_tile(const uint8_t* next_down, int r, int nr,
                                        std::size_t d_row, uint32_t& budget_rem,
                                        HintLevel hint, const Sink& sink) noexcept {
        if (!next_down || r < 0 || nr <= 0 || d_row == 0 || budget_rem == 0) return 0;
        const std::size_t tile_bytes = static_cast<std::size_t>(nr) * d_row;
        const std::size_t take = tile_bytes < budget_rem ? tile_bytes : budget_rem;
        const uint64_t issued = warm_span(next_down + static_cast<std::size_t>(r) * d_row,
                                          tile_bytes, take, hint, sink);
        budget_rem = issued < budget_rem ? static_cast<uint32_t>(budget_rem - issued) : 0u;
        return issued;
    }
};

}  // namespace moe_turbo::runahead
