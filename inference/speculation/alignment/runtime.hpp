#pragma once

#include "adapters/env_config.hpp"
#include "diagnostics/round_tracker.hpp"
#include "domain/ports.hpp"
#include "domain/types.hpp"
#include "policy/alignment_policy.hpp"

#include <atomic>
#include <cstdio>

namespace moe_turbo::speculation::alignment {

/// Process-wide lightweight atomic counters updated only when `MOE_TURBO_BRANCH_ALIGN=trace=1`.
struct AtomicKernelCounters {
    std::atomic<std::uint64_t> attn_prep_lin{0};
    std::atomic<std::uint64_t> attn_prep_tree{0};
    std::atomic<std::uint64_t> attn_prep_unfused{0};
    std::atomic<std::uint64_t> qsa_uniform_calls{0};
    std::atomic<std::uint64_t> cpu_q5k_m1{0};
    std::atomic<std::uint64_t> cpu_q5k_multi{0};
    std::atomic<std::uint64_t> wide_mma_calls{0};
    std::atomic<std::uint64_t> wide_native_calls{0};
    std::atomic<std::uint64_t> gr_mma_calls{0};
    std::atomic<std::uint64_t> gr_dp4a_calls{0};

    KernelCounterSnapshot read() const noexcept {
        KernelCounterSnapshot s{};
        s.attn_prep_lin = attn_prep_lin.load(std::memory_order_relaxed);
        s.attn_prep_tree = attn_prep_tree.load(std::memory_order_relaxed);
        s.attn_prep_unfused = attn_prep_unfused.load(std::memory_order_relaxed);
        s.qsa_uniform_calls = qsa_uniform_calls.load(std::memory_order_relaxed);
        s.cpu_q5k_m1 = cpu_q5k_m1.load(std::memory_order_relaxed);
        s.cpu_q5k_multi = cpu_q5k_multi.load(std::memory_order_relaxed);
        s.wide_mma_calls = wide_mma_calls.load(std::memory_order_relaxed);
        s.wide_native_calls = wide_native_calls.load(std::memory_order_relaxed);
        s.gr_mma_calls = gr_mma_calls.load(std::memory_order_relaxed);
        s.gr_dp4a_calls = gr_dp4a_calls.load(std::memory_order_relaxed);
        return s;
    }
};

inline AtomicKernelCounters& kernel_counters() noexcept {
    static AtomicKernelCounters counters{};
    return counters;
}

inline void count_attn_prep(AttnPrepMode mode) noexcept {
    if (!alignment_trace_enabled()) return;
    auto& c = kernel_counters();
    switch (mode) {
        case AttnPrepMode::LinearFused:
            c.attn_prep_lin.fetch_add(1, std::memory_order_relaxed);
            break;
        case AttnPrepMode::TreeFused:
            c.attn_prep_tree.fetch_add(1, std::memory_order_relaxed);
            break;
        case AttnPrepMode::Unfused:
            c.attn_prep_unfused.fetch_add(1, std::memory_order_relaxed);
            break;
    }
}

inline void count_qsa_uniform_call() noexcept {
    if (!alignment_trace_enabled()) return;
    kernel_counters().qsa_uniform_calls.fetch_add(1, std::memory_order_relaxed);
}

inline void count_cpu_q5k_runs(std::uint64_t m1_runs, std::uint64_t multi_runs) noexcept {
    if (!alignment_trace_enabled()) return;
    auto& c = kernel_counters();
    if (m1_runs > 0) c.cpu_q5k_m1.fetch_add(m1_runs, std::memory_order_relaxed);
    if (multi_runs > 0) c.cpu_q5k_multi.fetch_add(multi_runs, std::memory_order_relaxed);
}

inline void count_wide_mma(bool used_mma) noexcept {
    if (!alignment_trace_enabled()) return;
    auto& c = kernel_counters();
    if (used_mma) c.wide_mma_calls.fetch_add(1, std::memory_order_relaxed);
    else c.wide_native_calls.fetch_add(1, std::memory_order_relaxed);
}

inline void count_gr_mma(bool used_mma) noexcept {
    if (!alignment_trace_enabled()) return;
    auto& c = kernel_counters();
    if (used_mma) c.gr_mma_calls.fetch_add(1, std::memory_order_relaxed);
    else c.gr_dp4a_calls.fetch_add(1, std::memory_order_relaxed);
}

/// Process-wide policy helper functions wired through the single AlignmentPolicy implementation.
inline const AlignmentPolicy& default_policy() noexcept {
    static const AlignmentPolicy p{};
    return p;
}

inline AttnPrepMode active_attn_prep_mode(bool is_tree_verify,
                                          bool base_fused_eligible,
                                          bool has_device_at) noexcept {
    const IAlignmentPolicy& pol = default_policy();
    return pol.select_attn_prep(active_alignment_config(), is_tree_verify, base_fused_eligible, has_device_at);
}

inline bool active_qsa_uniform_committed(bool is_tree_verify) noexcept {
    const IAlignmentPolicy& pol = default_policy();
    return pol.use_uniform_committed_qsa(active_alignment_config(), is_tree_verify);
}

inline bool active_wide_mma_fast(bool env_fast_kq, int ncols) noexcept {
    const IAlignmentPolicy& pol = default_policy();
    return pol.wide_mma_fast_enabled(active_alignment_config(), env_fast_kq, ncols);
}

inline bool active_gr_mma_q6k(bool env_gr_mma, int rows) noexcept {
    const IAlignmentPolicy& pol = default_policy();
    return pol.gr_mma_q6k_enabled(active_alignment_config(), env_gr_mma, rows);
}

/// Single Composition Root wiring AlignmentConfig, AlignmentPolicy, and RoundTracker for per-request use.
class Runtime {
public:
    Runtime() noexcept : Runtime(active_alignment_config()) {}
    explicit Runtime(const AlignmentConfig& cfg) noexcept : cfg_(cfg) {}

    const AlignmentConfig& config() const noexcept { return cfg_; }
    bool trace_enabled() const noexcept { return cfg_.trace; }
    bool keep_budget_enabled() const noexcept { return cfg_.keep_budget; }

    bool should_clamp_probe_widening(bool probe_forced, int selected_nodes, int linear_budget) const noexcept {
        const IAlignmentPolicy& pol = policy_;
        return pol.should_clamp_probe_widening(cfg_, probe_forced, selected_nodes, linear_budget);
    }

    void reset_request() noexcept {
        IAlignmentObserver& obs = tracker_;
        obs.reset();
    }

    KernelCounterSnapshot capture_counters() const noexcept {
        return cfg_.trace ? kernel_counters().read() : KernelCounterSnapshot{};
    }

    void observe_and_maybe_log_round(const RoundTraceEntry& entry, FILE* out = stderr) noexcept {
        IAlignmentObserver& obs = tracker_;
        const bool should_emit = obs.observe_round(cfg_, entry);
        if (!should_emit || !out) return;
        char path_buf[48];
        int p_off = 0;
        const int lim = (entry.n_acc < kMaxTracePathLen) ? entry.n_acc : kMaxTracePathLen;
        for (int i = 0; i < lim && p_off < 40; ++i) {
            const int written = std::snprintf(path_buf + p_off, sizeof(path_buf) - static_cast<std::size_t>(p_off),
                                              "%s%d", (i > 0) ? ">" : "", static_cast<int>(entry.cpath[static_cast<std::size_t>(i)]));
            if (written > 0) p_off += written;
        }
        path_buf[p_off] = '\0';
        std::fprintf(
            out,
            "moe-turbo: branch-align-round: r=%llu pos=%lld n=%d bud=%d br=%d pr=%d cl=%d "
            "fd=%d sp=%d bl=%d acc=%d alt=%d path=%s prep[l=%llu t=%llu u=%llu] "
            "qsa_u=%llu q5k[m1=%llu multi=%llu] wide[m=%llu n=%llu] gr[m=%llu d=%llu]\n",
            static_cast<unsigned long long>(entry.round_idx),
            static_cast<long long>(entry.pos),
            entry.window_nodes,
            entry.linear_budget,
            entry.branched ? 1 : 0,
            entry.probe_forced ? 1 : 0,
            entry.probe_clamped ? 1 : 0,
            entry.fork_depth,
            entry.spine_len,
            entry.branch_len,
            entry.n_acc,
            entry.took_alt ? 1 : 0,
            path_buf,
            static_cast<unsigned long long>(entry.delta.attn_prep_lin),
            static_cast<unsigned long long>(entry.delta.attn_prep_tree),
            static_cast<unsigned long long>(entry.delta.attn_prep_unfused),
            static_cast<unsigned long long>(entry.delta.qsa_uniform_calls),
            static_cast<unsigned long long>(entry.delta.cpu_q5k_m1),
            static_cast<unsigned long long>(entry.delta.cpu_q5k_multi),
            static_cast<unsigned long long>(entry.delta.wide_mma_calls),
            static_cast<unsigned long long>(entry.delta.wide_native_calls),
            static_cast<unsigned long long>(entry.delta.gr_mma_calls),
            static_cast<unsigned long long>(entry.delta.gr_dp4a_calls));
    }

    AlignmentStats stats() const noexcept {
        const IAlignmentObserver& obs = tracker_;
        return obs.snapshot();
    }

    void emit_summary(FILE* out = stderr) const noexcept {
        if (!cfg_.trace || !out) return;
        const AlignmentStats s = stats();
        std::fprintf(
            out,
            "moe-turbo: branch-align: cfg[attn_prep=%d qsa_u=%d cpu_q5k=%s wide_mma=%s gr_mma=%s keep_bud=%d] "
            "rounds=%llu(br=%llu lin=%llu t1=%llu t2=%llu ge3=%llu pr_wide=%llu pr_clamp=%llu) "
            "prep[lin=%llu tree=%llu unfused=%llu] qsa_u=%llu "
            "cpu_q5k[m1=%llu multi=%llu] wide[mma=%llu nat=%llu] gr[mma=%llu dp4a=%llu]\n",
            cfg_.attn_prep_tree ? 1 : 0,
            cfg_.qsa_uniform_committed ? 1 : 0,
            cpu_q5k_mode_name(cfg_.cpu_q5k),
            wide_mma_mode_name(cfg_.wide_mma),
            gr_mma_mode_name(cfg_.gr_mma),
            cfg_.keep_budget ? 1 : 0,
            static_cast<unsigned long long>(s.total_rounds),
            static_cast<unsigned long long>(s.branched_rounds),
            static_cast<unsigned long long>(s.linear_rounds),
            static_cast<unsigned long long>(s.rounds_t1),
            static_cast<unsigned long long>(s.rounds_t2),
            static_cast<unsigned long long>(s.rounds_ge3),
            static_cast<unsigned long long>(s.probe_widened_rounds),
            static_cast<unsigned long long>(s.probe_clamped_rounds),
            static_cast<unsigned long long>(s.totals.attn_prep_lin),
            static_cast<unsigned long long>(s.totals.attn_prep_tree),
            static_cast<unsigned long long>(s.totals.attn_prep_unfused),
            static_cast<unsigned long long>(s.totals.qsa_uniform_calls),
            static_cast<unsigned long long>(s.totals.cpu_q5k_m1),
            static_cast<unsigned long long>(s.totals.cpu_q5k_multi),
            static_cast<unsigned long long>(s.totals.wide_mma_calls),
            static_cast<unsigned long long>(s.totals.wide_native_calls),
            static_cast<unsigned long long>(s.totals.gr_mma_calls),
            static_cast<unsigned long long>(s.totals.gr_dp4a_calls));
    }

private:
    AlignmentConfig cfg_{};
    AlignmentPolicy policy_{};
    RoundTracker tracker_{};
};

}  // namespace moe_turbo::speculation::alignment
