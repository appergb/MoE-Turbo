#pragma once

#include "../domain/ports.hpp"

#include <atomic>
#include <cstdio>

namespace moe_turbo::experts::gr_bell_bridge {

class AtomicTelemetrySink final : public TelemetrySink {
public:
    void record_hit(const BridgePlan& plan) noexcept override {
        hits_.fetch_add(1, std::memory_order_relaxed);
        if (plan.use_down_mma) wide_hits_.fetch_add(1, std::memory_order_relaxed);
        else short_hits_.fetch_add(1, std::memory_order_relaxed);
        if (plan.inline_lo_quant) inline_lo_quant_hits_.fetch_add(1, std::memory_order_relaxed);
        if (plan.defer_xq) deferred_xq_hits_.fetch_add(1, std::memory_order_relaxed);
        if (plan.async_side_shgate) async_side_shgate_hits_.fetch_add(1, std::memory_order_relaxed);
        else if (plan.defer_sh_gate) deferred_shgate_st_hits_.fetch_add(1, std::memory_order_relaxed);
        if (plan.build_groups) groups_fused_.fetch_add(1, std::memory_order_relaxed);
        if (plan.rows >= 1 && plan.rows <= kMaxRows) {
            rows_hist_[plan.rows].fetch_add(1, std::memory_order_relaxed);
        }
    }

    void record_bypass(BypassReason reason) noexcept override {
        fallbacks_.fetch_add(1, std::memory_order_relaxed);
        const size_t idx = static_cast<size_t>(reason);
        if (idx < static_cast<size_t>(BypassReason::Count)) {
            bypass_counts_[idx].fetch_add(1, std::memory_order_relaxed);
        }
    }

    TelemetrySnapshot snapshot() const noexcept override {
        TelemetrySnapshot out{};
        out.hits = hits_.load(std::memory_order_relaxed);
        out.fallbacks = fallbacks_.load(std::memory_order_relaxed);
        out.short_hits = short_hits_.load(std::memory_order_relaxed);
        out.wide_hits = wide_hits_.load(std::memory_order_relaxed);
        out.inline_lo_quant_hits = inline_lo_quant_hits_.load(std::memory_order_relaxed);
        out.deferred_xq_hits = deferred_xq_hits_.load(std::memory_order_relaxed);
        out.deferred_shgate_st_hits = deferred_shgate_st_hits_.load(std::memory_order_relaxed);
        out.async_side_shgate_hits = async_side_shgate_hits_.load(std::memory_order_relaxed);
        out.groups_fused = groups_fused_.load(std::memory_order_relaxed);
        for (int r = 0; r <= kMaxRows; ++r) {
            out.rows_hist[r] = rows_hist_[r].load(std::memory_order_relaxed);
        }
        for (size_t i = 0; i < static_cast<size_t>(BypassReason::Count); ++i) {
            out.bypass_counts[i] = bypass_counts_[i].load(std::memory_order_relaxed);
        }
        return out;
    }

    void reset() noexcept {
        hits_.store(0, std::memory_order_relaxed);
        fallbacks_.store(0, std::memory_order_relaxed);
        short_hits_.store(0, std::memory_order_relaxed);
        wide_hits_.store(0, std::memory_order_relaxed);
        inline_lo_quant_hits_.store(0, std::memory_order_relaxed);
        deferred_xq_hits_.store(0, std::memory_order_relaxed);
        deferred_shgate_st_hits_.store(0, std::memory_order_relaxed);
        async_side_shgate_hits_.store(0, std::memory_order_relaxed);
        groups_fused_.store(0, std::memory_order_relaxed);
        for (auto& c : rows_hist_) c.store(0, std::memory_order_relaxed);
        for (auto& c : bypass_counts_) c.store(0, std::memory_order_relaxed);
    }

private:
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> fallbacks_{0};
    std::atomic<uint64_t> short_hits_{0};
    std::atomic<uint64_t> wide_hits_{0};
    std::atomic<uint64_t> inline_lo_quant_hits_{0};
    std::atomic<uint64_t> deferred_xq_hits_{0};
    std::atomic<uint64_t> deferred_shgate_st_hits_{0};
    std::atomic<uint64_t> async_side_shgate_hits_{0};
    std::atomic<uint64_t> groups_fused_{0};
    std::atomic<uint64_t> rows_hist_[kMaxRows + 1]{};
    std::atomic<uint64_t> bypass_counts_[static_cast<size_t>(BypassReason::Count)]{};
};

inline void format_report_line(std::FILE* stream,
                               const Config& cfg,
                               const TelemetrySnapshot& snap,
                               bool has_dev,
                               uint64_t dev_execs,
                               uint64_t dev_short_rings,
                               uint64_t dev_wide_rings,
                               uint64_t dev_empty,
                               uint64_t dev_aborts,
                               uint64_t dev_groups,
                               uint64_t dev_xq_execs,
                               uint64_t dev_side_shgate_execs) noexcept {
    if (stream == nullptr || !cfg.enabled()) return;
    std::fprintf(stream,
                 "moe-turbo: gr_bell_bridge mode=%s trace=%d hits=%llu fb=%llu "
                 "short=%llu wide=%llu inline_lo=%llu defer_xq=%llu shgate_st=%llu shgate_side=%llu grp=%llu",
                 mode_name(cfg.mode),
                 cfg.trace ? 1 : 0,
                 static_cast<unsigned long long>(snap.hits),
                 static_cast<unsigned long long>(snap.fallbacks),
                 static_cast<unsigned long long>(snap.short_hits),
                 static_cast<unsigned long long>(snap.wide_hits),
                 static_cast<unsigned long long>(snap.inline_lo_quant_hits),
                 static_cast<unsigned long long>(snap.deferred_xq_hits),
                 static_cast<unsigned long long>(snap.deferred_shgate_st_hits),
                 static_cast<unsigned long long>(snap.async_side_shgate_hits),
                 static_cast<unsigned long long>(snap.groups_fused));
    if (has_dev) {
        std::fprintf(stream,
                     " dev_execs=%llu dev_short=%llu dev_wide=%llu dev_empty=%llu dev_aborts=%llu "
                     "dev_groups=%llu dev_xq=%llu dev_side_sh=%llu",
                     static_cast<unsigned long long>(dev_execs),
                     static_cast<unsigned long long>(dev_short_rings),
                     static_cast<unsigned long long>(dev_wide_rings),
                     static_cast<unsigned long long>(dev_empty),
                     static_cast<unsigned long long>(dev_aborts),
                     static_cast<unsigned long long>(dev_groups),
                     static_cast<unsigned long long>(dev_xq_execs),
                     static_cast<unsigned long long>(dev_side_shgate_execs));
    }
    std::fprintf(stream, " rows={");
    bool first = true;
    for (int r = 1; r <= kMaxRows; ++r) {
        if (snap.rows_hist[r] == 0) continue;
        std::fprintf(stream, "%s%d:%llu", first ? "" : ",", r, static_cast<unsigned long long>(snap.rows_hist[r]));
        first = false;
    }
    std::fprintf(stream, "} fallbacks={");
    first = true;
    for (size_t i = 1; i < static_cast<size_t>(BypassReason::Count); ++i) {
        if (snap.bypass_counts[i] == 0) continue;
        std::fprintf(stream, "%s%s:%llu",
                     first ? "" : ",",
                     bypass_name(static_cast<BypassReason>(i)),
                     static_cast<unsigned long long>(snap.bypass_counts[i]));
        first = false;
    }
    std::fprintf(stream, "}\n");
}

}  // namespace moe_turbo::experts::gr_bell_bridge
