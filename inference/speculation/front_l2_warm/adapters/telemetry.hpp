#pragma once

// Lock-free atomic telemetry adapter and one-line teardown reporter for front_l2_warm.

#include "../domain/ports.hpp"

#include <atomic>
#include <cstdarg>
#include <cstddef>
#include <cstdio>

namespace moe_turbo::speculation::front_l2_warm {

class AtomicTelemetrySink final : public ITelemetrySink {
public:
    void note_scheduled(const WarmPlan& plan, bool dual_bell) noexcept override {
        if (!plan.valid()) return;
        scheduled_.fetch_add(1, std::memory_order_relaxed);
        scheduled_bytes_.fetch_add(plan.total_bytes, std::memory_order_relaxed);
        scheduled_slices_.fetch_add(plan.n_slices, std::memory_order_relaxed);
        if (static_cast<TargetSite>(plan.site) == TargetSite::OutputHead) {
            output_head_hits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            next_layer_hits_.fetch_add(1, std::memory_order_relaxed);
        }
        if (dual_bell) dual_bell_hits_.fetch_add(1, std::memory_order_relaxed);
        hc_bytes_.fetch_add(plan.hc_bytes, std::memory_order_relaxed);
        qkv_bytes_.fetch_add(plan.qkv_bytes, std::memory_order_relaxed);
        head_bytes_.fetch_add(plan.head_bytes, std::memory_order_relaxed);
        wo_bytes_.fetch_add(plan.wo_bytes, std::memory_order_relaxed);
        if (plan.rows >= 1 && plan.rows <= kMaxVerifyRows) {
            rows_hits_[plan.rows].fetch_add(1, std::memory_order_relaxed);
        }
    }

    void note_fallback(BypassReason reason) noexcept override {
        if (reason == BypassReason::None) return;
        fallback_total_.fetch_add(1, std::memory_order_relaxed);
        const std::size_t idx = bypass_index(reason);
        if (idx < static_cast<std::size_t>(BypassReason::Count)) {
            fallback_by_reason_[idx].fetch_add(1, std::memory_order_relaxed);
        }
    }

    TelemetrySnapshot snapshot() const noexcept override {
        TelemetrySnapshot snap{};
        snap.scheduled = scheduled_.load(std::memory_order_relaxed);
        snap.scheduled_bytes = scheduled_bytes_.load(std::memory_order_relaxed);
        snap.scheduled_slices = scheduled_slices_.load(std::memory_order_relaxed);
        snap.next_layer_hits = next_layer_hits_.load(std::memory_order_relaxed);
        snap.output_head_hits = output_head_hits_.load(std::memory_order_relaxed);
        snap.dual_bell_hits = dual_bell_hits_.load(std::memory_order_relaxed);
        snap.hc_bytes = hc_bytes_.load(std::memory_order_relaxed);
        snap.qkv_bytes = qkv_bytes_.load(std::memory_order_relaxed);
        snap.head_bytes = head_bytes_.load(std::memory_order_relaxed);
        snap.wo_bytes = wo_bytes_.load(std::memory_order_relaxed);
        snap.fallback_total = fallback_total_.load(std::memory_order_relaxed);
        for (int r = 0; r <= kMaxVerifyRows; ++r) {
            snap.rows_hits[r] = rows_hits_[r].load(std::memory_order_relaxed);
        }
        for (std::size_t i = 0; i < static_cast<std::size_t>(BypassReason::Count); ++i) {
            snap.fallback_by_reason[i] = fallback_by_reason_[i].load(std::memory_order_relaxed);
        }
        return snap;
    }

    void reset() noexcept override {
        scheduled_.store(0, std::memory_order_relaxed);
        scheduled_bytes_.store(0, std::memory_order_relaxed);
        scheduled_slices_.store(0, std::memory_order_relaxed);
        next_layer_hits_.store(0, std::memory_order_relaxed);
        output_head_hits_.store(0, std::memory_order_relaxed);
        dual_bell_hits_.store(0, std::memory_order_relaxed);
        hc_bytes_.store(0, std::memory_order_relaxed);
        qkv_bytes_.store(0, std::memory_order_relaxed);
        head_bytes_.store(0, std::memory_order_relaxed);
        wo_bytes_.store(0, std::memory_order_relaxed);
        fallback_total_.store(0, std::memory_order_relaxed);
        for (auto& v : rows_hits_) v.store(0, std::memory_order_relaxed);
        for (auto& v : fallback_by_reason_) v.store(0, std::memory_order_relaxed);
    }

private:
    std::atomic<std::uint64_t> scheduled_{0};
    std::atomic<std::uint64_t> scheduled_bytes_{0};
    std::atomic<std::uint64_t> scheduled_slices_{0};
    std::atomic<std::uint64_t> next_layer_hits_{0};
    std::atomic<std::uint64_t> output_head_hits_{0};
    std::atomic<std::uint64_t> dual_bell_hits_{0};
    std::atomic<std::uint64_t> hc_bytes_{0};
    std::atomic<std::uint64_t> qkv_bytes_{0};
    std::atomic<std::uint64_t> head_bytes_{0};
    std::atomic<std::uint64_t> wo_bytes_{0};
    std::atomic<std::uint64_t> fallback_total_{0};
    std::atomic<std::uint64_t> rows_hits_[kMaxVerifyRows + 1]{};
    std::atomic<std::uint64_t> fallback_by_reason_[static_cast<std::size_t>(BypassReason::Count)]{};
};

inline void append_fmt(char* buf, std::size_t cap, std::size_t& used, const char* fmt, ...) noexcept {
    if (buf == nullptr || cap == 0 || used + 1 >= cap) return;
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf + used, cap - used, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    const std::size_t add = static_cast<std::size_t>(n);
    used = add >= cap - used ? cap - 1 : used + add;
}

inline void render_report(char* buf, std::size_t cap, const Config& cfg, const TelemetrySnapshot& s,
                          bool dev_ok, const DeviceCounters& dev) noexcept {
    if (buf == nullptr || cap == 0) return;
    buf[0] = '\0';
    std::size_t used = 0;
    append_fmt(buf, cap, used,
               "moe-turbo: front_l2_warm mode=%s grid=%d budget_mib=%d wo=%d trace=%d "
               "scheduled=%llu bytes=%llu slices=%llu next_layer=%llu output_head=%llu dual_bell=%llu "
               "hc_bytes=%llu qkv_bytes=%llu head_bytes=%llu wo_bytes=%llu fallback=%llu "
               "dev_ok=%d dev_execs=%llu dev_dual=%llu dev_empty=%llu dev_aborts=%llu "
               "dev_early_exits=%llu dev_warmed_bytes=%llu dev_merged_bytes=%llu rows={",
               mode_name(cfg.mode), cfg.grid_blocks, cfg.budget_mib, cfg.include_wo_tail ? 1 : 0,
               cfg.trace ? 1 : 0,
               static_cast<unsigned long long>(s.scheduled),
               static_cast<unsigned long long>(s.scheduled_bytes),
               static_cast<unsigned long long>(s.scheduled_slices),
               static_cast<unsigned long long>(s.next_layer_hits),
               static_cast<unsigned long long>(s.output_head_hits),
               static_cast<unsigned long long>(s.dual_bell_hits),
               static_cast<unsigned long long>(s.hc_bytes),
               static_cast<unsigned long long>(s.qkv_bytes),
               static_cast<unsigned long long>(s.head_bytes),
               static_cast<unsigned long long>(s.wo_bytes),
               static_cast<unsigned long long>(s.fallback_total),
               dev_ok ? 1 : 0,
               static_cast<unsigned long long>(dev.execs),
               static_cast<unsigned long long>(dev.dual_execs),
               static_cast<unsigned long long>(dev.empty_skips),
               static_cast<unsigned long long>(dev.aborts),
               static_cast<unsigned long long>(dev.early_exits),
               static_cast<unsigned long long>(dev.warmed_bytes),
               static_cast<unsigned long long>(dev.merged_bytes));
    bool first = true;
    for (int r = 1; r <= kMaxVerifyRows; ++r) {
        if (s.rows_hits[r] == 0) continue;
        append_fmt(buf, cap, used, "%s%d:%llu", first ? "" : ",", r,
                   static_cast<unsigned long long>(s.rows_hits[r]));
        first = false;
    }
    append_fmt(buf, cap, used, "} fallbacks={");
    first = true;
    for (std::size_t i = 1; i < static_cast<std::size_t>(BypassReason::Count); ++i) {
        if (s.fallback_by_reason[i] == 0) continue;
        append_fmt(buf, cap, used, "%s%s:%llu", first ? "" : ",",
                   bypass_name(static_cast<BypassReason>(i)),
                   static_cast<unsigned long long>(s.fallback_by_reason[i]));
        first = false;
    }
    append_fmt(buf, cap, used, "}\n");
}

}  // namespace moe_turbo::speculation::front_l2_warm
