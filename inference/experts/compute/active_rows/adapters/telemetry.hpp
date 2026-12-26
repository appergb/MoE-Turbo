#pragma once

// Lock-free atomic host telemetry adapter implementing TelemetrySink, plus a
// deterministic one-line stderr formatter for teardown and verification.

#include "../domain/ports.hpp"

#include <atomic>
#include <cstdarg>
#include <cstddef>
#include <cstdio>

namespace moe_turbo::experts::compute::active_rows {

class AtomicTelemetryAdapter final : public TelemetrySink {
public:
    void note_hit(int n_tok, const LaunchPlan& plan) noexcept override {
        hits_.fetch_add(1u, std::memory_order_relaxed);
        if (plan.down_single_step) {
            hits_single_step_.fetch_add(1u, std::memory_order_relaxed);
        } else {
            hits_multi_step_.fetch_add(1u, std::memory_order_relaxed);
        }
        launched_gu_ctas_.fetch_add(static_cast<std::uint64_t>(plan.gu_grid_ctas), std::memory_order_relaxed);
        launched_dn_ctas_.fetch_add(static_cast<std::uint64_t>(plan.dn_grid_ctas), std::memory_order_relaxed);
        baseline_gu_ctas_.fetch_add(static_cast<std::uint64_t>(plan.baseline_gu_ctas), std::memory_order_relaxed);
        baseline_dn_ctas_.fetch_add(static_cast<std::uint64_t>(plan.baseline_dn_ctas), std::memory_order_relaxed);
        const int clamped = (n_tok < 1) ? 1 : (n_tok > 16 ? 16 : n_tok);
        hits_by_rows_[static_cast<std::size_t>(clamped)].fetch_add(1u, std::memory_order_relaxed);
    }

    void note_fallback(BypassReason reason) noexcept override {
        if (reason == BypassReason::None || reason == BypassReason::Disabled) return;
        fallbacks_.fetch_add(1u, std::memory_order_relaxed);
        const std::size_t idx = bypass_index(reason);
        if (idx < static_cast<std::size_t>(BypassReason::Count)) {
            fallbacks_by_reason_[idx].fetch_add(1u, std::memory_order_relaxed);
        }
    }

    TelemetrySnapshot snapshot() const noexcept override {
        TelemetrySnapshot s{};
        s.hits = hits_.load(std::memory_order_relaxed);
        s.hits_single_step = hits_single_step_.load(std::memory_order_relaxed);
        s.hits_multi_step = hits_multi_step_.load(std::memory_order_relaxed);
        s.fallbacks = fallbacks_.load(std::memory_order_relaxed);
        s.launched_gu_ctas = launched_gu_ctas_.load(std::memory_order_relaxed);
        s.launched_dn_ctas = launched_dn_ctas_.load(std::memory_order_relaxed);
        s.baseline_gu_ctas = baseline_gu_ctas_.load(std::memory_order_relaxed);
        s.baseline_dn_ctas = baseline_dn_ctas_.load(std::memory_order_relaxed);
        for (std::size_t i = 0; i < 17u; ++i) {
            s.hits_by_rows[i] = hits_by_rows_[i].load(std::memory_order_relaxed);
        }
        for (std::size_t i = 0; i < static_cast<std::size_t>(BypassReason::Count); ++i) {
            s.fallbacks_by_reason[i] = fallbacks_by_reason_[i].load(std::memory_order_relaxed);
        }
        return s;
    }

    void reset() noexcept override {
        hits_.store(0u, std::memory_order_relaxed);
        hits_single_step_.store(0u, std::memory_order_relaxed);
        hits_multi_step_.store(0u, std::memory_order_relaxed);
        fallbacks_.store(0u, std::memory_order_relaxed);
        launched_gu_ctas_.store(0u, std::memory_order_relaxed);
        launched_dn_ctas_.store(0u, std::memory_order_relaxed);
        baseline_gu_ctas_.store(0u, std::memory_order_relaxed);
        baseline_dn_ctas_.store(0u, std::memory_order_relaxed);
        for (auto& v : hits_by_rows_) v.store(0u, std::memory_order_relaxed);
        for (auto& v : fallbacks_by_reason_) v.store(0u, std::memory_order_relaxed);
    }

private:
    std::atomic<std::uint64_t> hits_{0};
    std::atomic<std::uint64_t> hits_single_step_{0};
    std::atomic<std::uint64_t> hits_multi_step_{0};
    std::atomic<std::uint64_t> fallbacks_{0};
    std::atomic<std::uint64_t> launched_gu_ctas_{0};
    std::atomic<std::uint64_t> launched_dn_ctas_{0};
    std::atomic<std::uint64_t> baseline_gu_ctas_{0};
    std::atomic<std::uint64_t> baseline_dn_ctas_{0};
    std::atomic<std::uint64_t> hits_by_rows_[17]{};
    std::atomic<std::uint64_t> fallbacks_by_reason_[static_cast<std::size_t>(BypassReason::Count)]{};
};

inline void append_fmt(char* buf, std::size_t cap, std::size_t& used, const char* fmt, ...) noexcept {
    if (buf == nullptr || cap == 0 || used + 1u >= cap) return;
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf + used, cap - used, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    const std::size_t add = static_cast<std::size_t>(n);
    used = (add >= cap - used) ? (cap - 1u) : (used + add);
}

inline void render_telemetry_line(char* buf, std::size_t cap, const PolicyConfig& cfg,
                                  const TelemetrySnapshot& s) noexcept {
    if (buf == nullptr || cap == 0) return;
    buf[0] = '\0';
    std::size_t used = 0;
    append_fmt(buf, cap, used,
               "moe-turbo: active_rows mode=%s trace=%d hits=%llu (s1=%llu multi=%llu) fb=%llu "
               "gu_ctas=%llu/%llu dn_ctas=%llu/%llu",
               mode_name(cfg.mode), cfg.trace ? 1 : 0,
               static_cast<unsigned long long>(s.hits),
               static_cast<unsigned long long>(s.hits_single_step),
               static_cast<unsigned long long>(s.hits_multi_step),
               static_cast<unsigned long long>(s.fallbacks),
               static_cast<unsigned long long>(s.launched_gu_ctas),
               static_cast<unsigned long long>(s.baseline_gu_ctas),
               static_cast<unsigned long long>(s.launched_dn_ctas),
               static_cast<unsigned long long>(s.baseline_dn_ctas));
    if (s.device_counters_ok) {
        append_fmt(buf, cap, used,
                   " dev_execs=%llu hot_grps=%llu hot_ent=%llu cold_slots=%llu invalid=%llu "
                   "all_cold=%llu all_hot=%llu gu_tiles=%llu dn_tiles=%llu",
                   static_cast<unsigned long long>(s.device.plan_execs),
                   static_cast<unsigned long long>(s.device.hot_groups_sum),
                   static_cast<unsigned long long>(s.device.hot_entries_sum),
                   static_cast<unsigned long long>(s.device.cold_slots_sum),
                   static_cast<unsigned long long>(s.device.invalid_slots_sum),
                   static_cast<unsigned long long>(s.device.all_cold_execs),
                   static_cast<unsigned long long>(s.device.all_hot_execs),
                   static_cast<unsigned long long>(s.device.gu_active_tiles),
                   static_cast<unsigned long long>(s.device.dn_active_tiles));
    }
    append_fmt(buf, cap, used, " rows={");
    bool first = true;
    for (int r = 1; r <= 16; ++r) {
        const std::uint64_t c = s.hits_by_rows[static_cast<std::size_t>(r)];
        if (c == 0u) continue;
        append_fmt(buf, cap, used, "%s%d:%llu", first ? "" : ",", r, static_cast<unsigned long long>(c));
        first = false;
    }
    append_fmt(buf, cap, used, "} fallbacks={");
    first = true;
    for (std::size_t i = 1; i < static_cast<std::size_t>(BypassReason::Count); ++i) {
        const std::uint64_t c = s.fallbacks_by_reason[i];
        if (c == 0u) continue;
        append_fmt(buf, cap, used, "%s%s:%llu", first ? "" : ",",
                   bypass_name(static_cast<BypassReason>(i)), static_cast<unsigned long long>(c));
        first = false;
    }
    append_fmt(buf, cap, used, "}\n");
}

}  // namespace moe_turbo::experts::compute::active_rows
