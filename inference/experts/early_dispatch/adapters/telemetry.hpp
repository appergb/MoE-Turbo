#pragma once

// Lock-free atomic host telemetry adapter implementing TelemetrySink, plus a
// deterministic one-line stderr formatter for teardown and verification.

#include "../domain/ports.hpp"

#include <atomic>
#include <cstdarg>
#include <cstddef>
#include <cstdio>

namespace moe_turbo::experts::early_dispatch {

class AtomicTelemetryAdapter final : public TelemetrySink {
public:
    void note_pre_bell_hit(const PreBellPlan& plan) noexcept override {
        pre_bell_hits_.fetch_add(1u, std::memory_order_relaxed);
        if (plan.run_sh_gate_cta) pre_bell_with_shgate_.fetch_add(1u, std::memory_order_relaxed);
        if (plan.defer_sh_gate) pre_bell_deferred_shgate_.fetch_add(1u, std::memory_order_relaxed);
        if (plan.build_groups) pre_bell_with_groups_.fetch_add(1u, std::memory_order_relaxed);
        if (plan.rows >= 1 && plan.rows <= kMaxRows) {
            pre_bell_rows_[static_cast<std::size_t>(plan.rows)].fetch_add(1u, std::memory_order_relaxed);
        }
    }

    void note_pre_bell_fallback(BypassReason reason) noexcept override {
        if (reason == BypassReason::None || reason == BypassReason::Disabled) return;
        pre_bell_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
        const std::size_t idx = bypass_index(reason);
        if (idx < static_cast<std::size_t>(BypassReason::Count)) {
            fallback_by_reason_[idx].fetch_add(1u, std::memory_order_relaxed);
        }
    }

    void note_return_hit(int elements) noexcept override {
        return_hits_.fetch_add(1u, std::memory_order_relaxed);
        if (elements > 0) {
            return_bytes_.fetch_add(static_cast<std::uint64_t>(elements) * sizeof(float),
                                    std::memory_order_relaxed);
        }
    }

    void note_return_fallback(BypassReason reason) noexcept override {
        if (reason == BypassReason::None || reason == BypassReason::Disabled) return;
        return_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
        const std::size_t idx = bypass_index(reason);
        if (idx < static_cast<std::size_t>(BypassReason::Count)) {
            fallback_by_reason_[idx].fetch_add(1u, std::memory_order_relaxed);
        }
    }

    TelemetrySnapshot snapshot() const noexcept override {
        TelemetrySnapshot s{};
        s.pre_bell_hits = pre_bell_hits_.load(std::memory_order_relaxed);
        s.pre_bell_fallbacks = pre_bell_fallbacks_.load(std::memory_order_relaxed);
        s.pre_bell_with_shgate = pre_bell_with_shgate_.load(std::memory_order_relaxed);
        s.pre_bell_deferred_shgate = pre_bell_deferred_shgate_.load(std::memory_order_relaxed);
        s.pre_bell_with_groups = pre_bell_with_groups_.load(std::memory_order_relaxed);
        for (int r = 0; r <= kMaxRows; ++r) {
            s.pre_bell_rows[static_cast<std::size_t>(r)] =
                pre_bell_rows_[static_cast<std::size_t>(r)].load(std::memory_order_relaxed);
        }
        s.return_hits = return_hits_.load(std::memory_order_relaxed);
        s.return_fallbacks = return_fallbacks_.load(std::memory_order_relaxed);
        s.return_bytes = return_bytes_.load(std::memory_order_relaxed);
        for (std::size_t i = 0; i < static_cast<std::size_t>(BypassReason::Count); ++i) {
            s.fallback_by_reason[i] = fallback_by_reason_[i].load(std::memory_order_relaxed);
        }
        return s;
    }

    void reset() noexcept override {
        pre_bell_hits_.store(0u, std::memory_order_relaxed);
        pre_bell_fallbacks_.store(0u, std::memory_order_relaxed);
        pre_bell_with_shgate_.store(0u, std::memory_order_relaxed);
        pre_bell_deferred_shgate_.store(0u, std::memory_order_relaxed);
        pre_bell_with_groups_.store(0u, std::memory_order_relaxed);
        for (auto& v : pre_bell_rows_) v.store(0u, std::memory_order_relaxed);
        return_hits_.store(0u, std::memory_order_relaxed);
        return_fallbacks_.store(0u, std::memory_order_relaxed);
        return_bytes_.store(0u, std::memory_order_relaxed);
        for (auto& v : fallback_by_reason_) v.store(0u, std::memory_order_relaxed);
    }

private:
    std::atomic<std::uint64_t> pre_bell_hits_{0};
    std::atomic<std::uint64_t> pre_bell_fallbacks_{0};
    std::atomic<std::uint64_t> pre_bell_with_shgate_{0};
    std::atomic<std::uint64_t> pre_bell_deferred_shgate_{0};
    std::atomic<std::uint64_t> pre_bell_with_groups_{0};
    std::atomic<std::uint64_t> pre_bell_rows_[kMaxRows + 1]{};
    std::atomic<std::uint64_t> return_hits_{0};
    std::atomic<std::uint64_t> return_fallbacks_{0};
    std::atomic<std::uint64_t> return_bytes_{0};
    std::atomic<std::uint64_t> fallback_by_reason_[static_cast<std::size_t>(BypassReason::Count)]{};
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

/// Format a deterministic one-line teardown summary for stderr / verification.
inline void render_telemetry_line(char* buf, std::size_t cap, const PolicyConfig& cfg,
                                  const TelemetrySnapshot& s) noexcept {
    if (buf == nullptr || cap == 0) return;
    buf[0] = '\0';
    std::size_t used = 0;
    append_fmt(buf, cap, used,
               "moe-turbo: early_dispatch mode=%s trace=%d "
               "pre_bell_hits=%llu pre_bell_fb=%llu shgate_cta=%llu shgate_defer=%llu grp_fused=%llu "
               "return_hits=%llu return_fb=%llu return_bytes=%llu",
               mode_name(cfg.mode), cfg.trace ? 1 : 0,
               static_cast<unsigned long long>(s.pre_bell_hits),
               static_cast<unsigned long long>(s.pre_bell_fallbacks),
               static_cast<unsigned long long>(s.pre_bell_with_shgate),
               static_cast<unsigned long long>(s.pre_bell_deferred_shgate),
               static_cast<unsigned long long>(s.pre_bell_with_groups),
               static_cast<unsigned long long>(s.return_hits),
               static_cast<unsigned long long>(s.return_fallbacks),
               static_cast<unsigned long long>(s.return_bytes));
    if (s.device_counters_ok) {
        append_fmt(buf, cap, used,
                   " dev_bell_execs=%llu dev_rings=%llu dev_empty=%llu dev_aborts=%llu "
                   "dev_groups=%llu dev_ret_execs=%llu dev_ret_bytes=%llu",
                   static_cast<unsigned long long>(s.device_bell_execs),
                   static_cast<unsigned long long>(s.device_bell_rings),
                   static_cast<unsigned long long>(s.device_bell_empty),
                   static_cast<unsigned long long>(s.device_bell_aborts),
                   static_cast<unsigned long long>(s.device_bell_groups),
                   static_cast<unsigned long long>(s.device_return_execs),
                   static_cast<unsigned long long>(s.device_return_bytes));
    }
    append_fmt(buf, cap, used, " rows={");
    bool first = true;
    for (int r = 1; r <= kMaxRows; ++r) {
        const std::uint64_t c = s.pre_bell_rows[static_cast<std::size_t>(r)];
        if (c == 0) continue;
        append_fmt(buf, cap, used, "%s%d:%llu", first ? "" : ",", r, static_cast<unsigned long long>(c));
        first = false;
    }
    append_fmt(buf, cap, used, "} fallbacks={");
    first = true;
    for (std::size_t i = 1; i < static_cast<std::size_t>(BypassReason::Count); ++i) {
        const std::uint64_t c = s.fallback_by_reason[i];
        if (c == 0) continue;
        append_fmt(buf, cap, used, "%s%s:%llu", first ? "" : ",",
                   bypass_name(static_cast<BypassReason>(i)), static_cast<unsigned long long>(c));
        first = false;
    }
    append_fmt(buf, cap, used, "}\n");
}

}  // namespace moe_turbo::experts::early_dispatch
