#pragma once

// Host-side policy and telemetry for the opt-in speculative-verification Q8
// projection L2 prefetch candidate (MOE_TURBO_VERIFY_Q8=1, default OFF).
//
// The prefetch only warms immutable q8_planes weight bytes already resident in
// VRAM into the 32 MiB L2 while a doorbell bell_add block waits for host
// experts. It never quantizes or rewrites activations/weights/scales and never
// changes projection kernels, their accumulation order, routing or outputs.
//
// Disabled: a single cached bool check per layer_head/moe_card; no allocations,
// atomics, CUDA queries or extra kernel launches.
//
// Optional independent knobs:
//   MOE_TURBO_VERIFY_Q8=1              enable (strict decimal "1")
//   MOE_TURBO_VERIFY_Q8_BUDGET_MIB=N   L2 prefetch byte budget in MiB (default 24, 0 disables)

#include "verify_q8_types.hpp"

#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::speculation::projection {

inline constexpr const char* kEnvName = "MOE_TURBO_VERIFY_Q8";
inline constexpr const char* kBudgetEnvName = "MOE_TURBO_VERIFY_Q8_BUDGET_MIB";
inline constexpr int kMaxBudgetMiB = 256;

/// Strict "1" opt-in; empty/other values are OFF.
inline constexpr bool parse_enabled(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

/// Strict decimal MiB in [0, 256]; invalid or empty uses `fallback`.
inline int parse_budget_mib(const char* raw, int fallback = kDefaultBudgetMiB) noexcept {
    if (raw == nullptr || raw[0] == '\0') return fallback;
    int value = 0;
    for (const char* p = raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return fallback;
        value = value * 10 + (*p - '0');
        if (value > kMaxBudgetMiB) return fallback;
    }
    return value;
}

inline std::atomic<int>& enabled_state() noexcept {
    static std::atomic<int> state{-1};
    return state;
}

inline bool enabled() noexcept {
    auto& state = enabled_state();
    int s = state.load(std::memory_order_relaxed);
    if (s < 0) {
        const int parsed = parse_enabled(std::getenv(kEnvName)) ? 1 : 0;
        int expected = -1;
        if (state.compare_exchange_strong(expected, parsed, std::memory_order_relaxed)) {
            s = parsed;
        } else {
            s = expected;
            if (s < 0) s = state.load(std::memory_order_relaxed);
        }
    }
    return s != 0;
}

/// Test hook: -1 = read env, 0 = force OFF, 1 = force ON.
inline void set_enabled_for_test(int mode) noexcept {
    enabled_state().store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

inline int budget_mib() noexcept {
    static const int mib = parse_budget_mib(std::getenv(kBudgetEnvName));
    return mib;
}

inline int budget_bytes() noexcept { return budget_mib() * 1024 * 1024; }

inline constexpr int parse_grid(const char* raw) noexcept {
    if (raw && raw[0] && !raw[1]) {
        if (raw[0] == '2' || raw[0] == '4' || raw[0] == '8') return raw[0] - '0';
    }
    return raw && raw[0] == '1' && raw[1] == '6' && !raw[2] ? 16 : 1;
}

inline int projection_grid() noexcept {
    static const int blocks = parse_grid(std::getenv("MOE_TURBO_VERIFY_Q8_GRID"));
    return blocks;
}

inline constexpr unsigned parse_hint_spacing(const char* raw) noexcept {
    if (raw && raw[0] && raw[1] && !raw[2]) {
        if (raw[0] == '3' && raw[1] == '2') return 32;
        if (raw[0] == '6' && raw[1] == '4') return 64;
    }
    return kPrefetchLineBytes;
}

inline unsigned hint_spacing() noexcept {
    static const auto bytes = parse_hint_spacing(std::getenv("MOE_TURBO_PROJECTION_SPACING"));
    return bytes;
}

inline constexpr std::size_t site_index(Site site) noexcept {
    return site == Site::Attn ? 1u : 0u;
}

struct Telemetry {
    std::atomic<std::uint64_t> hits{0};
    std::atomic<std::uint64_t> bytes{0};
    std::atomic<std::uint64_t> slices{0};
    std::atomic<std::uint64_t> fallback_calls{0};
    std::atomic<std::uint64_t> hits_by_site[2]{};
    std::atomic<std::uint64_t> bytes_by_site[2]{};
    std::atomic<std::uint64_t> hit_rows[kMaxVerifyRows + 1]{};
    std::atomic<std::uint64_t> bytes_rows[kMaxVerifyRows + 1]{};
    std::atomic<std::uint64_t> fallback_by_reason[static_cast<std::size_t>(Bypass::Count)]{};
};

inline Telemetry g_telemetry{};

inline void note_hit(const PrefetchDesc& desc) noexcept {
    if (!desc.valid()) return;
    const std::size_t si = site_index(static_cast<Site>(desc.site));
    g_telemetry.hits.fetch_add(1, std::memory_order_relaxed);
    g_telemetry.bytes.fetch_add(desc.total_bytes, std::memory_order_relaxed);
    g_telemetry.slices.fetch_add(desc.n_slices, std::memory_order_relaxed);
    g_telemetry.hits_by_site[si].fetch_add(1, std::memory_order_relaxed);
    g_telemetry.bytes_by_site[si].fetch_add(desc.total_bytes, std::memory_order_relaxed);
    if (desc.rows >= 1 && desc.rows <= kMaxVerifyRows) {
        g_telemetry.hit_rows[desc.rows].fetch_add(1, std::memory_order_relaxed);
        g_telemetry.bytes_rows[desc.rows].fetch_add(desc.total_bytes, std::memory_order_relaxed);
    }
}

inline void note_fallback(Bypass why) noexcept {
    if (why == Bypass::None) return;
    g_telemetry.fallback_calls.fetch_add(1, std::memory_order_relaxed);
    const std::size_t i = bypass_index(why);
    if (i < static_cast<std::size_t>(Bypass::Count)) {
        g_telemetry.fallback_by_reason[i].fetch_add(1, std::memory_order_relaxed);
    }
}

inline void reset_telemetry() noexcept {
    g_telemetry.hits.store(0, std::memory_order_relaxed);
    g_telemetry.bytes.store(0, std::memory_order_relaxed);
    g_telemetry.slices.store(0, std::memory_order_relaxed);
    g_telemetry.fallback_calls.store(0, std::memory_order_relaxed);
    for (auto& v : g_telemetry.hits_by_site) v.store(0, std::memory_order_relaxed);
    for (auto& v : g_telemetry.bytes_by_site) v.store(0, std::memory_order_relaxed);
    for (auto& v : g_telemetry.hit_rows) v.store(0, std::memory_order_relaxed);
    for (auto& v : g_telemetry.bytes_rows) v.store(0, std::memory_order_relaxed);
    for (auto& v : g_telemetry.fallback_by_reason) v.store(0, std::memory_order_relaxed);
}

inline constexpr std::uint64_t align_up_line(std::uint64_t p) noexcept {
    return (p + (kPrefetchLineBytes - 1u)) & ~std::uint64_t(kPrefetchLineBytes - 1u);
}

inline constexpr std::uint64_t align_down_line(std::uint64_t p) noexcept {
    return p & ~std::uint64_t(kPrefetchLineBytes - 1u);
}

/// Pure host descriptor builder. Selects Q8_0-plane attention projection
/// weights of the next layer, emits their fp16 scale plane before their int8
/// code plane (so a partial budget never strands scales), and trims every
/// slice to whole 128-byte L2 lines within `budget_bytes`.
inline Bypass build_prefetch_desc(const MatrixMeta* mats, int n_mats, int rows, int budget_bytes,
                                  Site site, PrefetchDesc& out) noexcept {
    out.clear();
    if (rows < 1 || rows > kMaxVerifyRows) return Bypass::RowsOutOfRange;
    if (budget_bytes < static_cast<int>(kPrefetchLineBytes)) return Bypass::BudgetZero;
    if (mats == nullptr || n_mats <= 0) return Bypass::MissingWeight;

    out.rows = static_cast<std::uint16_t>(rows);
    out.site = static_cast<std::uint8_t>(site);
    std::uint64_t remaining = static_cast<std::uint64_t>(budget_bytes);
    int valid = 0;
    int wrong_type = 0;

    const auto add_slice = [&](const std::uint8_t* base, std::uint64_t len) noexcept {
        if (len == 0 || remaining < kPrefetchLineBytes) return;
        const std::uint64_t raw = reinterpret_cast<std::uint64_t>(base);
        const std::uint64_t start = align_up_line(raw);
        const std::uint64_t end = align_down_line(raw + len);
        if (end <= start) return;
        const std::uint64_t avail = end - start;
        std::uint64_t take = avail < remaining ? avail : remaining;
        take = align_down_line(take);
        if (take < kPrefetchLineBytes) return;
        if (out.n_slices >= static_cast<std::uint32_t>(kMaxSlices)) return;
        out.slices[out.n_slices].ptr = start;
        out.slices[out.n_slices].bytes = static_cast<std::uint32_t>(take);
        ++out.n_slices;
        out.total_bytes += static_cast<std::uint32_t>(take);
        remaining -= take;
    };

    for (int i = 0; i < n_mats; ++i) {
        const MatrixMeta& m = mats[i];
        if (m.ptr == nullptr) continue;
        if (m.type != kQ8PlanesType) {
            ++wrong_type;
            continue;
        }
        if (m.n_in < 256 || (m.n_in & 255) != 0 || m.n_out <= 0 || (m.n_out & (kQ8Block - 1)) != 0)
            return Bypass::Shape;
        if ((reinterpret_cast<std::uintptr_t>(m.ptr) & 7u) != 0u) return Bypass::Alignment;

        const std::uint64_t codes = static_cast<std::uint64_t>(m.n_out) * static_cast<std::uint64_t>(m.n_in);
        const std::uint64_t scales =
            static_cast<std::uint64_t>(m.n_out) * static_cast<std::uint64_t>(m.n_in / kQ8Block) * 2u;
        if (codes == 0 || scales == 0) continue;
        if (out.n_slices + 2u > static_cast<std::uint32_t>(kMaxSlices)) return Bypass::SlicesOverflow;
        ++valid;

        const std::uint8_t* base = static_cast<const std::uint8_t*>(m.ptr);
        add_slice(base + codes, scales);
        add_slice(base, codes);
        if (remaining < kPrefetchLineBytes) break;
    }

    if (valid == 0) return wrong_type > 0 ? Bypass::NotQ8Planes : Bypass::MissingWeight;
    if (out.n_slices == 0) return Bypass::BudgetZero;
    return Bypass::None;
}

/// Append a formatted fragment to `buf`, keeping a terminating NUL.
inline void append_report(char* buf, std::size_t cap, std::size_t& used, const char* fmt, ...) noexcept {
    if (buf == nullptr || cap == 0 || used + 1 >= cap) return;
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf + used, cap - used, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    const std::size_t add = static_cast<std::size_t>(n);
    used = add >= cap - used ? cap - 1 : used + add;
}

/// Render one-line summary for process teardown and tests.
inline void render_report(char* buf, std::size_t cap, std::uint64_t device_execs, std::uint64_t device_bytes,
                          bool device_ok) noexcept {
    if (buf == nullptr || cap == 0) return;
    buf[0] = '\0';
    std::size_t used = 0;
    const auto& t = g_telemetry;
    append_report(buf, cap, used,
                  "moe-turbo: verify_q8 scheduled=%llu bytes=%llu slices=%llu fallback=%llu device_ok=%d "
                  "device_execs=%llu device_hint_bytes=%llu",
                  static_cast<unsigned long long>(t.hits.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(t.bytes.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(t.slices.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(t.fallback_calls.load(std::memory_order_relaxed)),
                  device_ok ? 1 : 0, static_cast<unsigned long long>(device_execs),
                  static_cast<unsigned long long>(device_bytes));
    append_report(buf, cap, used, " grid=%d spacing=%u rows={", projection_grid(), hint_spacing());
    bool first = true;
    for (int r = 1; r <= kMaxVerifyRows; ++r) {
        const auto h = t.hit_rows[r].load(std::memory_order_relaxed);
        if (h == 0) continue;
        append_report(buf, cap, used, "%s%d:%llu/%llu", first ? "" : ",", r,
                      static_cast<unsigned long long>(h),
                      static_cast<unsigned long long>(t.bytes_rows[r].load(std::memory_order_relaxed)));
        first = false;
    }
    append_report(buf, cap, used, "} fallbacks={");
    first = true;
    for (std::size_t i = 1; i < static_cast<std::size_t>(Bypass::Count); ++i) {
        const auto c = t.fallback_by_reason[i].load(std::memory_order_relaxed);
        if (c == 0) continue;
        append_report(buf, cap, used, "%s%s:%llu", first ? "" : ",", bypass_name(static_cast<Bypass>(i)),
                      static_cast<unsigned long long>(c));
        first = false;
    }
    append_report(buf, cap, used, "}\n");
}

/// Report host counters (optionally device-side launch counters); gated by env.
inline void report_if_enabled(std::uint64_t device_execs, std::uint64_t device_bytes, bool device_ok) noexcept {
    if (!enabled()) return;
    char line[1024];
    render_report(line, sizeof(line), device_execs, device_bytes, device_ok);
    if (line[0] != '\0') std::fputs(line, stderr);
}

}  // namespace moe_turbo::speculation::projection
