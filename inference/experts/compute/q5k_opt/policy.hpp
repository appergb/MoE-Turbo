#pragma once

// Independent policy/telemetry for the Q5_K multi-row Opt-min slice.
//
// Default OFF.  MOE_TURBO_COLD_Q5K_OPT is parsed once (strict fail-closed):
//   unset / "" / 0 / off / false / no       disabled (original RowDot/align paths)
//   1 / on / q5kopt / true / yes            enabled (m >= 2 Q5_K gate/up/down)
//   observe / obs / shadow                  count would-be dispatches, no path change
// MOE_TURBO_COLD_Q5K_OPT_TRACE=1, observe, or a test override enables relaxed
// counters and an exit report; default On production path performs no atomics.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::q5k_opt {

enum class Mode : std::uint8_t { Off = 0, On = 1, Observe = 2 };

struct Config {
    Mode mode = Mode::Off;
};

struct Counters {
    std::uint64_t attempts = 0;
    std::uint64_t gu_calls = 0;
    std::uint64_t gu_rows = 0;
    std::uint64_t gu_chunks = 0;
    std::uint64_t down_calls = 0;
    std::uint64_t down_rows = 0;
    std::uint64_t down_chunks = 0;
    std::uint64_t would_gu_calls = 0;
    std::uint64_t would_gu_rows = 0;
    std::uint64_t would_gu_chunks = 0;
    std::uint64_t would_down_calls = 0;
    std::uint64_t would_down_rows = 0;
    std::uint64_t would_down_chunks = 0;
    std::uint64_t fallback_disabled = 0;
    std::uint64_t fallback_single = 0;
    std::uint64_t fallback_isa = 0;
    std::uint64_t fallback_shape = 0;
};

namespace detail {

inline bool blank(char c) noexcept { return c == ' ' || c == '\t'; }

inline char lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool equals(const char* s, std::size_t n, const char* lit) noexcept {
    std::size_t i = 0;
    for (; i < n && lit[i] != '\0'; ++i)
        if (lower(s[i]) != lit[i]) return false;
    return i == n && lit[i] == '\0';
}

}  // namespace detail

inline Config parse_config(const char* raw, bool* ok = nullptr) noexcept {
    Config out;
    if (ok) *ok = true;
    if (!raw || raw[0] == '\0') return out;
    const std::size_t len = std::strlen(raw);
    std::size_t b = 0, e = len;
    while (b < e && detail::blank(raw[b])) ++b;
    while (e > b && detail::blank(raw[e - 1])) --e;
    if (b == e) {
        if (ok) *ok = false;
        return {};
    }
    const char* tok = raw + b;
    const std::size_t n = e - b;
    if (detail::equals(tok, n, "0") || detail::equals(tok, n, "off") || detail::equals(tok, n, "false") ||
        detail::equals(tok, n, "no")) {
        out.mode = Mode::Off;
    } else if (detail::equals(tok, n, "1") || detail::equals(tok, n, "on") ||
               detail::equals(tok, n, "q5kopt") || detail::equals(tok, n, "true") ||
               detail::equals(tok, n, "yes")) {
        out.mode = Mode::On;
    } else if (detail::equals(tok, n, "observe") || detail::equals(tok, n, "obs") ||
               detail::equals(tok, n, "shadow")) {
        out.mode = Mode::Observe;
    } else {
        if (ok) *ok = false;
        return {};
    }
    return out;
}

namespace detail {

inline std::atomic<int>& override_slot() noexcept {
    static std::atomic<int> slot{-1};
    return slot;
}

inline Config& override_storage() noexcept {
    static Config cfg{};
    return cfg;
}

inline const char* env_raw() noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    return std::getenv("MOE_TURBO_COLD_Q5K_OPT");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
}

inline bool env_trace_cached() noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* raw = std::getenv("MOE_TURBO_COLD_Q5K_OPT_TRACE");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return raw && raw[0] == '1' && raw[1] == '\0';
}

inline Config env_config_cached() noexcept {
    bool ok = true;
    Config c = parse_config(env_raw(), &ok);
    if (!ok) return Config{};
    return c;
}

}  // namespace detail

inline Config active_config() noexcept {
    if (detail::override_slot().load(std::memory_order_acquire) >= 0) return detail::override_storage();
    static const Config cfg = detail::env_config_cached();
    return cfg;
}

inline bool probe_enabled() noexcept { return active_config().mode != Mode::Off; }

inline bool trace_enabled() noexcept {
    const Config cfg = active_config();
    if (cfg.mode == Mode::Off) return false;
    if (cfg.mode == Mode::Observe) return true;
    if (detail::override_slot().load(std::memory_order_acquire) >= 0) return true;
    static const bool env_trace = detail::env_trace_cached();
    return env_trace;
}

inline void set_override(const Config& cfg) noexcept {
    detail::override_storage() = cfg;
    detail::override_slot().store(1, std::memory_order_release);
}

inline void reset_override() noexcept { detail::override_slot().store(-1, std::memory_order_release); }

struct Telemetry {
    std::atomic<std::uint64_t> attempts{0}, gu_calls{0}, gu_rows{0}, gu_chunks{0};
    std::atomic<std::uint64_t> down_calls{0}, down_rows{0}, down_chunks{0};
    std::atomic<std::uint64_t> would_gu_calls{0}, would_gu_rows{0}, would_gu_chunks{0};
    std::atomic<std::uint64_t> would_down_calls{0}, would_down_rows{0}, would_down_chunks{0};
    std::atomic<std::uint64_t> fallback_disabled{0}, fallback_single{0}, fallback_isa{0}, fallback_shape{0};
    std::atomic<bool> report_on_exit{false};

    void reset() noexcept {
        attempts = 0; gu_calls = 0; gu_rows = 0; gu_chunks = 0;
        down_calls = 0; down_rows = 0; down_chunks = 0;
        would_gu_calls = 0; would_gu_rows = 0; would_gu_chunks = 0;
        would_down_calls = 0; would_down_rows = 0; would_down_chunks = 0;
        fallback_disabled = 0; fallback_single = 0; fallback_isa = 0; fallback_shape = 0;
        report_on_exit.store(false, std::memory_order_relaxed);
    }

    Counters snapshot() const noexcept {
        Counters c;
        c.attempts = attempts.load(std::memory_order_relaxed);
        c.gu_calls = gu_calls.load(std::memory_order_relaxed);
        c.gu_rows = gu_rows.load(std::memory_order_relaxed);
        c.gu_chunks = gu_chunks.load(std::memory_order_relaxed);
        c.down_calls = down_calls.load(std::memory_order_relaxed);
        c.down_rows = down_rows.load(std::memory_order_relaxed);
        c.down_chunks = down_chunks.load(std::memory_order_relaxed);
        c.would_gu_calls = would_gu_calls.load(std::memory_order_relaxed);
        c.would_gu_rows = would_gu_rows.load(std::memory_order_relaxed);
        c.would_gu_chunks = would_gu_chunks.load(std::memory_order_relaxed);
        c.would_down_calls = would_down_calls.load(std::memory_order_relaxed);
        c.would_down_rows = would_down_rows.load(std::memory_order_relaxed);
        c.would_down_chunks = would_down_chunks.load(std::memory_order_relaxed);
        c.fallback_disabled = fallback_disabled.load(std::memory_order_relaxed);
        c.fallback_single = fallback_single.load(std::memory_order_relaxed);
        c.fallback_isa = fallback_isa.load(std::memory_order_relaxed);
        c.fallback_shape = fallback_shape.load(std::memory_order_relaxed);
        return c;
    }

    void report_to(FILE* out) const noexcept {
        if (!out) return;
        const Counters c = snapshot();
        std::fprintf(out,
                     "moe-turbo: cold_q5k_opt: attempts=%llu gu_calls=%llu gu_rows=%llu gu_chunks=%llu "
                     "down_calls=%llu down_rows=%llu down_chunks=%llu would_gu_calls=%llu would_gu_rows=%llu "
                     "would_gu_chunks=%llu would_down_calls=%llu would_down_rows=%llu would_down_chunks=%llu "
                     "fallback(disabled=%llu single=%llu isa=%llu shape=%llu)\n",
                     static_cast<unsigned long long>(c.attempts), static_cast<unsigned long long>(c.gu_calls),
                     static_cast<unsigned long long>(c.gu_rows), static_cast<unsigned long long>(c.gu_chunks),
                     static_cast<unsigned long long>(c.down_calls),
                     static_cast<unsigned long long>(c.down_rows),
                     static_cast<unsigned long long>(c.down_chunks),
                     static_cast<unsigned long long>(c.would_gu_calls),
                     static_cast<unsigned long long>(c.would_gu_rows),
                     static_cast<unsigned long long>(c.would_gu_chunks),
                     static_cast<unsigned long long>(c.would_down_calls),
                     static_cast<unsigned long long>(c.would_down_rows),
                     static_cast<unsigned long long>(c.would_down_chunks),
                     static_cast<unsigned long long>(c.fallback_disabled),
                     static_cast<unsigned long long>(c.fallback_single),
                     static_cast<unsigned long long>(c.fallback_isa),
                     static_cast<unsigned long long>(c.fallback_shape));
    }
};

struct TelemetryReporter {
    Telemetry* t;
    ~TelemetryReporter() {
        if (t && t->report_on_exit.load(std::memory_order_relaxed)) t->report_to(stderr);
    }
};

inline Telemetry& telemetry() noexcept {
    static Telemetry t;
    static TelemetryReporter rep{&t};
    return t;
}

inline Counters snapshot() noexcept { return telemetry().snapshot(); }
inline void reset_telemetry() noexcept { telemetry().reset(); }

}  // namespace moe_turbo::q5k_opt
