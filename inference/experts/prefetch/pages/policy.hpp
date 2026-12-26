#pragma once

// Policy, strict parser and conserved telemetry for the cold-expert page
// prefetch slice (MOE_TURBO_COLD_PAGES).
//
// Default OFF.  On first use the environment is parsed once and cached; the
// production On path performs no atomics unless MOE_TURBO_COLD_PAGES_TRACE=1.
//
//   unset / "" / 0 / off / false / no       disabled
//   1 / on / true / yes / pages             enabled
//   observe / obs / shadow                  count candidates, never prefetch
//
// Optional comma-separated key=value tokens after the mode:
//   gu=1|0        next-run gate/up page hints (default 1)
//   down=1|0      next-run down page hints (default 1)
//   wait=1|0      prefetch the blocked down stripe while waiting on the
//                 cross-core hidden-ready release (default 1)
//   window=1..3   deterministic number of upcoming runs per task (default 1)
//   lines=1..8    cache lines touched at each 4 KiB page entry (default 2)
//   multi_lines=0..8  additional page-entry lines for reused runs (default 2)
//   multi_min=2..16   reuse count that selects multi_lines (default 2)
//   budget_kib=1..64  line budget per matrix per task (default 4)
//   hint=t2|t1|t0 prefetch level (default t2 = LLC)
//   trace=1|0     include the On path in telemetry (default 0)
//
// Invalid, duplicate, empty or unknown tokens fail closed to Off.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::prefetch::pages {

enum class Mode : std::uint8_t { Off = 0, On = 1, Observe = 2 };
enum class Hint : std::uint8_t { T2 = 0, T1 = 1, T0 = 2 };

struct Config {
    Mode mode = Mode::Off;
    bool gu = true;
    bool down = true;
    bool wait = true;
    std::uint8_t window = 1;
    std::uint8_t lines = 2;
    std::uint8_t multi_lines = 2;
    std::uint8_t multi_min = 2;
    std::uint16_t budget_kib = 4;
    Hint hint = Hint::T2;
    bool trace = false;
};

struct Counters {
    std::uint64_t tasks = 0;
    std::uint64_t gu_tasks = 0;
    std::uint64_t down_tasks = 0;
    std::uint64_t wait_calls = 0;
    std::uint64_t gu_targets = 0;
    std::uint64_t gu_multi_targets = 0;
    std::uint64_t gu_lines = 0;
    std::uint64_t gu_bytes = 0;
    std::uint64_t down_targets = 0;
    std::uint64_t down_multi_targets = 0;
    std::uint64_t down_lines = 0;
    std::uint64_t down_bytes = 0;
    std::uint64_t wait_events = 0;
    std::uint64_t wait_prefetched = 0;
    std::uint64_t wait_lines = 0;
    std::uint64_t wait_bytes = 0;
    std::uint64_t wait_spins = 0;
    std::uint64_t would_gu_targets = 0;
    std::uint64_t would_gu_multi_targets = 0;
    std::uint64_t would_gu_lines = 0;
    std::uint64_t would_gu_bytes = 0;
    std::uint64_t would_down_targets = 0;
    std::uint64_t would_down_multi_targets = 0;
    std::uint64_t would_down_lines = 0;
    std::uint64_t would_down_bytes = 0;
    std::uint64_t would_wait_events = 0;
    std::uint64_t would_wait_lines = 0;
    std::uint64_t would_wait_bytes = 0;
    std::uint64_t wait_ready = 0;
    std::uint64_t skip_no_next = 0;
    std::uint64_t skip_late = 0;
    std::uint64_t skip_tmac = 0;
    std::uint64_t skip_null = 0;
    std::uint64_t skip_bounds = 0;
    std::uint64_t skip_wait_disabled = 0;
    std::uint64_t skip_wait_covered = 0;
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

inline bool parse_bool(const char* s, std::size_t n, bool& out) noexcept {
    if (equals(s, n, "1") || equals(s, n, "on") || equals(s, n, "true") || equals(s, n, "yes")) {
        out = true;
        return true;
    }
    if (equals(s, n, "0") || equals(s, n, "off") || equals(s, n, "false") || equals(s, n, "no")) {
        out = false;
        return true;
    }
    return false;
}

inline bool parse_uint(const char* s, std::size_t n, std::uint64_t& out) noexcept {
    if (n == 0) return false;
    std::uint64_t v = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const char c = s[i];
        if (c < '0' || c > '9') return false;
        const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
        if (v > (UINT64_MAX - d) / 10u) return false;
        v = v * 10u + d;
    }
    out = v;
    return true;
}

inline bool parse_mode(const char* s, std::size_t n, Mode& out) noexcept {
    if (equals(s, n, "0") || equals(s, n, "off") || equals(s, n, "false") || equals(s, n, "no")) {
        out = Mode::Off;
        return true;
    }
    if (equals(s, n, "1") || equals(s, n, "on") || equals(s, n, "true") || equals(s, n, "yes") ||
        equals(s, n, "pages")) {
        out = Mode::On;
        return true;
    }
    if (equals(s, n, "observe") || equals(s, n, "obs") || equals(s, n, "shadow")) {
        out = Mode::Observe;
        return true;
    }
    return false;
}

inline bool parse_hint(const char* s, std::size_t n, Hint& out) noexcept {
    if (equals(s, n, "t2") || equals(s, n, "llc") || equals(s, n, "l3")) {
        out = Hint::T2;
        return true;
    }
    if (equals(s, n, "t1") || equals(s, n, "l2")) {
        out = Hint::T1;
        return true;
    }
    if (equals(s, n, "t0") || equals(s, n, "l1")) {
        out = Hint::T0;
        return true;
    }
    return false;
}

inline const char* env_raw() noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    return std::getenv("MOE_TURBO_COLD_PAGES");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
}

}  // namespace detail

inline Config parse_config(const char* raw, bool* ok = nullptr) noexcept {
    Config out;
    if (ok) *ok = true;
    if (!raw || raw[0] == '\0') return out;

    const std::size_t len = std::strlen(raw);
    if (raw[len - 1] == ',' || raw[len - 1] == ';') {
        if (ok) *ok = false;
        return {};
    }
    std::size_t pos = 0;
    bool mode_seen = false;
    bool gu_seen = false, down_seen = false, wait_seen = false, window_seen = false;
    bool lines_seen = false, multi_lines_seen = false, multi_min_seen = false;
    bool budget_seen = false, hint_seen = false, trace_seen = false;
    int tokens = 0;

    while (pos < len) {
        ++tokens;
        if (tokens > 16) {
            if (ok) *ok = false;
            return {};
        }
        const std::size_t raw_start = pos;
        while (pos < len && raw[pos] != ',' && raw[pos] != ';') ++pos;
        std::size_t b = raw_start, e = pos;
        while (b < e && detail::blank(raw[b])) ++b;
        while (e > b && detail::blank(raw[e - 1])) --e;
        if (pos < len) ++pos;
        if (b == e) {
            if (ok) *ok = false;
            return {};
        }
        const char* tok = raw + b;
        const std::size_t n = e - b;
        const char* eq = static_cast<const char*>(std::memchr(tok, '=', n));
        if (!eq) {
            if (mode_seen) {
                if (ok) *ok = false;
                return {};
            }
            if (!detail::parse_mode(tok, n, out.mode)) {
                if (ok) *ok = false;
                return {};
            }
            mode_seen = true;
            continue;
        }
        if (!mode_seen) {
            if (ok) *ok = false;
            return {};
        }
        const std::size_t klen = static_cast<std::size_t>(eq - tok);
        const char* v = eq + 1;
        std::size_t vb = 0, ve = n - klen - 1;
        std::size_t kb = 0, ke = klen;
        while (kb < ke && detail::blank(tok[kb])) ++kb;
        while (ke > kb && detail::blank(tok[ke - 1])) --ke;
        while (vb < ve && detail::blank(v[vb])) ++vb;
        while (ve > vb && detail::blank(v[ve - 1])) --ve;
        if (kb == ke || vb == ve) {
            if (ok) *ok = false;
            return {};
        }
        const char* key = tok + kb;
        const std::size_t kn = ke - kb;
        const char* val = v + vb;
        const std::size_t vn = ve - vb;

        auto mark = [&](bool& seen) -> bool {
            if (seen) return false;
            seen = true;
            return true;
        };
        if (detail::equals(key, kn, "gu")) {
            if (!mark(gu_seen) || !detail::parse_bool(val, vn, out.gu)) {
                if (ok) *ok = false;
                return {};
            }
        } else if (detail::equals(key, kn, "down")) {
            if (!mark(down_seen) || !detail::parse_bool(val, vn, out.down)) {
                if (ok) *ok = false;
                return {};
            }
        } else if (detail::equals(key, kn, "wait")) {
            if (!mark(wait_seen) || !detail::parse_bool(val, vn, out.wait)) {
                if (ok) *ok = false;
                return {};
            }
        } else if (detail::equals(key, kn, "window")) {
            std::uint64_t u = 0;
            if (!mark(window_seen) || !detail::parse_uint(val, vn, u) || u < 1 || u > 3) {
                if (ok) *ok = false;
                return {};
            }
            out.window = static_cast<std::uint8_t>(u);
        } else if (detail::equals(key, kn, "lines")) {
            std::uint64_t u = 0;
            if (!mark(lines_seen) || !detail::parse_uint(val, vn, u) || u < 1 || u > 8) {
                if (ok) *ok = false;
                return {};
            }
            out.lines = static_cast<std::uint8_t>(u);
        } else if (detail::equals(key, kn, "multi_lines")) {
            std::uint64_t u = 0;
            if (!mark(multi_lines_seen) || !detail::parse_uint(val, vn, u) || u > 8) {
                if (ok) *ok = false;
                return {};
            }
            out.multi_lines = static_cast<std::uint8_t>(u);
        } else if (detail::equals(key, kn, "multi_min")) {
            std::uint64_t u = 0;
            if (!mark(multi_min_seen) || !detail::parse_uint(val, vn, u) || u < 2 || u > 16) {
                if (ok) *ok = false;
                return {};
            }
            out.multi_min = static_cast<std::uint8_t>(u);
        } else if (detail::equals(key, kn, "budget_kib")) {
            std::uint64_t u = 0;
            if (!mark(budget_seen) || !detail::parse_uint(val, vn, u) || u < 1 || u > 64) {
                if (ok) *ok = false;
                return {};
            }
            out.budget_kib = static_cast<std::uint16_t>(u);
        } else if (detail::equals(key, kn, "hint")) {
            if (!mark(hint_seen) || !detail::parse_hint(val, vn, out.hint)) {
                if (ok) *ok = false;
                return {};
            }
        } else if (detail::equals(key, kn, "trace")) {
            if (!mark(trace_seen) || !detail::parse_bool(val, vn, out.trace)) {
                if (ok) *ok = false;
                return {};
            }
        } else {
            if (ok) *ok = false;
            return {};
        }
    }
    if (!mode_seen) {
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

inline Config env_config_cached() noexcept {
    const char* raw = env_raw();
    bool ok = true;
    Config c = parse_config(raw, &ok);
    if (!ok) return Config{};
    return c;
}

inline bool env_trace_cached() noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* raw = std::getenv("MOE_TURBO_COLD_PAGES_TRACE");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return raw && raw[0] == '1' && raw[1] == '\0';
}

}  // namespace detail

inline Config active_config() noexcept {
    if (detail::override_slot().load(std::memory_order_acquire) >= 0) return detail::override_storage();
    static const Config cfg = detail::env_config_cached();
    return cfg;
}

inline bool probe_enabled() noexcept {
    return active_config().mode != Mode::Off;
}

inline bool trace_enabled() noexcept {
    const Config cfg = active_config();
    if (cfg.mode == Mode::Off) return false;
    if (cfg.mode == Mode::Observe || cfg.trace) return true;
    if (detail::override_slot().load(std::memory_order_acquire) >= 0) return true;
    static const bool env_trace = detail::env_trace_cached();
    return env_trace;
}

inline void set_override(const Config& cfg) noexcept {
    detail::override_storage() = cfg;
    detail::override_slot().store(1, std::memory_order_release);
}

inline void reset_override() noexcept {
    detail::override_slot().store(-1, std::memory_order_release);
}

struct Telemetry {
    std::atomic<std::uint64_t> tasks{0}, gu_tasks{0}, down_tasks{0}, wait_calls{0};
    std::atomic<std::uint64_t> gu_targets{0}, gu_multi_targets{0}, gu_lines{0}, gu_bytes{0};
    std::atomic<std::uint64_t> down_targets{0}, down_multi_targets{0}, down_lines{0}, down_bytes{0};
    std::atomic<std::uint64_t> wait_events{0}, wait_prefetched{0}, wait_lines{0}, wait_bytes{0},
        wait_spins{0};
    std::atomic<std::uint64_t> would_gu_targets{0}, would_gu_multi_targets{0}, would_gu_lines{0},
        would_gu_bytes{0};
    std::atomic<std::uint64_t> would_down_targets{0}, would_down_multi_targets{0}, would_down_lines{0},
        would_down_bytes{0};
    std::atomic<std::uint64_t> would_wait_events{0}, would_wait_lines{0}, would_wait_bytes{0};
    std::atomic<std::uint64_t> wait_ready{0};
    std::atomic<std::uint64_t> skip_no_next{0}, skip_late{0}, skip_tmac{0}, skip_null{0},
        skip_bounds{0}, skip_wait_disabled{0}, skip_wait_covered{0};
    std::atomic<bool> report_on_exit{false};

    void reset() noexcept {
        tasks = 0; gu_tasks = 0; down_tasks = 0; wait_calls = 0;
        gu_targets = 0; gu_multi_targets = 0; gu_lines = 0; gu_bytes = 0;
        down_targets = 0; down_multi_targets = 0; down_lines = 0; down_bytes = 0;
        wait_events = 0; wait_prefetched = 0; wait_lines = 0; wait_bytes = 0; wait_spins = 0;
        would_gu_targets = 0; would_gu_multi_targets = 0; would_gu_lines = 0; would_gu_bytes = 0;
        would_down_targets = 0; would_down_multi_targets = 0; would_down_lines = 0; would_down_bytes = 0;
        would_wait_events = 0; would_wait_lines = 0; would_wait_bytes = 0;
        wait_ready = 0;
        skip_no_next = 0; skip_late = 0; skip_tmac = 0; skip_null = 0; skip_bounds = 0;
        skip_wait_disabled = 0; skip_wait_covered = 0;
        report_on_exit.store(false, std::memory_order_relaxed);
    }

    Counters snapshot() const noexcept {
        Counters c;
        c.tasks = tasks.load(std::memory_order_relaxed);
        c.gu_tasks = gu_tasks.load(std::memory_order_relaxed);
        c.down_tasks = down_tasks.load(std::memory_order_relaxed);
        c.wait_calls = wait_calls.load(std::memory_order_relaxed);
        c.gu_targets = gu_targets.load(std::memory_order_relaxed);
        c.gu_multi_targets = gu_multi_targets.load(std::memory_order_relaxed);
        c.gu_lines = gu_lines.load(std::memory_order_relaxed);
        c.gu_bytes = gu_bytes.load(std::memory_order_relaxed);
        c.down_targets = down_targets.load(std::memory_order_relaxed);
        c.down_multi_targets = down_multi_targets.load(std::memory_order_relaxed);
        c.down_lines = down_lines.load(std::memory_order_relaxed);
        c.down_bytes = down_bytes.load(std::memory_order_relaxed);
        c.wait_events = wait_events.load(std::memory_order_relaxed);
        c.wait_prefetched = wait_prefetched.load(std::memory_order_relaxed);
        c.wait_lines = wait_lines.load(std::memory_order_relaxed);
        c.wait_bytes = wait_bytes.load(std::memory_order_relaxed);
        c.wait_spins = wait_spins.load(std::memory_order_relaxed);
        c.would_gu_targets = would_gu_targets.load(std::memory_order_relaxed);
        c.would_gu_multi_targets = would_gu_multi_targets.load(std::memory_order_relaxed);
        c.would_gu_lines = would_gu_lines.load(std::memory_order_relaxed);
        c.would_gu_bytes = would_gu_bytes.load(std::memory_order_relaxed);
        c.would_down_targets = would_down_targets.load(std::memory_order_relaxed);
        c.would_down_multi_targets = would_down_multi_targets.load(std::memory_order_relaxed);
        c.would_down_lines = would_down_lines.load(std::memory_order_relaxed);
        c.would_down_bytes = would_down_bytes.load(std::memory_order_relaxed);
        c.would_wait_events = would_wait_events.load(std::memory_order_relaxed);
        c.would_wait_lines = would_wait_lines.load(std::memory_order_relaxed);
        c.would_wait_bytes = would_wait_bytes.load(std::memory_order_relaxed);
        c.wait_ready = wait_ready.load(std::memory_order_relaxed);
        c.skip_no_next = skip_no_next.load(std::memory_order_relaxed);
        c.skip_late = skip_late.load(std::memory_order_relaxed);
        c.skip_tmac = skip_tmac.load(std::memory_order_relaxed);
        c.skip_null = skip_null.load(std::memory_order_relaxed);
        c.skip_bounds = skip_bounds.load(std::memory_order_relaxed);
        c.skip_wait_disabled = skip_wait_disabled.load(std::memory_order_relaxed);
        c.skip_wait_covered = skip_wait_covered.load(std::memory_order_relaxed);
        return c;
    }

    void report_to(FILE* out) const noexcept {
        if (!out) return;
        const Counters c = snapshot();
        std::fprintf(
            out,
            "moe-turbo: cold_pages: tasks=%llu gu_tasks=%llu down_tasks=%llu wait_calls=%llu "
            "gu_targets=%llu gu_multi=%llu gu_lines=%llu gu_bytes=%llu "
            "down_targets=%llu down_multi=%llu down_lines=%llu down_bytes=%llu "
            "wait_events=%llu wait_prefetched=%llu wait_lines=%llu wait_bytes=%llu wait_spins=%llu "
            "wait_ready=%llu would_gu_targets=%llu would_gu_multi=%llu would_gu_lines=%llu "
            "would_gu_bytes=%llu would_down_targets=%llu would_down_multi=%llu would_down_lines=%llu "
            "would_down_bytes=%llu would_wait_events=%llu would_wait_lines=%llu "
            "would_wait_bytes=%llu skips(no_next=%llu late=%llu tmac=%llu null=%llu bounds=%llu "
            "wait_disabled=%llu wait_covered=%llu)\n",
            static_cast<unsigned long long>(c.tasks), static_cast<unsigned long long>(c.gu_tasks),
            static_cast<unsigned long long>(c.down_tasks), static_cast<unsigned long long>(c.wait_calls),
            static_cast<unsigned long long>(c.gu_targets), static_cast<unsigned long long>(c.gu_multi_targets),
            static_cast<unsigned long long>(c.gu_lines), static_cast<unsigned long long>(c.gu_bytes),
            static_cast<unsigned long long>(c.down_targets),
            static_cast<unsigned long long>(c.down_multi_targets),
            static_cast<unsigned long long>(c.down_lines), static_cast<unsigned long long>(c.down_bytes),
            static_cast<unsigned long long>(c.wait_events),
            static_cast<unsigned long long>(c.wait_prefetched),
            static_cast<unsigned long long>(c.wait_lines), static_cast<unsigned long long>(c.wait_bytes),
            static_cast<unsigned long long>(c.wait_spins), static_cast<unsigned long long>(c.wait_ready),
            static_cast<unsigned long long>(c.would_gu_targets),
            static_cast<unsigned long long>(c.would_gu_multi_targets),
            static_cast<unsigned long long>(c.would_gu_lines),
            static_cast<unsigned long long>(c.would_gu_bytes),
            static_cast<unsigned long long>(c.would_down_targets),
            static_cast<unsigned long long>(c.would_down_multi_targets),
            static_cast<unsigned long long>(c.would_down_lines),
            static_cast<unsigned long long>(c.would_down_bytes),
            static_cast<unsigned long long>(c.would_wait_events),
            static_cast<unsigned long long>(c.would_wait_lines),
            static_cast<unsigned long long>(c.would_wait_bytes),
            static_cast<unsigned long long>(c.skip_no_next), static_cast<unsigned long long>(c.skip_late),
            static_cast<unsigned long long>(c.skip_tmac), static_cast<unsigned long long>(c.skip_null),
            static_cast<unsigned long long>(c.skip_bounds),
            static_cast<unsigned long long>(c.skip_wait_disabled),
            static_cast<unsigned long long>(c.skip_wait_covered));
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

}  // namespace moe_turbo::prefetch::pages
