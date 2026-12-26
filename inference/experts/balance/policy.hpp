#pragma once

// Cold-expert single-use gate/up balance policy.
//
// Default OFF.  MOE_TURBO_COLD_BALANCE selects the fused gate+up row-pair kernel
// for cold experts used by exactly one token (m == 1), where the existing
// multi-token path cannot amortize activation loads across a second use:
//
//   unset / "" / 0 / off / false / no     disabled (baseline)
//   1 / on / fused / true / yes           enabled
//   observe / obs / shadow                count would-be fusions, no path change
//
// Optional comma-separated key after the mode:
//   types=both|all|q4k|q4|12|q5k|q5|13   restrict to one weight type
//   down=1|on|true|yes | 0|off|false|no   Q6_K single-use 16-row down tile (default on)
//
// The parser is strict and fail-closed: duplicate mode/type keys, unknown keys,
// empty tokens and malformed values select Off.  The environment is parsed once
// on first use; tests/benchmarks use the atomic override below.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::balance {

enum class Mode : std::uint8_t { Off = 0, On = 1, Observe = 2 };

struct Config {
    Mode mode = Mode::Off;
    bool q4k = true;
    bool q5k = true;
    bool down = true;
};

struct Counters {
    std::uint64_t attempts = 0;
    std::uint64_t fused_calls = 0;
    std::uint64_t fused_rows = 0;
    std::uint64_t would_fuse_calls = 0;
    std::uint64_t would_fuse_rows = 0;
    std::uint64_t fallback_uses = 0;
    std::uint64_t fallback_disabled = 0;
    std::uint64_t fallback_type = 0;
    std::uint64_t fallback_shape = 0;
    std::uint64_t fallback_isa = 0;
    std::uint64_t down_calls = 0;
    std::uint64_t down_rows = 0;
    std::uint64_t would_down_calls = 0;
    std::uint64_t would_down_rows = 0;
};

namespace detail {

inline bool blank(char c) noexcept { return c == ' ' || c == '\t'; }

inline bool token_equals(const char* s, std::size_t n, const char* literal) noexcept {
    std::size_t k = 0;
    for (; k < n && literal[k] != '\0'; ++k) {
        char a = s[k];
        char b = literal[k];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (a != b) return false;
    }
    return k == n && literal[k] == '\0';
}

inline bool parse_types_value(const char* s, std::size_t n, bool& q4k, bool& q5k) noexcept {
    if (token_equals(s, n, "both") || token_equals(s, n, "all")) {
        q4k = q5k = true;
        return true;
    }
    if (token_equals(s, n, "q4k") || token_equals(s, n, "q4") || token_equals(s, n, "12")) {
        q4k = true;
        q5k = false;
        return true;
    }
    if (token_equals(s, n, "q5k") || token_equals(s, n, "q5") || token_equals(s, n, "13")) {
        q4k = false;
        q5k = true;
        return true;
    }
    return false;
}

}  // namespace detail

inline Config parse_config(const char* raw, bool* ok = nullptr) noexcept {
    Config out;
    if (ok) *ok = true;
    if (!raw || raw[0] == '\0') return out;

    bool mode_seen = false;
    bool types_seen = false;
    bool down_seen = false;
    std::size_t pos = 0;
    std::size_t tokens = 0;
    while (true) {
        ++tokens;
        if (tokens > 8) {
            if (ok) *ok = false;
            return {};
        }
        const std::size_t start_raw = pos;
        while (raw[pos] != '\0' && raw[pos] != ',') ++pos;
        std::size_t begin = start_raw, end = pos;
        while (begin < end && detail::blank(raw[begin])) ++begin;
        while (end > begin && detail::blank(raw[end - 1])) --end;
        if (begin == end) {
            if (ok) *ok = false;
            return {};
        }
        const char* tok = raw + begin;
        const std::size_t len = end - begin;

        const char* eq = static_cast<const char*>(std::memchr(tok, '=', len));
        if (!eq) {
            if (mode_seen || types_seen) {
                if (ok) *ok = false;
                return {};
            }
            if (detail::token_equals(tok, len, "0") || detail::token_equals(tok, len, "off") ||
                detail::token_equals(tok, len, "false") || detail::token_equals(tok, len, "no")) {
                out.mode = Mode::Off;
            } else if (detail::token_equals(tok, len, "1") || detail::token_equals(tok, len, "on") ||
                       detail::token_equals(tok, len, "fused") || detail::token_equals(tok, len, "true") ||
                       detail::token_equals(tok, len, "yes")) {
                out.mode = Mode::On;
            } else if (detail::token_equals(tok, len, "observe") || detail::token_equals(tok, len, "obs") ||
                       detail::token_equals(tok, len, "shadow")) {
                out.mode = Mode::Observe;
            } else {
                if (ok) *ok = false;
                return {};
            }
            mode_seen = true;
        } else {
            const std::size_t key_len = static_cast<std::size_t>(eq - tok);
            const char* val = eq + 1;
            const std::size_t val_len = len - key_len - 1;
            if (!mode_seen || key_len == 0 || val_len == 0) {
                // keys must follow the mode token
                if (ok) *ok = false;
                return {};
            }
            if (detail::token_equals(tok, key_len, "types")) {
                if (types_seen) {
                    if (ok) *ok = false;
                    return {};
                }
                bool q4k = true, q5k = true;
                if (!detail::parse_types_value(val, val_len, q4k, q5k)) {
                    if (ok) *ok = false;
                    return {};
                }
                out.q4k = q4k;
                out.q5k = q5k;
                types_seen = true;
            } else if (detail::token_equals(tok, key_len, "down")) {
                if (down_seen) {
                    if (ok) *ok = false;
                    return {};
                }
                if (detail::token_equals(val, val_len, "1") || detail::token_equals(val, val_len, "on") ||
                    detail::token_equals(val, val_len, "true") || detail::token_equals(val, val_len, "yes")) {
                    out.down = true;
                } else if (detail::token_equals(val, val_len, "0") ||
                           detail::token_equals(val, val_len, "off") ||
                           detail::token_equals(val, val_len, "false") ||
                           detail::token_equals(val, val_len, "no")) {
                    out.down = false;
                } else {
                    if (ok) *ok = false;
                    return {};
                }
                down_seen = true;
            } else {
                if (ok) *ok = false;
                return {};
            }
        }

        if (raw[pos] == '\0') break;
        ++pos;
        if (raw[pos] == '\0') {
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

inline Config env_config() noexcept {
    static const Config cached = parse_config(std::getenv("MOE_TURBO_COLD_BALANCE"));
    return cached;
}

inline std::atomic<int>& override_slot() noexcept {
    static std::atomic<int> slot{-1};
    return slot;
}

inline int pack(const Config& c) noexcept {
    const int mode = static_cast<int>(c.mode) & 3;
    return mode | (c.q4k ? 4 : 0) | (c.q5k ? 8 : 0) | (c.down ? 16 : 0);
}

inline Config unpack(int packed) noexcept {
    Config c;
    c.mode = static_cast<Mode>(packed & 3);
    c.q4k = (packed & 4) != 0;
    c.q5k = (packed & 8) != 0;
    c.down = (packed & 16) != 0;
    return c;
}

// -1 follows MOE_TURBO_COLD_BALANCE; >= 0 forces a parsed config for tests.
inline void set_override(const Config& c) noexcept { override_slot().store(pack(c), std::memory_order_relaxed); }
inline void set_override_mode(Mode m) noexcept {
    Config c;
    c.mode = m;
    set_override(c);
}
inline void reset_override() noexcept { override_slot().store(-1, std::memory_order_relaxed); }

inline Config active_config() noexcept {
    const int ov = override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return unpack(ov);
    return env_config();
}

// Shared atomic counters can serialize the worker team. Keep them off on
// the measured path, including the most frequent single-row products.
inline bool trace_enabled() noexcept {
    static const bool trace = [] {
        const char* v = std::getenv("MOE_TURBO_COLD_BALANCE_TRACE");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return trace || env_config().mode == Mode::Observe || override_slot().load(std::memory_order_relaxed) >= 0;
}

struct Telemetry {
    std::atomic<std::uint64_t> attempts{0};
    std::atomic<std::uint64_t> fused_calls{0};
    std::atomic<std::uint64_t> fused_rows{0};
    std::atomic<std::uint64_t> would_fuse_calls{0};
    std::atomic<std::uint64_t> would_fuse_rows{0};
    std::atomic<std::uint64_t> fallback_uses{0};
    std::atomic<std::uint64_t> fallback_disabled{0};
    std::atomic<std::uint64_t> fallback_type{0};
    std::atomic<std::uint64_t> fallback_shape{0};
    std::atomic<std::uint64_t> fallback_isa{0};
    std::atomic<std::uint64_t> down_calls{0};
    std::atomic<std::uint64_t> down_rows{0};
    std::atomic<std::uint64_t> would_down_calls{0};
    std::atomic<std::uint64_t> would_down_rows{0};
};

inline Telemetry& telemetry() noexcept {
    static Telemetry t;
    return t;
}

inline void reset_telemetry() noexcept {
    Telemetry& t = telemetry();
    t.attempts.store(0, std::memory_order_relaxed);
    t.fused_calls.store(0, std::memory_order_relaxed);
    t.fused_rows.store(0, std::memory_order_relaxed);
    t.would_fuse_calls.store(0, std::memory_order_relaxed);
    t.would_fuse_rows.store(0, std::memory_order_relaxed);
    t.fallback_uses.store(0, std::memory_order_relaxed);
    t.fallback_disabled.store(0, std::memory_order_relaxed);
    t.fallback_type.store(0, std::memory_order_relaxed);
    t.fallback_shape.store(0, std::memory_order_relaxed);
    t.fallback_isa.store(0, std::memory_order_relaxed);
    t.down_calls.store(0, std::memory_order_relaxed);
    t.down_rows.store(0, std::memory_order_relaxed);
    t.would_down_calls.store(0, std::memory_order_relaxed);
    t.would_down_rows.store(0, std::memory_order_relaxed);
}

inline Counters snapshot() noexcept {
    const Telemetry& t = telemetry();
    Counters c;
    c.attempts = t.attempts.load(std::memory_order_relaxed);
    c.fused_calls = t.fused_calls.load(std::memory_order_relaxed);
    c.fused_rows = t.fused_rows.load(std::memory_order_relaxed);
    c.would_fuse_calls = t.would_fuse_calls.load(std::memory_order_relaxed);
    c.would_fuse_rows = t.would_fuse_rows.load(std::memory_order_relaxed);
    c.fallback_uses = t.fallback_uses.load(std::memory_order_relaxed);
    c.fallback_disabled = t.fallback_disabled.load(std::memory_order_relaxed);
    c.fallback_type = t.fallback_type.load(std::memory_order_relaxed);
    c.fallback_shape = t.fallback_shape.load(std::memory_order_relaxed);
    c.fallback_isa = t.fallback_isa.load(std::memory_order_relaxed);
    c.down_calls = t.down_calls.load(std::memory_order_relaxed);
    c.down_rows = t.down_rows.load(std::memory_order_relaxed);
    c.would_down_calls = t.would_down_calls.load(std::memory_order_relaxed);
    c.would_down_rows = t.would_down_rows.load(std::memory_order_relaxed);
    return c;
}

inline const char* mode_name(Mode m) noexcept {
    switch (m) {
        case Mode::On: return "fused";
        case Mode::Observe: return "observe";
        default: return "off";
    }
}

inline void report(std::FILE* out = stderr) noexcept {
    if (!out) return;
    const Config cfg = active_config();
    const Counters c = snapshot();
    std::fprintf(out,
                 "moe-turbo: cold_balance mode=%s types=%s%s down=%d attempts=%llu fused_calls=%llu fused_rows=%llu "
                 "would_fuse_calls=%llu would_fuse_rows=%llu down_calls=%llu down_rows=%llu would_down_calls=%llu "
                 "would_down_rows=%llu fallbacks={uses=%llu disabled=%llu type=%llu shape=%llu isa=%llu}\n",
                 mode_name(cfg.mode), cfg.q4k ? "q4" : "", cfg.q5k ? (cfg.q4k ? "+q5" : "q5") : "",
                 cfg.down ? 1 : 0,
                 static_cast<unsigned long long>(c.attempts),
                 static_cast<unsigned long long>(c.fused_calls),
                 static_cast<unsigned long long>(c.fused_rows),
                 static_cast<unsigned long long>(c.would_fuse_calls),
                 static_cast<unsigned long long>(c.would_fuse_rows),
                 static_cast<unsigned long long>(c.down_calls),
                 static_cast<unsigned long long>(c.down_rows),
                 static_cast<unsigned long long>(c.would_down_calls),
                 static_cast<unsigned long long>(c.would_down_rows),
                 static_cast<unsigned long long>(c.fallback_uses),
                 static_cast<unsigned long long>(c.fallback_disabled),
                 static_cast<unsigned long long>(c.fallback_type),
                 static_cast<unsigned long long>(c.fallback_shape),
                 static_cast<unsigned long long>(c.fallback_isa));
}

struct Reporter {
    ~Reporter() {
        if (env_config().mode != Mode::Off) report(stderr);
    }
};

inline void maybe_report_on_exit() noexcept {
    if (env_config().mode != Mode::Off) {
        (void) telemetry();  // construct before Reporter so it outlives the report
        static Reporter reporter;
        (void) reporter;
    }
}

inline bool probe_enabled() noexcept {
    const Config cfg = active_config();
    if (cfg.mode == Mode::Off) return false;
    if (trace_enabled()) maybe_report_on_exit();
    return true;
}

}  // namespace moe_turbo::balance
