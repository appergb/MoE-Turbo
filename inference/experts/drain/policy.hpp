#pragma once

// Cold-expert drain policy: service-capacity-aware fine-grained claim sizes and
// guided last-wave shrinking for the Wave CPU expert scheduler.
//
// Default OFF.  MOE_TURBO_COLD_DRAIN selects the adaptive unit scheduler:
//
//   unset / "" / 0 / off / false / no       disabled (original path)
//   1 / on / drain / true / yes             enabled
//   observe / obs / shadow                  record planned units/chunks; path unchanged
//
// Optional comma-separated keys after the mode (strict, fail-closed):
//   fine=4|8|16        base row unit (default 8)
//   slow=1..4          fast/slow chunk divisor for E-cores (default 2)
//   tail=0..4          guided tail window in rounds of fast chunks (default 1; 0 off)
//   gu=0|1             adapt gate/up phase (default 1)
//   down=0|1           adapt down phase (default 1)
//   trace=0|1          low-load per-claim counters (default 0; no production atomics)
//
// This slice intentionally owns its P/E classification; setting
// MOE_TURBO_WORKER_TAIL or MOE_TURBO_COLD_RUNAHEAD makes probe_enabled() return
// false so the existing static reserve/runahead path is never combined with it.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::drain {

enum class Mode : std::uint8_t { Off = 0, On = 1, Observe = 2 };

struct Config {
    Mode mode = Mode::Off;
    int fine_rows = 8;
    int slow_div = 2;
    int tail_factor = 1;
    bool gu = true;
    bool down = true;
    bool trace = false;
};

struct Counters {
    std::uint64_t calls = 0;
    std::uint64_t active_calls = 0;
    std::uint64_t invalid_plans = 0;
    std::uint64_t gu_units = 0;
    std::uint64_t down_units = 0;
    std::uint64_t gu_fast_chunk = 0;
    std::uint64_t gu_slow_chunk = 0;
    std::uint64_t gu_tail_units = 0;
    std::uint64_t down_fast_chunk = 0;
    std::uint64_t down_slow_chunk = 0;
    std::uint64_t down_tail_units = 0;
    std::uint64_t gu_claims = 0;
    std::uint64_t down_claims = 0;
    std::uint64_t slow_workers = 0;
    std::uint64_t fast_workers = 0;
    std::uint64_t gu_units_done = 0;
    std::uint64_t down_units_done = 0;
    std::uint64_t slow_claims = 0;
    std::uint64_t fast_claims = 0;
    std::uint64_t slow_units_done = 0;
    std::uint64_t fast_units_done = 0;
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

inline bool parse_int(const char* s, std::size_t n, int lo, int hi, int& out) noexcept {
    if (n == 0 || n > 6) return false;
    int v = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        v = v * 10 + (s[i] - '0');
        if (v > hi) return false;
    }
    if (v < lo) return false;
    out = v;
    return true;
}

inline bool parse_bool(const char* s, std::size_t n, bool& out) noexcept {
    if (token_equals(s, n, "1") || token_equals(s, n, "on") || token_equals(s, n, "true") ||
        token_equals(s, n, "yes")) {
        out = true;
        return true;
    }
    if (token_equals(s, n, "0") || token_equals(s, n, "off") || token_equals(s, n, "false") ||
        token_equals(s, n, "no")) {
        out = false;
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
    unsigned seen = 0;  // bit mask: fine, slow, tail, gu, down, trace
    std::size_t pos = 0;
    std::size_t tokens = 0;
    while (true) {
        ++tokens;
        if (tokens > 10) {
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
            if (mode_seen) {
                if (ok) *ok = false;
                return {};
            }
            if (detail::token_equals(tok, len, "0") || detail::token_equals(tok, len, "off") ||
                detail::token_equals(tok, len, "false") || detail::token_equals(tok, len, "no")) {
                out.mode = Mode::Off;
            } else if (detail::token_equals(tok, len, "1") || detail::token_equals(tok, len, "on") ||
                       detail::token_equals(tok, len, "drain") || detail::token_equals(tok, len, "true") ||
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
                if (ok) *ok = false;
                return {};
            }
            if (detail::token_equals(tok, key_len, "fine")) {
                if (seen & 1u) {
                    if (ok) *ok = false;
                    return {};
                }
                int v = 0;
                if (!detail::parse_int(val, val_len, 4, 16, v) || (v != 4 && v != 8 && v != 16)) {
                    if (ok) *ok = false;
                    return {};
                }
                out.fine_rows = v;
                seen |= 1u;
            } else if (detail::token_equals(tok, key_len, "slow")) {
                if (seen & 2u) {
                    if (ok) *ok = false;
                    return {};
                }
                int v = 0;
                if (!detail::parse_int(val, val_len, 1, 4, v)) {
                    if (ok) *ok = false;
                    return {};
                }
                out.slow_div = v;
                seen |= 2u;
            } else if (detail::token_equals(tok, key_len, "tail")) {
                if (seen & 4u) {
                    if (ok) *ok = false;
                    return {};
                }
                int v = 0;
                if (!detail::parse_int(val, val_len, 0, 4, v)) {
                    if (ok) *ok = false;
                    return {};
                }
                out.tail_factor = v;
                seen |= 4u;
            } else if (detail::token_equals(tok, key_len, "gu")) {
                if (seen & 8u) {
                    if (ok) *ok = false;
                    return {};
                }
                if (!detail::parse_bool(val, val_len, out.gu)) {
                    if (ok) *ok = false;
                    return {};
                }
                seen |= 8u;
            } else if (detail::token_equals(tok, key_len, "down")) {
                if (seen & 16u) {
                    if (ok) *ok = false;
                    return {};
                }
                if (!detail::parse_bool(val, val_len, out.down)) {
                    if (ok) *ok = false;
                    return {};
                }
                seen |= 16u;
            } else if (detail::token_equals(tok, key_len, "trace")) {
                if (seen & 32u) {
                    if (ok) *ok = false;
                    return {};
                }
                if (!detail::parse_bool(val, val_len, out.trace)) {
                    if (ok) *ok = false;
                    return {};
                }
                seen |= 32u;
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
    static const Config cached = parse_config(std::getenv("MOE_TURBO_COLD_DRAIN"));
    return cached;
}

inline bool legacy_claim_env() noexcept {
    static const bool present = []() noexcept {
        const char* wt = std::getenv("MOE_TURBO_WORKER_TAIL");
        const char* ra = std::getenv("MOE_TURBO_COLD_RUNAHEAD");
        return (wt && wt[0] != '\0') || (ra && ra[0] != '\0');
    }();
    return present;
}

inline std::atomic<int>& override_slot() noexcept {
    static std::atomic<int> slot{-1};
    return slot;
}

inline int pack(const Config& c) noexcept {
    return (static_cast<int>(c.mode) & 3) |
           (((c.fine_rows / 4) & 7) << 2) |
           (((c.slow_div - 1) & 7) << 5) |
           ((c.tail_factor & 7) << 8) |
           (c.gu ? (1 << 11) : 0) |
           (c.down ? (1 << 12) : 0) |
           (c.trace ? (1 << 13) : 0);
}

inline Config unpack(int packed) noexcept {
    Config c;
    c.mode = static_cast<Mode>(packed & 3);
    c.fine_rows = ((packed >> 2) & 7) * 4;
    if (c.fine_rows < 4) c.fine_rows = 8;
    c.slow_div = ((packed >> 5) & 7) + 1;
    c.tail_factor = (packed >> 8) & 7;
    c.gu = ((packed >> 11) & 1) != 0;
    c.down = ((packed >> 12) & 1) != 0;
    c.trace = ((packed >> 13) & 1) != 0;
    return c;
}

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

struct Telemetry {
    std::atomic<std::uint64_t> calls{0};
    std::atomic<std::uint64_t> active_calls{0};
    std::atomic<std::uint64_t> invalid_plans{0};
    std::atomic<std::uint64_t> gu_units{0};
    std::atomic<std::uint64_t> down_units{0};
    std::atomic<std::uint64_t> gu_fast_chunk{0};
    std::atomic<std::uint64_t> gu_slow_chunk{0};
    std::atomic<std::uint64_t> gu_tail_units{0};
    std::atomic<std::uint64_t> down_fast_chunk{0};
    std::atomic<std::uint64_t> down_slow_chunk{0};
    std::atomic<std::uint64_t> down_tail_units{0};
    std::atomic<std::uint64_t> gu_claims{0};
    std::atomic<std::uint64_t> down_claims{0};
    std::atomic<std::uint64_t> slow_workers{0};
    std::atomic<std::uint64_t> fast_workers{0};
    std::atomic<std::uint64_t> gu_units_done{0};
    std::atomic<std::uint64_t> down_units_done{0};
    std::atomic<std::uint64_t> slow_claims{0};
    std::atomic<std::uint64_t> fast_claims{0};
    std::atomic<std::uint64_t> slow_units_done{0};
    std::atomic<std::uint64_t> fast_units_done{0};
};

inline Telemetry& telemetry() noexcept {
    static Telemetry t;
    return t;
}

inline void reset_telemetry() noexcept {
    Telemetry& t = telemetry();
    t.calls.store(0, std::memory_order_relaxed);
    t.active_calls.store(0, std::memory_order_relaxed);
    t.invalid_plans.store(0, std::memory_order_relaxed);
    t.gu_units.store(0, std::memory_order_relaxed);
    t.down_units.store(0, std::memory_order_relaxed);
    t.gu_fast_chunk.store(0, std::memory_order_relaxed);
    t.gu_slow_chunk.store(0, std::memory_order_relaxed);
    t.gu_tail_units.store(0, std::memory_order_relaxed);
    t.down_fast_chunk.store(0, std::memory_order_relaxed);
    t.down_slow_chunk.store(0, std::memory_order_relaxed);
    t.down_tail_units.store(0, std::memory_order_relaxed);
    t.gu_claims.store(0, std::memory_order_relaxed);
    t.down_claims.store(0, std::memory_order_relaxed);
    t.slow_workers.store(0, std::memory_order_relaxed);
    t.fast_workers.store(0, std::memory_order_relaxed);
    t.gu_units_done.store(0, std::memory_order_relaxed);
    t.down_units_done.store(0, std::memory_order_relaxed);
    t.slow_claims.store(0, std::memory_order_relaxed);
    t.fast_claims.store(0, std::memory_order_relaxed);
    t.slow_units_done.store(0, std::memory_order_relaxed);
    t.fast_units_done.store(0, std::memory_order_relaxed);
}

inline Counters snapshot() noexcept {
    const Telemetry& t = telemetry();
    Counters c;
    c.calls = t.calls.load(std::memory_order_relaxed);
    c.active_calls = t.active_calls.load(std::memory_order_relaxed);
    c.invalid_plans = t.invalid_plans.load(std::memory_order_relaxed);
    c.gu_units = t.gu_units.load(std::memory_order_relaxed);
    c.down_units = t.down_units.load(std::memory_order_relaxed);
    c.gu_fast_chunk = t.gu_fast_chunk.load(std::memory_order_relaxed);
    c.gu_slow_chunk = t.gu_slow_chunk.load(std::memory_order_relaxed);
    c.gu_tail_units = t.gu_tail_units.load(std::memory_order_relaxed);
    c.down_fast_chunk = t.down_fast_chunk.load(std::memory_order_relaxed);
    c.down_slow_chunk = t.down_slow_chunk.load(std::memory_order_relaxed);
    c.down_tail_units = t.down_tail_units.load(std::memory_order_relaxed);
    c.gu_claims = t.gu_claims.load(std::memory_order_relaxed);
    c.down_claims = t.down_claims.load(std::memory_order_relaxed);
    c.slow_workers = t.slow_workers.load(std::memory_order_relaxed);
    c.fast_workers = t.fast_workers.load(std::memory_order_relaxed);
    c.gu_units_done = t.gu_units_done.load(std::memory_order_relaxed);
    c.down_units_done = t.down_units_done.load(std::memory_order_relaxed);
    c.slow_claims = t.slow_claims.load(std::memory_order_relaxed);
    c.fast_claims = t.fast_claims.load(std::memory_order_relaxed);
    c.slow_units_done = t.slow_units_done.load(std::memory_order_relaxed);
    c.fast_units_done = t.fast_units_done.load(std::memory_order_relaxed);
    return c;
}

inline const char* mode_name(Mode m) noexcept {
    switch (m) {
        case Mode::On: return "on";
        case Mode::Observe: return "observe";
        default: return "off";
    }
}

inline void report(std::FILE* out = stderr) noexcept {
    if (!out) return;
    const Config cfg = active_config();
    const Counters c = snapshot();
    std::fprintf(out,
                 "moe-turbo: cold_drain mode=%s fine=%d slow_div=%d tail=%d gu=%d down=%d trace=%d calls=%llu "
                 "active_calls=%llu invalid=%llu gu_units=%llu down_units=%llu gu_fast=%llu gu_slow=%llu "
                 "gu_tail_units=%llu down_fast=%llu down_slow=%llu down_tail_units=%llu gu_claims=%llu "
                 "down_claims=%llu slow_workers=%llu fast_workers=%llu gu_done=%llu down_done=%llu "
                 "slow_claims=%llu fast_claims=%llu slow_done=%llu fast_done=%llu\n",
                 mode_name(cfg.mode), cfg.fine_rows, cfg.slow_div, cfg.tail_factor, cfg.gu ? 1 : 0,
                 cfg.down ? 1 : 0, cfg.trace ? 1 : 0,
                 static_cast<unsigned long long>(c.calls),
                 static_cast<unsigned long long>(c.active_calls),
                 static_cast<unsigned long long>(c.invalid_plans),
                 static_cast<unsigned long long>(c.gu_units),
                 static_cast<unsigned long long>(c.down_units),
                 static_cast<unsigned long long>(c.gu_fast_chunk),
                 static_cast<unsigned long long>(c.gu_slow_chunk),
                 static_cast<unsigned long long>(c.gu_tail_units),
                 static_cast<unsigned long long>(c.down_fast_chunk),
                 static_cast<unsigned long long>(c.down_slow_chunk),
                 static_cast<unsigned long long>(c.down_tail_units),
                 static_cast<unsigned long long>(c.gu_claims),
                 static_cast<unsigned long long>(c.down_claims),
                 static_cast<unsigned long long>(c.slow_workers),
                 static_cast<unsigned long long>(c.fast_workers),
                 static_cast<unsigned long long>(c.gu_units_done),
                 static_cast<unsigned long long>(c.down_units_done),
                 static_cast<unsigned long long>(c.slow_claims),
                 static_cast<unsigned long long>(c.fast_claims),
                 static_cast<unsigned long long>(c.slow_units_done),
                 static_cast<unsigned long long>(c.fast_units_done));
}

struct Reporter {
    ~Reporter() {
        if (env_config().mode != Mode::Off && !legacy_claim_env()) report(stderr);
    }
};

inline void maybe_report_on_exit() noexcept {
    if (env_config().mode != Mode::Off && !legacy_claim_env()) {
        (void) telemetry();
        static Reporter reporter;
        (void) reporter;
    }
}

inline bool probe_enabled() noexcept {
    const Config cfg = active_config();
    if (cfg.mode == Mode::Off) return false;
    if (legacy_claim_env()) return false;
    maybe_report_on_exit();
    return true;
}

}  // namespace moe_turbo::drain
