#pragma once

#include "../domain/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::runahead {

namespace env_detail {

constexpr char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool iequals(const char* a, std::size_t n, const char* lit) noexcept {
    std::size_t i = 0;
    for (; i < n && lit[i] != '\0'; ++i) {
        if (ascii_lower(a[i]) != ascii_lower(lit[i])) return false;
    }
    return i == n && lit[i] == '\0';
}

inline void trim(const char*& p, std::size_t& n) noexcept {
    while (n > 0 && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) {
        ++p;
        --n;
    }
    while (n > 0 && (p[n - 1] == ' ' || p[n - 1] == '\t' || p[n - 1] == '\r' || p[n - 1] == '\n')) {
        --n;
    }
}

inline bool parse_uint(const char* p, std::size_t n, uint64_t& out) noexcept {
    if (n == 0) return false;
    uint64_t acc = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const char c = p[i];
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (acc > (UINT64_MAX - d) / 10u) return false;
        acc = acc * 10u + d;
    }
    out = acc;
    return true;
}

inline bool parse_bool(const char* p, std::size_t n, bool& out) noexcept {
    if (iequals(p, n, "1") || iequals(p, n, "true") || iequals(p, n, "on") || iequals(p, n, "yes")) {
        out = true;
        return true;
    }
    if (iequals(p, n, "0") || iequals(p, n, "false") || iequals(p, n, "off") || iequals(p, n, "no")) {
        out = false;
        return true;
    }
    return false;
}

inline bool parse_hint(const char* p, std::size_t n, HintLevel& out) noexcept {
    if (iequals(p, n, "t2") || iequals(p, n, "llc") || iequals(p, n, "l3")) {
        out = HintLevel::t2;
        return true;
    }
    if (iequals(p, n, "t1") || iequals(p, n, "l2")) {
        out = HintLevel::t1;
        return true;
    }
    if (iequals(p, n, "t0") || iequals(p, n, "l1")) {
        out = HintLevel::t0;
        return true;
    }
    if (iequals(p, n, "nta")) {
        out = HintLevel::nta;
        return true;
    }
    return false;
}

inline bool parse_mode(const char* p, std::size_t n, Mode& out) noexcept {
    if (iequals(p, n, "0") || iequals(p, n, "off") || iequals(p, n, "false")) {
        out = Mode::off;
        return true;
    }
    if (iequals(p, n, "1") || iequals(p, n, "on") || iequals(p, n, "true") || iequals(p, n, "both")) {
        out = Mode::both;
        return true;
    }
    if (iequals(p, n, "next") || iequals(p, n, "next_only")) {
        out = Mode::next_only;
        return true;
    }
    if (iequals(p, n, "same") || iequals(p, n, "same_only")) {
        out = Mode::same_only;
        return true;
    }
    return false;
}

inline Config fail_closed() noexcept {
    Config c{};
    c.mode = Mode::off;
    c.valid = false;
    return c;
}

inline std::atomic<bool>& test_override_active() noexcept {
    static std::atomic<bool> on{false};
    return on;
}

inline Config& test_override_value() noexcept {
    static Config cfg{};
    return cfg;
}

}  // namespace env_detail

/// Pure, allocation-free, fail-closed parser for MOE_TURBO_COLD_RUNAHEAD.
/// Examples:
///   "0" / unset                                           -> OFF
///   "1" / "on" / "both"                                   -> ON (next-layer + same-layer)
///   "next"                                                -> next-layer idle-gap runahead only
///   "same"                                                -> same-layer DRAM hiding only
///   "1,k=6,budget_kib=6144,readers=6,hint=t2,min_hit=20"  -> tuned override
inline Config parse_config(const char* raw) noexcept {
    Config cfg{};
    if (!raw || !*raw) return cfg;

    const std::size_t len = std::strlen(raw);
    std::size_t pos = 0;
    bool mode_set = false;
    bool any_token = false;

    while (pos < len) {
        std::size_t next = pos;
        while (next < len && raw[next] != ',' && raw[next] != ';') ++next;
        const char* tok = raw + pos;
        std::size_t tok_len = next - pos;
        env_detail::trim(tok, tok_len);
        pos = (next < len) ? (next + 1) : len;
        if (tok_len == 0) continue;
        any_token = true;

        const char* eq = nullptr;
        for (std::size_t i = 0; i < tok_len; ++i) {
            if (tok[i] == '=') {
                eq = tok + i;
                break;
            }
        }

        if (!eq) {
            Mode m = Mode::off;
            if (!env_detail::parse_mode(tok, tok_len, m)) return env_detail::fail_closed();
            cfg.mode = m;
            mode_set = true;
            continue;
        }

        const char* k = tok;
        std::size_t k_len = static_cast<std::size_t>(eq - tok);
        const char* v = eq + 1;
        std::size_t v_len = tok_len - k_len - 1;
        env_detail::trim(k, k_len);
        env_detail::trim(v, v_len);
        if (k_len == 0 || v_len == 0) return env_detail::fail_closed();

        if (env_detail::iequals(k, k_len, "mode")) {
            Mode m = Mode::off;
            if (!env_detail::parse_mode(v, v_len, m)) return env_detail::fail_closed();
            cfg.mode = m;
            mode_set = true;
        } else if (env_detail::iequals(k, k_len, "k") || env_detail::iequals(k, k_len, "candidates")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u < 1 || u > static_cast<uint64_t>(kMaxCandidates))
                return env_detail::fail_closed();
            cfg.max_candidates = static_cast<uint8_t>(u);
        } else if (env_detail::iequals(k, k_len, "budget_kib")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u < 64 || u > 16384)
                return env_detail::fail_closed();
            cfg.layer_budget_bytes = static_cast<uint32_t>(u * 1024u);
        } else if (env_detail::iequals(k, k_len, "expert_kib")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u < 64 || u > 4096)
                return env_detail::fail_closed();
            cfg.expert_budget_bytes = static_cast<uint32_t>(u * 1024u);
        } else if (env_detail::iequals(k, k_len, "chunk_bytes")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u < 512 || u > 32768 || (u % kCacheLine) != 0)
                return env_detail::fail_closed();
            cfg.chunk_bytes = static_cast<uint32_t>(u);
        } else if (env_detail::iequals(k, k_len, "readers")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u < 1 || u > 32)
                return env_detail::fail_closed();
            cfg.max_readers = static_cast<uint8_t>(u);
        } else if (env_detail::iequals(k, k_len, "min_conf")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u < 1 || u > 16)
                return env_detail::fail_closed();
            cfg.min_confidence = static_cast<uint8_t>(u);
        } else if (env_detail::iequals(k, k_len, "hint") || env_detail::iequals(k, k_len, "next_hint")) {
            HintLevel h = HintLevel::t2;
            if (!env_detail::parse_hint(v, v_len, h)) return env_detail::fail_closed();
            cfg.next_hint = h;
        } else if (env_detail::iequals(k, k_len, "same_hint")) {
            HintLevel h = HintLevel::t1;
            if (!env_detail::parse_hint(v, v_len, h)) return env_detail::fail_closed();
            cfg.same_hint = h;
        } else if (env_detail::iequals(k, k_len, "down")) {
            bool b = false;
            if (!env_detail::parse_bool(v, v_len, b)) return env_detail::fail_closed();
            cfg.include_down = b;
        } else if (env_detail::iequals(k, k_len, "pinned_only")) {
            bool b = false;
            if (!env_detail::parse_bool(v, v_len, b)) return env_detail::fail_closed();
            cfg.pinned_only = b;
        } else if (env_detail::iequals(k, k_len, "p_priority")) {
            bool b = true;
            if (!env_detail::parse_bool(v, v_len, b)) return env_detail::fail_closed();
            cfg.p_core_priority = b;
        } else if (env_detail::iequals(k, k_len, "same_gu_kib")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u > 64) return env_detail::fail_closed();
            cfg.same_gu_budget_bytes = static_cast<uint32_t>(u * 1024u);
        } else if (env_detail::iequals(k, k_len, "same_wave_kib")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u > 512) return env_detail::fail_closed();
            cfg.same_down_wave_bytes = static_cast<uint32_t>(u * 1024u);
        } else if (env_detail::iequals(k, k_len, "same_down_kib")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u > 32) return env_detail::fail_closed();
            cfg.same_down_next_bytes = static_cast<uint32_t>(u * 1024u);
        } else if (env_detail::iequals(k, k_len, "min_hit")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u > 100) return env_detail::fail_closed();
            cfg.breaker_min_hit_pct = static_cast<uint8_t>(u);
        } else if (env_detail::iequals(k, k_len, "window")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u < 4 || u > 512) return env_detail::fail_closed();
            cfg.breaker_window = static_cast<uint16_t>(u);
        } else if (env_detail::iequals(k, k_len, "bad_windows")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u < 1 || u > 16) return env_detail::fail_closed();
            cfg.breaker_max_bad_windows = static_cast<uint8_t>(u);
        } else if (env_detail::iequals(k, k_len, "cooldown")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u < 1 || u > 1024) return env_detail::fail_closed();
            cfg.breaker_cooldown_layers = static_cast<uint16_t>(u);
            if (cfg.breaker_max_cooldown_layers < cfg.breaker_cooldown_layers)
                cfg.breaker_max_cooldown_layers = cfg.breaker_cooldown_layers;
        } else if (env_detail::iequals(k, k_len, "probe")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u < 4 || u > 128) return env_detail::fail_closed();
            cfg.breaker_probe_candidates = static_cast<uint16_t>(u);
        } else if (env_detail::iequals(k, k_len, "trace")) {
            bool b = false;
            if (!env_detail::parse_bool(v, v_len, b)) return env_detail::fail_closed();
            cfg.trace = b;
        } else {
            return env_detail::fail_closed();
        }
    }

    if (any_token && !mode_set) {
        cfg.mode = Mode::both;
    }
    cfg.valid = true;
    return cfg;
}

inline Config read_env_config() noexcept {
#if defined(_MSC_VER)
    char* raw = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&raw, &len, "MOE_TURBO_COLD_RUNAHEAD") != 0 || !raw) {
        return Config{};
    }
    const Config cfg = parse_config(raw);
    std::free(raw);
    return cfg;
#else
    return parse_config(std::getenv("MOE_TURBO_COLD_RUNAHEAD"));
#endif
}

/// Process-wide cached config from MOE_TURBO_COLD_RUNAHEAD (read once, zero hot-path overhead).
inline const Config& active_config() noexcept {
    if (env_detail::test_override_active().load(std::memory_order_acquire)) {
        return env_detail::test_override_value();
    }
    static const Config cached = read_env_config();
    return cached;
}

inline bool cold_runahead_enabled() noexcept { return active_config().active(); }

/// RAII test helper to inject a Config without mutating process environment variables.
class ScopedConfigOverride {
public:
    explicit ScopedConfigOverride(const Config& cfg) noexcept
        : prev_active_(env_detail::test_override_active().load(std::memory_order_acquire)),
          prev_cfg_(env_detail::test_override_value()) {
        env_detail::test_override_value() = cfg;
        env_detail::test_override_active().store(true, std::memory_order_release);
    }

    ~ScopedConfigOverride() noexcept {
        env_detail::test_override_value() = prev_cfg_;
        env_detail::test_override_active().store(prev_active_, std::memory_order_release);
    }

    ScopedConfigOverride(const ScopedConfigOverride&) = delete;
    ScopedConfigOverride& operator=(const ScopedConfigOverride&) = delete;

private:
    bool prev_active_ = false;
    Config prev_cfg_{};
};

}  // namespace moe_turbo::runahead
