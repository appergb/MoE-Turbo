#pragma once

#include "../domain/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::lens {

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

inline bool parse_mode(const char* p, std::size_t n, Mode& out) noexcept {
    if (iequals(p, n, "0") || iequals(p, n, "off") || iequals(p, n, "false")) {
        out = Mode::off;
        return true;
    }
    if (iequals(p, n, "diag") || iequals(p, n, "shadow")) {
        out = Mode::diag;
        return true;
    }
    if (iequals(p, n, "1") || iequals(p, n, "on") || iequals(p, n, "true") ||
        iequals(p, n, "cpu") || iequals(p, n, "lens")) {
        out = Mode::cpu;
        return true;
    }
    if (iequals(p, n, "hybrid")) {
        out = Mode::hybrid;
        return true;
    }
    return false;
}

inline bool parse_isa(const char* p, std::size_t n, IsaPreference& out) noexcept {
    if (iequals(p, n, "auto")) {
        out = IsaPreference::auto_detect;
        return true;
    }
    if (iequals(p, n, "vnni") || iequals(p, n, "avxvnni") || iequals(p, n, "avx-vnni")) {
        out = IsaPreference::vnni;
        return true;
    }
    if (iequals(p, n, "avx2")) {
        out = IsaPreference::avx2;
        return true;
    }
    if (iequals(p, n, "scalar")) {
        out = IsaPreference::scalar;
        return true;
    }
    return false;
}

inline bool parse_hint(const char* p, std::size_t n, moe_turbo::runahead::HintLevel& out) noexcept {
    using moe_turbo::runahead::HintLevel;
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

/// Pure, allocation-free, fail-closed parser for MOE_TURBO_ROUTER_LENS.
///
/// Finite switch combinations:
///   unset / "0" / "off"                          -> OFF (default, zero overhead)
///   "diag" / "shadow"                            -> diagnostic route-match measurement only (0 prefetches)
///   "1" / "on" / "cpu" / "lens"                  -> CPU Router Lens -> RunaheadChannel LLC prefetch
///   "hybrid"                                     -> Router Lens primary + MultiRowHistory fallback
///
/// Optional comma-separated bounded overrides:
///   "cpu,k=4,top_m=8,margin_milli=250,min_rows=1,max_rows=8,budget_kib=4096,expert_kib=1280,"
///   "readers=6,hint=t2,down=0,pinned_only=0,min_hit=25,isa=auto,trace=1"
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
        } else if (env_detail::iequals(k, k_len, "top_m")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u < 1 || u > static_cast<uint64_t>(kMaxTopM))
                return env_detail::fail_closed();
            cfg.top_m = static_cast<uint8_t>(u);
        } else if (env_detail::iequals(k, k_len, "margin_milli")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u > 4000u)
                return env_detail::fail_closed();
            cfg.margin_milli = static_cast<uint16_t>(u);
        } else if (env_detail::iequals(k, k_len, "min_rows")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u < 1 || u > static_cast<uint64_t>(kMaxLensRows))
                return env_detail::fail_closed();
            cfg.min_rows = static_cast<uint8_t>(u);
        } else if (env_detail::iequals(k, k_len, "max_rows")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u < 1 || u > static_cast<uint64_t>(kMaxLensRows))
                return env_detail::fail_closed();
            cfg.max_rows = static_cast<uint8_t>(u);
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
        } else if (env_detail::iequals(k, k_len, "readers")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u < 1 || u > 32)
                return env_detail::fail_closed();
            cfg.max_readers = static_cast<uint8_t>(u);
        } else if (env_detail::iequals(k, k_len, "hint")) {
            moe_turbo::runahead::HintLevel h = moe_turbo::runahead::HintLevel::t2;
            if (!env_detail::parse_hint(v, v_len, h)) return env_detail::fail_closed();
            cfg.hint = h;
        } else if (env_detail::iequals(k, k_len, "down")) {
            bool b = false;
            if (!env_detail::parse_bool(v, v_len, b)) return env_detail::fail_closed();
            cfg.include_down = b;
        } else if (env_detail::iequals(k, k_len, "pinned_only")) {
            bool b = false;
            if (!env_detail::parse_bool(v, v_len, b)) return env_detail::fail_closed();
            cfg.pinned_only = b;
        } else if (env_detail::iequals(k, k_len, "min_hit")) {
            uint64_t u = 0;
            if (!env_detail::parse_uint(v, v_len, u) || u > 100)
                return env_detail::fail_closed();
            cfg.breaker_min_hit_pct = static_cast<uint8_t>(u);
        } else if (env_detail::iequals(k, k_len, "isa")) {
            IsaPreference isa = IsaPreference::auto_detect;
            if (!env_detail::parse_isa(v, v_len, isa)) return env_detail::fail_closed();
            cfg.isa = isa;
        } else if (env_detail::iequals(k, k_len, "trace")) {
            bool b = false;
            if (!env_detail::parse_bool(v, v_len, b)) return env_detail::fail_closed();
            cfg.trace = b;
        } else {
            return env_detail::fail_closed();
        }
    }

    if (cfg.min_rows > cfg.max_rows) {
        return env_detail::fail_closed();
    }
    if (any_token && !mode_set) {
        cfg.mode = Mode::cpu;
    }
    cfg.valid = true;
    return cfg;
}

inline Config read_env_config() noexcept {
#if defined(_MSC_VER)
    char* raw = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&raw, &len, "MOE_TURBO_ROUTER_LENS") != 0 || !raw) {
        return Config{};
    }
    const Config cfg = parse_config(raw);
    std::free(raw);
    return cfg;
#else
    return parse_config(std::getenv("MOE_TURBO_ROUTER_LENS"));
#endif
}

inline const Config& active_config() noexcept {
    if (env_detail::test_override_active().load(std::memory_order_acquire)) {
        return env_detail::test_override_value();
    }
    static const Config cached = read_env_config();
    return cached;
}

inline bool router_lens_enabled() noexcept { return active_config().active(); }

/// RAII test helper to override MOE_TURBO_ROUTER_LENS without mutating process env.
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

}  // namespace moe_turbo::lens
