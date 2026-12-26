#pragma once

#include "../domain/types.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::speculation {

namespace detail {

inline bool is_ascii_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline char to_ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool iequals(const char* s, std::size_t n, const char* lit) noexcept {
    std::size_t i = 0;
    for (; i < n && lit[i] != '\0'; ++i) {
        if (to_ascii_lower(s[i]) != lit[i]) return false;
    }
    return i == n && lit[i] == '\0';
}

inline bool parse_strict_int(const char* s, std::size_t n, int& out) noexcept {
    if (n == 0 || n > 10) return false;
    long long val = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        val = val * 10 + static_cast<long long>(s[i] - '0');
        if (val > 1000000LL) return false;
    }
    out = static_cast<int>(val);
    return true;
}

inline bool parse_strict_bool(const char* s, std::size_t n, bool& out) noexcept {
    if (iequals(s, n, "1") || iequals(s, n, "true") || iequals(s, n, "on") || iequals(s, n, "yes")) {
        out = true;
        return true;
    }
    if (iequals(s, n, "0") || iequals(s, n, "false") || iequals(s, n, "off") || iequals(s, n, "no")) {
        out = false;
        return true;
    }
    return false;
}

inline bool parse_strict_double(const char* s, std::size_t n, double& out) noexcept {
    if (n == 0 || n >= 48) return false;
    char buf[48];
    for (std::size_t i = 0; i < n; ++i) {
        const char c = s[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') return false;
        buf[i] = c;
    }
    buf[n] = '\0';
    char* end = nullptr;
    const double v = std::strtod(buf, &end);
    if (end == buf || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

inline bool parse_bucket_mask(const char* s, std::size_t n, std::uint32_t& mask_out) noexcept {
    if (n == 0) return false;
    std::uint32_t mask = 0;
    std::size_t pos = 0;
    while (pos < n) {
        std::size_t sep = pos;
        while (sep < n && s[sep] != ':' && s[sep] != '+') ++sep;
        int w = 0;
        if (!parse_strict_int(s + pos, sep - pos, w) || w < 1 || w > kMaxWidth) return false;
        mask |= (1u << w);
        pos = (sep < n) ? (sep + 1) : n;
        if (sep == n - 1) return false;  // trailing separator
    }
    if ((mask & ~2u) == 0u) return false;  // must include at least one width >= 2
    mask_out = mask;
    return true;
}

inline PolicyConfig fail_closed() noexcept {
    PolicyConfig cfg{};
    cfg.mode = PolicyMode::Off;
    cfg.valid = false;
    return cfg;
}

}  // namespace detail

/// Pure, allocation-free parser for MOE_TURBO_SPEC_POLICY.
///
/// Grammar:
///   "" | "0" | "off" | "stock" | "legacy" | "none" -> PolicyMode::Off (valid = true)
///   "<preset>[,key=value]*"
/// Presets:
///   - calibrated (alias: fixed): deterministic resident-aware curve + acceptance calibration
///   - calibrated_bucketed: calibrated + buckets=2:4:6:8
///   - adaptive: online verify RLS + capture amortization + renewal-reward gate
///   - bucketed: adaptive + buckets=2:4:6:8
/// Keys:
///   buckets=2:4:6:8 | min_w=2 | max_w=8 | allow1=0|1 | resident=0..1 | slope=0.02..0.85 |
///   ask=0..0.8 | min_slope=0.02..0.5 | cap_ms=0..250 | cap_horizon=0..500 |
///   warmup=0..64 | swap_burst=1..1024 | cal=0|1 | gate=0|1 | live=0|1
/// Any invalid token or out-of-range value fails closed to PolicyMode::Off (valid = false).
inline PolicyConfig parse_policy_config(const char* raw) noexcept {
    PolicyConfig cfg{};
    if (!raw) return cfg;

    // Trim leading/trailing ASCII whitespace.
    while (*raw && detail::is_ascii_space(*raw)) ++raw;
    std::size_t len = std::strlen(raw);
    while (len > 0 && detail::is_ascii_space(raw[len - 1])) --len;
    if (len == 0) return cfg;
    if (len > 256) return detail::fail_closed();

    if (detail::iequals(raw, len, "0") || detail::iequals(raw, len, "off") ||
        detail::iequals(raw, len, "stock") || detail::iequals(raw, len, "legacy") ||
        detail::iequals(raw, len, "none")) {
        return cfg;
    }

    // Parse first comma-delimited token as preset name.
    std::size_t pos = 0;
    std::size_t comma = 0;
    while (comma < len && raw[comma] != ',') ++comma;
    const char* head = raw;
    std::size_t head_len = comma;
    while (head_len > 0 && detail::is_ascii_space(*head)) {
        ++head;
        --head_len;
    }
    while (head_len > 0 && detail::is_ascii_space(head[head_len - 1])) --head_len;

    if (detail::iequals(head, head_len, "calibrated") || detail::iequals(head, head_len, "fixed")) {
        cfg.mode = PolicyMode::Calibrated;
        cfg.capture_horizon = 0;  // Strict determinism by default.
        cfg.enable_gate = false;
    } else if (detail::iequals(head, head_len, "calibrated_bucketed")) {
        cfg.mode = PolicyMode::Calibrated;
        cfg.allowed_width_mask = kBucketedWidths12468;
        cfg.capture_horizon = 0;
        cfg.enable_gate = false;
    } else if (detail::iequals(head, head_len, "adaptive")) {
        cfg.mode = PolicyMode::Adaptive;
        cfg.capture_horizon = 48;
        cfg.enable_gate = true;
    } else if (detail::iequals(head, head_len, "bucketed")) {
        cfg.mode = PolicyMode::Adaptive;
        cfg.allowed_width_mask = kBucketedWidths12468;
        cfg.capture_horizon = 48;
        cfg.enable_gate = true;
    } else {
        return detail::fail_closed();
    }

    bool explicit_buckets = false;
    bool preset_bucketed = false;
    bool explicit_allow1 = false;
    if (detail::iequals(head, head_len, "calibrated_bucketed") ||
        detail::iequals(head, head_len, "bucketed")) {
        preset_bucketed = true;
    }
    pos = (comma < len) ? (comma + 1) : len;
    if (comma == len - 1) return detail::fail_closed();  // trailing comma

    while (pos < len) {
        std::size_t next = pos;
        while (next < len && raw[next] != ',') ++next;
        if (next == len - 1) return detail::fail_closed();  // trailing comma

        const char* tok = raw + pos;
        std::size_t tok_len = next - pos;
        while (tok_len > 0 && detail::is_ascii_space(*tok)) {
            ++tok;
            --tok_len;
        }
        while (tok_len > 0 && detail::is_ascii_space(tok[tok_len - 1])) --tok_len;
        if (tok_len == 0) return detail::fail_closed();

        const char* eq = static_cast<const char*>(std::memchr(tok, '=', tok_len));
        if (!eq) return detail::fail_closed();
        const char* k = tok;
        std::size_t k_len = static_cast<std::size_t>(eq - tok);
        const char* v = eq + 1;
        std::size_t v_len = tok_len - k_len - 1;
        while (k_len > 0 && detail::is_ascii_space(k[k_len - 1])) --k_len;
        while (v_len > 0 && detail::is_ascii_space(*v)) {
            ++v;
            --v_len;
        }
        if (k_len == 0 || v_len == 0) return detail::fail_closed();

        if (detail::iequals(k, k_len, "buckets")) {
            std::uint32_t mask = 0;
            if (!detail::parse_bucket_mask(v, v_len, mask)) return detail::fail_closed();
            cfg.allowed_width_mask = mask;
            explicit_buckets = true;
        } else if (detail::iequals(k, k_len, "min_w")) {
            int iv = 0;
            if (!detail::parse_strict_int(v, v_len, iv) || iv < 1 || iv > kMaxWidth) return detail::fail_closed();
            cfg.min_width = iv;
        } else if (detail::iequals(k, k_len, "max_w")) {
            int iv = 0;
            if (!detail::parse_strict_int(v, v_len, iv) || iv < 2 || iv > kMaxWidth) return detail::fail_closed();
            cfg.max_width = iv;
        } else if (detail::iequals(k, k_len, "allow1")) {
            bool bv = false;
            if (!detail::parse_strict_bool(v, v_len, bv)) return detail::fail_closed();
            cfg.allow_fallback_t1 = bv;
            explicit_allow1 = true;
        } else if (detail::iequals(k, k_len, "resident")) {
            double dv = 0.0;
            if (!detail::parse_strict_double(v, v_len, dv) || dv < 0.0 || dv > 1.0) return detail::fail_closed();
            cfg.resident_override = dv;
        } else if (detail::iequals(k, k_len, "slope")) {
            double dv = 0.0;
            if (!detail::parse_strict_double(v, v_len, dv) || dv < 0.02 || dv > 0.85) return detail::fail_closed();
            cfg.slope_override = dv;
        } else if (detail::iequals(k, k_len, "ask")) {
            double dv = 0.0;
            if (!detail::parse_strict_double(v, v_len, dv) || dv < 0.0 || dv > 0.80) return detail::fail_closed();
            cfg.ask_override = dv;
        } else if (detail::iequals(k, k_len, "min_slope")) {
            double dv = 0.0;
            if (!detail::parse_strict_double(v, v_len, dv) || dv < 0.02 || dv > 0.50) return detail::fail_closed();
            cfg.min_slope_ratio = dv;
        } else if (detail::iequals(k, k_len, "cap_ms")) {
            double dv = 0.0;
            if (!detail::parse_strict_double(v, v_len, dv) || dv < 0.0 || dv > 250.0) return detail::fail_closed();
            cfg.initial_capture_ms = dv;
        } else if (detail::iequals(k, k_len, "cap_horizon")) {
            int iv = 0;
            if (!detail::parse_strict_int(v, v_len, iv) || iv < 0 || iv > 500) return detail::fail_closed();
            cfg.capture_horizon = iv;
        } else if (detail::iequals(k, k_len, "warmup")) {
            int iv = 0;
            if (!detail::parse_strict_int(v, v_len, iv) || iv < 0 || iv > 64) return detail::fail_closed();
            cfg.warmup_steps = iv;
        } else if (detail::iequals(k, k_len, "swap_burst")) {
            int iv = 0;
            if (!detail::parse_strict_int(v, v_len, iv) || iv < 1 || iv > 1024) return detail::fail_closed();
            cfg.heavy_swap_burst = iv;
        } else if (detail::iequals(k, k_len, "cal")) {
            bool bv = false;
            if (!detail::parse_strict_bool(v, v_len, bv)) return detail::fail_closed();
            cfg.enable_calibration = bv;
        } else if (detail::iequals(k, k_len, "gate")) {
            bool bv = false;
            if (!detail::parse_strict_bool(v, v_len, bv)) return detail::fail_closed();
            cfg.enable_gate = bv;
        } else if (detail::iequals(k, k_len, "live")) {
            bool bv = false;
            if (!detail::parse_strict_bool(v, v_len, bv)) return detail::fail_closed();
            cfg.live_override = bv;
        } else {
            return detail::fail_closed();
        }

        pos = (next < len) ? (next + 1) : len;
    }

    if (cfg.min_width > cfg.max_width) return detail::fail_closed();
    if (cfg.min_slope_ratio > cfg.max_slope_ratio) return detail::fail_closed();

    if (!explicit_buckets && !preset_bucketed) {
        std::uint32_t mask = 0;
        for (int t = 1; t <= cfg.max_width && t <= kMaxWidth; ++t) {
            mask |= (1u << t);
        }
        cfg.allowed_width_mask = mask;
    }

    // If user passed explicit buckets without mentioning `1` and without `allow1=0`,
    // keep safe fallback bit 1 enabled when allow_fallback_t1 is true.
    if (explicit_buckets && !explicit_allow1 && cfg.allow_fallback_t1) {
        cfg.allowed_width_mask |= (1u << 1);
    }
    if (!cfg.allow_fallback_t1) {
        cfg.allowed_width_mask &= ~(1u << 1);
    }

    // Ensure at least one width in [max(2, min_width), max_width] is enabled.
    bool has_spec_width = false;
    for (int t = (cfg.min_width > 2 ? cfg.min_width : 2); t <= cfg.max_width; ++t) {
        if (cfg.allows_width(t)) {
            has_spec_width = true;
            break;
        }
    }
    if (!has_spec_width) return detail::fail_closed();

    cfg.valid = true;
    return cfg;
}

inline PolicyConfig read_env_policy_config() noexcept {
#if defined(_MSC_VER)
    char* raw = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&raw, &len, "MOE_TURBO_SPEC_POLICY") != 0 || !raw) {
        return PolicyConfig{};
    }
    const PolicyConfig cfg = parse_policy_config(raw);
    std::free(raw);
    return cfg;
#else
    return parse_policy_config(std::getenv("MOE_TURBO_SPEC_POLICY"));
#endif
}

namespace detail {
inline bool& test_override_active() noexcept {
    static bool active = false;
    return active;
}
inline PolicyConfig& test_override_config() noexcept {
    static PolicyConfig cfg{};
    return cfg;
}
}  // namespace detail

/// Process-wide cached config from MOE_TURBO_SPEC_POLICY (read once, zero hot-path overhead).
inline const PolicyConfig& active_env_config() noexcept {
    if (detail::test_override_active()) return detail::test_override_config();
    static const PolicyConfig cached = read_env_policy_config();
    return cached;
}

/// RAII test helper to inject a PolicyConfig without mutating process environment variables.
class ScopedConfigOverride {
public:
    explicit ScopedConfigOverride(const PolicyConfig& cfg) noexcept
        : prev_active_(detail::test_override_active()), prev_cfg_(detail::test_override_config()) {
        detail::test_override_config() = cfg;
        detail::test_override_active() = true;
    }
    ~ScopedConfigOverride() noexcept {
        detail::test_override_config() = prev_cfg_;
        detail::test_override_active() = prev_active_;
    }
    ScopedConfigOverride(const ScopedConfigOverride&) = delete;
    ScopedConfigOverride& operator=(const ScopedConfigOverride&) = delete;

private:
    bool prev_active_ = false;
    PolicyConfig prev_cfg_{};
};

}  // namespace moe_turbo::speculation
