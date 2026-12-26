#pragma once

#include "../domain/types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace moe_turbo::speculation::vocabulary {

namespace env_detail {

inline bool is_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline char lower_ascii(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool iequals(const char* s, std::size_t n, const char* lit) noexcept {
    std::size_t i = 0;
    for (; i < n && lit[i] != '\0'; ++i) {
        if (lower_ascii(s[i]) != lit[i]) return false;
    }
    return i == n && lit[i] == '\0';
}

inline bool parse_int(const char* s, std::size_t n, std::int32_t& out) noexcept {
    if (n == 0 || n > 9) return false;
    std::int64_t val = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        val = val * 10 + (s[i] - '0');
        if (val > 10000000LL) return false;
    }
    out = static_cast<std::int32_t>(val);
    return true;
}

inline bool parse_bool(const char* s, std::size_t n, bool& out) noexcept {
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

inline VocabularyConfig fail_closed() noexcept {
    VocabularyConfig cfg{};
    cfg.mode = VocabularyMode::Off;
    cfg.valid = false;
    return cfg;
}

inline std::string read_env_var(const char* name) {
#if defined(_MSC_VER)
    char* raw = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&raw, &len, name) != 0 || !raw) return {};
    std::string out(raw);
    std::free(raw);
    return out;
#else
    const char* raw = std::getenv(name);
    return raw ? std::string(raw) : std::string{};
#endif
}

}  // namespace env_detail

/// Strict, fail-closed parser for `MOE_TURBO_DRAFT_VOCAB` (and optional `MOE_TURBO_DRAFT_VOCAB_SOURCE`).
///
/// Default (unset / empty / "0" / "off" / "full" / "stock" / "none") -> VocabularyMode::Off (valid = true).
/// Opt-in grammar:
///   `dynamic[,key=value]*`  (aliases: `hysteresis`, `auto`)
/// Supported keys:
///   - `narrow=<4096..131072>`   (default 65536; shortlist row cap in full-vocab mode)
///   - `cooldown=<1..4096>`      (default 64; wide cooldown rounds after CJK / non-ASCII / uncertain)
///   - `confirm=<1..64>`         (default 2; consecutive NarrowAscii rounds before entering Narrow)
///   - `oov_burst=<0..64>`       (default 3; consecutive WideAscii rounds before escalating; 0 disables)
///   - `control_tail=<0|1>`      (default 1; include verified special/control token tail tiles in Narrow)
///   - `greedy_only=<0|1>`       (default 0; force Wide whenever stochastic draw_temp > 0)
///   - `observe_drafts=<0|1>`    (default 1; inspect completed draft tokens to escalate early)
///   - `source=<path>`           (optional verified path; `MOE_TURBO_DRAFT_VOCAB_SOURCE` also supported)
/// Any unrecognized preset, key, syntax error, or out-of-range value fails closed to Off (`valid = false`).
inline VocabularyConfig parse_vocabulary_config(const char* raw, const char* source_env = nullptr) {
    VocabularyConfig cfg{};
    if (source_env && *source_env) {
        cfg.source_path = source_env;
    }
    if (!raw) return cfg;

    while (*raw && env_detail::is_ws(*raw)) ++raw;
    std::size_t len = std::strlen(raw);
    while (len > 0 && env_detail::is_ws(raw[len - 1])) --len;
    if (len == 0) return cfg;
    if (len > 1024) return env_detail::fail_closed();

    if (env_detail::iequals(raw, len, "0") || env_detail::iequals(raw, len, "off") ||
        env_detail::iequals(raw, len, "disabled") || env_detail::iequals(raw, len, "stock") ||
        env_detail::iequals(raw, len, "none") || env_detail::iequals(raw, len, "full")) {
        return cfg;
    }

    std::size_t comma = 0;
    while (comma < len && raw[comma] != ',') ++comma;
    const char* head = raw;
    std::size_t head_len = comma;
    while (head_len > 0 && env_detail::is_ws(*head)) { ++head; --head_len; }
    while (head_len > 0 && env_detail::is_ws(head[head_len - 1])) --head_len;

    if (env_detail::iequals(head, head_len, "dynamic") ||
        env_detail::iequals(head, head_len, "hysteresis") ||
        env_detail::iequals(head, head_len, "auto")) {
        cfg.mode = VocabularyMode::DynamicHysteresis;
    } else {
        return env_detail::fail_closed();
    }

    if (comma == len - 1) return env_detail::fail_closed();  // trailing comma
    std::size_t pos = (comma < len) ? (comma + 1) : len;

    while (pos < len) {
        std::size_t next = pos;
        while (next < len && raw[next] != ',') ++next;
        if (next == len - 1) return env_detail::fail_closed();

        const char* tok = raw + pos;
        std::size_t tok_len = next - pos;
        while (tok_len > 0 && env_detail::is_ws(*tok)) { ++tok; --tok_len; }
        while (tok_len > 0 && env_detail::is_ws(tok[tok_len - 1])) --tok_len;
        if (tok_len == 0) return env_detail::fail_closed();

        const char* eq = static_cast<const char*>(std::memchr(tok, '=', tok_len));
        if (!eq) return env_detail::fail_closed();
        const char* k = tok;
        std::size_t k_len = static_cast<std::size_t>(eq - tok);
        const char* v = eq + 1;
        std::size_t v_len = tok_len - k_len - 1;
        while (k_len > 0 && env_detail::is_ws(k[k_len - 1])) --k_len;
        while (v_len > 0 && env_detail::is_ws(*v)) { ++v; --v_len; }
        if (k_len == 0 || v_len == 0) return env_detail::fail_closed();

        if (env_detail::iequals(k, k_len, "narrow")) {
            std::int32_t iv = 0;
            if (!env_detail::parse_int(v, v_len, iv) || iv < kMinNarrowRows || iv > kMaxNarrowRows) {
                return env_detail::fail_closed();
            }
            cfg.narrow_rows = iv;
        } else if (env_detail::iequals(k, k_len, "cooldown")) {
            std::int32_t iv = 0;
            if (!env_detail::parse_int(v, v_len, iv) || iv < 1 || iv > 4096) {
                return env_detail::fail_closed();
            }
            cfg.cooldown_steps = iv;
        } else if (env_detail::iequals(k, k_len, "confirm")) {
            std::int32_t iv = 0;
            if (!env_detail::parse_int(v, v_len, iv) || iv < 1 || iv > 64) {
                return env_detail::fail_closed();
            }
            cfg.confirm_steps = iv;
        } else if (env_detail::iequals(k, k_len, "oov_burst")) {
            std::int32_t iv = 0;
            if (!env_detail::parse_int(v, v_len, iv) || iv < 0 || iv > 64) {
                return env_detail::fail_closed();
            }
            cfg.wide_ascii_burst = iv;
        } else if (env_detail::iequals(k, k_len, "control_tail")) {
            bool bv = false;
            if (!env_detail::parse_bool(v, v_len, bv)) return env_detail::fail_closed();
            cfg.include_control_tail = bv;
        } else if (env_detail::iequals(k, k_len, "greedy_only")) {
            bool bv = false;
            if (!env_detail::parse_bool(v, v_len, bv)) return env_detail::fail_closed();
            cfg.greedy_only = bv;
        } else if (env_detail::iequals(k, k_len, "observe_drafts")) {
            bool bv = false;
            if (!env_detail::parse_bool(v, v_len, bv)) return env_detail::fail_closed();
            cfg.observe_drafts = bv;
        } else if (env_detail::iequals(k, k_len, "source")) {
            cfg.source_path.assign(v, v_len);
        } else {
            return env_detail::fail_closed();
        }

        pos = (next < len) ? (next + 1) : len;
    }

    cfg.valid = true;
    return cfg;
}

inline VocabularyConfig read_env_vocabulary_config() {
    const std::string main_v = env_detail::read_env_var("MOE_TURBO_DRAFT_VOCAB");
    const std::string src_v = env_detail::read_env_var("MOE_TURBO_DRAFT_VOCAB_SOURCE");
    return parse_vocabulary_config(main_v.empty() ? nullptr : main_v.c_str(),
                                   src_v.empty() ? nullptr : src_v.c_str());
}

inline DeviceHysteresisConfig to_device_config(const VocabularyConfig& cfg) noexcept {
    DeviceHysteresisConfig dc{};
    dc.cooldown_steps = cfg.cooldown_steps;
    dc.confirm_steps = cfg.confirm_steps;
    dc.wide_ascii_burst = cfg.wide_ascii_burst;
    dc.greedy_only = cfg.greedy_only ? 1u : 0u;
    return dc;
}

}  // namespace moe_turbo::speculation::vocabulary
