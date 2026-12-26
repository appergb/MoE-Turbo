#pragma once

// Fail-closed environment adapter for MOE_TURBO_PREFILL_STREAMING (default OFF).
//
// Supported syntax:
//   unset / "" / "0" / "off" / "false" / "no" -> disabled, malformed=false
//   "1" / "on" / "true" / "yes"               -> enabled with defaults
//   "1,key=val,..." (comma-separated, ASCII case-insensitive keys/booleans):
//     slots=auto|2|3|4
//     cap_mib=auto|off|0|64..1024
//     cap_stage=0|1|on|off|true|false
//     cross_layer=0|1|on|off|true|false
//     wddm_kick=0|1|on|off|true|false
//     trace=0|1|on|off|true|false
//
// Any unknown key, duplicate key, empty token, whitespace, or out-of-range value
// fails closed ({enabled=false, malformed=true}).

#include "../domain/types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace moe_turbo::prefill::streaming {

namespace detail {

inline constexpr char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool ieq_span(const char* s, std::size_t n, const char* lit) noexcept {
    if (!s || !lit) return false;
    std::size_t i = 0;
    while (i < n && lit[i] != '\0') {
        if (ascii_lower(s[i]) != lit[i]) return false;
        ++i;
    }
    return i == n && lit[i] == '\0';
}

inline bool parse_strict_bool_span(const char* s, std::size_t n, bool& out) noexcept {
    if (ieq_span(s, n, "1") || ieq_span(s, n, "true") || ieq_span(s, n, "on") || ieq_span(s, n, "yes")) {
        out = true;
        return true;
    }
    if (ieq_span(s, n, "0") || ieq_span(s, n, "false") || ieq_span(s, n, "off") || ieq_span(s, n, "no")) {
        out = false;
        return true;
    }
    return false;
}

inline bool parse_strict_int_span(const char* s, std::size_t n, int& out) noexcept {
    if (!s || n == 0 || n > 9) return false;
    std::int64_t val = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const char ch = s[i];
        if (ch < '0' || ch > '9') return false;
        val = val * 10 + (ch - '0');
    }
    if (val > 0x7fffffffLL) return false;
    out = static_cast<int>(val);
    return true;
}

inline std::string read_env_var(const char* name) noexcept {
    if (!name || !*name) return {};
#if defined(_MSC_VER)
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || !buf) {
        if (buf) std::free(buf);
        return {};
    }
    std::string out(buf);
    std::free(buf);
    return out;
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string{};
#endif
}

}  // namespace detail

inline Config parse_env_config(const char* raw) noexcept {
    Config cfg{};
    if (!raw || raw[0] == '\0') return cfg;

    std::size_t len = 0;
    while (raw[len] != '\0') ++len;

    // Whole-string off tokens.
    bool whole_bool = false;
    if (detail::parse_strict_bool_span(raw, len, whole_bool)) {
        cfg.enabled = whole_bool;
        return cfg;
    }

    auto fail_closed = []() noexcept -> Config {
        Config bad{};
        bad.enabled = false;
        bad.malformed = true;
        return bad;
    };

    // Comma-separated tokens: first token must be an enable token ("1"/"on"/"true"/"yes").
    std::size_t pos = 0;
    bool first = true;
    unsigned seen_keys = 0u;

    while (pos <= len) {
        std::size_t end = pos;
        while (end < len && raw[end] != ',') ++end;
        const std::size_t tok_len = end - pos;
        if (tok_len == 0) return fail_closed();

        const char* tok = raw + pos;
        if (first) {
            first = false;
            bool en = false;
            if (!detail::parse_strict_bool_span(tok, tok_len, en) || !en) {
                return fail_closed();
            }
            cfg.enabled = true;
        } else {
            std::size_t eq = 0;
            while (eq < tok_len && tok[eq] != '=') ++eq;
            if (eq == 0 || eq + 1 >= tok_len) return fail_closed();

            const char* k = tok;
            const std::size_t klen = eq;
            const char* v = tok + eq + 1;
            const std::size_t vlen = tok_len - eq - 1;

            auto mark_key = [&](unsigned bit) noexcept -> bool {
                if ((seen_keys & bit) != 0u) return false;
                seen_keys |= bit;
                return true;
            };

            if (detail::ieq_span(k, klen, "slots")) {
                if (!mark_key(1u << 0)) return fail_closed();
                if (detail::ieq_span(v, vlen, "auto")) {
                    cfg.ring_slots = 0;
                } else {
                    int s = 0;
                    if (!detail::parse_strict_int_span(v, vlen, s) || s < kRingSlotsMin || s > kRingSlotsMax) {
                        return fail_closed();
                    }
                    cfg.ring_slots = s;
                }
            } else if (detail::ieq_span(k, klen, "cap_mib")) {
                if (!mark_key(1u << 1)) return fail_closed();
                if (detail::ieq_span(v, vlen, "auto")) {
                    cfg.stage_cap_mib = -1;
                } else if (detail::ieq_span(v, vlen, "off") || detail::ieq_span(v, vlen, "0")) {
                    cfg.stage_cap_mib = 0;
                } else {
                    int mib = 0;
                    if (!detail::parse_strict_int_span(v, vlen, mib) || mib < kStageCapMinMib ||
                        mib > kStageCapMaxMib) {
                        return fail_closed();
                    }
                    cfg.stage_cap_mib = mib;
                }
            } else if (detail::ieq_span(k, klen, "cap_stage")) {
                if (!mark_key(1u << 2)) return fail_closed();
                if (!detail::parse_strict_bool_span(v, vlen, cfg.cap_stage)) return fail_closed();
            } else if (detail::ieq_span(k, klen, "cross_layer")) {
                if (!mark_key(1u << 3)) return fail_closed();
                if (!detail::parse_strict_bool_span(v, vlen, cfg.cross_layer)) return fail_closed();
            } else if (detail::ieq_span(k, klen, "wddm_kick")) {
                if (!mark_key(1u << 4)) return fail_closed();
                if (!detail::parse_strict_bool_span(v, vlen, cfg.wddm_kick)) return fail_closed();
            } else if (detail::ieq_span(k, klen, "trace")) {
                if (!mark_key(1u << 5)) return fail_closed();
                if (!detail::parse_strict_bool_span(v, vlen, cfg.trace)) return fail_closed();
            } else {
                return fail_closed();
            }
        }

        if (end == len) break;
        pos = end + 1;
    }

    return cfg;
}

inline Config load_env_config() noexcept {
    const std::string raw = detail::read_env_var("MOE_TURBO_PREFILL_STREAMING");
    if (raw.empty()) return Config{};
    return parse_env_config(raw.c_str());
}

}  // namespace moe_turbo::prefill::streaming
