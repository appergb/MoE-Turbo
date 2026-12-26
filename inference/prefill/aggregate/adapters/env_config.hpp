#pragma once

// Allocation-free, fail-closed environment parser for MOE_TURBO_AGG_ASYNC_RING.
//
// Syntax:
//   Default OFF: unset, "", "0", "off", "false", "no"
//   Enable:      "1", "on", "true", "yes"
//   With options (comma-separated key=value after enabling token):
//     MOE_TURBO_AGG_ASYNC_RING=1,slots=3,cap_mib=192,cap_stage=1,ramp_chunks=2,first_experts=14,wddm_kick=1,trace=1
//
// Any unknown key, malformed integer, out-of-range value, empty segment, or
// trailing garbage sets cfg.enabled = false and cfg.malformed = true (fail-closed).

#include "../domain/types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace moe_turbo::prefill::aggregate {

namespace detail {

constexpr char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

constexpr bool token_ieq(const char* begin, std::size_t len, const char* lit) noexcept {
    std::size_t i = 0;
    while (i < len && lit[i] != '\0') {
        if (ascii_lower(begin[i]) != lit[i]) return false;
        ++i;
    }
    return i == len && lit[i] == '\0';
}

constexpr bool parse_strict_int(const char* begin, std::size_t len, int min_v, int max_v, int& out) noexcept {
    if (!begin || len == 0) return false;
    std::int64_t val = 0;
    for (std::size_t i = 0; i < len; ++i) {
        const char c = begin[i];
        if (c < '0' || c > '9') return false;
        val = val * 10 + (c - '0');
        if (val > static_cast<std::int64_t>(max_v)) return false;
    }
    if (val < static_cast<std::int64_t>(min_v)) return false;
    out = static_cast<int>(val);
    return true;
}

constexpr bool parse_strict_bool(const char* begin, std::size_t len, bool& out) noexcept {
    if (token_ieq(begin, len, "1") || token_ieq(begin, len, "true") || token_ieq(begin, len, "on") ||
        token_ieq(begin, len, "yes")) {
        out = true;
        return true;
    }
    if (token_ieq(begin, len, "0") || token_ieq(begin, len, "false") || token_ieq(begin, len, "off") ||
        token_ieq(begin, len, "no")) {
        out = false;
        return true;
    }
    return false;
}

}  // namespace detail

inline Config parse_env_config(const char* raw) noexcept {
    Config cfg{};
    if (!raw || raw[0] == '\0') return cfg;

    // Locate first comma (if any) to parse the leading enable/disable token.
    std::size_t first_len = 0;
    while (raw[first_len] != '\0' && raw[first_len] != ',') ++first_len;

    bool lead_on = false;
    if (!detail::parse_strict_bool(raw, first_len, lead_on)) {
        cfg.enabled = false;
        cfg.malformed = true;
        return cfg;
    }
    if (!lead_on) {
        if (raw[first_len] != '\0') {
            cfg.enabled = false;
            cfg.malformed = true;
        }
        return cfg;
    }

    cfg.enabled = true;
    if (raw[first_len] == '\0') return cfg;

    const char* p = raw + first_len + 1;
    if (*p == '\0') {
        cfg.enabled = false;
        cfg.malformed = true;
        return cfg;
    }

    while (*p != '\0') {
        const char* seg_start = p;
        const char* eq = nullptr;
        while (*p != '\0' && *p != ',') {
            if (*p == '=' && !eq) eq = p;
            ++p;
        }
        const char* seg_end = p;
        const bool has_more = (*p == ',');
        if (has_more) {
            ++p;
            if (*p == '\0') {
                // Trailing comma -> malformed.
                cfg.enabled = false;
                cfg.malformed = true;
                return cfg;
            }
        }

        if (!eq || eq == seg_start || eq + 1 >= seg_end) {
            cfg.enabled = false;
            cfg.malformed = true;
            return cfg;
        }

        const char* k = seg_start;
        const std::size_t klen = static_cast<std::size_t>(eq - seg_start);
        const char* v = eq + 1;
        const std::size_t vlen = static_cast<std::size_t>(seg_end - (eq + 1));

        bool ok = false;
        if (detail::token_ieq(k, klen, "slots")) {
            ok = detail::parse_strict_int(v, vlen, kMinRingSlots, kMaxRingSlots, cfg.slots);
        } else if (detail::token_ieq(k, klen, "cap_mib")) {
            if (detail::token_ieq(v, vlen, "auto")) {
                cfg.cap_mib = kDefaultCapMib;
                cfg.cap_stage = true;
                ok = true;
            } else if (detail::token_ieq(v, vlen, "off") || detail::token_ieq(v, vlen, "0")) {
                cfg.cap_mib = 0;
                cfg.cap_stage = false;
                ok = true;
            } else {
                ok = detail::parse_strict_int(v, vlen, kMinCapMib, kMaxCapMib, cfg.cap_mib);
                if (ok) cfg.cap_stage = true;
            }
        } else if (detail::token_ieq(k, klen, "cap_stage")) {
            ok = detail::parse_strict_bool(v, vlen, cfg.cap_stage);
        } else if (detail::token_ieq(k, klen, "ramp_chunks")) {
            ok = detail::parse_strict_int(v, vlen, 0, kMaxRampChunks, cfg.ramp_chunks);
        } else if (detail::token_ieq(k, klen, "first_experts")) {
            if (detail::token_ieq(v, vlen, "auto") || detail::token_ieq(v, vlen, "0")) {
                cfg.first_experts = 0;
                ok = true;
            } else {
                ok = detail::parse_strict_int(v, vlen, kMinFirstExperts, kMaxFirstExperts, cfg.first_experts);
            }
        } else if (detail::token_ieq(k, klen, "wddm_kick")) {
            ok = detail::parse_strict_bool(v, vlen, cfg.wddm_kick);
        } else if (detail::token_ieq(k, klen, "trace")) {
            ok = detail::parse_strict_bool(v, vlen, cfg.trace);
        }

        if (!ok) {
            cfg.enabled = false;
            cfg.malformed = true;
            return cfg;
        }
    }
    return cfg;
}

inline Config load_env_config() noexcept {
    return parse_env_config(std::getenv(kEnvName));
}

}  // namespace moe_turbo::prefill::aggregate
