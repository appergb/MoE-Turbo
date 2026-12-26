#pragma once

// Fail-closed environment adapter for MOE_TURBO_PREFILL_GATHER.
//
// Default OFF: unset, "", "0", "off", "false", "no".
// Enable:      "1", "on", "true", "yes".
// Optional comma-separated key=value pairs after the leading enable token:
//   MOE_TURBO_PREFILL_GATHER=1,mode=256x2|128x4,cache=cs|l2|normal,order=fwd|rev,sort_tok=0|1,trace=0|1
//
// Any unknown key, malformed value, duplicate/empty segment, or trailing comma
// fails closed (cfg.enabled = false, cfg.malformed = true).

#include "../domain/types.hpp"

#include <cstddef>
#include <cstdlib>

namespace moe_turbo::prefill::gather {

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
        if (*p == ',') {
            ++p;
            if (*p == '\0') {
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
        if (detail::token_ieq(k, klen, "mode")) {
            if (detail::token_ieq(v, vlen, "256x2")) {
                cfg.variant = KernelVariant::k256x2;
                ok = true;
            } else if (detail::token_ieq(v, vlen, "128x4")) {
                cfg.variant = KernelVariant::k128x4;
                ok = true;
            }
        } else if (detail::token_ieq(k, klen, "cache")) {
            if (detail::token_ieq(v, vlen, "cs")) {
                cfg.cache = CachePolicy::kStreamingCs;
                ok = true;
            } else if (detail::token_ieq(v, vlen, "l2")) {
                cfg.cache = CachePolicy::kL2EvictFirst;
                ok = true;
            } else if (detail::token_ieq(v, vlen, "normal")) {
                cfg.cache = CachePolicy::kNormal;
                ok = true;
            }
        } else if (detail::token_ieq(k, klen, "order")) {
            if (detail::token_ieq(v, vlen, "fwd")) {
                cfg.order = DispatchOrder::kForward;
                ok = true;
            } else if (detail::token_ieq(v, vlen, "rev")) {
                cfg.order = DispatchOrder::kReverse;
                ok = true;
            }
        } else if (detail::token_ieq(k, klen, "sort_tok")) {
            ok = detail::parse_strict_bool(v, vlen, cfg.sort_tok);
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
#if defined(_MSC_VER)
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, kEnvName) != 0 || !buf) {
        if (buf) std::free(buf);
        return Config{};
    }
    const Config cfg = parse_env_config(buf);
    std::free(buf);
    return cfg;
#else
    return parse_env_config(std::getenv(kEnvName));
#endif
}

}  // namespace moe_turbo::prefill::gather
