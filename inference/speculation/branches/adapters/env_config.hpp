#pragma once

#include "../domain/types.hpp"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::speculation::branches {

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
    if (n == 0 || n > 9) return false;
    long long v = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        v = v * 10 + static_cast<long long>(s[i] - '0');
        if (v > 100000LL) return false;
    }
    out = static_cast<int>(v);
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
        if (is_ascii_space(s[i])) return false;
        buf[i] = s[i];
    }
    buf[n] = '\0';
    char* end = nullptr;
    const double v = std::strtod(buf, &end);
    if (end == buf || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

inline BranchConfig fail_closed_branch_config() noexcept {
    BranchConfig cfg{};
    cfg.enabled = false;
    cfg.valid = false;
    return cfg;
}

}  // namespace detail

/// Pure, allocation-free parser for MOE_TURBO_BRANCH_VERIFY.
///
/// Grammar:
///   "" | "0" | "off" | "false" | "none" -> disabled (valid = true)
///   "1" | "on" | "true" | "sparse"[,key=value]* -> enabled single-branch candidate
/// Keys:
///   max_w=3..8 | max_depth=0..4 | max_branch=1..4 | parent_cap=0.10..0.95 |
///   min_alt=0.05..0.50 | sel_pen=0.10..1.00 | penalty=0.00..0.50 |
///   cached_penalty=0.00..0.50 | min_gain=1.00..1.50 | temp=0.10..4.00 |
///   decay=0.50..1.00 | replace_only=0|1 | probe=0|1 (alias stress=0|1) | trace=0|1
/// Any unknown key, syntax error, or out-of-range value fails closed (`enabled=false, valid=false`).
inline BranchConfig parse_branch_config(const char* raw) noexcept {
    BranchConfig cfg{};
    if (!raw) return cfg;

    while (*raw && detail::is_ascii_space(*raw)) ++raw;
    std::size_t len = std::strlen(raw);
    while (len > 0 && detail::is_ascii_space(raw[len - 1])) --len;
    if (len == 0) return cfg;
    if (len > 256) return detail::fail_closed_branch_config();

    if (detail::iequals(raw, len, "0") || detail::iequals(raw, len, "off") ||
        detail::iequals(raw, len, "false") || detail::iequals(raw, len, "none")) {
        return cfg;
    }

    std::size_t comma = 0;
    while (comma < len && raw[comma] != ',') ++comma;
    const char* head = raw;
    std::size_t head_len = comma;
    while (head_len > 0 && detail::is_ascii_space(*head)) {
        ++head;
        --head_len;
    }
    while (head_len > 0 && detail::is_ascii_space(head[head_len - 1])) --head_len;

    if (detail::iequals(head, head_len, "1") || detail::iequals(head, head_len, "on") ||
        detail::iequals(head, head_len, "true") || detail::iequals(head, head_len, "sparse")) {
        cfg.enabled = true;
    } else {
        return detail::fail_closed_branch_config();
    }

    if (comma == len - 1) return detail::fail_closed_branch_config();
    std::size_t pos = (comma < len) ? (comma + 1) : len;

    while (pos < len) {
        std::size_t next = pos;
        while (next < len && raw[next] != ',') ++next;
        if (next == len - 1) return detail::fail_closed_branch_config();

        const char* tok = raw + pos;
        std::size_t tok_len = next - pos;
        while (tok_len > 0 && detail::is_ascii_space(*tok)) {
            ++tok;
            --tok_len;
        }
        while (tok_len > 0 && detail::is_ascii_space(tok[tok_len - 1])) --tok_len;
        if (tok_len == 0) return detail::fail_closed_branch_config();

        const char* eq = static_cast<const char*>(std::memchr(tok, '=', tok_len));
        if (!eq) return detail::fail_closed_branch_config();
        const char* k = tok;
        std::size_t k_len = static_cast<std::size_t>(eq - tok);
        const char* v = eq + 1;
        std::size_t v_len = tok_len - k_len - 1;
        while (k_len > 0 && detail::is_ascii_space(k[k_len - 1])) --k_len;
        while (v_len > 0 && detail::is_ascii_space(*v)) {
            ++v;
            --v_len;
        }
        if (k_len == 0 || v_len == 0) return detail::fail_closed_branch_config();

        if (detail::iequals(k, k_len, "max_w")) {
            int iv = 0;
            if (!detail::parse_strict_int(v, v_len, iv) || iv < 3 || iv > kMaxTreeNodes)
                return detail::fail_closed_branch_config();
            cfg.max_window = iv;
        } else if (detail::iequals(k, k_len, "max_depth")) {
            int iv = 0;
            if (!detail::parse_strict_int(v, v_len, iv) || iv < 0 || iv > 4)
                return detail::fail_closed_branch_config();
            cfg.max_fork_depth = iv;
        } else if (detail::iequals(k, k_len, "max_branch")) {
            int iv = 0;
            if (!detail::parse_strict_int(v, v_len, iv) || iv < 1 || iv > 4)
                return detail::fail_closed_branch_config();
            cfg.max_branch_nodes = iv;
        } else if (detail::iequals(k, k_len, "parent_cap")) {
            double dv = 0.0;
            if (!detail::parse_strict_double(v, v_len, dv) || dv < 0.10 || dv > 0.95)
                return detail::fail_closed_branch_config();
            cfg.parent_top1_cap = static_cast<float>(dv);
        } else if (detail::iequals(k, k_len, "min_alt")) {
            double dv = 0.0;
            if (!detail::parse_strict_double(v, v_len, dv) || dv < 0.05 || dv > 0.50)
                return detail::fail_closed_branch_config();
            cfg.min_alt_prob = static_cast<float>(dv);
        } else if (detail::iequals(k, k_len, "sel_pen")) {
            double dv = 0.0;
            if (!detail::parse_strict_double(v, v_len, dv) || dv < 0.10 || dv > 1.00)
                return detail::fail_closed_branch_config();
            cfg.fork_select_penalty = static_cast<float>(dv);
        } else if (detail::iequals(k, k_len, "penalty")) {
            double dv = 0.0;
            if (!detail::parse_strict_double(v, v_len, dv) || dv < 0.0 || dv > 0.50)
                return detail::fail_closed_branch_config();
            cfg.partial_branch_penalty = dv;
        } else if (detail::iequals(k, k_len, "cached_penalty")) {
            double dv = 0.0;
            if (!detail::parse_strict_double(v, v_len, dv) || dv < 0.0 || dv > 0.50)
                return detail::fail_closed_branch_config();
            cfg.cached_branch_penalty = dv;
        } else if (detail::iequals(k, k_len, "min_gain")) {
            double dv = 0.0;
            if (!detail::parse_strict_double(v, v_len, dv) || dv < 1.00 || dv > 1.50)
                return detail::fail_closed_branch_config();
            cfg.min_rate_gain = dv;
        } else if (detail::iequals(k, k_len, "temp")) {
            double dv = 0.0;
            if (!detail::parse_strict_double(v, v_len, dv) || dv < 0.10 || dv > 4.00)
                return detail::fail_closed_branch_config();
            cfg.tree_temp = static_cast<float>(dv);
        } else if (detail::iequals(k, k_len, "decay")) {
            double dv = 0.0;
            if (!detail::parse_strict_double(v, v_len, dv) || dv < 0.50 || dv > 1.00)
                return detail::fail_closed_branch_config();
            cfg.tree_decay = static_cast<float>(dv);
        } else if (detail::iequals(k, k_len, "replace_only")) {
            bool bv = true;
            if (!detail::parse_strict_bool(v, v_len, bv))
                return detail::fail_closed_branch_config();
            cfg.replace_tail_only = bv;
        } else if (detail::iequals(k, k_len, "probe") || detail::iequals(k, k_len, "stress")) {
            bool bv = false;
            if (!detail::parse_strict_bool(v, v_len, bv))
                return detail::fail_closed_branch_config();
            cfg.force_branch_probe = bv;
        } else if (detail::iequals(k, k_len, "trace")) {
            bool bv = false;
            if (!detail::parse_strict_bool(v, v_len, bv))
                return detail::fail_closed_branch_config();
            cfg.trace = bv;
        } else {
            return detail::fail_closed_branch_config();
        }

        pos = (next < len) ? (next + 1) : len;
    }

    if (cfg.max_fork_depth > cfg.max_window - 3) {
        cfg.max_fork_depth = cfg.max_window - 3;
    }
    if (cfg.max_branch_nodes > cfg.max_window - 2) {
        cfg.max_branch_nodes = cfg.max_window - 2;
    }
    cfg.valid = true;
    return cfg;
}

inline BranchConfig read_env_branch_config() noexcept {
#if defined(_MSC_VER)
    char* raw = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&raw, &len, "MOE_TURBO_BRANCH_VERIFY") != 0 || !raw) {
        return BranchConfig{};
    }
    const BranchConfig cfg = parse_branch_config(raw);
    std::free(raw);
    return cfg;
#else
    return parse_branch_config(std::getenv("MOE_TURBO_BRANCH_VERIFY"));
#endif
}

namespace detail {
inline bool& branch_test_override_active() noexcept {
    static bool active = false;
    return active;
}
inline BranchConfig& branch_test_override_config() noexcept {
    static BranchConfig cfg{};
    return cfg;
}
}  // namespace detail

/// Process-wide cached config from MOE_TURBO_BRANCH_VERIFY (read once, zero hot-path overhead).
inline const BranchConfig& active_branch_config() noexcept {
    if (detail::branch_test_override_active()) return detail::branch_test_override_config();
    static const BranchConfig cached = read_env_branch_config();
    return cached;
}

inline bool branch_verify_enabled() noexcept { return active_branch_config().active(); }

/// RAII test helper to inject a BranchConfig without mutating process environment variables.
class ScopedBranchConfigOverride {
public:
    explicit ScopedBranchConfigOverride(const BranchConfig& cfg) noexcept
        : prev_active_(detail::branch_test_override_active()),
          prev_cfg_(detail::branch_test_override_config()) {
        detail::branch_test_override_config() = cfg;
        detail::branch_test_override_active() = true;
    }
    ~ScopedBranchConfigOverride() noexcept {
        detail::branch_test_override_config() = prev_cfg_;
        detail::branch_test_override_active() = prev_active_;
    }
    ScopedBranchConfigOverride(const ScopedBranchConfigOverride&) = delete;
    ScopedBranchConfigOverride& operator=(const ScopedBranchConfigOverride&) = delete;

private:
    bool prev_active_ = false;
    BranchConfig prev_cfg_{};
};

}  // namespace moe_turbo::speculation::branches
