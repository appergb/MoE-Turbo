#pragma once

#include "../domain/types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::speculation::alignment {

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

inline bool parse_strict_i64(const char* s, std::size_t n, std::int64_t& out) noexcept {
    if (n == 0 || n > 10) return false;
    std::int64_t v = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        v = v * 10 + static_cast<std::int64_t>(s[i] - '0');
        if (v > 100000000LL) return false;
    }
    out = v;
    return true;
}

inline AlignmentConfig fail_closed_alignment_config() noexcept {
    AlignmentConfig cfg{};
    cfg.valid = false;
    cfg.configured = false;
    return cfg;
}

}  // namespace detail

/// Pure, allocation-free, fail-closed parser for `MOE_TURBO_BRANCH_ALIGN`.
///
/// Grammar:
///   "" | "0" | "off" | "false" | "default" -> default config (valid=true, configured=false)
///   ["1"|"on"|"trace",]key=value[,key=value]*
/// Keys:
///   attn_prep=0|1                  (default 1: fused q4_attn_prep_f16_tree on CUDA tree_verify_)
///   qsa_uniform=0|1                (default 1: committed-only QSA block scoring on CUDA tree_verify_)
///   cpu_q5k=off|rowdot|opt         (default off: uniform cold-CPU Q5_K min-term rounding)
///   wide_mma=off|native|mma        (default off: uniform wide_mmvq Q4_K/Q5_K/Q6_K across ncols=1..8)
///   gr_mma=off|dp4a|mma            (default off: uniform Q6_K GR-up across rows=1..8)
///   keep_budget=0|1                (default 0: prevent probe=1 widening beyond linear_budget)
///   trace=0|1                      (default 0: emit bounded per-round + summary alignment trace)
///   trace_pos=0..10000000          (default -1: focus per-round trace around a token position)
///   trace_span=0..256              (default 16: +/- token span around trace_pos)
///   trace_max=1..256               (default 16: maximum per-round trace lines per request)
/// Any unknown key, syntax error, or out-of-range value fails closed to safe defaults (`valid=false`).
inline AlignmentConfig parse_alignment_config(const char* raw) noexcept {
    AlignmentConfig cfg{};
    if (!raw) return cfg;

    while (*raw && detail::is_ascii_space(*raw)) ++raw;
    std::size_t len = std::strlen(raw);
    while (len > 0 && detail::is_ascii_space(raw[len - 1])) --len;
    if (len == 0) return cfg;
    if (len > 256) return detail::fail_closed_alignment_config();

    if (detail::iequals(raw, len, "0") || detail::iequals(raw, len, "off") ||
        detail::iequals(raw, len, "false") || detail::iequals(raw, len, "default") ||
        detail::iequals(raw, len, "none")) {
        return cfg;
    }

    cfg.configured = true;
    std::size_t pos = 0;
    while (pos < len) {
        std::size_t next = pos;
        while (next < len && raw[next] != ',') ++next;
        if (next == len - 1) return detail::fail_closed_alignment_config();

        const char* tok = raw + pos;
        std::size_t tok_len = next - pos;
        while (tok_len > 0 && detail::is_ascii_space(*tok)) {
            ++tok;
            --tok_len;
        }
        while (tok_len > 0 && detail::is_ascii_space(tok[tok_len - 1])) --tok_len;
        if (tok_len == 0) return detail::fail_closed_alignment_config();

        const char* eq = static_cast<const char*>(std::memchr(tok, '=', tok_len));
        if (!eq) {
            if (pos == 0 && (detail::iequals(tok, tok_len, "1") || detail::iequals(tok, tok_len, "on") ||
                             detail::iequals(tok, tok_len, "true"))) {
                // Bare "1" / "on" keeps default proven fixes active without changing experimental modes.
            } else if (detail::iequals(tok, tok_len, "trace")) {
                cfg.trace = true;
            } else {
                return detail::fail_closed_alignment_config();
            }
            pos = (next < len) ? (next + 1) : len;
            continue;
        }

        const char* k = tok;
        std::size_t k_len = static_cast<std::size_t>(eq - tok);
        const char* v = eq + 1;
        std::size_t v_len = tok_len - k_len - 1;
        while (k_len > 0 && detail::is_ascii_space(k[k_len - 1])) --k_len;
        while (v_len > 0 && detail::is_ascii_space(*v)) {
            ++v;
            --v_len;
        }
        if (k_len == 0 || v_len == 0) return detail::fail_closed_alignment_config();

        if (detail::iequals(k, k_len, "attn_prep")) {
            bool bv = false;
            if (!detail::parse_strict_bool(v, v_len, bv)) return detail::fail_closed_alignment_config();
            cfg.attn_prep_tree = bv;
        } else if (detail::iequals(k, k_len, "qsa_uniform")) {
            bool bv = false;
            if (!detail::parse_strict_bool(v, v_len, bv)) return detail::fail_closed_alignment_config();
            cfg.qsa_uniform_committed = bv;
        } else if (detail::iequals(k, k_len, "cpu_q5k")) {
            if (detail::iequals(v, v_len, "off") || detail::iequals(v, v_len, "0")) {
                cfg.cpu_q5k = CpuQ5kMode::Off;
            } else if (detail::iequals(v, v_len, "rowdot") || detail::iequals(v, v_len, "1")) {
                cfg.cpu_q5k = CpuQ5kMode::RowDot;
            } else if (detail::iequals(v, v_len, "opt") || detail::iequals(v, v_len, "2")) {
                cfg.cpu_q5k = CpuQ5kMode::Opt;
            } else {
                return detail::fail_closed_alignment_config();
            }
        } else if (detail::iequals(k, k_len, "wide_mma")) {
            if (detail::iequals(v, v_len, "off") || detail::iequals(v, v_len, "0")) {
                cfg.wide_mma = WideMmaMode::Off;
            } else if (detail::iequals(v, v_len, "native") || detail::iequals(v, v_len, "1")) {
                cfg.wide_mma = WideMmaMode::Native;
            } else if (detail::iequals(v, v_len, "mma") || detail::iequals(v, v_len, "2")) {
                cfg.wide_mma = WideMmaMode::Mma;
            } else {
                return detail::fail_closed_alignment_config();
            }
        } else if (detail::iequals(k, k_len, "gr_mma")) {
            if (detail::iequals(v, v_len, "off") || detail::iequals(v, v_len, "0")) {
                cfg.gr_mma = GrMmaMode::Off;
            } else if (detail::iequals(v, v_len, "dp4a") || detail::iequals(v, v_len, "1")) {
                cfg.gr_mma = GrMmaMode::Dp4a;
            } else if (detail::iequals(v, v_len, "mma") || detail::iequals(v, v_len, "2")) {
                cfg.gr_mma = GrMmaMode::Mma;
            } else {
                return detail::fail_closed_alignment_config();
            }
        } else if (detail::iequals(k, k_len, "keep_budget")) {
            bool bv = false;
            if (!detail::parse_strict_bool(v, v_len, bv)) return detail::fail_closed_alignment_config();
            cfg.keep_budget = bv;
        } else if (detail::iequals(k, k_len, "trace")) {
            bool bv = false;
            if (!detail::parse_strict_bool(v, v_len, bv)) return detail::fail_closed_alignment_config();
            cfg.trace = bv;
        } else if (detail::iequals(k, k_len, "trace_pos")) {
            std::int64_t iv = -1;
            if (!detail::parse_strict_i64(v, v_len, iv) || iv < 0 || iv > 10000000LL)
                return detail::fail_closed_alignment_config();
            cfg.trace_pos = iv;
        } else if (detail::iequals(k, k_len, "trace_span")) {
            std::int64_t iv = 0;
            if (!detail::parse_strict_i64(v, v_len, iv) || iv < 0 || iv > 256)
                return detail::fail_closed_alignment_config();
            cfg.trace_span = static_cast<int>(iv);
        } else if (detail::iequals(k, k_len, "trace_max")) {
            std::int64_t iv = 0;
            if (!detail::parse_strict_i64(v, v_len, iv) || iv < 1 || iv > 256)
                return detail::fail_closed_alignment_config();
            cfg.trace_max = static_cast<int>(iv);
        } else {
            return detail::fail_closed_alignment_config();
        }

        pos = (next < len) ? (next + 1) : len;
    }

    return cfg;
}

/// Process-cached active alignment config parsed once from MOE_TURBO_BRANCH_ALIGN.
inline const AlignmentConfig& active_alignment_config() noexcept {
    static const AlignmentConfig cfg = parse_alignment_config(std::getenv("MOE_TURBO_BRANCH_ALIGN"));
    return cfg;
}

inline bool alignment_trace_enabled() noexcept { return active_alignment_config().trace; }

}  // namespace moe_turbo::speculation::alignment
