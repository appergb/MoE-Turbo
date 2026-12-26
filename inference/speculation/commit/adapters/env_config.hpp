#pragma once

#include "../domain/types.hpp"

#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::speculation::commit {

inline constexpr const char* kCommitEnvName = "MOE_TURBO_BRANCH_COMMIT";

namespace detail {

inline bool iequals(const char* a, std::size_t len, const char* b) noexcept {
    const std::size_t blen = std::strlen(b);
    if (len != blen) return false;
    for (std::size_t i = 0; i < len; ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

inline bool parse_strict_bool(const char* s, std::size_t len, bool& out) noexcept {
    if (iequals(s, len, "1") || iequals(s, len, "true") || iequals(s, len, "on")) {
        out = true;
        return true;
    }
    if (iequals(s, len, "0") || iequals(s, len, "false") || iequals(s, len, "off")) {
        out = false;
        return true;
    }
    return false;
}

inline bool parse_strict_int(const char* s, std::size_t len, int lo, int hi, int& out) noexcept {
    if (len == 0 || len > 9) return false;
    int val = 0;
    for (std::size_t i = 0; i < len; ++i) {
        const unsigned char ch = static_cast<unsigned char>(s[i]);
        if (ch < '0' || ch > '9') return false;
        val = val * 10 + static_cast<int>(ch - '0');
        if (val > hi) return false;
    }
    if (val < lo || val > hi) return false;
    out = val;
    return true;
}

}  // namespace detail

/// Fail-closed parser for `MOE_TURBO_BRANCH_COMMIT`.
///
/// Supported syntax (comma-separated, ASCII case-insensitive):
///   "" / "0" / "off"               defaults (validate=1, qsa_f16_u=1, conv_fma=tree, trace=0, audit=0)
///   "1" / "on"                     same as trace=1 (zero hot-path GPU sync)
///   "validate=0|1"                 host O(n) pre-commit path & tree-edge validator (default 1)
///   "qsa_f16_u=0|1"                CUDA FP16 QSA pool uniform_committed fix (default 1)
///   "conv_fma=off|tree|all"        CUDA GDN conv4 left-to-right FMA order (default tree)
///   "trace=0|1"                    low-overhead per-branched-round commit trace (default 0)
///   "trace_max=0..512"             max trace lines per request (default 64)
///   "audit=0|1"                    opt-in diagnostic pre-vs-post GPU slot readback audit (default 0)
///   "audit_all=0|1"                audit spine-only tree commits too when audit=1 (default 0)
///   "audit_fail_fast=0|1"          throw on first slot mismatch when audit=1 (default 0)
///   "audit_max=1..64"              max audited tree commits per request (default 8)
///
/// Any unknown key or malformed value fails closed: returns safe defaults with `valid = false`.
inline CommitConfig parse_commit_config(const char* raw) noexcept {
    CommitConfig cfg{};
    if (!raw || raw[0] == '\0') return cfg;

    auto fail_closed = []() noexcept -> CommitConfig {
        CommitConfig safe{};
        safe.valid = false;
        return safe;
    };

    const char* p = raw;
    bool saw_token = false;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == ',') ++p;
        if (*p == '\0') break;
        const char* start = p;
        while (*p != '\0' && *p != ',') ++p;
        const char* end = p;
        while (end > start && (end[-1] == ' ' || end[-1] == '\t')) --end;
        const std::size_t tlen = static_cast<std::size_t>(end - start);
        if (tlen == 0) continue;
        saw_token = true;

        const char* eq = nullptr;
        for (const char* q = start; q < end; ++q) {
            if (*q == '=') {
                eq = q;
                break;
            }
        }

        if (!eq) {
            if (detail::iequals(start, tlen, "0") || detail::iequals(start, tlen, "off") ||
                detail::iequals(start, tlen, "false")) {
                cfg.trace = false;
                cfg.audit = false;
                continue;
            }
            if (detail::iequals(start, tlen, "1") || detail::iequals(start, tlen, "on") ||
                detail::iequals(start, tlen, "true")) {
                cfg.trace = true;
                continue;
            }
            return fail_closed();
        }

        const char* k = start;
        const char* kend = eq;
        while (kend > k && (kend[-1] == ' ' || kend[-1] == '\t')) --kend;
        const std::size_t klen = static_cast<std::size_t>(kend - k);

        const char* v = eq + 1;
        while (v < end && (*v == ' ' || *v == '\t')) ++v;
        const std::size_t vlen = static_cast<std::size_t>(end - v);
        if (klen == 0 || vlen == 0) return fail_closed();

        bool bval = false;
        int ival = 0;
        if (detail::iequals(k, klen, "validate")) {
            if (!detail::parse_strict_bool(v, vlen, bval)) return fail_closed();
            cfg.validate_commit_path = bval;
        } else if (detail::iequals(k, klen, "qsa_f16_u")) {
            if (!detail::parse_strict_bool(v, vlen, bval)) return fail_closed();
            cfg.qsa_f16_uniform = bval;
        } else if (detail::iequals(k, klen, "conv_fma")) {
            if (detail::iequals(v, vlen, "off") || detail::iequals(v, vlen, "0")) {
                cfg.conv_fma = ConvFmaMode::Off;
            } else if (detail::iequals(v, vlen, "tree") || detail::iequals(v, vlen, "1")) {
                cfg.conv_fma = ConvFmaMode::Tree;
            } else if (detail::iequals(v, vlen, "all") || detail::iequals(v, vlen, "strict")) {
                cfg.conv_fma = ConvFmaMode::All;
            } else {
                return fail_closed();
            }
        } else if (detail::iequals(k, klen, "trace")) {
            if (!detail::parse_strict_bool(v, vlen, bval)) return fail_closed();
            cfg.trace = bval;
        } else if (detail::iequals(k, klen, "trace_max")) {
            if (!detail::parse_strict_int(v, vlen, 0, 512, ival)) return fail_closed();
            cfg.trace_max = ival;
        } else if (detail::iequals(k, klen, "audit")) {
            if (!detail::parse_strict_bool(v, vlen, bval)) return fail_closed();
            cfg.audit = bval;
        } else if (detail::iequals(k, klen, "audit_all")) {
            if (!detail::parse_strict_bool(v, vlen, bval)) return fail_closed();
            cfg.audit_all = bval;
        } else if (detail::iequals(k, klen, "audit_fail_fast")) {
            if (!detail::parse_strict_bool(v, vlen, bval)) return fail_closed();
            cfg.audit_fail_fast = bval;
        } else if (detail::iequals(k, klen, "audit_max")) {
            if (!detail::parse_strict_int(v, vlen, 1, 64, ival)) return fail_closed();
            cfg.audit_max = ival;
        } else {
            return fail_closed();
        }
    }
    if (!saw_token) return cfg;
    return cfg;
}

inline std::atomic<int>& commit_override_slot() noexcept {
    static std::atomic<int> slot{0};
    return slot;
}

inline CommitConfig& commit_override_value() noexcept {
    static CommitConfig val{};
    return val;
}

inline void set_commit_config_for_test(const CommitConfig& cfg) noexcept {
    commit_override_value() = cfg;
    commit_override_slot().store(1, std::memory_order_release);
}

inline void clear_commit_config_for_test() noexcept {
    commit_override_slot().store(0, std::memory_order_release);
}

inline const CommitConfig& active_commit_config() noexcept {
    if (commit_override_slot().load(std::memory_order_acquire) != 0) {
        return commit_override_value();
    }
    static const CommitConfig cached = parse_commit_config(std::getenv(kCommitEnvName));
    return cached;
}

inline bool commit_trace_enabled() noexcept { return active_commit_config().trace; }
inline bool commit_audit_enabled() noexcept { return active_commit_config().audit; }

}  // namespace moe_turbo::speculation::commit
