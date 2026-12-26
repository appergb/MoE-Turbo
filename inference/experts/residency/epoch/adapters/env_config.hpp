#pragma once

#include "../domain/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::residency::epoch {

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
    if (iequals(p, n, "0") || iequals(p, n, "off") || iequals(p, n, "false") || iequals(p, n, "no")) {
        out = Mode::off;
        return true;
    }
    if (iequals(p, n, "1") || iequals(p, n, "on") || iequals(p, n, "true") || iequals(p, n, "yes") ||
        iequals(p, n, "gated") || iequals(p, n, "epoch")) {
        out = Mode::gated;
        return true;
    }
    if (iequals(p, n, "observe") || iequals(p, n, "obs")) {
        out = Mode::observe;
        return true;
    }
    return false;
}

inline bool parse_digest(const char* p, std::size_t n, DigestLevel& out) noexcept {
    if (iequals(p, n, "0") || iequals(p, n, "off") || iequals(p, n, "none")) {
        out = DigestLevel::none;
        return true;
    }
    if (iequals(p, n, "1") || iequals(p, n, "summary") || iequals(p, n, "boundaries")) {
        out = DigestLevel::boundaries;
        return true;
    }
    if (iequals(p, n, "2") || iequals(p, n, "step") || iequals(p, n, "epoch") || iequals(p, n, "all")) {
        out = DigestLevel::per_epoch;
        return true;
    }
    return false;
}

inline Config fail_closed() noexcept {
    Config c{};
    c.mode = Mode::off;
    c.digest = DigestLevel::none;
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

inline bool read_env_copy(const char* name, char* buf, std::size_t cap) noexcept {
    if (!name || !buf || cap == 0) return false;
    buf[0] = '\0';
#if defined(_MSC_VER)
    char* dup = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&dup, &len, name) != 0 || dup == nullptr) return false;
    const std::size_t copy_n = std::strlen(dup);
    const bool fits = copy_n < cap;
    if (fits) std::memcpy(buf, dup, copy_n + 1);
    std::free(dup);
    return fits;
#else
    const char* raw = std::getenv(name);
    if (!raw) return false;
    const std::size_t copy_n = std::strlen(raw);
    if (copy_n >= cap) return false;
    std::memcpy(buf, raw, copy_n + 1);
    return true;
#endif
}

}  // namespace env_detail

/// Strict fail-closed parser for `MOE_TURBO_RESIDENCY_EPOCH`.
///
/// Grammar:
///   unset / "" / "0" / "off" -> disabled (valid=true, mode=off)
///   "1" / "on" / "gated"[,key=val,...] -> epoch-gated deterministic mode
///   "observe"[,key=val,...] -> observe-only residency digest (default digest=2)
///
/// Keys:
///   mode=off|observe|gated|1|0
///   loan_batches|loan=1..64     (default 1; 64-expert loan batches visible per epoch >= 1)
///   loan_init=0..64             (default 0; batches visible at epoch 0 / first token)
///   swap_lag|lag=1..8           (default 1; epochs from swap dispatch to visibility)
///   init_experts|init=0..65536  (default 0=auto; deterministic initial expert cap, swaps stay ON)
///   pool_mib|pool=0..131072     (default 0=auto; deterministic --vram-pool claim ceiling MiB)
///   strict_init|strict=0|1      (default 0; throw if available VRAM < requested init/pool)
///   digest|trace=0|1|2          (default 0 for gated, 2 for observe)
inline Config parse_config(const char* raw) noexcept {
    Config cfg{};
    if (raw == nullptr) return cfg;

    const char* s = raw;
    std::size_t total = std::strlen(raw);
    env_detail::trim(s, total);
    if (total == 0) return cfg;

    bool saw_mode = false;
    bool saw_digest = false;
    std::size_t pos = 0;

    while (pos <= total) {
        std::size_t end = pos;
        while (end < total && s[end] != ',') ++end;

        const char* tok = s + pos;
        std::size_t tok_len = end - pos;
        env_detail::trim(tok, tok_len);
        if (tok_len == 0) return env_detail::fail_closed();

        const char* eq = nullptr;
        for (std::size_t i = 0; i < tok_len; ++i) {
            if (tok[i] == '=') {
                eq = tok + i;
                break;
            }
        }

        if (eq == nullptr) {
            if (pos != 0 || saw_mode) return env_detail::fail_closed();
            if (!env_detail::parse_mode(tok, tok_len, cfg.mode)) return env_detail::fail_closed();
            saw_mode = true;
        } else {
            const char* key = tok;
            std::size_t key_len = static_cast<std::size_t>(eq - tok);
            const char* val = eq + 1;
            std::size_t val_len = tok_len - key_len - 1;
            env_detail::trim(key, key_len);
            env_detail::trim(val, val_len);
            if (key_len == 0 || val_len == 0) return env_detail::fail_closed();

            if (env_detail::iequals(key, key_len, "mode")) {
                if (!env_detail::parse_mode(val, val_len, cfg.mode)) return env_detail::fail_closed();
                saw_mode = true;
            } else if (env_detail::iequals(key, key_len, "loan_batches") ||
                       env_detail::iequals(key, key_len, "loan")) {
                uint64_t n = 0;
                if (!env_detail::parse_uint(val, val_len, n) || n < 1 || n > kMaxLoanBatchesPerEpoch) {
                    return env_detail::fail_closed();
                }
                cfg.loan_batches = static_cast<uint32_t>(n);
            } else if (env_detail::iequals(key, key_len, "loan_init")) {
                uint64_t n = 0;
                if (!env_detail::parse_uint(val, val_len, n) || n > kMaxLoanInitBatches) {
                    return env_detail::fail_closed();
                }
                cfg.loan_init = static_cast<uint32_t>(n);
            } else if (env_detail::iequals(key, key_len, "swap_lag") ||
                       env_detail::iequals(key, key_len, "lag")) {
                uint64_t n = 0;
                if (!env_detail::parse_uint(val, val_len, n) || n < kMinSwapLag || n > kMaxSwapLag) {
                    return env_detail::fail_closed();
                }
                cfg.swap_lag = static_cast<uint32_t>(n);
            } else if (env_detail::iequals(key, key_len, "init_experts") ||
                       env_detail::iequals(key, key_len, "init")) {
                uint64_t n = 0;
                if (!env_detail::parse_uint(val, val_len, n) || n > kMaxInitExperts) {
                    return env_detail::fail_closed();
                }
                cfg.init_experts = static_cast<uint32_t>(n);
            } else if (env_detail::iequals(key, key_len, "pool_mib") ||
                       env_detail::iequals(key, key_len, "pool")) {
                uint64_t n = 0;
                if (!env_detail::parse_uint(val, val_len, n) || n > kMaxPoolMib) {
                    return env_detail::fail_closed();
                }
                cfg.pool_mib = static_cast<uint32_t>(n);
            } else if (env_detail::iequals(key, key_len, "strict_init") ||
                       env_detail::iequals(key, key_len, "strict")) {
                bool b = false;
                if (!env_detail::parse_bool(val, val_len, b)) return env_detail::fail_closed();
                cfg.strict_init = b;
            } else if (env_detail::iequals(key, key_len, "digest") ||
                       env_detail::iequals(key, key_len, "trace")) {
                if (!env_detail::parse_digest(val, val_len, cfg.digest)) return env_detail::fail_closed();
                saw_digest = true;
            } else {
                return env_detail::fail_closed();
            }
        }

        if (end == total) break;
        pos = end + 1;
    }

    // Key-only configuration implies gated mode if any option was provided without explicit mode=.
    if (!saw_mode) {
        cfg.mode = Mode::gated;
    }
    if (cfg.mode == Mode::observe && !saw_digest) {
        cfg.digest = DigestLevel::per_epoch;
    }
    if (cfg.mode == Mode::off) {
        cfg.digest = DigestLevel::none;
    }
    cfg.valid = true;
    return cfg;
}

inline Config read_env_config() noexcept {
    char buf[512];
    if (!env_detail::read_env_copy("MOE_TURBO_RESIDENCY_EPOCH", buf, sizeof(buf))) {
        return Config{};
    }
    return parse_config(buf);
}

inline Config active_config() noexcept {
    if (env_detail::test_override_active().load(std::memory_order_acquire)) {
        return env_detail::test_override_value();
    }
    static const Config cached = read_env_config();
    return cached;
}

class ScopedEnvOverride {
public:
    explicit ScopedEnvOverride(const Config& cfg) noexcept
        : prev_active_(env_detail::test_override_active().load(std::memory_order_acquire)),
          prev_value_(env_detail::test_override_value()) {
        env_detail::test_override_value() = cfg;
        env_detail::test_override_active().store(true, std::memory_order_release);
    }

    ~ScopedEnvOverride() noexcept {
        env_detail::test_override_value() = prev_value_;
        env_detail::test_override_active().store(prev_active_, std::memory_order_release);
    }

    ScopedEnvOverride(const ScopedEnvOverride&) = delete;
    ScopedEnvOverride& operator=(const ScopedEnvOverride&) = delete;

private:
    bool prev_active_;
    Config prev_value_;
};

}  // namespace moe_turbo::residency::epoch
