#pragma once

// Host-only policy for the opt-in post-prefill expert residency bootstrap
// candidate (MOE_TURBO_RESIDENCY_BOOTSTRAP, default OFF).
//
// The candidate records only real router expert IDs selected by the current
// prompt's prefill pass, per layer, using a deterministic integer decay. At the
// end of the prompt it reorders the existing asynchronous loan-return entries
// (same selected experts, same slot pointers, same batch count/bytes, same
// epoch publication rules) so experts recently used during the prompt enter
// earlier upload/publish batches. It never changes router logits, picks,
// weights, arithmetic, cache size, VMM mappings, or synchronization.
//
// Default OFF: no tracker is constructed in Engine -> zero hot-path cost.
// Observe mode computes and reports the would-be permutation/digest without
// modifying the loan entries. Malformed configuration fails closed to OFF.
//
// Environment grammar:
//   unset / "" / "0" / "off"            -> disabled
//   "1" / "on" / "order"[,key=val,...]  -> reorder loan entries
//   "observe"[,key=val,...]             -> collect/plan only, no reorder
//   keys: mode=off|observe|order|1|0
//         half_rows=N  (alias window=N, half=N), 1..4096, default 32
//         min_rows=N, 0..65536, default 1
//
// Units and budgets:
//   - one state cell per (layer, expert): 8 bytes (uint32 decayed count +
//     uint32 epoch); 40x256 -> 81,920 B (max 48x256 -> 98,304 B) host RAM;
//   - one integer update per observed prefill routing pick; no GPU memory,
//     no CUDA calls, no background thread, no device synchronization;
//   - half_rows is measured in prefill token rows per layer (one halving of
//     the decayed count every half_rows rows);
//   - counters report rows, picks, distinct experts, entries (experts), and
//     moved entries (entries); bytes are host state bytes only.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::residency::bootstrap {

inline constexpr const char* kEnvName = "MOE_TURBO_RESIDENCY_BOOTSTRAP";
inline constexpr int kMaxLayers = 48;
inline constexpr int kMaxExperts = 256;
inline constexpr int kMaxHalfRows = 4096;
inline constexpr int kMaxMinRows = 65536;
inline constexpr int kDefaultHalfRows = 32;
inline constexpr int kDefaultMinRows = 1;
inline constexpr std::size_t kLoanReturnBatch = 64;
inline constexpr std::size_t kCellBytes = 8;
inline constexpr std::size_t kMaxStateBytes =
    static_cast<std::size_t>(kMaxLayers) * static_cast<std::size_t>(kMaxExperts) * kCellBytes;

enum class Mode : std::uint8_t {
    off = 0,
    observe = 1,
    order = 2,
};

enum class Bypass : std::uint8_t {
    None = 0,
    Disabled,
    InvalidConfig,
    NoPromptData,
    RowsBelowMin,
    AlreadyConsumed,
    EmptyEntries,
    ShapeUnsupported,
    AllZeroScore,
    NoLoanPath,
    Other,
    Count,
};

inline constexpr const char* bypass_name(Bypass why) noexcept {
    switch (why) {
        case Bypass::None: return "none";
        case Bypass::Disabled: return "disabled";
        case Bypass::InvalidConfig: return "invalid-config";
        case Bypass::NoPromptData: return "no-prompt-data";
        case Bypass::RowsBelowMin: return "rows-below-min";
        case Bypass::AlreadyConsumed: return "already-consumed";
        case Bypass::EmptyEntries: return "empty-entries";
        case Bypass::ShapeUnsupported: return "shape-unsupported";
        case Bypass::AllZeroScore: return "all-zero-score";
        case Bypass::NoLoanPath: return "no-loan-path";
        case Bypass::Other: return "other";
        case Bypass::Count: break;
    }
    return "unknown";
}

inline constexpr const char* mode_name(Mode mode) noexcept {
    switch (mode) {
        case Mode::off: return "off";
        case Mode::observe: return "observe";
        case Mode::order: return "order";
    }
    return "off";
}

struct Config {
    Mode mode = Mode::off;
    std::uint32_t half_rows = kDefaultHalfRows;
    std::uint32_t min_rows = kDefaultMinRows;
    bool valid = true;

    constexpr bool enabled() const noexcept { return valid && mode != Mode::off; }
    constexpr bool observe_only() const noexcept { return valid && mode == Mode::observe; }
    constexpr bool ordering() const noexcept { return valid && mode == Mode::order; }
};

namespace detail {

inline constexpr bool ascii_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline void trim(const char*& s, std::size_t& n) noexcept {
    while (n > 0 && ascii_space(s[0])) {
        ++s;
        --n;
    }
    while (n > 0 && ascii_space(s[n - 1])) --n;
}

inline bool ieq(const char* a, std::size_t n, const char* literal) noexcept {
    std::size_t i = 0;
    for (; i < n && literal[i] != '\0'; ++i) {
        char ca = a[i];
        char cb = literal[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return i == n && literal[i] == '\0';
}

inline bool parse_u64(const char* s, std::size_t n, std::uint64_t& out) noexcept {
    if (n == 0) return false;
    std::uint64_t v = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const char c = s[i];
        if (c < '0' || c > '9') return false;
        const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
        if (v > (UINT64_MAX - d) / 10u) return false;
        v = v * 10u + d;
    }
    out = v;
    return true;
}

inline bool parse_mode_token(const char* s, std::size_t n, Mode& out) noexcept {
    if (ieq(s, n, "0") || ieq(s, n, "off")) {
        out = Mode::off;
        return true;
    }
    if (ieq(s, n, "1") || ieq(s, n, "on") || ieq(s, n, "order")) {
        out = Mode::order;
        return true;
    }
    if (ieq(s, n, "observe") || ieq(s, n, "obs")) {
        out = Mode::observe;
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

}  // namespace detail

/// Strict fail-closed parser; invalid input yields valid=false, mode=off.
inline Config parse_config(const char* raw) noexcept {
    Config cfg{};
    if (raw == nullptr) return cfg;

    const char* s = raw;
    std::size_t total = std::strlen(raw);
    detail::trim(s, total);
    if (total == 0) return cfg;

    bool saw_mode = false;
    bool saw_key = false;
    std::size_t pos = 0;
    while (pos <= total) {
        std::size_t end = pos;
        while (end < total && s[end] != ',') ++end;
        const char* tok = s + pos;
        std::size_t tok_len = end - pos;
        detail::trim(tok, tok_len);
        if (tok_len == 0) return detail::fail_closed();

        const char* eq = nullptr;
        for (std::size_t i = 0; i < tok_len; ++i) {
            if (tok[i] == '=') {
                eq = tok + i;
                break;
            }
        }
        if (eq == nullptr) {
            if (pos != 0 || saw_mode) return detail::fail_closed();
            if (!detail::parse_mode_token(tok, tok_len, cfg.mode)) return detail::fail_closed();
            saw_mode = true;
        } else {
            const char* key = tok;
            std::size_t key_len = static_cast<std::size_t>(eq - tok);
            const char* val = eq + 1;
            std::size_t val_len = tok_len - key_len - 1;
            detail::trim(key, key_len);
            detail::trim(val, val_len);
            if (key_len == 0 || val_len == 0) return detail::fail_closed();
            saw_key = true;
            if (detail::ieq(key, key_len, "mode")) {
                if (saw_mode || !detail::parse_mode_token(val, val_len, cfg.mode)) return detail::fail_closed();
                saw_mode = true;
            } else if (detail::ieq(key, key_len, "half_rows") || detail::ieq(key, key_len, "window") ||
                       detail::ieq(key, key_len, "half")) {
                std::uint64_t v = 0;
                if (!detail::parse_u64(val, val_len, v) || v < 1 || v > kMaxHalfRows)
                    return detail::fail_closed();
                cfg.half_rows = static_cast<std::uint32_t>(v);
            } else if (detail::ieq(key, key_len, "min_rows")) {
                std::uint64_t v = 0;
                if (!detail::parse_u64(val, val_len, v) || v > kMaxMinRows)
                    return detail::fail_closed();
                cfg.min_rows = static_cast<std::uint32_t>(v);
            } else {
                return detail::fail_closed();
            }
        }
        if (end == total) break;
        pos = end + 1;
    }
    if (!saw_mode && saw_key) cfg.mode = Mode::order;
    cfg.valid = true;
    return cfg;
}

inline Config read_env_config() noexcept {
    char buf[512];
    if (!detail::read_env_copy(kEnvName, buf, sizeof(buf))) return Config{};
    return parse_config(buf);
}

namespace detail {

inline std::atomic<bool>& test_override_active() noexcept {
    static std::atomic<bool> active{false};
    return active;
}

inline Config& test_override_value() noexcept {
    static Config cfg{};
    return cfg;
}

}  // namespace detail

inline Config active_config() noexcept {
    if (detail::test_override_active().load(std::memory_order_acquire)) {
        return detail::test_override_value();
    }
    static const Config cached = read_env_config();
    return cached;
}

class ScopedConfigOverride {
public:
    explicit ScopedConfigOverride(const Config& cfg) noexcept
        : prev_active_(detail::test_override_active().load(std::memory_order_acquire)),
          prev_value_(detail::test_override_value()) {
        detail::test_override_value() = cfg;
        detail::test_override_active().store(true, std::memory_order_release);
    }

    ~ScopedConfigOverride() noexcept {
        detail::test_override_value() = prev_value_;
        detail::test_override_active().store(prev_active_, std::memory_order_release);
    }

    ScopedConfigOverride(const ScopedConfigOverride&) = delete;
    ScopedConfigOverride& operator=(const ScopedConfigOverride&) = delete;

private:
    bool prev_active_;
    Config prev_value_;
};

}  // namespace moe_turbo::residency::bootstrap
