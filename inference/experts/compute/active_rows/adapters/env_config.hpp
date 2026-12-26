#pragma once

// Environment configuration adapter implementing ConfigSource.
// Default is strictly OFF; unknown tokens fail closed to Mode::Off.

#include "../domain/ports.hpp"

#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::experts::compute::active_rows {

inline constexpr const char* kModeEnvName = "MOE_TURBO_ACTIVE_ROWS";
inline constexpr const char* kTraceEnvName = "MOE_TURBO_ACTIVE_ROWS_TRACE";

/// Strict allowlist parser for MOE_TURBO_ACTIVE_ROWS.
inline Mode parse_mode(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0') return Mode::Off;
    if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "off") == 0) return Mode::Off;
    if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "compact") == 0) return Mode::Compact;
    if (std::strcmp(raw, "static") == 0) return Mode::Static;
    if (std::strcmp(raw, "compact_wide") == 0) return Mode::CompactWide;
    return Mode::Off;
}

/// Strict "1" parser for MOE_TURBO_ACTIVE_ROWS_TRACE.
inline constexpr bool parse_trace(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

class EnvConfigAdapter final : public ConfigSource {
public:
    PolicyConfig load() const noexcept override {
        PolicyConfig cfg{};
        cfg.mode = read_mode_env(kModeEnvName);
        cfg.trace = read_trace_env(kTraceEnvName);
        return cfg;
    }

private:
    static Mode read_mode_env(const char* name) noexcept {
#if defined(_MSC_VER)
        char* raw = nullptr;
        std::size_t len = 0;
        if (_dupenv_s(&raw, &len, name) != 0 || raw == nullptr) return Mode::Off;
        const Mode m = parse_mode(raw);
        std::free(raw);
        return m;
#else
        return parse_mode(std::getenv(name));
#endif
    }

    static bool read_trace_env(const char* name) noexcept {
#if defined(_MSC_VER)
        char* raw = nullptr;
        std::size_t len = 0;
        if (_dupenv_s(&raw, &len, name) != 0 || raw == nullptr) return false;
        const bool t = parse_trace(raw);
        std::free(raw);
        return t;
#else
        return parse_trace(std::getenv(name));
#endif
    }
};

}  // namespace moe_turbo::experts::compute::active_rows
