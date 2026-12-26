#pragma once

// Strict allowlist environment config adapter for front_l2_warm (default OFF).
//
// Switches:
//   MOE_TURBO_FRONT_L2_WARM         = off|0|sector32|sector32_qkv|bind128|bind256|full16|prefetch (default: off)
//   MOE_TURBO_FRONT_L2_GRID         = 4|8|12|16|24|32 (default: 16)
//   MOE_TURBO_FRONT_L2_BUDGET_MIB   = 1..32 (default: 28)
//   MOE_TURBO_FRONT_L2_WO           = 0|1 (default: 0; opt-in QSA B.wo tail fill)
//   MOE_TURBO_FRONT_L2_TRACE        = 0|1 (default: 0; device-side counters)

#include "../domain/ports.hpp"
#include "../policy/planner.hpp"

#include <cstdlib>
#include <cstring>

namespace moe_turbo::speculation::front_l2_warm {

inline constexpr const char* kModeEnv = "MOE_TURBO_FRONT_L2_WARM";
inline constexpr const char* kGridEnv = "MOE_TURBO_FRONT_L2_GRID";
inline constexpr const char* kBudgetEnv = "MOE_TURBO_FRONT_L2_BUDGET_MIB";
inline constexpr const char* kWoEnv = "MOE_TURBO_FRONT_L2_WO";
inline constexpr const char* kTraceEnv = "MOE_TURBO_FRONT_L2_TRACE";

inline WarmMode parse_mode(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0') return WarmMode::Off;
    if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "off") == 0) return WarmMode::Off;
    if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "sector32") == 0) return WarmMode::Sector32;
    if (std::strcmp(raw, "sector32_qkv") == 0) return WarmMode::Sector32QkvOnly;
    if (std::strcmp(raw, "bind128") == 0) return WarmMode::Bind128;
    if (std::strcmp(raw, "bind256") == 0) return WarmMode::Bind256;
    if (std::strcmp(raw, "full16") == 0) return WarmMode::Full16;
    if (std::strcmp(raw, "prefetch") == 0) return WarmMode::Prefetch;
    return WarmMode::Off;
}

inline int parse_strict_int(const char* raw, int lo, int hi, int fallback) noexcept {
    if (raw == nullptr || raw[0] == '\0') return fallback;
    int v = 0;
    for (const char* p = raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return fallback;
        v = v * 10 + (*p - '0');
        if (v > hi) return fallback;
    }
    return (v >= lo && v <= hi) ? v : fallback;
}

inline int parse_grid_blocks(const char* raw) noexcept {
    const int parsed = parse_strict_int(raw, kMinGridBlocks, kMaxGridBlocks, kDefaultGridBlocks);
    return valid_grid_blocks(parsed) ? parsed : kDefaultGridBlocks;
}

inline int parse_budget_mib(const char* raw) noexcept {
    return parse_strict_int(raw, kMinBudgetMiB, kMaxBudgetMiB, kDefaultBudgetMiB);
}

inline constexpr bool parse_bool_strict(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

inline Config parse_config_strings(const char* mode_raw, const char* grid_raw, const char* budget_raw,
                                   const char* wo_raw, const char* trace_raw) noexcept {
    Config cfg{};
    cfg.mode = parse_mode(mode_raw);
    cfg.grid_blocks = parse_grid_blocks(grid_raw);
    cfg.budget_mib = parse_budget_mib(budget_raw);
    cfg.include_wo_tail = parse_bool_strict(wo_raw);
    cfg.trace = parse_bool_strict(trace_raw);
    return cfg;
}

class EnvConfigSource final : public IConfigSource {
public:
    Config load() const noexcept override {
        return parse_config_strings(std::getenv(kModeEnv), std::getenv(kGridEnv), std::getenv(kBudgetEnv),
                                    std::getenv(kWoEnv), std::getenv(kTraceEnv));
    }
};

class FixedConfigSource final : public IConfigSource {
public:
    explicit FixedConfigSource(Config cfg) noexcept : cfg_(cfg) {}
    Config load() const noexcept override { return cfg_; }

private:
    Config cfg_;
};

}  // namespace moe_turbo::speculation::front_l2_warm
