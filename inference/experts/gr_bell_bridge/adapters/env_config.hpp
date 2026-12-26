#pragma once

#include "../domain/ports.hpp"

#include <cctype>
#include <cstdlib>
#include <string>

namespace moe_turbo::experts::gr_bell_bridge {

inline Mode parse_mode_string(const char* raw) noexcept {
    if (raw == nullptr || *raw == '\0') return Mode::Off;
    std::string s;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(raw); *p != '\0'; ++p) {
        if (!std::isspace(*p)) s.push_back(static_cast<char>(std::tolower(*p)));
    }
    if (s.empty() || s == "0" || s == "off" || s == "false" || s == "none") return Mode::Off;
    if (s == "short") return Mode::ShortRows;
    if (s == "1" || s == "on" || s == "true" || s == "fused") return Mode::Fused;
    if (s == "2" || s == "fused_async" || s == "async") return Mode::FusedAsync;
    return Mode::Off;
}

inline bool parse_trace_string(const char* raw) noexcept {
    if (raw == nullptr || *raw == '\0') return false;
    std::string s;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(raw); *p != '\0'; ++p) {
        if (!std::isspace(*p)) s.push_back(static_cast<char>(std::tolower(*p)));
    }
    return s == "1" || s == "true" || s == "on" || s == "yes";
}

class EnvConfigSource final : public ConfigSource {
public:
    Config load() const noexcept override {
        Config cfg{};
        cfg.mode = parse_mode_string(std::getenv("MOE_TURBO_GR_BELL_BRIDGE"));
        cfg.trace = parse_trace_string(std::getenv("MOE_TURBO_GR_BELL_BRIDGE_TRACE"));
        return cfg;
    }
};

}  // namespace moe_turbo::experts::gr_bell_bridge
