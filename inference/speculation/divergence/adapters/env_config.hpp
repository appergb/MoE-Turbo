#pragma once

#include "inference/speculation/divergence/domain/ports.hpp"
#include "inference/speculation/divergence/domain/types.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

namespace moe_turbo::speculation::divergence {

class EnvConfigSource final : public IConfigSource {
public:
    std::optional<std::string> get(const char* name) const override {
        const char* v = std::getenv(name);
        if (!v || !*v) return std::nullopt;
        return std::string(v);
    }
};

namespace detail {

inline std::string_view trim_sv(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

inline bool parse_bool_sv(std::string_view v, bool fallback) noexcept {
    v = trim_sv(v);
    if (v == "1" || v == "true" || v == "on" || v == "yes") return true;
    if (v == "0" || v == "false" || v == "off" || v == "no") return false;
    return fallback;
}

inline int64_t parse_i64_sv(std::string_view v, int64_t fallback) noexcept {
    v = trim_sv(v);
    if (v.empty()) return fallback;
    std::string tmp(v);
    char* end = nullptr;
    const long long parsed = std::strtoll(tmp.c_str(), &end, 10);
    if (!end || *end != '\0') return fallback;
    return static_cast<int64_t>(parsed);
}

inline Q80MmaMode parse_q80_mma_sv(std::string_view v) noexcept {
    v = trim_sv(v);
    if (v == "mma" || v == "1") return Q80MmaMode::Mma;
    if (v == "native" || v == "dp4a") return Q80MmaMode::Native;
    return Q80MmaMode::Off;
}

}  // namespace detail

// Parses MOE_TURBO_BRANCH_DIVERGE:
//   conv_fma_sym=1|0
//   q80_mma=off|mma|native
//   capture=<path.jsonl>
//   pos_min=<int64>
//   pos_max=<int64>
//   max_rounds=<1..256>
//   max_layers=<1..128>
//   main_only=1|0
inline DivergeConfig parse_diverge_config(std::string_view spec) {
    DivergeConfig cfg{};
    spec = detail::trim_sv(spec);
    if (spec.empty() || spec == "0" || spec == "off") return cfg;

    size_t pos = 0;
    while (pos < spec.size()) {
        size_t comma = spec.find(',', pos);
        if (comma == std::string_view::npos) comma = spec.size();
        const std::string_view item = detail::trim_sv(spec.substr(pos, comma - pos));
        pos = comma + 1;
        if (item.empty()) continue;

        const size_t eq = item.find('=');
        if (eq == std::string_view::npos) {
            if (item == "conv_fma_sym") cfg.conv_fma_sym = true;
            else if (item == "main_only") cfg.main_only = true;
            continue;
        }
        const std::string_view key = detail::trim_sv(item.substr(0, eq));
        const std::string_view val = detail::trim_sv(item.substr(eq + 1));

        if (key == "conv_fma_sym") {
            cfg.conv_fma_sym = detail::parse_bool_sv(val, cfg.conv_fma_sym);
        } else if (key == "q80_mma") {
            cfg.q80_mma = detail::parse_q80_mma_sv(val);
        } else if (key == "capture") {
            cfg.capture_path = std::string(val);
        } else if (key == "pos_min") {
            cfg.pos_min = std::max<int64_t>(0, detail::parse_i64_sv(val, cfg.pos_min));
        } else if (key == "pos_max") {
            const int64_t parsed = detail::parse_i64_sv(val, cfg.pos_max);
            if (parsed > 0) cfg.pos_max = parsed;
        } else if (key == "max_rounds") {
            const int64_t parsed = detail::parse_i64_sv(val, cfg.max_rounds);
            cfg.max_rounds = static_cast<int>(std::clamp<int64_t>(parsed, 1, kHardMaxRounds));
        } else if (key == "max_layers") {
            const int64_t parsed = detail::parse_i64_sv(val, cfg.max_layers);
            cfg.max_layers = static_cast<int>(std::clamp<int64_t>(parsed, 1, 128));
        } else if (key == "main_only") {
            cfg.main_only = detail::parse_bool_sv(val, cfg.main_only);
        }
    }
    return cfg;
}

inline DivergeConfig load_diverge_config(const IConfigSource& source) {
    const auto raw = source.get("MOE_TURBO_BRANCH_DIVERGE");
    if (!raw.has_value()) return DivergeConfig{};
    return parse_diverge_config(*raw);
}

}  // namespace moe_turbo::speculation::divergence
