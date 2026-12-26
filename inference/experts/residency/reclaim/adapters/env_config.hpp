#pragma once

// Fail-closed environment configuration adapter for MOE_TURBO_RESIDENCY_RECLAIM.
// MSVC _dupenv_s safe; pure C++17; zero platform macros leaking into domain logic.

#include "../domain/types.hpp"

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>

namespace moe_turbo::residency::reclaim {

inline constexpr const char* kEnvVar = "MOE_TURBO_RESIDENCY_RECLAIM";

namespace detail {

inline std::string read_env_string(const char* name) {
    if (name == nullptr || *name == '\0') return {};
#if defined(_MSC_VER)
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return {};
    std::string out(buf);
    std::free(buf);
    return out;
#else
    const char* v = std::getenv(name);
    return v != nullptr ? std::string(v) : std::string{};
#endif
}

inline std::string trim_lower(const std::string& s) {
    std::size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a])) != 0) ++a;
    std::size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1])) != 0) --b;
    std::string out;
    out.reserve(b - a);
    for (std::size_t i = a; i < b; ++i) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
    }
    return out;
}

inline bool parse_bool_val(const std::string& v, bool& out) noexcept {
    if (v == "1" || v == "true" || v == "on" || v == "yes") {
        out = true;
        return true;
    }
    if (v == "0" || v == "false" || v == "off" || v == "no") {
        out = false;
        return true;
    }
    return false;
}

inline bool parse_feature_name(const std::string& k, Feature& f) noexcept {
    if (k == "snap" || k == "snap_elide") {
        f = kSnapElide;
        return true;
    }
    if (k == "score" || k == "score_split") {
        f = kScoreSplit;
        return true;
    }
    if (k == "dense_tc" || k == "densetc") {
        f = kDenseTcPrompt;
        return true;
    }
    if (k == "xq_q8" || k == "xqq8") {
        f = kXqQ8Split;
        return true;
    }
    if (k == "qsa_select" || k == "qsa") {
        f = kQsaSelectPrompt;
        return true;
    }
    if (k == "stage_zero" || k == "stage") {
        f = kStageZeroFloor;
        return true;
    }
    if (k == "pool_slack" || k == "slack") {
        f = kPoolSlack;
        return true;
    }
    return false;
}

}  // namespace detail

/// Strictly parses `MOE_TURBO_RESIDENCY_RECLAIM`.
///
/// Supported forms:
/// - unset / "" / "0" / "off" / "false"        -> Mode::Off (default)
/// - "audit"                                   -> Mode::Audit (dry-run ledger, trace=true)
/// - "1" / "on" / "workspace"                  -> Mode::Workspace (pure workspace reclaim, pool_slack=0)
/// - "full"                                    -> Mode::Full (workspace + pool_slack)
/// - Comma-separated overrides after a mode or standalone feature keys:
///     e.g. "workspace,trace=1" / "full,snap=0,trace=1" / "score=1,snap=1"
///
/// Any unknown token, empty comma item, or invalid boolean value fails closed to Mode::Off with `parse_error=true`.
inline Config parse_config(const char* raw) {
    Config cfg{};
    if (raw == nullptr || *raw == '\0') return cfg;
    const std::string all = detail::trim_lower(std::string(raw));
    if (all.empty() || all == "0" || all == "off" || all == "false" || all == "no") return cfg;

    auto fail_closed = []() noexcept -> Config {
        Config bad{};
        bad.mode = Mode::Off;
        bad.features = kNone;
        bad.trace = false;
        bad.parse_error = true;
        return bad;
    };

    bool saw_mode = false;
    bool saw_feature = false;
    bool saw_trace = false;
    std::uint32_t enabled_bits = kNone;
    std::uint32_t disabled_bits = kNone;

    std::size_t pos = 0;
    while (pos <= all.size()) {
        const std::size_t comma = all.find(',', pos);
        const std::size_t end = (comma == std::string::npos) ? all.size() : comma;
        const std::string tok = detail::trim_lower(all.substr(pos, end - pos));
        if (tok.empty()) return fail_closed();

        const std::size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            if (tok == "0" || tok == "off" || tok == "false" || tok == "no") {
                if (saw_mode || saw_feature) return fail_closed();
                cfg.mode = Mode::Off;
                cfg.features = kNone;
                saw_mode = true;
            } else if (tok == "audit") {
                if (saw_mode) return fail_closed();
                cfg.mode = Mode::Audit;
                cfg.features = kFullMask;
                if (!saw_trace) cfg.trace = true;
                saw_mode = true;
            } else if (tok == "1" || tok == "on" || tok == "true" || tok == "workspace") {
                if (saw_mode) return fail_closed();
                cfg.mode = Mode::Workspace;
                cfg.features = kWorkspaceMask;
                saw_mode = true;
            } else if (tok == "full") {
                if (saw_mode) return fail_closed();
                cfg.mode = Mode::Full;
                cfg.features = kFullMask;
                saw_mode = true;
            } else {
                Feature f = kNone;
                if (!detail::parse_feature_name(tok, f)) return fail_closed();
                enabled_bits |= static_cast<std::uint32_t>(f);
                saw_feature = true;
            }
        } else {
            const std::string key = detail::trim_lower(tok.substr(0, eq));
            const std::string val = detail::trim_lower(tok.substr(eq + 1));
            if (key.empty() || val.empty()) return fail_closed();
            if (key == "mode") {
                if (saw_mode) return fail_closed();
                if (val == "off" || val == "0") {
                    cfg.mode = Mode::Off;
                    cfg.features = kNone;
                } else if (val == "audit") {
                    cfg.mode = Mode::Audit;
                    cfg.features = kFullMask;
                    if (!saw_trace) cfg.trace = true;
                } else if (val == "workspace" || val == "1" || val == "on") {
                    cfg.mode = Mode::Workspace;
                    cfg.features = kWorkspaceMask;
                } else if (val == "full") {
                    cfg.mode = Mode::Full;
                    cfg.features = kFullMask;
                } else {
                    return fail_closed();
                }
                saw_mode = true;
            } else if (key == "trace") {
                bool b = false;
                if (!detail::parse_bool_val(val, b)) return fail_closed();
                cfg.trace = b;
                saw_trace = true;
            } else {
                Feature f = kNone;
                bool b = false;
                if (!detail::parse_feature_name(key, f) || !detail::parse_bool_val(val, b)) return fail_closed();
                const std::uint32_t bit = static_cast<std::uint32_t>(f);
                if (b) {
                    enabled_bits |= bit;
                    disabled_bits &= ~bit;
                } else {
                    disabled_bits |= bit;
                    enabled_bits &= ~bit;
                }
                saw_feature = true;
            }
        }

        if (comma == std::string::npos) break;
        pos = comma + 1;
    }

    if (!saw_mode) {
        if (enabled_bits == kNone) {
            if (saw_trace && cfg.trace && disabled_bits == kNone) {
                cfg.mode = Mode::Audit;
                cfg.features = kFullMask;
                return cfg;
            }
            return cfg;
        }
        cfg.mode = ((enabled_bits & static_cast<std::uint32_t>(kPoolSlack)) != 0u) ? Mode::Full : Mode::Workspace;
        cfg.features = enabled_bits;
    } else if (cfg.mode == Mode::Off) {
        if (saw_feature) return fail_closed();
        cfg.features = kNone;
        return cfg;
    } else {
        cfg.features = (cfg.features | enabled_bits) & ~disabled_bits;
        if (cfg.mode != Mode::Audit) {
            if (cfg.features == kNone) {
                cfg.mode = Mode::Off;
                return cfg;
            }
            if ((cfg.features & static_cast<std::uint32_t>(kPoolSlack)) != 0u) {
                cfg.mode = Mode::Full;
            } else {
                cfg.mode = Mode::Workspace;
            }
        }
    }
    return cfg;
}

inline Config read_env_config() {
    const std::string val = detail::read_env_string(kEnvVar);
    return parse_config(val.c_str());
}

/// Process-scoped active configuration accessor (default OFF unless explicitly configured).
inline Config active_config() { return read_env_config(); }

}  // namespace moe_turbo::residency::reclaim
