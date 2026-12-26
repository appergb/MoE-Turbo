#pragma once

#include "adapters/env_config.hpp"
#include "adapters/telemetry.hpp"
#include "domain/ports.hpp"
#include "policy/gate.hpp"

#include <cstdio>

namespace moe_turbo::experts::gr_bell_bridge {

class Runtime {
public:
    Runtime(const ConfigSource& cfg_src, TelemetrySink& telemetry) noexcept
        : cfg_(cfg_src.load()), telemetry_(telemetry) {}

    const Config& config() const noexcept { return cfg_; }
    bool enabled() const noexcept { return cfg_.enabled(); }
    bool trace_enabled() const noexcept { return cfg_.trace; }
    bool allows_wide() const noexcept { return cfg_.allows_wide(); }
    bool wants_async_side() const noexcept { return cfg_.wants_async_side(); }

    BypassReason plan_bridge(const BridgeGateInput& in, BridgePlan& out) noexcept {
        const BypassReason why = evaluate_bridge_gate(cfg_, in, out);
        if (why != BypassReason::None && cfg_.enabled()) {
            telemetry_.record_bypass(why);
        }
        return why;
    }

    void note_launched(const BridgePlan& dispatched) noexcept {
        if (cfg_.enabled() && dispatched.valid()) telemetry_.record_hit(dispatched);
    }

    void note_down_launch_failed() noexcept {
        if (cfg_.enabled()) telemetry_.record_bypass(BypassReason::DownLaunchFailed);
    }

    void note_bridge_launch_failed() noexcept {
        if (cfg_.enabled()) telemetry_.record_bypass(BypassReason::BridgeLaunchFailed);
    }

    TelemetrySnapshot snapshot() const noexcept { return telemetry_.snapshot(); }

    void report_to_stderr(bool has_dev,
                          uint64_t dev_execs,
                          uint64_t dev_short_rings,
                          uint64_t dev_wide_rings,
                          uint64_t dev_empty,
                          uint64_t dev_aborts,
                          uint64_t dev_groups,
                          uint64_t dev_xq_execs,
                          uint64_t dev_side_shgate_execs) const noexcept {
        format_report_line(stderr, cfg_, telemetry_.snapshot(), has_dev,
                           dev_execs, dev_short_rings, dev_wide_rings, dev_empty,
                           dev_aborts, dev_groups, dev_xq_execs, dev_side_shgate_execs);
    }

private:
    Config cfg_;
    TelemetrySink& telemetry_;
};

inline Runtime& process_runtime() noexcept {
    static EnvConfigSource env_cfg{};
    static AtomicTelemetrySink telemetry{};
    static Runtime rt{env_cfg, telemetry};
    return rt;
}

}  // namespace moe_turbo::experts::gr_bell_bridge
