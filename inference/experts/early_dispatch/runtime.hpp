#pragma once

// Single Composition Root for the early-dispatch vertical slice.
// Wires ConfigSource + TelemetrySink + PolicyGate with dependency inversion so
// production callers get a cached zero-overhead singleton while offline tests
// inject mock ports without mutating process environment or global state.

#include "adapters/env_config.hpp"
#include "adapters/telemetry.hpp"
#include "domain/ports.hpp"
#include "domain/types.hpp"
#include "policy/gate.hpp"

#include <cstdio>

namespace moe_turbo::experts::early_dispatch {

class EarlyDispatchRuntime {
public:
    EarlyDispatchRuntime(const ConfigSource& cfg_src, TelemetrySink& telemetry) noexcept
        : cfg_(cfg_src.load()), telemetry_(telemetry) {}

    const PolicyConfig& config() const noexcept { return cfg_; }
    bool enabled() const noexcept { return cfg_.enabled(); }
    bool uses_pre_bell() const noexcept { return cfg_.uses_pre_bell(); }
    bool defers_shgate() const noexcept { return cfg_.defers_shgate(); }
    bool uses_vec4_return() const noexcept { return cfg_.uses_vec4_return(); }
    bool trace_enabled() const noexcept { return cfg_.trace; }

    BypassReason plan_pre_bell(const PreBellGateInput& in, PreBellPlan& out) noexcept {
        const BypassReason why = evaluate_pre_bell(cfg_, in, out);
        if (why == BypassReason::None) {
            telemetry_.note_pre_bell_hit(out);
        } else {
            telemetry_.note_pre_bell_fallback(why);
        }
        return why;
    }

    void note_pre_bell_launch_failed() noexcept {
        telemetry_.note_pre_bell_fallback(BypassReason::LaunchFailed);
    }

    BypassReason plan_return(const ReturnGateInput& in, ReturnPlan& out) noexcept {
        const BypassReason why = evaluate_return(cfg_, in, out);
        if (why == BypassReason::None) {
            telemetry_.note_return_hit(out.elements);
        } else {
            telemetry_.note_return_fallback(why);
        }
        return why;
    }

    void note_return_launch_failed() noexcept {
        telemetry_.note_return_fallback(BypassReason::LaunchFailed);
    }

    TelemetrySnapshot snapshot() const noexcept { return telemetry_.snapshot(); }
    void reset_telemetry() noexcept { telemetry_.reset(); }

    void report_to_stderr(bool device_ok,
                          std::uint64_t dev_bell_execs, std::uint64_t dev_bell_rings,
                          std::uint64_t dev_bell_empty, std::uint64_t dev_bell_aborts,
                          std::uint64_t dev_bell_groups, std::uint64_t dev_return_execs,
                          std::uint64_t dev_return_bytes) const noexcept {
        if (!cfg_.enabled()) return;
        TelemetrySnapshot s = telemetry_.snapshot();
        s.device_counters_ok = device_ok;
        s.device_bell_execs = dev_bell_execs;
        s.device_bell_rings = dev_bell_rings;
        s.device_bell_empty = dev_bell_empty;
        s.device_bell_aborts = dev_bell_aborts;
        s.device_bell_groups = dev_bell_groups;
        s.device_return_execs = dev_return_execs;
        s.device_return_bytes = dev_return_bytes;
        char line[1024];
        render_telemetry_line(line, sizeof(line), cfg_, s);
        if (line[0] != '\0') std::fputs(line, stderr);
    }

private:
    PolicyConfig cfg_;
    TelemetrySink& telemetry_;
};

/// Process-wide Composition Root singleton (initialized once from environment).
inline EarlyDispatchRuntime& process_runtime() noexcept {
    static const EnvConfigAdapter kEnvConfig{};
    static AtomicTelemetryAdapter g_telemetry{};
    static EarlyDispatchRuntime g_runtime{kEnvConfig, g_telemetry};
    return g_runtime;
}

}  // namespace moe_turbo::experts::early_dispatch
