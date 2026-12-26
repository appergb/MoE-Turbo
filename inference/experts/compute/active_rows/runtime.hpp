#pragma once

// Single Composition Root for the active_rows vertical slice.
// Wires ConfigSource (EnvConfigAdapter) + TelemetrySink (AtomicTelemetryAdapter)
// + pure eligibility gate, plus test-only override hooks.

#include "adapters/env_config.hpp"
#include "adapters/telemetry.hpp"
#include "domain/ports.hpp"
#include "domain/types.hpp"
#include "policy/gate.hpp"

#include <atomic>
#include <cstdio>

namespace moe_turbo::experts::compute::active_rows {

class ActiveRowsRuntime {
public:
    ActiveRowsRuntime(const ConfigSource& cfg_source, TelemetrySink& sink) noexcept
        : env_config_(cfg_source.load()), sink_(sink) {}

    /// Effective config honoring any test/benchmark override (-1 = follow env).
    PolicyConfig effective_config() const noexcept {
        const int ov = mode_override_.load(std::memory_order_relaxed);
        const int tr = trace_override_.load(std::memory_order_relaxed);
        PolicyConfig cfg = env_config_;
        if (ov >= 0 && ov <= static_cast<int>(Mode::CompactWide)) {
            cfg.mode = static_cast<Mode>(ov);
        }
        if (tr >= 0) {
            cfg.trace = (tr != 0);
        }
        return cfg;
    }

    bool env_enabled() const noexcept { return env_config_.enabled(); }

    bool active() const noexcept { return effective_config().enabled(); }

    bool trace_enabled() const noexcept { return effective_config().trace; }

    /// Test/benchmark override: -1 = follow env, 0..3 = force Mode::Off..CompactWide.
    void set_mode_override(int mode) noexcept {
        if (mode < 0) {
            mode_override_.store(-1, std::memory_order_relaxed);
        } else if (mode <= static_cast<int>(Mode::CompactWide)) {
            mode_override_.store(mode, std::memory_order_relaxed);
        }
    }

    /// Test/benchmark trace override: -1 = follow env, 0 = off, 1 = on.
    void set_trace_override(int mode) noexcept {
        trace_override_.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
    }

    BypassReason plan_dispatch(const DispatchInput& in, LaunchPlan& out) noexcept {
        const PolicyConfig cfg = effective_config();
        const BypassReason reason = evaluate_dispatch(cfg, in, out);
        if (reason == BypassReason::None) {
            sink_.note_hit(in.n_tok, out);
        } else if (reason != BypassReason::Disabled) {
            sink_.note_fallback(reason);
        }
        return reason;
    }

    void note_launch_failed() noexcept { sink_.note_fallback(BypassReason::LaunchFailed); }

    TelemetrySnapshot snapshot() const noexcept { return sink_.snapshot(); }

    void reset_telemetry() noexcept { sink_.reset(); }

    void report_to_stderr(bool dev_ok, const DeviceCounters& dev) const noexcept {
        const PolicyConfig cfg = effective_config();
        if (!cfg.enabled()) return;
        TelemetrySnapshot s = sink_.snapshot();
        s.device_counters_ok = dev_ok;
        s.device = dev;
        char line[1024];
        render_telemetry_line(line, sizeof(line), cfg, s);
        std::fputs(line, stderr);
    }

private:
    PolicyConfig env_config_{};
    TelemetrySink& sink_;
    std::atomic<int> mode_override_{-1};
    std::atomic<int> trace_override_{-1};
};

inline ActiveRowsRuntime& process_runtime() noexcept {
    static EnvConfigAdapter env_adapter{};
    static AtomicTelemetryAdapter telemetry_adapter{};
    static ActiveRowsRuntime rt(env_adapter, telemetry_adapter);
    return rt;
}

}  // namespace moe_turbo::experts::compute::active_rows
