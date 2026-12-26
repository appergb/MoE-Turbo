#pragma once

// Single Composition Root for the front_l2_warm vertical slice.
// Wires ConfigSource + TelemetrySink via Dependency Inversion.
// Default-OFF path performs a single cached bool load with zero allocations,
// zero CUDA queries, and zero extra launches.

#include "adapters/env_config.hpp"
#include "adapters/telemetry.hpp"
#include "domain/ports.hpp"
#include "policy/planner.hpp"

#include <cstdio>

namespace moe_turbo::speculation::front_l2_warm {

class Runtime {
public:
    Runtime(const IConfigSource& config_source, ITelemetrySink& telemetry) noexcept
        : cfg_(config_source.load()), telemetry_(telemetry) {}

    const Config& config() const noexcept { return cfg_; }
    bool enabled() const noexcept { return cfg_.enabled(); }
    bool trace_enabled() const noexcept { return cfg_.enabled() && cfg_.trace; }
    WarmMode mode() const noexcept { return cfg_.mode; }
    int grid_blocks() const noexcept { return cfg_.grid_blocks; }
    int budget_mib() const noexcept { return cfg_.budget_mib; }

    BypassReason build_plan(const PlanInputs& in, WarmPlan& out) noexcept {
        if (!cfg_.enabled()) {
            out.clear();
            return BypassReason::Disabled;
        }
        const BypassReason why = build_warm_plan(cfg_, in, out);
        if (why != BypassReason::None) telemetry_.note_fallback(why);
        return why;
    }

    void note_scheduled(const WarmPlan& plan, bool dual_bell) noexcept {
        if (!cfg_.enabled()) return;
        telemetry_.note_scheduled(plan, dual_bell);
    }

    void note_fallback(BypassReason reason) noexcept {
        if (!cfg_.enabled()) return;
        telemetry_.note_fallback(reason);
    }

    TelemetrySnapshot snapshot() const noexcept { return telemetry_.snapshot(); }
    void reset_telemetry() noexcept { telemetry_.reset(); }

    void report_to_file(std::FILE* stream, bool dev_ok, const DeviceCounters& dev) const noexcept {
        if (!cfg_.enabled() || stream == nullptr) return;
        char line[1280];
        render_report(line, sizeof(line), cfg_, telemetry_.snapshot(), dev_ok, dev);
        if (line[0] != '\0') std::fputs(line, stream);
    }

private:
    Config cfg_{};
    ITelemetrySink& telemetry_;
};

/// Process-wide Composition Root (cached once from environment; default OFF).
inline Runtime& process_runtime() noexcept {
    static EnvConfigSource env_src{};
    static AtomicTelemetrySink sink{};
    static Runtime rt{env_src, sink};
    return rt;
}

}  // namespace moe_turbo::speculation::front_l2_warm
