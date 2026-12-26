#pragma once

// Clean Architecture Ports (abstract boundaries) for the early-dispatch slice.
// High-level policy/runtime logic depends strictly on these narrow ports; concrete
// adapters (env_config, telemetry, CUDA launcher) are wired at the single
// Composition Root in runtime.hpp.

#include "types.hpp"

#include <cstdint>

namespace moe_turbo::experts::early_dispatch {

/// Outbound port for loading slice configuration (env adapter or test mock).
struct ConfigSource {
    virtual ~ConfigSource() = default;
    virtual PolicyConfig load() const noexcept = 0;
};

/// Outbound port for recording gate hits, fallbacks, and snapshots.
struct TelemetrySink {
    virtual ~TelemetrySink() = default;
    virtual void note_pre_bell_hit(const PreBellPlan& plan) noexcept = 0;
    virtual void note_pre_bell_fallback(BypassReason reason) noexcept = 0;
    virtual void note_return_hit(int elements) noexcept = 0;
    virtual void note_return_fallback(BypassReason reason) noexcept = 0;
    virtual TelemetrySnapshot snapshot() const noexcept = 0;
    virtual void reset() noexcept = 0;
};

}  // namespace moe_turbo::experts::early_dispatch
