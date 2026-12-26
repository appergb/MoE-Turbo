#pragma once

// Clean Architecture outbound ports for the active_rows vertical slice.
// Keeps pure policy independent of environment I/O and concrete telemetry storage.

#include "types.hpp"

namespace moe_turbo::experts::compute::active_rows {

class ConfigSource {
public:
    virtual ~ConfigSource() = default;
    virtual PolicyConfig load() const noexcept = 0;
};

class TelemetrySink {
public:
    virtual ~TelemetrySink() = default;
    virtual void note_hit(int n_tok, const LaunchPlan& plan) noexcept = 0;
    virtual void note_fallback(BypassReason reason) noexcept = 0;
    virtual TelemetrySnapshot snapshot() const noexcept = 0;
    virtual void reset() noexcept = 0;
};

}  // namespace moe_turbo::experts::compute::active_rows
