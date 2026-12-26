#pragma once

// Clean Architecture ports for front_l2_warm (Dependency Inversion).
// Core policy and runtime depend solely on these abstract interfaces; concrete
// env/telemetry adapters are wired only at the single Composition Root.

#include "types.hpp"

namespace moe_turbo::speculation::front_l2_warm {

class IConfigSource {
public:
    virtual ~IConfigSource() = default;
    virtual Config load() const noexcept = 0;
};

class ITelemetrySink {
public:
    virtual ~ITelemetrySink() = default;
    virtual void note_scheduled(const WarmPlan& plan, bool dual_bell) noexcept = 0;
    virtual void note_fallback(BypassReason reason) noexcept = 0;
    virtual TelemetrySnapshot snapshot() const noexcept = 0;
    virtual void reset() noexcept = 0;
};

}  // namespace moe_turbo::speculation::front_l2_warm
