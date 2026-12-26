#pragma once

#include "types.hpp"

namespace moe_turbo::experts::gr_bell_bridge {

class ConfigSource {
public:
    virtual ~ConfigSource() = default;
    virtual Config load() const noexcept = 0;
};

class TelemetrySink {
public:
    virtual ~TelemetrySink() = default;
    virtual void record_hit(const BridgePlan& plan) noexcept = 0;
    virtual void record_bypass(BypassReason reason) noexcept = 0;
    virtual TelemetrySnapshot snapshot() const noexcept = 0;
};

}  // namespace moe_turbo::experts::gr_bell_bridge
