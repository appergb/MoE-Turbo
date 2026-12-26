#pragma once

// Ports (Dependency Inversion interfaces) for Decode expert residency VRAM reclaim.

#include <string>

namespace moe_turbo::residency::reclaim {

/// Abstract diagnostic sink injected at the Composition Root.
class TraceSink {
public:
    virtual ~TraceSink() = default;
    virtual void write_line(const std::string& line) noexcept = 0;
};

}  // namespace moe_turbo::residency::reclaim
