#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::dispatch {

enum class ReturnPath { original, profile, fan, staged };

inline ReturnPath parse_return_path(const char* name) noexcept {
    if (name && !std::strcmp(name, "profile")) return ReturnPath::profile;
    if (name && !std::strcmp(name, "fan")) return ReturnPath::fan;
    if (name && !std::strcmp(name, "staged")) return ReturnPath::staged;
    return ReturnPath::original;
}

inline ReturnPath return_path() noexcept {
    static const ReturnPath selected = parse_return_path(std::getenv("MOE_TURBO_BELL_RETURN"));
    return selected;
}

}  // namespace moe_turbo::dispatch

namespace strata::poly {

struct ExpertBell;

// Callers own the acknowledgement and payload until all work on stream is done.
void launch_bell_return(moe_turbo::dispatch::ReturnPath path, const ExpertBell* bell,
                        const std::uint32_t* sequence, const float* result, float* acc,
                        int elements, void* stream);
void report_bell_return() noexcept;

}  // namespace strata::poly
