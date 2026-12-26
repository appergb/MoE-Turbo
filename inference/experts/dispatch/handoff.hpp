#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::poly {

struct ExpertBell;
void publish_and_count(const void* const* slots, const int32_t* ids, const float* weights,
                       int experts, int layer, const float* x, float* hx, int channels, int rows,
                       ExpertBell* bell, uint32_t* sequence, int32_t* uses, void* stream);

}  // namespace strata::poly

namespace moe_turbo::dispatch {

inline bool enabled(const char* key) noexcept {
    const auto* v = std::getenv(key);
    return v && v[0] == '1' && !v[1];
}

inline bool fused_bell(int rows, int width, int capacity, int split, int skip,
                       bool deferred, bool block_pass) noexcept {
    static const bool active = enabled("MOE_TURBO_FUSED_BELL");
    return active && rows > 0 && width == 8 && rows <= capacity / 8 &&
           (split <= 0 || rows <= split) && skip <= 0 && !deferred && !block_pass;
}

inline bool zero_placeholder() noexcept {
    static const bool active = enabled("MOE_TURBO_ZERO_PLACEHOLDER");
    return active;
}

}  // namespace moe_turbo::dispatch
