#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace moe_turbo::projection {

inline constexpr int kRowsPerCta = 16;
inline constexpr int kMinCols = 1;
inline constexpr int kMaxCols = 8;
inline constexpr int kInAlign = 256;
inline constexpr uintptr_t kPlanesAlign = 8u;
inline constexpr uintptr_t kInputAlign = 16u;
inline std::atomic<bool> launched{false};

inline bool parse_enabled(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

inline bool enabled() noexcept {
    static const bool active = parse_enabled(std::getenv("MOE_TURBO_Q8_PROJECTION"));
    return active;
}

inline constexpr bool plane_aligned(uintptr_t planes_addr) noexcept {
    return planes_addr != 0u && (planes_addr & (kPlanesAlign - 1u)) == 0u;
}

inline constexpr bool shape_eligible(bool active, bool sm80, bool use_gemv,
                                     int n_mats, int max_mats, int n_in, int ncols,
                                     uintptr_t x_addr) noexcept {
    return active && sm80 && !use_gemv &&
           n_mats >= 1 && n_mats <= max_mats &&
           n_in >= kInAlign && (n_in & (kInAlign - 1)) == 0 &&
           ncols >= kMinCols && ncols <= kMaxCols &&
           x_addr != 0u && (x_addr & (kInputAlign - 1u)) == 0u;
}

inline constexpr int cta_count(int n_out) noexcept {
    return n_out > 0 ? (n_out + kRowsPerCta - 1) / kRowsPerCta : 0;
}

}  // namespace moe_turbo::projection
