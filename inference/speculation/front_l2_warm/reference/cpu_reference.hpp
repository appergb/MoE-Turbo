#pragma once

// Portable host reference model for front_l2_warm offline verification:
//   1. Exact stripe-coverage verifier proving disjoint, complete, in-bounds
//      coverage of every WarmSlice across all valid grids and modes.
//   2. Bit-exact IEEE-754 bell_add merge reference matching both baseline
//      bell_add_kernel and coalesced float4 + scalar-tail epilogue (0-ULP).

#include "../domain/types.hpp"

#include <cstdint>
#include <cstring>
#include <vector>

namespace moe_turbo::speculation::front_l2_warm::reference {

struct StripeCoverageReport {
    bool in_bounds = true;
    bool disjoint = true;
    bool complete = true;
    std::uint64_t expected_steps = 0;
    std::uint64_t visited_steps = 0;
    std::uint64_t duplicate_steps = 0;
    std::uint64_t oob_steps = 0;
};

/// Simulate all `blocks * kWorkerWarpsPerBlock` worker warps traversing one
/// WarmSlice of length `slice_bytes` (128B multiple) with lane stride `step_bytes`.
/// Verifies every step offset in [0, slice_bytes) is visited strictly once and
/// every accessed byte lies inside [0, slice_bytes).
inline StripeCoverageReport verify_slice_stripes(std::uint32_t slice_bytes, std::uint32_t blocks,
                                                 std::uint32_t step_bytes,
                                                 std::uint32_t load_width_bytes) {
    StripeCoverageReport rep{};
    if (slice_bytes == 0 || blocks == 0 || step_bytes == 0 || (slice_bytes % step_bytes) != 0) {
        rep.in_bounds = false;
        rep.complete = false;
        return rep;
    }
    const std::uint32_t n_steps = slice_bytes / step_bytes;
    rep.expected_steps = n_steps;
    std::vector<std::uint8_t> hits(n_steps, 0u);

    for (std::uint32_t b = 0; b < blocks; ++b) {
        for (std::uint32_t w = 1; w < static_cast<std::uint32_t>(kWarpsPerBlock); ++w) {
            const Stripe st = compute_stripe(b, blocks, w, step_bytes);
            for (std::uint32_t batch = st.first; batch < slice_bytes; batch += st.stride) {
                for (std::uint32_t lane = 0; lane < 32u; ++lane) {
                    const std::uint64_t off =
                        static_cast<std::uint64_t>(batch) + static_cast<std::uint64_t>(lane) * step_bytes;
                    if (off >= slice_bytes) continue;
                    if (off + load_width_bytes > slice_bytes) {
                        rep.in_bounds = false;
                        ++rep.oob_steps;
                        continue;
                    }
                    const std::size_t idx = static_cast<std::size_t>(off / step_bytes);
                    if (hits[idx] != 0u) {
                        rep.disjoint = false;
                        ++rep.duplicate_steps;
                    }
                    hits[idx] = static_cast<std::uint8_t>(hits[idx] + 1u);
                    ++rep.visited_steps;
                }
            }
        }
    }
    for (std::uint8_t h : hits) {
        if (h != 1u) {
            rep.complete = false;
            break;
        }
    }
    return rep;
}

/// Bit-exact scalar reference matching original bell_add_kernel.
inline void bell_add_scalar_ref(std::uint32_t seq, const float* hy, float* acc, int n) noexcept {
    if (seq == 0u || hy == nullptr || acc == nullptr || n <= 0) return;
    for (int i = 0; i < n; ++i) {
        acc[i] = acc[i] + hy[i];
    }
}

/// Exact simulation of the coalesced vec4 + scalar-tail epilogue across `blocks * kThreadsPerBlock` threads.
inline void bell_add_vec4_sim(std::uint32_t seq, const float* hy, float* acc, int n, int blocks,
                              bool aligned16) noexcept {
    if (seq == 0u || hy == nullptr || acc == nullptr || n <= 0 || blocks <= 0) return;
    const std::uint32_t nthr = static_cast<std::uint32_t>(blocks) * static_cast<std::uint32_t>(kThreadsPerBlock);
    if (aligned16 && n >= 4) {
        const std::uint32_t n4 = static_cast<std::uint32_t>(n) >> 2u;
        for (std::uint32_t tid = 0; tid < nthr; ++tid) {
            for (std::uint32_t i4 = tid; i4 < n4; i4 += nthr) {
                const std::uint32_t base = i4 << 2u;
                acc[base + 0u] = acc[base + 0u] + hy[base + 0u];
                acc[base + 1u] = acc[base + 1u] + hy[base + 1u];
                acc[base + 2u] = acc[base + 2u] + hy[base + 2u];
                acc[base + 3u] = acc[base + 3u] + hy[base + 3u];
            }
        }
        const std::uint32_t tail0 = n4 << 2u;
        for (std::uint32_t tid = 0; tid < nthr; ++tid) {
            for (std::uint32_t i = tail0 + tid; i < static_cast<std::uint32_t>(n); i += nthr) {
                acc[i] = acc[i] + hy[i];
            }
        }
    } else {
        for (std::uint32_t tid = 0; tid < nthr; ++tid) {
            for (std::uint32_t i = tid; i < static_cast<std::uint32_t>(n); i += nthr) {
                acc[i] = acc[i] + hy[i];
            }
        }
    }
}

inline std::uint32_t float_bits(float v) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline bool exact_bit_equal(const float* a, const float* b, int n, int* first_diff = nullptr) noexcept {
    for (int i = 0; i < n; ++i) {
        if (float_bits(a[i]) != float_bits(b[i])) {
            if (first_diff != nullptr) *first_diff = i;
            return false;
        }
    }
    return true;
}

}  // namespace moe_turbo::speculation::front_l2_warm::reference
