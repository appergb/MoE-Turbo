#pragma once

// Host-callable CUDA entry points for the early-dispatch vertical slice.
// Compatible with C++17 and C++20; contains no CUDA device syntax so host
// translation units (engine.cpp, qwen4.cpp, offline tests) can include it cleanly.

#include "../domain/types.hpp"

#include <cstdint>

namespace strata::poly {

struct ExpertBell;
struct PolyMoeGroups;

/// Launch parameters for the fused pre-bell exact router + route + count +
/// concurrent float4 h_x_ transfer + doorbell ring (+ optional post-ring groups).
struct EarlyRouterBellArgs {
    const void* w_gate = nullptr;             ///< [256, 2048] BF16 weights (16B aligned)
    const void* w_sh = nullptr;               ///< optional [1, 2048] BF16 sh_gate weights (16B aligned)
    const float* x = nullptr;                 ///< [rows, 2048] FP32 hidden states (16B aligned)
    float* hx = nullptr;                      ///< [rows, 2048] pinned host FP32 buffer (16B aligned)
    float* rl = nullptr;                      ///< [rows, 256] FP32 router logits output
    float* sg = nullptr;                      ///< optional [rows] FP32 shared gate output
    const void* const* slots = nullptr;       ///< [256] device resident expert pointer table
    std::int32_t* ids = nullptr;              ///< [rows * 8] top-8 expert IDs output
    float* wts = nullptr;                     ///< [rows * 8] normalized top-8 routing weights output
    ExpertBell* bell = nullptr;               ///< mapped pinned doorbell struct
    std::uint32_t* seq = nullptr;             ///< [4] device sequence array
    std::int32_t* uses = nullptr;             ///< optional [256] expert pick counters
    std::uint32_t* done_cnt = nullptr;        ///< zero-initialized dedicated CTA arrival counter
    PolyMoeGroups* grp_out = nullptr;         ///< optional post-ring PolyMoeGroups output
    int layer = 0;                            ///< layer index written to bell->layer
    int rows = 0;                             ///< 1..8
    int copy_ctas = 0;                        ///< 1, 2, or 4
    bool trace = false;                       ///< record device execution counters when true
};

struct EarlyDispatchDeviceCounters {
    std::uint64_t bell_execs = 0;
    std::uint64_t bell_rings = 0;
    std::uint64_t bell_empty = 0;
    std::uint64_t bell_aborts = 0;
    std::uint64_t bell_groups = 0;
    std::uint64_t return_execs = 0;
    std::uint64_t return_bytes = 0;
};

/// Launch the fused pre-bell kernel on `stream`.
/// Returns false without launching if any low-level argument invariant fails;
/// throws std::runtime_error if cudaGetLastError() fails after launch.
bool early_router_bell_launch(const EarlyRouterBellArgs& args, void* stream);

/// Launch the vectorized 128-bit ld.global.cv.v4.f32 bell return kernel.
/// Returns false without launching if alignment/size invariants fail;
/// throws std::runtime_error if cudaGetLastError() fails after launch.
bool early_bell_return_vec4(const ExpertBell* bell, const std::uint32_t* seq,
                            const float* hy, float* acc, int elements, int blocks,
                            bool trace, void* stream);

/// Read accumulated device counters (used at teardown / in CUDA device tests).
bool early_dispatch_read_device_counters(EarlyDispatchDeviceCounters& out) noexcept;

/// Reset device counters to zero (used by CUDA device tests).
bool early_dispatch_reset_device_counters() noexcept;

}  // namespace strata::poly
