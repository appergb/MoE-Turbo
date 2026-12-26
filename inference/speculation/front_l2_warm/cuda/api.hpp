#pragma once

// CUDA-free host API for front_l2_warm (implemented in cuda/kernels.cuh,
// included from engine/src/poly/kernels.cu). Kept free of CUDA headers so
// engine.cpp and offline host tests compile cleanly without nvcc.

#include "../domain/types.hpp"

#include <cstdint>

namespace strata::poly {

struct ExpertBell;

/// Launch binding L2 front-half weight warmer + doorbell wait + 0-ULP vec4 merge.
/// `dev_state` points to a per-Engine 4-word (16 B) device scratch buffer.
/// `bell_slot` is 0 for single-bell / first dual-bell chunk, 1 for second dual-bell chunk.
/// Returns false ONLY before kernel submission on invalid arguments (caller may fall back).
/// Throws std::runtime_error if cudaGetLastError() fails after submission (never re-executes add).
bool front_l2_warm_bell_add(const ExpertBell* bell, const std::uint32_t* seq, const float* hy,
                            float* acc, int elements,
                            const moe_turbo::speculation::front_l2_warm::WarmPlan& plan,
                            std::uint32_t* dev_state, int bell_slot, int blocks, bool trace,
                            void* stream);

/// Copy device-side diagnostic counters to host. Returns false if unavailable.
bool front_l2_warm_read_counters(moe_turbo::speculation::front_l2_warm::DeviceCounters& out) noexcept;

/// Reset device-side diagnostic counters (for tests/benchmarks).
bool front_l2_warm_reset_counters() noexcept;

}  // namespace strata::poly
