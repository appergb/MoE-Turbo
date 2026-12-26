#pragma once

// Host-callable CUDA API declarations for the active_rows vertical slice.
// Implemented in cuda/kernels.cuh (compiled inside engine/src/poly/moe_grouped.cu).
// Safe to include from pure C++17/20 host translation units without CUDA headers.

#include "../domain/types.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Read device-side replay counters (populated when MOE_TURBO_ACTIVE_ROWS_TRACE=1).
bool active_rows_read_device_counters(
    moe_turbo::experts::compute::active_rows::DeviceCounters& out) noexcept;

/// Reset device-side replay counters to zero.
bool active_rows_reset_device_counters() noexcept;

/// Direct device entry point for standalone verification of tail-row DOWN shapes
/// (including n_embd % 64 != 0 or non-multiple-of-4 cold-slot zeroing).
bool active_rows_direct_down_test_launch(
    int d_type, const void* const* table, const void* cpu_placeholder,
    const int32_t* ids, const void* hq, float* out, void* grp_buf, size_t grp_bytes,
    size_t down_off, int n_tok, int n_used, int n_ff, int n_embd,
    bool work_steal, bool trace, void* stream);

}  // namespace strata::poly
