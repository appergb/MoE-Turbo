#pragma once

// Host callable API implemented by the CUDA kernels translation unit
// (engine/src/poly/kernels.cu via verify_q8_prefetch.cuh). Kept CUDA-free so
// engine.hpp/qwen4.cpp and the offline contract test can include it.

#include "verify_q8_types.hpp"

#include <cstdint>

namespace strata::poly {

struct ExpertBell;

/// Same wait/add contract as bell_add(), plus non-blocking L2 prefetch of
/// `desc` issued by idle warps while thread 0 waits on the doorbell ack.
/// False means no launch was attempted. Propagate submission errors to avoid
/// repeating an add after a possibly asynchronous error.
bool verify_q8_bell_add(const ExpertBell* bell, const std::uint32_t* sequence, const float* result, float* acc,
                        int elements, const moe_turbo::speculation::projection::PrefetchDesc& desc,
                        void* stream, int blocks = 0, unsigned spacing = 0);

/// Standalone prefetch-only launch for device A/B checks (no wait/add).
bool verify_q8_prefetch_only(const moe_turbo::speculation::projection::PrefetchDesc& desc, void* stream);

/// Read optional device-side execution counters, then print the host/device
/// telemetry line to stderr when MOE_TURBO_VERIFY_Q8=1. No-op when disabled.
void verify_q8_report_telemetry();

}  // namespace strata::poly
