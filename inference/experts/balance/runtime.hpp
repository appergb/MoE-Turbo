#pragma once

// Guarded dispatch for the fused single-token gate+up kernel.
//
// The caller only invokes gu_pair_dispatch from the raw gate/up product path of
// cpu_experts() when probe_enabled() is true and the layer/expert is otherwise
// eligible (Q4_K/Q5_K same type, no T-MAC/NVFP4/ungated path, m == 1, alignment
// Off, non-row-dot Q5_K).  This file repeats the configuration/shape/ISA checks
// so the entry is safe on its own and records exact fallback counters.  With
// mode=observe it only records would-be fusions and returns false.

#include "fused_gu.hpp"
#include "policy.hpp"

#include <cstddef>
#include <cstdint>

// cpu_experts.cpp includes cpu_q4k_compute.hpp before this header; the x86
// condition below uses its inline active_for()/use_vnni()/use_avx2() helpers.

namespace moe_turbo::balance {

inline bool gu_pair_dispatch(int type, int n_embd, int nr, float* out_g, float* out_u, int out_stride,
                             const uint8_t* gate, const uint8_t* up, size_t row_bytes,
                             const void* act0) noexcept {
    const bool count = trace_enabled();
    Telemetry& t = telemetry();
    const Config cfg = active_config();
    if (cfg.mode == Mode::Off) {
        if (count) t.fallback_disabled.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (count) t.attempts.fetch_add(1, std::memory_order_relaxed);
    if (type != 12 && type != 13) {
        if (count) t.fallback_type.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if ((type == 12 && !cfg.q4k) || (type == 13 && !cfg.q5k)) {
        if (count) t.fallback_type.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const size_t block_bytes = type == 12 ? 144u : 176u;
    if (n_embd <= 0 || (n_embd % 256) != 0 || nr <= 0 || out_stride < 1 || !out_g || !out_u || !gate ||
        !up || !act0 || row_bytes != static_cast<size_t>(n_embd / 256) * block_bytes) {
        if (count) t.fallback_shape.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (cfg.mode == Mode::Observe) {
        if (count) t.would_fuse_calls.fetch_add(1, std::memory_order_relaxed);
        if (count) t.would_fuse_rows.fetch_add(static_cast<std::uint64_t>(nr), std::memory_order_relaxed);
        return false;
    }
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
    if (!strata::poly::moe_turbo_q4k::active_for(false)) {
        if (count) t.fallback_isa.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
#if defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
    if (strata::poly::moe_turbo_q4k::use_vnni()) {
        fused_gu_avxvnni(type, n_embd, nr, out_g, out_u, out_stride, gate, up, row_bytes, act0);
        if (count) t.fused_calls.fetch_add(1, std::memory_order_relaxed);
        if (count) t.fused_rows.fetch_add(static_cast<std::uint64_t>(nr), std::memory_order_relaxed);
        return true;
    }
#endif
    if (strata::poly::moe_turbo_q4k::use_avx2()) {
        fused_gu_avx2(type, n_embd, nr, out_g, out_u, out_stride, gate, up, row_bytes, act0);
        if (count) t.fused_calls.fetch_add(1, std::memory_order_relaxed);
        if (count) t.fused_rows.fetch_add(static_cast<std::uint64_t>(nr), std::memory_order_relaxed);
        return true;
    }
#endif
    if (count) t.fallback_isa.fetch_add(1, std::memory_order_relaxed);
    return false;
}


// Q6_K single-use down products: existing q6k_compute kernels are called once
// over the whole task row span (up to 16 rows) instead of four rows at a time.
// This reuses the existing row-stream kernel unchanged and only changes the
// caller's r block size, so every output row keeps its exact arithmetic and
// accumulation order.  m >= 2 runs keep the existing multi-token row tile.
inline bool down_row_tile_dispatch(int gu_type, int run_uses, int rows) noexcept {
    const bool count = trace_enabled();
    Telemetry& t = telemetry();
    const Config cfg = active_config();
    if (cfg.mode == Mode::Off) return false;
    if (run_uses != 1 || rows <= 4 || !cfg.down) return false;
    if (!((gu_type == 12 && cfg.q4k) || (gu_type == 13 && cfg.q5k))) return false;
    if (cfg.mode == Mode::Observe) {
        if (count) t.would_down_calls.fetch_add(1, std::memory_order_relaxed);
        if (count) t.would_down_rows.fetch_add(static_cast<std::uint64_t>(rows), std::memory_order_relaxed);
        return false;
    }
    if (count) t.down_calls.fetch_add(1, std::memory_order_relaxed);
    if (count) t.down_rows.fetch_add(static_cast<std::uint64_t>(rows), std::memory_order_relaxed);
    return true;
}

}  // namespace moe_turbo::balance
