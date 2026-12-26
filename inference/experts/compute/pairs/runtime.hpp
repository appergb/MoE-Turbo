#pragma once

// Guarded row-range dispatch for exact m == 2 cold experts.
//
// Existing qk_multi_tile<2>/q6k_multi_tile<2> kernels are already register
// clean (see README); the repeated cost in cpu_experts() is launching the same
// external product kernel for every 4-row chunk (8 calls per matrix per task,
// 4 calls per down task per expert) and restarting each launch's prologue.
// These helpers reuse those exact kernels once over the whole task row range
// (nr rows), keeping the same per-row arithmetic and output layout while
// cutting external dispatches and prefetch-head restarts.  Every validation is
// done before the kernel call; any mismatch returns false without writing.

#include "policy.hpp"

#include <cstddef>
#include <cstdint>

// cpu_experts.cpp includes cpu_q4k_compute.hpp and cpu_q6k_compute.hpp before
// this header; the x86 branches below call their inline run_q4k()/run_q6k().

namespace moe_turbo::pairs {

inline bool gu_m2_batch_dispatch(int type, int n_embd, int nr, float* out_g, float* out_u, int out_stride,
                                 const uint8_t* gate, const uint8_t* up, size_t row_bytes,
                                 const void* act0, const void* act1) noexcept {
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
    if (!cfg.gu) {
        if (count) t.fallback_type.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const size_t block_bytes = type == 12 ? 144u : 176u;
    if (n_embd <= 0 || (n_embd % 256) != 0 || nr <= 0 || out_stride < 2 || !out_g || !out_u || !gate ||
        !up || !act0 || !act1 || row_bytes != static_cast<size_t>(n_embd / 256) * block_bytes) {
        if (count) t.fallback_shape.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (cfg.mode == Mode::Observe) {
        if (count) {
            t.would_gu_calls.fetch_add(1, std::memory_order_relaxed);
            t.would_gu_rows.fetch_add(static_cast<std::uint64_t>(nr), std::memory_order_relaxed);
        }
        return false;
    }
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
    if (!strata::poly::moe_turbo_q4k::active_for(true) ||
        (type == 13 && !strata::poly::moe_turbo_q4k::q5k_rowdot_baseline(n_embd, 2))) {
        if (count) t.fallback_isa.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const void* const acts[2] = {act0, act1};
    strata::poly::moe_turbo_q4k::run_q4k(type, n_embd, nr, 2, out_g, out_stride, gate, row_bytes, acts, false);
    strata::poly::moe_turbo_q4k::run_q4k(type, n_embd, nr, 2, out_u, out_stride, up, row_bytes, acts, false);
    if (count) {
        t.gu_calls.fetch_add(1, std::memory_order_relaxed);
        t.gu_rows.fetch_add(static_cast<std::uint64_t>(nr), std::memory_order_relaxed);
    }
    return true;
#else
    if (count) t.fallback_isa.fetch_add(1, std::memory_order_relaxed);
    return false;
#endif
}

inline bool q6k_down_m2_batch_dispatch(int n_ff, int nr, float* out, int out_stride, const uint8_t* down,
                                       size_t row_bytes, const void* act0, const void* act1) noexcept {
    const bool count = trace_enabled();
    Telemetry& t = telemetry();
    const Config cfg = active_config();
    if (cfg.mode == Mode::Off) {
        if (count) t.fallback_disabled.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (!cfg.down) {
        if (count) t.fallback_type.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (count) t.attempts.fetch_add(1, std::memory_order_relaxed);
    if (n_ff <= 0 || (n_ff % 256) != 0 || nr <= 0 || out_stride < 2 || !out || !down || !act0 || !act1 ||
        row_bytes != static_cast<size_t>(n_ff / 256) * 210u) {
        if (count) t.fallback_shape.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (cfg.mode == Mode::Observe) {
        if (count) {
            t.would_down_calls.fetch_add(1, std::memory_order_relaxed);
            t.would_down_rows.fetch_add(static_cast<std::uint64_t>(nr), std::memory_order_relaxed);
        }
        return false;
    }
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
    if (!strata::poly::moe_turbo_q6k::active_for(true)) {
        if (count) t.fallback_isa.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const void* const acts[2] = {act0, act1};
    strata::poly::moe_turbo_q6k::run_q6k(14, n_ff, nr, 2, out, out_stride, down, row_bytes, acts);
    if (count) {
        t.down_calls.fetch_add(1, std::memory_order_relaxed);
        t.down_rows.fetch_add(static_cast<std::uint64_t>(nr), std::memory_order_relaxed);
    }
    return true;
#else
    if (count) t.fallback_isa.fetch_add(1, std::memory_order_relaxed);
    return false;
#endif
}

}  // namespace moe_turbo::pairs
