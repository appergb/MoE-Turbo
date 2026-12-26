#pragma once

// Independent runtime wiring for the Q5_K multi-row Opt-min VNNI/AVX2 slice.
// It never consults moe_parity or alignment overrides: callers pass an eligible
// LayerPlan only when MOE_TURBO_BRANCH_ALIGN's cpu_q5k mode is Off.  m == 1
// deliberately falls through to the existing official single-row Opt path;
// m >= 2 dispatches the new multi-token kernel (or declines for ISA/shape
// fallback).  Observe records would-be work and never writes output.

#include "policy.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>

// Implemented by q5k_opt.inc in the AVX2 and AVX-VNNI x86 units; only called
// from the guarded x86 dispatch below.
namespace strata::poly::moe_turbo_q4k {
void q5k_opt_products_avx2(int n, int nr, int m, float* out, int out_stride, const std::uint8_t* w,
                           std::size_t row_bytes, const void* const* act_rows) noexcept;
void q5k_opt_products_avxvnni(int n, int nr, int m, float* out, int out_stride, const std::uint8_t* w,
                              std::size_t row_bytes, const void* const* act_rows) noexcept;
}  // namespace strata::poly::moe_turbo_q4k

namespace moe_turbo::q5k_opt {

struct LayerPlan {
    Config cfg{};
    bool valid = false;
    bool count = false;

    bool observing() const noexcept { return valid && cfg.mode == Mode::Observe; }
    bool on() const noexcept { return valid && cfg.mode == Mode::On; }
};

inline LayerPlan make_layer_plan(bool eligible) noexcept {
    LayerPlan p;
    if (!eligible) return p;
    const Config cfg = active_config();
    if (cfg.mode == Mode::Off) return p;
    p.cfg = cfg;
    p.valid = true;
    p.count = trace_enabled();
    if (p.count) telemetry().report_on_exit.store(true, std::memory_order_relaxed);
    return p;
}

inline bool shape_ok(int n, int nr, int m, float* out, int out_stride, const std::uint8_t* w,
                     std::size_t row_bytes, const void* const* act_rows) noexcept {
    if (n <= 0 || (n % 256) != 0 || nr <= 0 || m <= 0 || out_stride < m || !out || !w || !act_rows)
        return false;
    return row_bytes == static_cast<std::size_t>(n / 256) * 176u;
}

namespace detail {

inline bool isa_vnni() noexcept {
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
    return strata::poly::moe_turbo_q4k::use_vnni();
#else
    return false;
#endif
}

inline bool isa_avx2() noexcept {
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
    return strata::poly::moe_turbo_q4k::use_avx2();
#else
    return false;
#endif
}

}  // namespace detail

inline bool kernel_isa_available(const LayerPlan& plan) noexcept {
    if (!plan.valid) return false;
    return detail::isa_vnni() || detail::isa_avx2();
}

namespace detail {

inline bool dispatch(const LayerPlan& plan, bool down, int n, int nr, int m, float* out, int out_stride,
                     const std::uint8_t* w, std::size_t row_bytes, const void* const* act_rows) noexcept {
    if (!plan.valid) return false;
    const bool cnt = plan.count;
    Telemetry* const tp = cnt ? &telemetry() : nullptr;
    if (cnt) tp->attempts.fetch_add(1, std::memory_order_relaxed);
    if (!shape_ok(n, nr, m, out, out_stride, w, row_bytes, act_rows)) {
        if (cnt) tp->fallback_shape.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    // m == 1 stays on the existing official single-row Opt kernel (preserves
    // single-token path exactly and avoids a needless multi-token wrapper).
    if (m < 2) {
        if (cnt) tp->fallback_single.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const std::uint64_t chunks = static_cast<std::uint64_t>((m + 7) / 8);
    if (plan.observing()) {
        if (cnt) {
            if (down) {
                tp->would_down_calls.fetch_add(1, std::memory_order_relaxed);
                tp->would_down_rows.fetch_add(static_cast<std::uint64_t>(m), std::memory_order_relaxed);
                tp->would_down_chunks.fetch_add(chunks, std::memory_order_relaxed);
            } else {
                tp->would_gu_calls.fetch_add(1, std::memory_order_relaxed);
                tp->would_gu_rows.fetch_add(static_cast<std::uint64_t>(m), std::memory_order_relaxed);
                tp->would_gu_chunks.fetch_add(chunks, std::memory_order_relaxed);
            }
        }
        return false;
    }
    const bool use_vnni = isa_vnni();
    const bool use_avx2 = !use_vnni && isa_avx2();
    if (!use_vnni && !use_avx2) {
        if (cnt) tp->fallback_isa.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
    if (use_vnni)
        strata::poly::moe_turbo_q4k::q5k_opt_products_avxvnni(n, nr, m, out, out_stride, w, row_bytes, act_rows);
    else
        strata::poly::moe_turbo_q4k::q5k_opt_products_avx2(n, nr, m, out, out_stride, w, row_bytes, act_rows);
    if (cnt) {
        if (down) {
            tp->down_calls.fetch_add(1, std::memory_order_relaxed);
            tp->down_rows.fetch_add(static_cast<std::uint64_t>(m), std::memory_order_relaxed);
            tp->down_chunks.fetch_add(chunks, std::memory_order_relaxed);
        } else {
            tp->gu_calls.fetch_add(1, std::memory_order_relaxed);
            tp->gu_rows.fetch_add(static_cast<std::uint64_t>(m), std::memory_order_relaxed);
            tp->gu_chunks.fetch_add(chunks, std::memory_order_relaxed);
        }
    }
    return true;
#else
    (void) down; (void) chunks;
    return false;
#endif
}

}  // namespace detail

inline bool gu_dispatch(const LayerPlan& plan, int n, int nr, int m, float* out, int out_stride,
                        const std::uint8_t* w, std::size_t row_bytes, const void* const* act_rows) noexcept {
    return detail::dispatch(plan, false, n, nr, m, out, out_stride, w, row_bytes, act_rows);
}

inline bool down_dispatch(const LayerPlan& plan, int n, int nr, int m, float* out, int out_stride,
                          const std::uint8_t* w, std::size_t row_bytes, const void* const* act_rows) noexcept {
    return detail::dispatch(plan, true, n, nr, m, out, out_stride, w, row_bytes, act_rows);
}

}  // namespace moe_turbo::q5k_opt
