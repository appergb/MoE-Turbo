// cpu_q6k_compute.hpp - runtime-dispatched Q6_K (GGML type 14) cold-expert compute
// operators (MoE Turbo).
//
// This header is included by cpu_experts.cpp and by the two x86 8-row kernel units
// (cpu_iq_avx2_8row.cpp / cpu_iq_avxvnni_8row.cpp).  The implementation lives in
// cpu_q6k_compute.inc and is compiled into those existing units so no new CMake target
// is needed.  It covers one GGUF format of Unsloth's UD-Q4_K_XL expert files:
//   * Q6_K (14): 210-byte blocks of 256 values, Q8_K activations.
//
// Every path is bit-exact with the baseline kernels PolyStrata selects for Q6_K on the
// same ISA tier:
//   * one activation row: dot_q6_K_q8_K_opt (AVX2 tier; the AVX-VNNI tier has no Q6_K
//     entry) and row_dot_q6k<1>,
//   * several activation rows: cpu_iq8_dot_rows(14, ...) / row_dot_q6k<NT> (AVX2,
//     AVX-VNNI and AVX-512 VNNI units all give the same bits for finite inputs).
// The arithmetic is preserved exactly: per 256-value block one 8-lane int32 sum
// (modulo 2^32 additions of int16 scale * unsigned-6-bit * signed-8-bit pair products),
// one block-level float FMA d = y.d * h2f(x.d), and the baseline hsum8 order.
//
// Runtime controls (read once and cached, except the test overrides):
//   MOE_TURBO_Q6K_COMPUTE=0   baseline kernels only (safe fallback)
//                       1   default: decode + multi-token Q6_K kernels (AVX-VNNI if
//                           present, else AVX2)
//                       2   decode kernels only (m == 1)
//                       3   multi-token kernels only (m > 1)
//   MOE_TURBO_Q6K_PREFETCH=0  no software prefetch
//                        1  T0, 2 blocks ahead
//                        2  default: T0, 4 blocks ahead
//                        3  T0, 8 blocks ahead
//                        4  T1, 4 blocks ahead
//   MOE_TURBO_Q6K_VNNI=0      use the AVX2 variant even on an AVX-VNNI CPU (A/B)
//
// Test/benchmark overrides (atomic, -1 = follow environment):
//   moe_turbo_q6k::override_mode(int), override_prefetch(int), override_vnni(int)
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if !defined(MOE_TURBO_Q6K_EMU)
#include "strata/quant/isa.hpp"
#endif

namespace strata::poly::moe_turbo_q6k {

// ---------------------------------------------------------------------------------------
// Kernel entry points (defined by cpu_q6k_compute.inc in the AVX2 / AVX-VNNI units).
//
// out[r * out_stride + k] = dot(weight row r, activation row k) for r in [0, nr),
// k in [0, m).  type must be 14 (Q6_K), n a positive multiple of 256 and
// row_bytes == (n / 256) * 210 (GGUF Q6_K block bytes).  Activation rows are Q8_K
// blocks (block_q8_K, 292 bytes per 256 values).
void q6k_products_avx2(int type, int n, int nr, int m, float* out, int out_stride, const uint8_t* w,
                       size_t row_bytes, const void* const* act_rows) noexcept;
void q6k_products_avxvnni(int type, int n, int nr, int m, float* out, int out_stride, const uint8_t* w,
                          size_t row_bytes, const void* const* act_rows) noexcept;

// ---------------------------------------------------------------------------------------
// Configuration state.  Inline external-linkage functions so every TU in one binary sees
// the same override slots (tests / benchmarks toggle them without restarting the process).

inline std::atomic<int>& mode_override_slot() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
inline std::atomic<int>& prefetch_override_slot() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
inline std::atomic<int>& vnni_override_slot() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
inline void override_mode(int mode) noexcept { mode_override_slot().store(mode, std::memory_order_relaxed); }
inline void override_prefetch(int mode) noexcept { prefetch_override_slot().store(mode, std::memory_order_relaxed); }
inline void override_vnni(int mode) noexcept { vnni_override_slot().store(mode, std::memory_order_relaxed); }

inline int enabled_mode() noexcept {
    const int ov = mode_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int env_mode = []() noexcept {
        const char* v = std::getenv("MOE_TURBO_Q6K_COMPUTE");
        if (!v || !*v) return 1;
        if (std::strcmp(v, "0") == 0) return 0;
        if (std::strcmp(v, "2") == 0) return 2;
        if (std::strcmp(v, "3") == 0) return 3;
        return 1;
    }();
    return env_mode;
}

inline int prefetch_mode() noexcept {
    const int ov = prefetch_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return ov <= 4 ? ov : 2;
    static const int env_mode = []() noexcept {
        const char* v = std::getenv("MOE_TURBO_Q6K_PREFETCH");
        if (!v || !*v) return 2;
        const int n = std::atoi(v);
        return (n >= 0 && n <= 4) ? n : 2;
    }();
    return env_mode;
}

inline bool vnni_requested() noexcept {
    const int ov = vnni_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() noexcept {
        const char* v = std::getenv("MOE_TURBO_Q6K_VNNI");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}

// Build + CPU check.  static inline: the macros can differ between translation units
// (e.g. a target that does not link the x86 kernel objects), so these live per TU.
static inline bool use_vnni() noexcept {
#if defined(MOE_TURBO_Q6K_EMU)
    return false;
#elif defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
    return vnni_requested() && strata::quant::isa_ok(strata::quant::Isa::AvxVnni);
#else
    return false;
#endif
}

static inline bool use_avx2() noexcept {
#if defined(MOE_TURBO_Q6K_EMU)
    return false;
#elif defined(STRATA_POLY_HAVE_CPU_IQ8)
    return strata::quant::isa_ok(strata::quant::Isa::Avx2);
#else
    return false;
#endif
}

static inline bool active_for(bool multi_token) noexcept {
    const int mode = enabled_mode();
    if (mode == 0) return false;
    if (mode == 2 && multi_token) return false;
    if (mode == 3 && !multi_token) return false;
    return use_vnni() || use_avx2();
}

// Runs the selected optimized kernel.  Caller must have checked active_for() and shape.
static inline void run_q6k(int type, int n, int nr, int m, float* out, int out_stride, const uint8_t* w,
                           size_t row_bytes, const void* const* act_rows) noexcept {
    (void)type; (void)n; (void)nr; (void)m; (void)out; (void)out_stride; (void)w; (void)row_bytes; (void)act_rows;
#if !defined(MOE_TURBO_Q6K_EMU)
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
    if (use_vnni()) {
        q6k_products_avxvnni(type, n, nr, m, out, out_stride, w, row_bytes, act_rows);
        return;
    }
#endif
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
    q6k_products_avx2(type, n, nr, m, out, out_stride, w, row_bytes, act_rows);
#endif
#endif
}

static inline bool q6k_type_supported(int type) noexcept { return type == 14; }
static inline int q6k_block_elems(int type) noexcept { return type == 14 ? 256 : 0; }
static inline size_t q6k_block_bytes(int type) noexcept { return type == 14 ? 210u : 0u; }

static inline bool q6k_shape_ok(int type, int n, size_t row_bytes) noexcept {
    const int blck = q6k_block_elems(type);
    if (blck == 0 || n <= 0 || (n % blck) != 0) return false;
    return row_bytes == static_cast<size_t>(n / blck) * q6k_block_bytes(type);
}

// Guarded dispatch for products(): returns true when out has been written by an optimized
// kernel, false when the caller must keep its existing baseline path.
static inline bool products_dispatch(int type, int n, int nr, int m, float* out, int out_stride, const uint8_t* w,
                                     size_t row_bytes, const void* const* act_rows) noexcept {
    if (!q6k_shape_ok(type, n, row_bytes) || nr <= 0 || m <= 0) return false;
    if (!out || !w || !act_rows || out_stride < m) return false;
    if (!active_for(m > 1)) return false;
    run_q6k(type, n, nr, m, out, out_stride, w, row_bytes, act_rows);
    return true;
}

}  // namespace strata::poly::moe_turbo_q6k
