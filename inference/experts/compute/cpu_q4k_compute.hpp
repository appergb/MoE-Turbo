// cpu_q4k_compute.hpp - runtime-dispatched Q4_K cold-expert compute operators (MoE Turbo).
//
// This header is included by cpu_experts.cpp and by the two x86 8-row kernel units
// (cpu_iq_avx2_8row.cpp / cpu_iq_avxvnni_8row.cpp).  The implementation lives in
// cpu_q4k_compute.inc and is compiled into those existing units so no new CMake target
// is needed.  Every path here is bit-exact with the existing Q4_K kernels:
//   * one weight row x one Q8_K activation row: dot_q4_K_q8_K_opt / row_dot_q4k
//   * four weight rows x one activation row: dot_q4_K_q8_K_x4_avx2
// It also covers the other routed-expert formats of Unsloth's UD-Q4_K_XL files:
//   * Q5_K (13) gate/up against Q8_K,
//   * Q5_1 (7) down against Q8_1,
//   * Q8_0 (8) down against Q8_0.
// The arithmetic is preserved exactly: the same scale/min decode, the same integer
// products (VPDPWSSD/VPDPBUSD accumulate the identical modulo-2^32 integer sums as
// VPMADDWD/VPMADDUBSEQ + VPADDD, with no saturation in these ranges), and the same
// per-block FMA order and horizontal reduction (including each baseline format's
// own scalar-vs-vector min-term rounding difference between decode and multi-token).
//
// Runtime controls (all read once and cached, except the test overrides):
//   MOE_TURBO_Q4K_COMPUTE=0   baseline kernels only (safe fallback)
//                        1   default: decode + multi-token Q4_K kernels (AVX-VNNI if present, else AVX2)
//                        2   decode kernels only
//                        3   multi-token kernels only
//   MOE_TURBO_Q4K_PREFETCH=0 no software prefetch
//                         1   T0, 2 blocks ahead (3 lines per block)
//                         2   default: T0, 4 blocks ahead
//                         3   T0, 8 blocks ahead
//                         4   T1, 4 blocks ahead
//                         5   T0, 4 blocks ahead, one bounded rolling stream across the
//                             nr contiguous rows of the multi-token Q4_K/Q5_K kernel
//                             (head-preloads 4 blocks, continues past short rows such as
//                             down nb=2, never prefetches past the weight buffer; m=1
//                             decode keeps mode 2's prefetch)
//   MOE_TURBO_Q4K_VNNI=0     use the AVX2 variant even on an AVX-VNNI CPU (A/B testing)
//   MOE_TURBO_Q4K_PER=N      optional gate/up task rows (4..32, multiple of 4; default: engine heuristic)
//   MOE_TURBO_Q4K_DPER=N     optional down task rows (4..64; default: 16)
//
// Test/benchmark overrides (atomic, -1 = follow environment):
//   moe_turbo_q4k::override_mode(int), override_prefetch(int), override_vnni(int)
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if !defined(MOE_TURBO_Q4K_EMU)
#include "strata/quant/isa.hpp"
#endif

namespace strata::poly::moe_turbo_q4k {

// ---------------------------------------------------------------------------------------
// Kernel entry points (defined by cpu_q4k_compute.inc in the AVX2 / AVX-VNNI units).

// out[r * out_stride + k] = dot_q4_K_q8_K(w + r * row_bytes, act_rows[k])
// for r in [0, nr), k in [0, m).  n must be a positive multiple of 256 and
// row_bytes == (n / 256) * 144 (GGUF Q4_K block bytes).
// Weight types: 12 (Q4_K), 13 (Q5_K), 7 (Q5_1), 8 (Q8_0).  n must be a positive
// multiple of 256 (12/13) or 32 (7/8); row_bytes must equal (n/block_elems)*block_bytes.
// out[r * out_stride + k] = dot(weight row r, activation row k), r in [0,nr), k in [0,m).
// q5k_rowdot_min: Q5_K m==1 only; false reproduces dot_q5_K_q8_K_opt (decode/projects),
// true reproduces the 8-row row_dot_q5k<1> min-lane arithmetic (down inside an iq8 run of
// length >= min_m, or products with STRATA_POLY_CPU_IQ8_MIN_M=1).
void q4k_products_avx2(int type, int n, int nr, int m, float* out, int out_stride, const uint8_t* w,
                       size_t row_bytes, const void* const* act_rows, bool q5k_rowdot_min = false) noexcept;
void q4k_products_avxvnni(int type, int n, int nr, int m, float* out, int out_stride, const uint8_t* w,
                          size_t row_bytes, const void* const* act_rows, bool q5k_rowdot_min = false) noexcept;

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
        const char* v = std::getenv("MOE_TURBO_Q4K_COMPUTE");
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
    if (ov >= 0) return ov <= 5 ? ov : 2;
    static const int env_mode = []() noexcept {
        const char* v = std::getenv("MOE_TURBO_Q4K_PREFETCH");
        if (!v || !*v) return 2;
        const int n = std::atoi(v);
        return (n >= 0 && n <= 5) ? n : 2;
    }();
    return env_mode;
}

inline bool vnni_requested() noexcept {
    const int ov = vnni_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() noexcept {
        const char* v = std::getenv("MOE_TURBO_Q4K_VNNI");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}


inline int task_rows_override() noexcept {
    static const int v = []() noexcept {
        const char* s = std::getenv("MOE_TURBO_Q4K_PER");
        if (!s || !*s) return 0;
        const int n = std::atoi(s);
        return (n >= 4 && n <= 32) ? (n - n % 4) : 0;
    }();
    return v;
}

inline int down_task_rows_override() noexcept {
    static const int v = []() noexcept {
        const char* s = std::getenv("MOE_TURBO_Q4K_DPER");
        if (!s || !*s) return 0;
        const int n = std::atoi(s);
        return (n >= 4 && n <= 64) ? n : 0;
    }();
    return v;
}

// Build + CPU check.  static inline: the macros can differ between translation units
// (e.g. a target that does not link the x86 kernel objects), so these live per TU.
static inline bool use_vnni() noexcept {
#if defined(MOE_TURBO_Q4K_EMU)
    return false;
#elif defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
    return vnni_requested() && strata::quant::isa_ok(strata::quant::Isa::AvxVnni);
#else
    return false;
#endif
}

static inline bool use_avx2() noexcept {
#if defined(MOE_TURBO_Q4K_EMU)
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

// Baseline style helpers for Q5_K (the one format whose baseline 8-row and one-row
// kernels round their min term differently).
static inline bool poly_iq8_env_enabled() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("STRATA_POLY_CPU_IQ8");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}
static inline int poly_iq8_min_m_override() noexcept {
    static const int n = []() noexcept {
        const char* v = std::getenv("STRATA_POLY_CPU_IQ8_MIN_M");
        if (v && *v) {
            const int x = std::atoi(v);
            if (x >= 1 && x <= 16) return x;
        }
        return 0;
    }();
    return n;
}
// True when the baseline engine takes its 8-row/min-lane path for Q5_K weights.
static inline bool q5k_rowdot_baseline(int n, int m) noexcept {
    if (!poly_iq8_env_enabled() || (n % 256) != 0) return false;
    const int min_m = poly_iq8_min_m_override() > 0 ? poly_iq8_min_m_override() : 2;
    return m >= min_m;
}

// Runs the selected optimized kernel.  Caller must have checked active_for() and shape.
static inline void run_q4k(int type, int n, int nr, int m, float* out, int out_stride, const uint8_t* w,
                           size_t row_bytes, const void* const* act_rows, bool q5k_rowdot_min = false) noexcept {
    (void)type; (void)n; (void)nr; (void)m; (void)out; (void)out_stride; (void)w; (void)row_bytes; (void)act_rows;
    (void)q5k_rowdot_min;
#if defined(MOE_TURBO_Q4K_EMU)
    (void)type; (void)n; (void)nr; (void)m; (void)out; (void)out_stride; (void)w; (void)row_bytes; (void)act_rows;
    (void)q5k_rowdot_min;
#else
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
    if (use_vnni()) {
        q4k_products_avxvnni(type, n, nr, m, out, out_stride, w, row_bytes, act_rows, q5k_rowdot_min);
        return;
    }
#endif
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
    q4k_products_avx2(type, n, nr, m, out, out_stride, w, row_bytes, act_rows, q5k_rowdot_min);
#endif
#endif
}

static inline int q4k_block_elems(int type) noexcept {
    return (type == 12 || type == 13) ? 256 : (type == 7 || type == 8) ? 32 : 0;
}
static inline size_t q4k_block_bytes(int type) noexcept {
    return type == 12 ? 144u : type == 13 ? 176u : type == 7 ? 24u : type == 8 ? 34u : 0u;
}
static inline bool q4k_type_supported(int type) noexcept {
    return type == 12 || type == 13 || type == 7 || type == 8;
}

// Guarded dispatch: returns true when out has been written by an optimized kernel, false
// when the caller must keep its existing baseline path.  Static inline so the macro
// configuration of the including TU decides availability; safe to call from any ISA.
static inline bool products_dispatch(int type, int n, int nr, int m, float* out, int out_stride,
                                     const uint8_t* w, size_t row_bytes,
                                     const void* const* act_rows) noexcept {
    const int blck = q4k_block_elems(type);
    if (blck == 0 || n <= 0 || (n % blck) != 0 || nr <= 0 || m <= 0) return false;
    if (!out || !w || !act_rows || out_stride < m) return false;
    if (row_bytes != static_cast<size_t>(n / blck) * q4k_block_bytes(type)) return false;
    if (!active_for(m > 1)) return false;
    bool rowdot_min = false;
    if (type == 13) {
        const bool rowdot = q5k_rowdot_baseline(n, m);
        if (m > 1 && !rowdot) return false;  // baseline would use the opt min-term for all tokens
        rowdot_min = rowdot && m == 1;
    }
    run_q4k(type, n, nr, m, out, out_stride, w, row_bytes, act_rows, rowdot_min);
    return true;
}

}  // namespace strata::poly::moe_turbo_q4k
