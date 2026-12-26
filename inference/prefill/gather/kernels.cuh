#pragma once

// Opt-in CUDA sm_89-targeted gather-add kernels for prefill token-aggregated MoE
// (MOE_TURBO_PREFILL_GATHER=1).
//
// Targets the concrete hardware bottlenecks measured on RTX 4070 Laptop (AD106,
// sm_89, 36 SMs, 32 MiB L2, 237 GB/s GDDR6) on Qwen4-35B-A3B (n_embd=2048,
// n4=512, ~3500 rows / 28.7 MiB dx per launch, 165.4 MiB cold acc):
//   1. Streaming / evict-first L1/L2 cache control (__ldcs/__stcs or sm_80+
//      createpolicy L2::evict_first + L1::no_allocate + L2::256B acc prefetch)
//      prevents cold acc R+W (~52.9 MiB) from evicting hot unread dx (~28.7 MiB)
//      out of the 32 MiB L2 cache mid-kernel.
//   2. Hoists cold acc4 loads BEFORE row_idx/row_w/dx4 gather so the ~450-cycle
//      GDDR6 miss overlaps with CSR metadata reads, L2 dx4 loads, and FMAs.
//   3. Maps 1 CTA per token covering full n4=512 (256x2 for 100% occupancy or
//      128x4 for 4x ILP), halving/quartering CTA count and CSR metadata traffic,
//      with zero-loop deg==1 (~84-92%) and deg==2 (~7.5-14%) fast paths.
//   4. Strictly preserves stock per-token FMA order (__fmaf_rn from +0.0f in
//      exact p=p0..p1-1 order) and separate final addition (__fadd_rn(a, s))
//      preventing NVCC -fmad contraction -> 0-ULP bit-for-bit identical FP32.
//
// Zero extra VRAM; default OFF; clean fallback to stock kernels on any error or
// ineligible shape/alignment/CC.

#include "runtime.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace moe_turbo::prefill::gather {

namespace detail {

inline int cached_compute_major() noexcept {
    static std::atomic<int> cc_major[kMaxDevices];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
        (void) cudaGetLastError();
        return 0;
    }
    int cached = cc_major[dev].load(std::memory_order_relaxed);
    if (cached > 0) return cached;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || major <= 0) {
        (void) cudaGetLastError();
        return 0;
    }
    cc_major[dev].store(major, std::memory_order_relaxed);
    return major;
}

__device__ __forceinline__ unsigned long long make_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIPCC__)
    unsigned long long policy = 0ull;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

template <CachePolicy Policy>
__device__ __forceinline__ float4 load_dx4(const float4* ptr, unsigned long long policy) {
    if constexpr (Policy == CachePolicy::kStreamingCs) {
        (void) policy;
        return __ldcs(ptr);
    } else if constexpr (Policy == CachePolicy::kL2EvictFirst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIPCC__)
        float4 v;
        asm("ld.global.L1::no_allocate.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
            : "l"(ptr), "l"(policy));
        return v;
#else
        (void) policy;
        return __ldcs(ptr);
#endif
    } else {
        (void) policy;
        return *ptr;
    }
}

template <CachePolicy Policy>
__device__ __forceinline__ float4 load_acc4(const float4* ptr, unsigned long long policy) {
    if constexpr (Policy == CachePolicy::kStreamingCs) {
        (void) policy;
        return __ldcs(ptr);
    } else if constexpr (Policy == CachePolicy::kL2EvictFirst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIPCC__)
        float4 v;
        asm("ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
            : "l"(ptr), "l"(policy));
        return v;
#else
        (void) policy;
        return __ldcs(ptr);
#endif
    } else {
        (void) policy;
        return *ptr;
    }
}

template <CachePolicy Policy>
__device__ __forceinline__ void store_acc4(float4* ptr, float4 v, unsigned long long policy) {
    if constexpr (Policy == CachePolicy::kStreamingCs) {
        (void) policy;
        __stcs(ptr, v);
    } else if constexpr (Policy == CachePolicy::kL2EvictFirst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIPCC__)
        asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;"
                     :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(policy)
                     : "memory");
#else
        (void) policy;
        __stcs(ptr, v);
#endif
    } else {
        (void) policy;
        *ptr = v;
    }
}

__device__ __forceinline__ float4 fma4_exact(float4 xv, float w, float4 s) {
    float4 out;
    out.x = __fmaf_rn(xv.x, w, s.x);
    out.y = __fmaf_rn(xv.y, w, s.y);
    out.z = __fmaf_rn(xv.z, w, s.z);
    out.w = __fmaf_rn(xv.w, w, s.w);
    return out;
}

__device__ __forceinline__ float4 add4_exact(float4 a, float4 s) {
    float4 out;
    out.x = __fadd_rn(a.x, s.x);
    out.y = __fadd_rn(a.y, s.y);
    out.z = __fadd_rn(a.z, s.z);
    out.w = __fadd_rn(a.w, s.w);
    return out;
}

// Specialized full-row CTA kernel for n4 == 512 (Qwen4-35B-A3B n_embd == 2048).
// kBlock * kUnroll == 512: zero bounds branches, zero outer tile loop.
template <int kBlock, int kUnroll, int kMinBlocksPerSm, CachePolicy Policy>
__launch_bounds__(kBlock, kMinBlocksPerSm) __global__
void moe_gather_add_opt_512_kernel(const float4* __restrict__ dx4, const std::int32_t* __restrict__ tok_ids,
                                   const std::int32_t* __restrict__ tok_off,
                                   const std::int32_t* __restrict__ row_idx, const float* __restrict__ row_w,
                                   float4* __restrict__ acc4, int n_tok, int reverse_order) {
    static_assert(kBlock * kUnroll == kFastN4, "specialized 512 kernel requires kBlock * kUnroll == 512");
    const unsigned long long policy =
        (Policy == CachePolicy::kL2EvictFirst) ? make_l2_evict_first_policy() : 0ull;
    const int tid = static_cast<int>(threadIdx.x);

    for (int step = static_cast<int>(blockIdx.x); step < n_tok; step += static_cast<int>(gridDim.x)) {
        const int i = reverse_order ? (n_tok - 1 - step) : step;
        const int p0 = __ldg(tok_off + i);
        const int p1 = __ldg(tok_off + i + 1);
        const int deg = p1 - p0;
        if (deg <= 0) continue;

        const std::size_t tok_base = static_cast<std::size_t>(__ldg(tok_ids + i)) * static_cast<std::size_t>(kFastN4);

        // Hoist cold acc4 loads BEFORE dx4 gather so the ~450-cycle DRAM miss
        // overlaps CSR metadata reads, L2 dx4 reads, and FMAs.
        float4 a[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int c4 = tid + u * kBlock;
            a[u] = load_acc4<Policy>(acc4 + tok_base + static_cast<std::size_t>(c4), policy);
        }

        if (deg == 1) {
            const std::size_t r0_base =
                static_cast<std::size_t>(__ldg(row_idx + p0)) * static_cast<std::size_t>(kFastN4);
            const float w0 = __ldg(row_w + p0);
            float4 x0[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const int c4 = tid + u * kBlock;
                x0[u] = load_dx4<Policy>(dx4 + r0_base + static_cast<std::size_t>(c4), policy);
            }
            const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const int c4 = tid + u * kBlock;
                const float4 s = fma4_exact(x0[u], w0, zero4);
                store_acc4<Policy>(acc4 + tok_base + static_cast<std::size_t>(c4), add4_exact(a[u], s), policy);
            }
            continue;
        }

        if (deg == 2) {
            const std::size_t r0_base =
                static_cast<std::size_t>(__ldg(row_idx + p0)) * static_cast<std::size_t>(kFastN4);
            const float w0 = __ldg(row_w + p0);
            const std::size_t r1_base =
                static_cast<std::size_t>(__ldg(row_idx + p0 + 1)) * static_cast<std::size_t>(kFastN4);
            const float w1 = __ldg(row_w + p0 + 1);
            const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if constexpr (kUnroll <= 2) {
                // 256x2: issue x0 and x1 concurrently alongside hoisted acc4 (24 float regs total).
                float4 x0[kUnroll];
                float4 x1[kUnroll];
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const int c4 = tid + u * kBlock;
                    x0[u] = load_dx4<Policy>(dx4 + r0_base + static_cast<std::size_t>(c4), policy);
                    x1[u] = load_dx4<Policy>(dx4 + r1_base + static_cast<std::size_t>(c4), policy);
                }
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const int c4 = tid + u * kBlock;
                    float4 s = fma4_exact(x0[u], w0, zero4);
                    s = fma4_exact(x1[u], w1, s);
                    store_acc4<Policy>(acc4 + tok_base + static_cast<std::size_t>(c4), add4_exact(a[u], s), policy);
                }
            } else {
                // 128x4: consume x0 before loading x1 to keep register count <= 48 for high sm_89 occupancy.
                float4 x0[kUnroll];
                float4 s[kUnroll];
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const int c4 = tid + u * kBlock;
                    x0[u] = load_dx4<Policy>(dx4 + r0_base + static_cast<std::size_t>(c4), policy);
                }
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    s[u] = fma4_exact(x0[u], w0, zero4);
                }
                float4 x1[kUnroll];
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const int c4 = tid + u * kBlock;
                    x1[u] = load_dx4<Policy>(dx4 + r1_base + static_cast<std::size_t>(c4), policy);
                }
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const int c4 = tid + u * kBlock;
                    s[u] = fma4_exact(x1[u], w1, s[u]);
                    store_acc4<Policy>(acc4 + tok_base + static_cast<std::size_t>(c4), add4_exact(a[u], s[u]), policy);
                }
            }
            continue;
        }

        // deg >= 3: exact p = p0 .. p1 - 1 FMA order, hoisted acc4 already in flight.
        float4 s[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            s[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        for (int p = p0; p < p1; ++p) {
            const std::size_t r_base =
                static_cast<std::size_t>(__ldg(row_idx + p)) * static_cast<std::size_t>(kFastN4);
            const float w = __ldg(row_w + p);
            float4 xv[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const int c4 = tid + u * kBlock;
                xv[u] = load_dx4<Policy>(dx4 + r_base + static_cast<std::size_t>(c4), policy);
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                s[u] = fma4_exact(xv[u], w, s[u]);
            }
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int c4 = tid + u * kBlock;
            store_acc4<Policy>(acc4 + tok_base + static_cast<std::size_t>(c4), add4_exact(a[u], s[u]), policy);
        }
    }
}

// Generic aligned float4 CTA kernel for any n4 (n_embd % 4 == 0, n4 != 512).
template <int kBlock, int kUnroll, int kMinBlocksPerSm, CachePolicy Policy>
__launch_bounds__(kBlock, kMinBlocksPerSm) __global__
void moe_gather_add_opt_generic_kernel(const float4* __restrict__ dx4, const std::int32_t* __restrict__ tok_ids,
                                       const std::int32_t* __restrict__ tok_off,
                                       const std::int32_t* __restrict__ row_idx, const float* __restrict__ row_w,
                                       float4* __restrict__ acc4, int n4, int n_tok, int reverse_order) {
    const unsigned long long policy =
        (Policy == CachePolicy::kL2EvictFirst) ? make_l2_evict_first_policy() : 0ull;
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t stride = static_cast<std::size_t>(n4);
    constexpr int kTile = kBlock * kUnroll;

    for (int step = static_cast<int>(blockIdx.x); step < n_tok; step += static_cast<int>(gridDim.x)) {
        const int i = reverse_order ? (n_tok - 1 - step) : step;
        const int p0 = __ldg(tok_off + i);
        const int p1 = __ldg(tok_off + i + 1);
        const int deg = p1 - p0;
        if (deg <= 0) continue;

        const std::size_t tok_base = static_cast<std::size_t>(__ldg(tok_ids + i)) * stride;

        for (int tile = 0; tile < n4; tile += kTile) {
            float4 a[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const int c4 = tile + tid + u * kBlock;
                if (c4 < n4) {
                    a[u] = load_acc4<Policy>(acc4 + tok_base + static_cast<std::size_t>(c4), policy);
                }
            }

            if (deg == 1) {
                const std::size_t r0_base = static_cast<std::size_t>(__ldg(row_idx + p0)) * stride;
                const float w0 = __ldg(row_w + p0);
                float4 x0[kUnroll];
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const int c4 = tile + tid + u * kBlock;
                    if (c4 < n4) {
                        x0[u] = load_dx4<Policy>(dx4 + r0_base + static_cast<std::size_t>(c4), policy);
                    }
                }
                const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const int c4 = tile + tid + u * kBlock;
                    if (c4 < n4) {
                        const float4 s = fma4_exact(x0[u], w0, zero4);
                        store_acc4<Policy>(acc4 + tok_base + static_cast<std::size_t>(c4), add4_exact(a[u], s), policy);
                    }
                }
                continue;
            }

            float4 s[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                s[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            for (int p = p0; p < p1; ++p) {
                const std::size_t r_base = static_cast<std::size_t>(__ldg(row_idx + p)) * stride;
                const float w = __ldg(row_w + p);
                float4 xv[kUnroll];
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const int c4 = tile + tid + u * kBlock;
                    if (c4 < n4) {
                        xv[u] = load_dx4<Policy>(dx4 + r_base + static_cast<std::size_t>(c4), policy);
                    }
                }
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const int c4 = tile + tid + u * kBlock;
                    if (c4 < n4) {
                        s[u] = fma4_exact(xv[u], w, s[u]);
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const int c4 = tile + tid + u * kBlock;
                if (c4 < n4) {
                    store_acc4<Policy>(acc4 + tok_base + static_cast<std::size_t>(c4), add4_exact(a[u], s[u]), policy);
                }
            }
        }
    }
}

template <int kBlock, int kUnroll, int kMinBlocksPerSm, CachePolicy Policy>
inline void launch_variant_policy(const float4* dx4, const std::int32_t* tok_ids, const std::int32_t* tok_off,
                                  const std::int32_t* row_idx, const float* row_w, float4* acc4, int n4, int n_tok,
                                  bool fast_512, int reverse_order, cudaStream_t stream) {
    const int gx = n_tok < 1048576 ? n_tok : 1048576;
    if (fast_512) {
        moe_gather_add_opt_512_kernel<kBlock, kUnroll, kMinBlocksPerSm, Policy>
            <<<dim3(static_cast<unsigned int>(gx)), static_cast<unsigned int>(kBlock), 0, stream>>>(
                dx4, tok_ids, tok_off, row_idx, row_w, acc4, n_tok, reverse_order);
    } else {
        moe_gather_add_opt_generic_kernel<kBlock, kUnroll, kMinBlocksPerSm, Policy>
            <<<dim3(static_cast<unsigned int>(gx)), static_cast<unsigned int>(kBlock), 0, stream>>>(
                dx4, tok_ids, tok_off, row_idx, row_w, acc4, n4, n_tok, reverse_order);
    }
}

template <int kBlock, int kUnroll, int kMinBlocksPerSm>
inline void dispatch_policy(CachePolicy policy, const float4* dx4, const std::int32_t* tok_ids,
                            const std::int32_t* tok_off, const std::int32_t* row_idx, const float* row_w,
                            float4* acc4, int n4, int n_tok, bool fast_512, int reverse_order, cudaStream_t stream) {
    switch (policy) {
        case CachePolicy::kStreamingCs:
            launch_variant_policy<kBlock, kUnroll, kMinBlocksPerSm, CachePolicy::kStreamingCs>(
                dx4, tok_ids, tok_off, row_idx, row_w, acc4, n4, n_tok, fast_512, reverse_order, stream);
            return;
        case CachePolicy::kL2EvictFirst:
            launch_variant_policy<kBlock, kUnroll, kMinBlocksPerSm, CachePolicy::kL2EvictFirst>(
                dx4, tok_ids, tok_off, row_idx, row_w, acc4, n4, n_tok, fast_512, reverse_order, stream);
            return;
        case CachePolicy::kNormal:
            launch_variant_policy<kBlock, kUnroll, kMinBlocksPerSm, CachePolicy::kNormal>(
                dx4, tok_ids, tok_off, row_idx, row_w, acc4, n4, n_tok, fast_512, reverse_order, stream);
            return;
    }
}

}  // namespace detail

// Entry point called from strata::poly::moe_gather_add() in kernels.cu.
// Returns true iff the optimized kernel launched; returns false on default-OFF
// or any ineligible shape/alignment/CC so the caller falls back cleanly to stock.
inline bool try_launch_cuda_moe_gather_add(const float* dx, const std::int32_t* tok_ids,
                                           const std::int32_t* tok_off, const std::int32_t* row_idx,
                                           const float* row_w, float* acc, int n_embd, int n_tok, int n_rows,
                                           int acc_rows, cudaStream_t stream) noexcept {
    Runtime& rt = process_runtime();
    const Config cfg = rt.config();
    if (!cfg.enabled || cfg.malformed) {
        rt.record_fallback(cfg.malformed ? FallbackReason::MalformedEnv : FallbackReason::Disabled);
        return false;
    }

    LaunchRequest req{};
    req.dx = dx;
    req.tok_ids = tok_ids;
    req.tok_off = tok_off;
    req.row_idx = row_idx;
    req.row_w = row_w;
    req.acc = acc;
    req.n_embd = n_embd;
    req.n_tok = n_tok;
    req.n_rows = n_rows;
    req.acc_rows = acc_rows;
    req.compute_major = detail::cached_compute_major();
    req.cuda_backend = true;

    const EligibilityDecision dec = rt.evaluate_launch(req);
    if (!dec.eligible) return false;

    const float4* dx4 = reinterpret_cast<const float4*>(dx);
    float4* acc4 = reinterpret_cast<float4*>(acc);
    const int reverse_order = (dec.order == DispatchOrder::kReverse) ? 1 : 0;

    if (dec.variant == KernelVariant::k128x4) {
        detail::dispatch_policy<128, 4, 10>(dec.cache, dx4, tok_ids, tok_off, row_idx, row_w, acc4, dec.n4, n_tok,
                                            dec.fast_512, reverse_order, stream);
    } else {
        detail::dispatch_policy<256, 2, 6>(dec.cache, dx4, tok_ids, tok_off, row_idx, row_w, acc4, dec.n4, n_tok,
                                           dec.fast_512, reverse_order, stream);
    }
    rt.record_launch(dec, n_embd, n_tok, n_rows);
    return true;
}

}  // namespace moe_turbo::prefill::gather
