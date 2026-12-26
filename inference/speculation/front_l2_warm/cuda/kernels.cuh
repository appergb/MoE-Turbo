#pragma once

// Compiled in kernels.cu, after bell.cuh. A single lane polls the CPU signal
// in CTA 0. Other CTAs also check the physical bell periodically so that a
// delayed CTA 0, stale sequence or wrap cannot block them indefinitely.
// Worker warps stop on a CTA-local release/acquire flag. Weight reads are
// advisory. Neither the address span nor a prefetch instruction guarantees
// that a later projection will find the corresponding sector in L2.

#include "api.hpp"
#include "../policy/planner.hpp"

#include <cuda_runtime.h>
#if defined(_WIN32)
// cuda/atomic can include Windows headers that define the legacy far and near
// macros. The surrounding kernels use far as the name of an expert pointer.
#pragma push_macro("far")
#pragma push_macro("near")
#endif
#include <cuda/atomic>
#if defined(_WIN32)
#pragma pop_macro("near")
#pragma pop_macro("far")
#endif
#include <stdexcept>
#include <string>

namespace strata::poly {

namespace front_l2_warm_detail {

struct DeviceCounterBlock {
    unsigned long long execs;
    unsigned long long dual_execs;
    unsigned long long empty_skips;
    unsigned long long aborts;
    unsigned long long early_exits;
    unsigned long long warmed_bytes;
    unsigned long long merged_bytes;
};

__device__ DeviceCounterBlock g_dev_counters = {0ull, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull};

__device__ __forceinline__ std::uint32_t load_acquire_gpu_u32(const std::uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    std::uint32_t v = 0u;
    asm volatile("ld.acquire.gpu.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *reinterpret_cast<const volatile std::uint32_t*>(p);
#endif
}

__device__ __forceinline__ void store_release_gpu_u32(std::uint32_t* p, std::uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.u32 [%0], %1;\n" : : "l"(p), "r"(v) : "memory");
#else
    *reinterpret_cast<volatile std::uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ std::uint32_t load_cg_u32(const void* p) {
#if defined(__CUDA_ARCH__)
    std::uint32_t v = 0u;
    asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
#else
    (void) p;
    return 0u;
#endif
}

__device__ __forceinline__ std::uint32_t load_cg_l2_128_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    std::uint32_t v = 0u;
    asm volatile("ld.global.cg.L2::128B.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
#else
    return load_cg_u32(p);
#endif
}

__device__ __forceinline__ std::uint32_t load_cg_l2_256_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    std::uint32_t v = 0u;
    asm volatile("ld.global.cg.L2::256B.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
#else
    return load_cg_u32(p);
#endif
}

__device__ __forceinline__ std::uint32_t load_cg_v4_xor(const void* p) {
#if defined(__CUDA_ARCH__)
    std::uint32_t x = 0u, y = 0u, z = 0u, w = 0u;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                 : "l"(p));
    return (x ^ y) ^ (z ^ w);
#else
    (void) p;
    return 0u;
#endif
}

__device__ __forceinline__ void prefetch_l2_line(const void* p) {
#if defined(__CUDA_ARCH__)
    asm volatile("prefetch.global.L2 [%0];\n" : : "l"(p) : "memory");
#else
    (void) p;
#endif
}

__device__ __forceinline__ float4 load_cv_f4(const float* p) {
#if defined(__CUDA_ARCH__)
    float4 v{};
    asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
#else
    const volatile float* vp = p;
    return make_float4(vp[0], vp[1], vp[2], vp[3]);
#endif
}

__device__ __forceinline__ void signal_cta_done(int* s_done) {
    ::cuda::atomic_ref<int, ::cuda::thread_scope_block> ready(*s_done);
    ready.store(1, ::cuda::memory_order_release);
}

__device__ __forceinline__ bool warp_read_cta_done(int* s_done, std::uint32_t lane) {
    ::cuda::atomic_ref<int, ::cuda::thread_scope_block> ready(*s_done);
    const int r = (lane == 0u) ? ready.load(::cuda::memory_order_acquire) : 0;
#if defined(__CUDA_ARCH__)
    return __shfl_sync(0xffffffffu, r, 0) != 0;
#else
    return r != 0;
#endif
}

__device__ __forceinline__ void pause_l2_poll() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(250);
#endif
}

/// Deadlock-proof single-PCIe-poller bell wait.
/// Returns true iff bell->abort was observed.
__device__ __forceinline__ bool wait_bell_single_pcie(const ExpertBell* bell, std::uint32_t s,
                                                      std::uint32_t* done_flag) {
    if (blockIdx.x == 0u) {
        bool aborted = false;
        for (;;) {
            if (bell_peek(&bell->ack) == s) break;
            if (bell_peek(&bell->abort) != 0u) {
                aborted = true;
                break;
            }
            bell_pause();
        }
        store_release_gpu_u32(done_flag, s);
        return aborted;
    }

    unsigned iters = 0u;
    for (;;) {
        const bool hint_ready = (load_acquire_gpu_u32(done_flag) == s);
        if (hint_ready || ((iters & 15u) == 15u)) {
            if (bell_peek(&bell->ack) == s) return false;
            if (bell_peek(&bell->abort) != 0u) return true;
        }
        pause_l2_poll();
        ++iters;
    }
}

enum class KernelMode : int {
    Sector32 = 1,
    Bind128 = 2,
    Bind256 = 3,
    Full16 = 4,
    Prefetch = 5,
};

template <KernelMode KM>
__device__ __forceinline__ constexpr std::uint32_t kernel_step_bytes() {
    if constexpr (KM == KernelMode::Full16) return 16u;
    else if constexpr (KM == KernelMode::Sector32) return 32u;
    else if constexpr (KM == KernelMode::Bind128 || KM == KernelMode::Prefetch) return 128u;
    else return 256u;
}

template <KernelMode KM>
__device__ __forceinline__ std::uint32_t touch_address(const void* p) {
    if constexpr (KM == KernelMode::Sector32) {
        return load_cg_u32(p);
    } else if constexpr (KM == KernelMode::Bind128) {
        return load_cg_l2_128_u32(p);
    } else if constexpr (KM == KernelMode::Bind256) {
        return load_cg_l2_256_u32(p);
    } else if constexpr (KM == KernelMode::Full16) {
        return load_cg_v4_xor(p);
    } else {
        prefetch_l2_line(p);
        return 0u;
    }
}

}  // namespace front_l2_warm_detail

template <front_l2_warm_detail::KernelMode KM, bool TRACE>
__global__ void __launch_bounds__(moe_turbo::speculation::front_l2_warm::kThreadsPerBlock)
front_l2_warm_bell_add_kernel(const ExpertBell* bell, const std::uint32_t* __restrict__ seq,
                              const float* __restrict__ hy, float* __restrict__ acc, int n,
                              moe_turbo::speculation::front_l2_warm::WarmPlan plan,
                              std::uint32_t* __restrict__ dev_state, int bell_slot) {
    namespace fl2 = moe_turbo::speculation::front_l2_warm;
    namespace det = front_l2_warm_detail;
    const std::uint32_t s = seq[1];
    if (s == 0u) {
        if constexpr (TRACE) {
            if (blockIdx.x == 0u && threadIdx.x == 0u) {
                atomicAdd(&det::g_dev_counters.empty_skips, 1ull);
            }
        }
        return;
    }

    __shared__ int s_done;
    __shared__ std::uint32_t s_sink[fl2::kWarpsPerBlock];
    __shared__ std::uint32_t s_warmed[fl2::kWarpsPerBlock];
    __shared__ int s_early[fl2::kWarpsPerBlock];
    __shared__ int s_aborted;

    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t warp = tid >> 5u;

    if (tid == 0u) {
        s_done = 0;
        s_aborted = 0;
    }
    if (tid < static_cast<std::uint32_t>(fl2::kWarpsPerBlock)) {
        s_sink[tid] = 0u;
        s_warmed[tid] = 0u;
        s_early[tid] = 0;
    }
    __syncthreads();

    if (warp == 0u) {
        if (lane == 0u) {
            const bool aborted = det::wait_bell_single_pcie(bell, s, dev_state + bell_slot);
            if (aborted) s_aborted = 1;
            det::signal_cta_done(&s_done);
        }
    } else {
        constexpr std::uint32_t kStep = det::kernel_step_bytes<KM>();
        const fl2::Stripe st = fl2::compute_stripe(static_cast<std::uint32_t>(blockIdx.x),
                                                   static_cast<std::uint32_t>(gridDim.x), warp, kStep);
        std::uint32_t sink = 0u;
        std::uint32_t warmed = 0u;
        int early = 0;
        bool stop = det::warp_read_cta_done(&s_done, lane);
        if (stop) early = 1;

        for (std::uint32_t si = 0u; si < plan.n_slices && !stop; ++si) {
            const std::uint64_t base = plan.slices[si].ptr;
            const std::uint32_t bytes = plan.slices[si].bytes;
            std::uint32_t iter = 0u;
            for (std::uint32_t batch = st.first; batch < bytes; batch += st.stride, ++iter) {
                // Warp-uniform volatile shared s_done check every 2 iterations (zero SMEM atomics, ~1-2 us stop).
                if ((iter & 1u) == 0u && det::warp_read_cta_done(&s_done, lane)) {
                    stop = true;
                    early = 1;
                    break;
                }
                const std::uint32_t off = batch + lane * kStep;
                if (off < bytes) {
                    sink ^= det::touch_address<KM>(reinterpret_cast<const void*>(base + off));
                }
                if constexpr (TRACE) {
                    const std::uint32_t rem = bytes - batch;
                    warmed += rem < st.warp_span ? rem : st.warp_span;
                }
            }
        }

        if constexpr (KM != det::KernelMode::Prefetch) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sink ^= __shfl_xor_sync(0xffffffffu, sink, o);
            }
            if (lane == 0u) s_sink[warp] = sink;
        }
        if constexpr (TRACE) {
            if (lane == 0u) {
                s_warmed[warp] = warmed;
                s_early[warp] = early;
            }
        }
    }

    __syncthreads();

    if (tid == 0u) {
        if constexpr (KM != det::KernelMode::Prefetch) {
            std::uint32_t cta_sink = 0u;
#pragma unroll
            for (int w = 1; w < fl2::kWarpsPerBlock; ++w) cta_sink ^= s_sink[w];
            // Single L2 atomic per CTA keeps all binding loads strictly live under PTXAS and racecheck-clean.
            atomicXor(reinterpret_cast<unsigned int*>(dev_state + 2), static_cast<unsigned int>(cta_sink));
        }
        if constexpr (TRACE) {
            unsigned long long cta_warmed = 0ull;
            int cta_early = 0;
#pragma unroll
            for (int w = 1; w < fl2::kWarpsPerBlock; ++w) {
                cta_warmed += static_cast<unsigned long long>(s_warmed[w]);
                cta_early |= s_early[w];
            }
            if (cta_warmed > 0ull) atomicAdd(&det::g_dev_counters.warmed_bytes, cta_warmed);
            if (blockIdx.x == 0u) {
                atomicAdd(&det::g_dev_counters.execs, 1ull);
                if (bell_slot != 0) atomicAdd(&det::g_dev_counters.dual_execs, 1ull);
                if (s_aborted != 0) atomicAdd(&det::g_dev_counters.aborts, 1ull);
                if (cta_early != 0) atomicAdd(&det::g_dev_counters.early_exits, 1ull);
                atomicAdd(&det::g_dev_counters.merged_bytes,
                          static_cast<unsigned long long>(n > 0 ? n : 0) * sizeof(float));
            }
        }
    }

    // Acquire host writes to hy before reading; identical ordering to bell_add_kernel.
    __threadfence_system();

    const std::uint32_t gtid =
        static_cast<std::uint32_t>(blockIdx.x) * static_cast<std::uint32_t>(blockDim.x) + tid;
    const std::uint32_t gstride =
        static_cast<std::uint32_t>(gridDim.x) * static_cast<std::uint32_t>(blockDim.x);
    const std::uint32_t un = static_cast<std::uint32_t>(n);

    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(hy) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(acc) & 15u) == 0u);
    if (aligned16 && un >= 4u) {
        const std::uint32_t n4 = un >> 2u;
        float4* __restrict__ acc4 = reinterpret_cast<float4*>(acc);
        for (std::uint32_t i4 = gtid; i4 < n4; i4 += gstride) {
            const float4 h = det::load_cv_f4(hy + (static_cast<std::size_t>(i4) << 2u));
            float4 a = acc4[i4];
            a.x += h.x;
            a.y += h.y;
            a.z += h.z;
            a.w += h.w;
            acc4[i4] = a;
        }
        const std::uint32_t tail0 = n4 << 2u;
        for (std::uint32_t i = tail0 + gtid; i < un; i += gstride) {
            acc[i] += *reinterpret_cast<const volatile float*>(hy + i);
        }
    } else {
        for (std::uint32_t i = gtid; i < un; i += gstride) {
            acc[i] += *reinterpret_cast<const volatile float*>(hy + i);
        }
    }
}

template <front_l2_warm_detail::KernelMode KM>
inline void launch_front_l2_warm_mode(const ExpertBell* bell, const std::uint32_t* seq, const float* hy,
                                      float* acc, int elements,
                                      const moe_turbo::speculation::front_l2_warm::WarmPlan& plan,
                                      std::uint32_t* dev_state, int bell_slot, int blocks, bool trace,
                                      cudaStream_t st) {
    namespace fl2 = moe_turbo::speculation::front_l2_warm;
    if (trace) {
        front_l2_warm_bell_add_kernel<KM, true><<<blocks, fl2::kThreadsPerBlock, 0, st>>>(
            bell, seq, hy, acc, elements, plan, dev_state, bell_slot);
    } else {
        front_l2_warm_bell_add_kernel<KM, false><<<blocks, fl2::kThreadsPerBlock, 0, st>>>(
            bell, seq, hy, acc, elements, plan, dev_state, bell_slot);
    }
}

bool front_l2_warm_bell_add(const ExpertBell* bell, const std::uint32_t* seq, const float* hy,
                            float* acc, int elements,
                            const moe_turbo::speculation::front_l2_warm::WarmPlan& plan,
                            std::uint32_t* dev_state, int bell_slot, int blocks, bool trace,
                            void* stream) {
    namespace fl2 = moe_turbo::speculation::front_l2_warm;
    namespace det = front_l2_warm_detail;
    if (bell == nullptr || seq == nullptr || hy == nullptr || acc == nullptr || elements <= 0 ||
        !plan.valid() || dev_state == nullptr || (bell_slot != 0 && bell_slot != 1) ||
        !fl2::valid_grid_blocks(blocks)) {
        return false;
    }

    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const fl2::WarmMode mode = static_cast<fl2::WarmMode>(plan.mode);

    switch (mode) {
        case fl2::WarmMode::Sector32:
        case fl2::WarmMode::Sector32QkvOnly:
            launch_front_l2_warm_mode<det::KernelMode::Sector32>(
                bell, seq, hy, acc, elements, plan, dev_state, bell_slot, blocks, trace, st);
            break;
        case fl2::WarmMode::Bind128:
            launch_front_l2_warm_mode<det::KernelMode::Bind128>(
                bell, seq, hy, acc, elements, plan, dev_state, bell_slot, blocks, trace, st);
            break;
        case fl2::WarmMode::Bind256:
            launch_front_l2_warm_mode<det::KernelMode::Bind256>(
                bell, seq, hy, acc, elements, plan, dev_state, bell_slot, blocks, trace, st);
            break;
        case fl2::WarmMode::Full16:
            launch_front_l2_warm_mode<det::KernelMode::Full16>(
                bell, seq, hy, acc, elements, plan, dev_state, bell_slot, blocks, trace, st);
            break;
        case fl2::WarmMode::Prefetch:
            launch_front_l2_warm_mode<det::KernelMode::Prefetch>(
                bell, seq, hy, acc, elements, plan, dev_state, bell_slot, blocks, trace, st);
            break;
        default:
            return false;
    }

    // Once submitted, an asynchronous failure must never re-execute the add.
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("front_l2_warm_bell_add: ") + cudaGetErrorString(status));
    }
    return true;
}

bool front_l2_warm_read_counters(moe_turbo::speculation::front_l2_warm::DeviceCounters& out) noexcept {
    front_l2_warm_detail::DeviceCounterBlock raw{};
    if (cudaMemcpyFromSymbol(&raw, front_l2_warm_detail::g_dev_counters, sizeof(raw)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    out.execs = static_cast<std::uint64_t>(raw.execs);
    out.dual_execs = static_cast<std::uint64_t>(raw.dual_execs);
    out.empty_skips = static_cast<std::uint64_t>(raw.empty_skips);
    out.aborts = static_cast<std::uint64_t>(raw.aborts);
    out.early_exits = static_cast<std::uint64_t>(raw.early_exits);
    out.warmed_bytes = static_cast<std::uint64_t>(raw.warmed_bytes);
    out.merged_bytes = static_cast<std::uint64_t>(raw.merged_bytes);
    return true;
}

bool front_l2_warm_reset_counters() noexcept {
    const front_l2_warm_detail::DeviceCounterBlock zeros{};
    if (cudaMemcpyToSymbol(front_l2_warm_detail::g_dev_counters, &zeros, sizeof(zeros)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace strata::poly
