#pragma once

// Included inside engine/src/poly/kernels.cu (CUDA only, top-level before the
// strata::poly namespace) after bell.cuh and cuda_runtime.h.
//
// Doorbell wait + next-layer Q8 projection L2 prefetch:
//   - thread 0 keeps the exact bell_wait() polling cadence;
//   - idle warps issue prefetch.global.L2 at 32, 64 or 128 byte intervals
//     inside each aligned slice while the bell is outstanding, stopping as soon as
//     thread 0 publishes completion through shared memory;
//   - after the barrier the original volatile system-fenced acc += hy loop runs
//     unchanged, so numeric bytes and all fallbacks match bell_add_kernel.
// No output buffer, activation, scale, routing or weight byte is modified.

#include "verify_q8_api.hpp"
#include "verify_q8_policy.hpp"

#include <cuda_runtime.h>
#include <stdexcept>

namespace strata::poly {

namespace verify_q8_detail {

__device__ unsigned long long g_execs = 0;
__device__ unsigned long long g_bytes = 0;

__device__ __forceinline__ void prefetch_l2_line(const void* p) {
#if defined(__CUDA_ARCH__)
    asm volatile("prefetch.global.L2 [%0];\n" : : "l"(p) : "memory");
#else
    (void)p;
#endif
}

}  // namespace verify_q8_detail

template <unsigned Spacing>
__global__ void __launch_bounds__(512)
verify_q8_bell_add_kernel(const ExpertBell* bell, const uint32_t* __restrict__ seq, const float* hy,
                          float* __restrict__ acc, int n,
                          moe_turbo::speculation::projection::PrefetchDesc desc) {
#if defined(__CUDA_ARCH__)
    const uint32_t s = seq[1];
    if (s == 0) return;
    // Only warp leaders poll. All lanes of a warp participate in each
    // shuffle, including the final partial group of cache lines.
    __shared__ int done;
    __shared__ unsigned int attempted[16];
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp = threadIdx.x >> 5u;
    if (threadIdx.x == 0) done = 0;
    __syncthreads();
    if (threadIdx.x == 0) {
        bell_wait(bell, s);
        atomicExch(&done, 1);
    } else if (warp > 0) {
        constexpr unsigned int span = 32 * Spacing;
        const auto stripe =
            moe_turbo::speculation::projection::hint_stripe(blockIdx.x, gridDim.x, warp, Spacing);
        unsigned int requested = 0;
        bool stop = false;
        for (unsigned int si = 0; si < desc.n_slices && !stop; ++si) {
            const unsigned long long base = desc.slices[si].ptr;
            const unsigned int bytes = desc.slices[si].bytes;
            for (unsigned int batch = stripe.first; batch < bytes; batch += stripe.stride) {
                const int ready = lane == 0 ? atomicAdd(&done, 0) : 0;
                if (__shfl_sync(0xffffffffu, ready, 0)) {
                    stop = true;
                    break;
                }
                const unsigned int off = batch + lane * Spacing;
                if (off < bytes)
                    verify_q8_detail::prefetch_l2_line(reinterpret_cast<const void*>(base + off));
                requested += bytes - batch < span ? bytes - batch : span;
            }
        }
        if (lane == 0) attempted[warp] = requested;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int sum = 0;
        for (unsigned int w = 1; w < blockDim.x / 32; ++w) sum += attempted[w];
        if (blockIdx.x == 0) atomicAdd(&verify_q8_detail::g_execs, 1ull);
        atomicAdd(&verify_q8_detail::g_bytes, static_cast<unsigned long long>(sum));
    }
    __threadfence_system();
    const auto stride = static_cast<unsigned int>(gridDim.x * blockDim.x);
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < static_cast<unsigned>(n); i += stride) {
        acc[i] += *(volatile const float*)(hy + i);
    }
#else
    (void)bell;
    (void)seq;
    (void)hy;
    (void)acc;
    (void)n;
    (void)desc;
#endif
}

__global__ void __launch_bounds__(256)
verify_q8_prefetch_only_kernel(moe_turbo::speculation::projection::PrefetchDesc desc) {
#if defined(__CUDA_ARCH__)
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int nthr = gridDim.x * blockDim.x;
    for (unsigned int si = 0; si < desc.n_slices; ++si) {
        const unsigned long long base = desc.slices[si].ptr;
        const unsigned int bytes = desc.slices[si].bytes;
        for (unsigned int off = tid * 128u; off < bytes; off += nthr * 128u) {
            verify_q8_detail::prefetch_l2_line(reinterpret_cast<const void*>(base + off));
        }
    }
#else
    (void)desc;
#endif
}

bool verify_q8_bell_add(const ExpertBell* bell, const std::uint32_t* sequence, const float* result, float* acc,
                        int elements, const moe_turbo::speculation::projection::PrefetchDesc& desc, void* stream,
                        int blocks, unsigned spacing) {
    if (bell == nullptr || sequence == nullptr || result == nullptr || acc == nullptr || elements <= 0 ||
        !desc.valid())
        return false;
    if (blocks == 0) blocks = moe_turbo::speculation::projection::projection_grid();
    if (blocks < 1 || blocks > 16 || (blocks & (blocks - 1))) return false;
    if (!spacing) spacing = moe_turbo::speculation::projection::hint_spacing();
    const auto st = reinterpret_cast<cudaStream_t>(stream);
    switch (spacing) {
        case 32:
            verify_q8_bell_add_kernel<32><<<blocks, 512, 0, st>>>(bell, sequence, result, acc, elements, desc);
            break;
        case 64:
            verify_q8_bell_add_kernel<64><<<blocks, 512, 0, st>>>(bell, sequence, result, acc, elements, desc);
            break;
        case 128:
            verify_q8_bell_add_kernel<128><<<blocks, 512, 0, st>>>(bell, sequence, result, acc, elements, desc);
            break;
        default: return false;
    }
    // Once submitted, an asynchronous failure must never re-execute the add.
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return true;
}

bool verify_q8_prefetch_only(const moe_turbo::speculation::projection::PrefetchDesc& desc, void* stream) {
    if (!desc.valid()) return false;
    verify_q8_prefetch_only_kernel<<<8, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(desc);
    // Once submitted, an asynchronous failure must never re-execute the add.
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return true;
}

void verify_q8_report_telemetry() {
    namespace vq = moe_turbo::speculation::projection;
    if (!vq::enabled()) return;
    unsigned long long execs = 0;
    unsigned long long bytes = 0;
    bool ok = cudaMemcpyFromSymbol(&execs, verify_q8_detail::g_execs, sizeof(execs)) == cudaSuccess;
    if (!ok) (void)cudaGetLastError();
    if (ok) {
        ok = cudaMemcpyFromSymbol(&bytes, verify_q8_detail::g_bytes, sizeof(bytes)) == cudaSuccess;
        if (!ok) (void)cudaGetLastError();
    }
    vq::report_if_enabled(ok ? static_cast<std::uint64_t>(execs) : 0u,
                          ok ? static_cast<std::uint64_t>(bytes) : 0u, ok);
}

}  // namespace strata::poly
