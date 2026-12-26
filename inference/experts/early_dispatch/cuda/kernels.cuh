#pragma once

// CUDA device kernels for the early-dispatch vertical slice.
// Included inside engine/src/poly/kernels.cu (native CUDA only, outside HIP/Metal/SYCL)
// after strata/poly/kernels.hpp, bell.cuh, and moe_grouped.hpp.
//
// Kernels:
//   1. early_router_bell_kernel<MAX_R, TRACE>:
//      Single-launch exact fusion of:
//        - Copy CTAs [0 .. copy_ctas-1]: dispatched first by GigaThread Engine;
//          copy xn_ -> pinned h_x_ with 128-bit float4 coalesced PCIe stores and
//          __threadfence_system() in parallel with the router GEMV.
//        - Router CTAs [copy_ctas .. copy_ctas+63]: 4 output rows/CTA BF16 GEMV
//          preserving the exact 0-ULP fmaf / warp_sum / 8-warp reduction order of
//          gemv_rows_bf16_vec8_kernel (4x less xn_ L2 traffic, 1 single wave on
//          36-SM RTX 4070 Laptop).
//        - Optional uncounted sh_gate CTA [copy_ctas+64]: computes B.sh_gate_inp
//          -> sg_ with exact 0-ULP order without participating in the arrival
//          barrier, so it never delays bell->ring. (Omitted when w_sh == nullptr.)
//        - Winning CTA (last of copy_ctas + 64 arriving via GPU acq_rel atomicAdd):
//          resets done_cnt=0, reads rl_ from L2 via acquire loads, executes 0-ULP
//          bit-exact route_kernel<8> (1 warp/row in parallel), runs count_picks +
//          warp-ballot cold job compaction in token/route order, fences system
//          scope, pokes bell->ring (with h_x_ already in host RAM!), and strictly
//          AFTER bell->ring builds bit-exact PolyMoeGroups in d_grp_ (for both
//          total > 0 and total == 0).
//   2. early_bell_return_vec4_kernel<TRACE>:
//      Multi-CTA fan-out bell_add using 128-bit ld.global.cv.v4.f32 PCIe loads
//      + float4 acc += hy (0-ULP bit-exact to bell_add_kernel, 4x fewer PCIe
//      read transactions than scalar volatile float).

#include "api.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::poly {

namespace early_dispatch_detail {

struct DeviceCounters {
    unsigned long long bell_execs;
    unsigned long long bell_rings;
    unsigned long long bell_empty;
    unsigned long long bell_aborts;
    unsigned long long bell_groups;
    unsigned long long return_execs;
    unsigned long long return_bytes;
};

__device__ DeviceCounters g_dev_counters = {0, 0, 0, 0, 0, 0, 0};

struct KernelParams {
    const uint16_t* w_gate;
    const uint16_t* w_sh;
    const float* x;
    float* hx;
    float* rl;
    float* sg;
    const void* const* slots;
    int32_t* ids;
    float* wts;
    ExpertBell* bell;
    uint32_t* seq;
    int32_t* uses;
    uint32_t* done_cnt;
    PolyMoeGroups* grp_out;
    int layer;
    int rows;
    int copy_ctas;
};

__device__ __forceinline__ float ed_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
    return v;
}

__device__ __forceinline__ float ed_bf16_vec8_dot8(uint4 raw, float4 a, float4 b) {
    return fmaf(__uint_as_float(raw.x << 16), a.x,
           fmaf(__uint_as_float(raw.x & 0xffff0000u), a.y,
           fmaf(__uint_as_float(raw.y << 16), a.z,
           fmaf(__uint_as_float(raw.y & 0xffff0000u), a.w,
           fmaf(__uint_as_float(raw.z << 16), b.x,
           fmaf(__uint_as_float(raw.z & 0xffff0000u), b.y,
           fmaf(__uint_as_float(raw.w << 16), b.z,
                __uint_as_float(raw.w & 0xffff0000u) * b.w)))))));
}

__device__ __forceinline__ uint32_t ed_atomic_inc_acq_rel_gpu(uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t old = 0u;
    const uint32_t one = 1u;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(ptr), "r"(one)
                 : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(ptr, 1u);
#endif
}

__device__ __forceinline__ void ed_store_u32_gpu(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
#else
    *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ float ed_ld_l2_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float v = 0.0f;
    asm volatile("ld.acquire.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *reinterpret_cast<const volatile float*>(ptr);
#endif
}

__device__ __forceinline__ float4 ed_ld_cv_f4(const float4* ptr) {
#if defined(__CUDA_ARCH__)
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
#else
    return *ptr;
#endif
}

template <int MAX_R, bool TRACE>
__global__ void __launch_bounds__(256)
early_router_bell_kernel(KernelParams p) {
#if defined(__CUDA_ARCH__)
    constexpr int kExperts = 256;
    constexpr int kUsed = 8;
    constexpr int kEmbd = 2048;
    constexpr int kRouterCtas = 64;  // 4 output rows/CTA
    constexpr int kEmbdF4 = kEmbd >> 2;  // 512

    __shared__ float s_part[8][4][MAX_R];
    __shared__ int32_t s_ids[64];
    __shared__ float s_wts[64];
    __shared__ int s_cold_cnt[8];
    __shared__ uint32_t s_grp_mask[2];
    __shared__ uint16_t s_grp[64];
    __shared__ uint16_t s_cnt[64];
    __shared__ uint16_t s_base[64];
    __shared__ int s_last;
    __shared__ int s_aborted;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blk = static_cast<int>(blockIdx.x);
    const int copy_ctas = p.copy_ctas;
    const int sh_blk = copy_ctas + kRouterCtas;
    const uint32_t expected_arrivals = static_cast<uint32_t>(sh_blk);

    // ---- Path A: Optional uncounted sh_gate_inp CTA (never delays bell->ring) ----
    if (blk == sh_blk) {
        const uint4 rw = __ldg(reinterpret_cast<const uint4*>(p.w_sh) + tid);
        const float4* x4 = reinterpret_cast<const float4*>(p.x) + (tid << 1);
        for (int t = 0; t < p.rows; ++t) {
            const float4* xr = x4 + static_cast<size_t>(t) * kEmbdF4;
            const float4 xa = __ldg(xr);
            const float4 xb = __ldg(xr + 1);
            const float acc = ed_warp_sum(ed_bf16_vec8_dot8(rw, xa, xb));
            if (lane == 0) s_part[warp][0][t] = acc;
        }
        __syncthreads();
        if (tid < p.rows) {
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) s += s_part[k][0][tid];
            p.sg[tid] = s;
        }
        return;
    }

    // ---- Path B: Early PCIe float4 copy CTAs [0 .. copy_ctas-1] ----
    if (blk < copy_ctas) {
        const int total_f4 = p.rows * kEmbdF4;
        const int stride_f4 = copy_ctas * 256;
        const float4* x4 = reinterpret_cast<const float4*>(p.x);
        float4* hx4 = reinterpret_cast<float4*>(p.hx);
        for (int idx = blk * 256 + tid; idx < total_f4; idx += stride_f4) {
            hx4[idx] = __ldg(x4 + idx);
        }
        // Every producer thread fences its own PCIe writes to system scope
        // before thread 0 publishes completion through done_cnt.
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            const uint32_t old = ed_atomic_inc_acq_rel_gpu(p.done_cnt);
            if (old == expected_arrivals - 1u) {
                ed_store_u32_gpu(p.done_cnt, 0u);
                s_last = 1;
            } else {
                s_last = 0;
            }
        }
        __syncthreads();
    } else {
        // ---- Path C: 4-output-rows/CTA 0-ULP BF16 Router GEMV CTAs ----
        const int r_blk = blk - copy_ctas;
        const int o0 = r_blk * 4;
        uint4 rw[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            rw[r] = __ldg(reinterpret_cast<const uint4*>(p.w_gate + static_cast<size_t>(o0 + r) * kEmbd) + tid);
        }
        const float4* x4 = reinterpret_cast<const float4*>(p.x) + (tid << 1);
        for (int t = 0; t < p.rows; ++t) {
            const float4* xr = x4 + static_cast<size_t>(t) * kEmbdF4;
            const float4 xa = __ldg(xr);
            const float4 xb = __ldg(xr + 1);
            const float a0 = ed_warp_sum(ed_bf16_vec8_dot8(rw[0], xa, xb));
            const float a1 = ed_warp_sum(ed_bf16_vec8_dot8(rw[1], xa, xb));
            const float a2 = ed_warp_sum(ed_bf16_vec8_dot8(rw[2], xa, xb));
            const float a3 = ed_warp_sum(ed_bf16_vec8_dot8(rw[3], xa, xb));
            if (lane == 0) {
                s_part[warp][0][t] = a0;
                s_part[warp][1][t] = a1;
                s_part[warp][2][t] = a2;
                s_part[warp][3][t] = a3;
            }
        }
        __syncthreads();
        const int out_elems = 4 * p.rows;
        for (int idx = tid; idx < out_elems; idx += 256) {
            const int r = idx / p.rows;
            const int t = idx - r * p.rows;
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) s += s_part[k][r][t];
            p.rl[static_cast<size_t>(t) * kExperts + static_cast<size_t>(o0 + r)] = s;
        }
        // Flush rl_ stores to GPU L2 before signaling arrival.
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t old = ed_atomic_inc_acq_rel_gpu(p.done_cnt);
            if (old == expected_arrivals - 1u) {
                ed_store_u32_gpu(p.done_cnt, 0u);
                s_last = 1;
            } else {
                s_last = 0;
            }
        }
        __syncthreads();
    }

    if (!s_last) return;

    // ---- Winning CTA: Exact route_kernel<8> (gate==0, norm==true, unbiased) ----
    if (tid == 0) s_aborted = (bell_peek(&p.bell->abort) != 0) ? 1 : 0;

    if (warp < p.rows) {
        const float* lg = p.rl + static_cast<size_t>(warp) * kExperts;
        float pv[8];
        float pick[8];
        float mx = -INFINITY;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int e = lane + k * 32;
            pv[k] = ed_ld_l2_f32(lg + e) * 1.0f;
            mx = fmaxf(mx, pv[k]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o, 32));
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            pv[k] = expf(pv[k] - mx);
            sum += pv[k];
        }
        const float inv = 1.0f / ed_warp_sum(sum);
#pragma unroll
        for (int k = 0; k < 8; ++k) pv[k] *= inv;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            pick[k] = pv[k] + 0.0f;
            if (!(pick[k] > -INFINITY)) {
                pick[k] = -FLT_MAX;
                pv[k] = 0.0f;
            }
        }
        float sum_w = 0.0f;
        float mine = 0.0f;
        int my_id = 0;
        for (int j = 0; j < kUsed; ++j) {
            float best = -INFINITY;
            int at = kExperts;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (pick[k] > best) {
                    best = pick[k];
                    at = lane + k * 32;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float b = __shfl_xor_sync(0xffffffffu, best, o, 32);
                const int a = __shfl_xor_sync(0xffffffffu, at, o, 32);
                if (b > best || (b == best && a < at)) {
                    best = b;
                    at = a;
                }
            }
            if (at >= kExperts) at = j;
            float pw = 0.0f;
            if (at < kExperts) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (lane + k * 32 == at) {
                        pw = pv[k];
                        pick[k] = -INFINITY;
                    }
                }
                pw = __shfl_sync(0xffffffffu, pw, at & 31, 32);
                if (!isfinite(pw)) pw = 0.0f;
            }
            sum_w += pw;
            if (lane == j) {
                mine = pw;
                my_id = at;
            }
        }
        if (lane < kUsed) {
            const int slot = warp * kUsed + lane;
            if (my_id < 0 || my_id >= kExperts) {
                p.ids[slot] = 0;
                p.wts[slot] = 0.0f;
                s_ids[slot] = 0;
                s_wts[slot] = 0.0f;
            } else {
                const float v = mine / fmaxf(sum_w, 6.103515625e-5f);
                p.ids[slot] = my_id;
                p.wts[slot] = v;
                s_ids[slot] = my_id;
                s_wts[slot] = v;
            }
        }
    }
    __syncthreads();

    // ---- Inline count_picks + warp-ballot cold job compaction + bell_poke ----
    const int rr = p.rows * kUsed;
    const bool valid = tid < rr;
    const int id = valid ? s_ids[tid] : -1;
    if (p.uses != nullptr && id >= 0 && id < kExperts) atomicAdd(p.uses + id, 1);
    const bool cold = (id >= 0 && id < kExperts && p.slots[id] == nullptr);
    const unsigned present = __ballot_sync(0xffffffffu, cold);
    if (lane == 0) s_cold_cnt[warp] = __popc(present);
    __syncthreads();

    int total = 0;
    int index = __popc(present & ((1u << lane) - 1u));
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        total += s_cold_cnt[w];
        if (w < warp) index += s_cold_cnt[w];
    }

    if (s_aborted != 0 || total == 0) {
        if (tid == 0) {
            p.seq[1] = 0u;
            if constexpr (TRACE) {
                atomicAdd(&g_dev_counters.bell_execs, 1ull);
                if (s_aborted != 0) atomicAdd(&g_dev_counters.bell_aborts, 1ull);
                else atomicAdd(&g_dev_counters.bell_empty, 1ull);
            }
        }
    } else {
        if (cold) {
            p.bell->e[index] = id;
            p.bell->row[index] = tid >> 3;
            p.bell->w[index] = s_wts[tid];
        }
        if (tid == 0) {
            p.bell->layer = p.layer;
            p.bell->n = total;
            p.bell->rows = p.rows;
        }
        // Every producer fences bell payload writes before lane 0 pokes bell->ring.
        // h_x_ was already fenced at system scope by Copy CTAs before done_cnt completed.
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            uint32_t s = ++p.seq[0];
            if (s == 0u) s = ++p.seq[0];
            bell_poke(&p.bell->ring, s);
            __threadfence_system();
            p.seq[1] = s;
            if constexpr (TRACE) {
                atomicAdd(&g_dev_counters.bell_execs, 1ull);
                atomicAdd(&g_dev_counters.bell_rings, 1ull);
            }
        }
    }

    // ---- Post-Ring PolyMoeGroups dedup (strictly AFTER bell_poke, also runs when total==0) ----
    if constexpr (MAX_R > 1) {
        if (p.grp_out != nullptr && p.rows > 1 && rr <= 64) {
            int prev = 0;
            int lead = tid;
            int is_lead = 0;
            const int32_t ex = (tid < rr) ? s_ids[tid] : -1;
            if (tid < rr) {
                for (int k = 0; k < tid; ++k) {
                    if (s_ids[k] == ex) {
                        if (prev == 0) lead = k;
                        ++prev;
                    }
                }
                if (prev == 0) {
                    is_lead = 1;
                    lead = tid;
                }
            }
            const uint32_t wm = __ballot_sync(0xffffffffu, is_lead != 0);
            if (warp < 2 && lane == 0) s_grp_mask[warp] = wm;
            __syncthreads();

            const int ng = __popc(s_grp_mask[0]) + __popc(s_grp_mask[1]);
            if (tid == 0) p.grp_out->n_groups = ng;
            if (is_lead) {
                const uint32_t below = (lane == 0) ? 0u : ((1u << lane) - 1u);
                const int g = (warp == 0 ? 0 : __popc(s_grp_mask[0])) + __popc(s_grp_mask[warp] & below);
                s_grp[tid] = static_cast<uint16_t>(g);
                int cnt = 1;
                for (int k = tid + 1; k < rr; ++k) {
                    if (s_ids[k] == ex) ++cnt;
                }
                p.grp_out->grp_expert[g] = ex;
                s_cnt[g] = static_cast<uint16_t>(cnt);
            }
            __syncthreads();

            if (tid == 0) {
                uint16_t acc = 0u;
                for (int g = 0; g < ng; ++g) {
                    p.grp_out->grp_start[g] = acc;
                    s_base[g] = acc;
                    acc = static_cast<uint16_t>(acc + s_cnt[g]);
                }
                p.grp_out->grp_start[ng] = acc;
                if constexpr (TRACE) atomicAdd(&g_dev_counters.bell_groups, 1ull);
            }
            __syncthreads();

            if (tid < rr) {
                const int g = static_cast<int>(s_grp[lead]);
                const int pos = static_cast<int>(s_base[g]) + prev;
                p.grp_out->ent_slot[pos] = static_cast<uint16_t>(tid);
                p.grp_out->ent_tok[pos] = static_cast<uint16_t>(tid >> 3);
            }
        }
    }
#else
    (void) p;
#endif
}

template <bool TRACE>
__global__ void __launch_bounds__(512)
early_bell_return_vec4_kernel(const ExpertBell* bell, const uint32_t* __restrict__ seq,
                              const float* __restrict__ hy, float* __restrict__ acc, int n) {
#if defined(__CUDA_ARCH__)
    const uint32_t expected = seq[1];
    if (expected == 0u) return;
    if (threadIdx.x == 0) bell_wait(bell, expected);
    __syncthreads();
    __threadfence_system();
    const int n4 = n >> 2;
    const float4* __restrict__ hy4 = reinterpret_cast<const float4*>(hy);
    float4* __restrict__ acc4 = reinterpret_cast<float4*>(acc);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n4; i += stride) {
        const float4 h = ed_ld_cv_f4(hy4 + i);
        float4 a = acc4[i];
        a.x += h.x;
        a.y += h.y;
        a.z += h.z;
        a.w += h.w;
        acc4[i] = a;
    }
    if constexpr (TRACE) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            atomicAdd(&g_dev_counters.return_execs, 1ull);
            atomicAdd(&g_dev_counters.return_bytes, static_cast<unsigned long long>(n) * sizeof(float));
        }
    }
#else
    (void) bell; (void) seq; (void) hy; (void) acc; (void) n;
#endif
}

template <bool TRACE>
inline void dispatch_router_bell_rows(const KernelParams& p, unsigned grid_x, cudaStream_t s) {
    if (p.rows == 1) {
        early_router_bell_kernel<1, TRACE><<<grid_x, 256, 0, s>>>(p);
    } else if (p.rows == 2) {
        early_router_bell_kernel<2, TRACE><<<grid_x, 256, 0, s>>>(p);
    } else if (p.rows <= 4) {
        early_router_bell_kernel<4, TRACE><<<grid_x, 256, 0, s>>>(p);
    } else {
        early_router_bell_kernel<8, TRACE><<<grid_x, 256, 0, s>>>(p);
    }
}

}  // namespace early_dispatch_detail

bool early_router_bell_launch(const EarlyRouterBellArgs& args, void* stream) {
    if (args.w_gate == nullptr || args.x == nullptr || args.hx == nullptr ||
        args.rl == nullptr || args.slots == nullptr || args.ids == nullptr ||
        args.wts == nullptr || args.bell == nullptr || args.seq == nullptr ||
        args.done_cnt == nullptr) {
        return false;
    }
    if (args.rows < 1 || args.rows > 8 || args.copy_ctas < 1 || args.copy_ctas > 8) return false;
    if (args.w_sh != nullptr && args.sg == nullptr) return false;
    const auto a16 = [](const void* p) noexcept { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u; };
    if (!a16(args.w_gate) || !a16(args.x) || !a16(args.hx)) return false;
    if (args.w_sh != nullptr && !a16(args.w_sh)) return false;

    early_dispatch_detail::KernelParams p{};
    p.w_gate = static_cast<const uint16_t*>(args.w_gate);
    p.w_sh = static_cast<const uint16_t*>(args.w_sh);
    p.x = args.x;
    p.hx = args.hx;
    p.rl = args.rl;
    p.sg = args.sg;
    p.slots = args.slots;
    p.ids = args.ids;
    p.wts = args.wts;
    p.bell = args.bell;
    p.seq = args.seq;
    p.uses = args.uses;
    p.done_cnt = args.done_cnt;
    p.grp_out = (args.rows > 1) ? args.grp_out : nullptr;
    p.layer = args.layer;
    p.rows = args.rows;
    p.copy_ctas = args.copy_ctas;

    const unsigned grid_x = static_cast<unsigned>(args.copy_ctas + 64 + (args.w_sh != nullptr ? 1 : 0));
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (args.trace) {
        early_dispatch_detail::dispatch_router_bell_rows<true>(p, grid_x, s);
    } else {
        early_dispatch_detail::dispatch_router_bell_rows<false>(p, grid_x, s);
    }
    if (const cudaError_t status = cudaGetLastError(); status != cudaSuccess) {
        throw std::runtime_error(std::string("early_router_bell_launch: ") + cudaGetErrorString(status));
    }
    return true;
}

bool early_bell_return_vec4(const ExpertBell* bell, const std::uint32_t* seq,
                            const float* hy, float* acc, int elements, int blocks,
                            bool trace, void* stream) {
    if (bell == nullptr || seq == nullptr || hy == nullptr || acc == nullptr) return false;
    if (elements <= 0 || (elements & 3) != 0 || blocks < 1) return false;
    if (((reinterpret_cast<std::uintptr_t>(hy) | reinterpret_cast<std::uintptr_t>(acc)) & 15u) != 0u) return false;

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (trace) {
        early_dispatch_detail::early_bell_return_vec4_kernel<true><<<static_cast<unsigned>(blocks), 512, 0, s>>>(
            bell, seq, hy, acc, elements);
    } else {
        early_dispatch_detail::early_bell_return_vec4_kernel<false><<<static_cast<unsigned>(blocks), 512, 0, s>>>(
            bell, seq, hy, acc, elements);
    }
    if (const cudaError_t status = cudaGetLastError(); status != cudaSuccess) {
        throw std::runtime_error(std::string("early_bell_return_vec4: ") + cudaGetErrorString(status));
    }
    return true;
}

bool early_dispatch_read_device_counters(EarlyDispatchDeviceCounters& out) noexcept {
    early_dispatch_detail::DeviceCounters raw{};
    if (cudaMemcpyFromSymbol(&raw, early_dispatch_detail::g_dev_counters, sizeof(raw)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    out.bell_execs = static_cast<std::uint64_t>(raw.bell_execs);
    out.bell_rings = static_cast<std::uint64_t>(raw.bell_rings);
    out.bell_empty = static_cast<std::uint64_t>(raw.bell_empty);
    out.bell_aborts = static_cast<std::uint64_t>(raw.bell_aborts);
    out.bell_groups = static_cast<std::uint64_t>(raw.bell_groups);
    out.return_execs = static_cast<std::uint64_t>(raw.return_execs);
    out.return_bytes = static_cast<std::uint64_t>(raw.return_bytes);
    return true;
}

bool early_dispatch_reset_device_counters() noexcept {
    const early_dispatch_detail::DeviceCounters zero{};
    if (cudaMemcpyToSymbol(early_dispatch_detail::g_dev_counters, &zero, sizeof(zero)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace strata::poly
