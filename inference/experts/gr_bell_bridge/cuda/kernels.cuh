#pragma once

// CUDA device kernels for the gr_bell_bridge vertical slice.
// Included inside engine/src/poly/qwen4.cu (native CUDA only, inside namespace strata::poly,
// where STRATA_Q81_FASTMATH_DIV == 1, Q80B, QB, q8_put, q4_sigmoid, load_int_b2, warp_sum,
// warp_max, pdl_trigger, pdl_wait, launch_pdl, bell_peek, bell_poke, and PolyMoeGroups are defined).
//
// Architecture:
//   1. gr_bell_bridge_kernel<MAX_T, TRACE> (grid=64, block=512 = 16 warps):
//      - Stage 0: Loads pre-quantized lo_xq OR inline-quantizes lo_f32 into SMEM Q8_1
//                 (0-ULP identical to q4_gr_quant_lo_pdl + q8_put, eliminating that launch on rows 1..8).
//      - Stage 1: Computes 0-ULP Q8_0 GR up-projection + sigmoid gate + stream mean for 32 cols/CTA
//                 (0-ULP identical to BOTH q4_gr_up_q8_fast_kernel for rows 1..8 AND
//                 poly_q80_mma_wide_kernel + q4_gr_gate_mean_kernel for rows 9..16),
//                 omits premature xq_ quantization, streams coalesced float4 to BOTH xn_ (L2) and
//                 pinned h_x_ (PCIe) immediately as each CTA finishes, fences system scope, and
//                 signals its 8-CTA slice arrival counter (cnt[blk >> 3], self-resetting, zero spinning).
//      - Stage 2: Winning CTA of each 256-column slice k (k = 0..7) stages xn_[0..rows-1, 256*k..+255]
//                 into SMEM once via L2 acquire loads, sweeps all 256 experts across 16 warps with
//                 100% coalesced 512 B/warp BF16 loads, writes exact warp_sum partials to
//                 part_buf[(k * rows + t) * 256 + e] (reusing dead gr_gate_ scratch, 0 extra VRAM),
//                 fences GPU scope, and signals global slice counter cnt[8] (self-resetting).
//      - Stage 3: The 8th slice winner (16 warps) runs warp < rows in parallel (up to 16 rows!) to
//                 reduce part_buf[0..7] -> rl_ while keeping logits in registers, runs 0-ULP
//                 route_kernel<8>, count_picks, warp-ballot cold job compaction, and bell_poke for
//                 BOTH widths through the native 128-job queue.
//                 Strictly AFTER bell_poke, populates bit-exact PolyMoeGroups in d_grp_ (up to 128 slots).
//   2. gr_bell_deferred_xq_quant_kernel<TRACE>:
//      Post-bell Q8_1 quantization of xn_ -> xq_ using exact q8_put (hidden inside CPU wait window).
//   3. gr_bell_shgate_bf16_kernel<MAX_T, TRACE>:
//      0-ULP BF16 B.sh_gate_inp GEMV suitable for concurrent side_st_ execution inside CUDA Graphs.

#include "api.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::poly {

namespace gr_bell_bridge_detail {

struct DeviceCounters {
    unsigned long long bridge_execs;
    unsigned long long short_rings;
    unsigned long long wide_rings;
    unsigned long long empty_rings;
    unsigned long long aborts;
    unsigned long long groups_built;
    unsigned long long deferred_xq_execs;
    unsigned long long side_shgate_execs;
};

__device__ DeviceCounters g_dev_counters = {0, 0, 0, 0, 0, 0, 0, 0};

struct KernelParams {
    const Q80B* w_up;
    const QB* lo_xq;
    const float* lo_f32;
    const float* gr_xn;
    const uint16_t* w_gate;
    float* xn;
    float* hx;
    float* part_buf;
    float* rl;
    const void* const* slots;
    int32_t* ids;
    float* wts;
    ExpertBell* bell;
    uint32_t* seq;
    int32_t* uses;
    uint32_t* cnt;
    PolyMoeGroups* grp_out;
    int layer;
    int rows;
};

__device__ __forceinline__ float gbb_bf16_vec8_dot8(uint4 raw, float4 a, float4 b) {
    return fmaf(__uint_as_float(raw.x << 16), a.x,
           fmaf(__uint_as_float(raw.x & 0xffff0000u), a.y,
           fmaf(__uint_as_float(raw.y << 16), a.z,
           fmaf(__uint_as_float(raw.y & 0xffff0000u), a.w,
           fmaf(__uint_as_float(raw.z << 16), b.x,
           fmaf(__uint_as_float(raw.z & 0xffff0000u), b.y,
           fmaf(__uint_as_float(raw.w << 16), b.z,
                __uint_as_float(raw.w & 0xffff0000u) * b.w)))))));
}

__device__ __forceinline__ uint32_t gbb_atomic_inc_acq_rel_gpu(uint32_t* ptr) {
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

__device__ __forceinline__ void gbb_store_u32_gpu(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
#else
    *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ float gbb_ld_l2_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float v = 0.0f;
    asm volatile("ld.acquire.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *reinterpret_cast<const volatile float*>(ptr);
#endif
}

__device__ __forceinline__ float4 gbb_ld_l2_f4(const float4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float4 v;
    asm volatile("ld.acquire.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
#else
    const volatile float* f = reinterpret_cast<const volatile float*>(ptr);
    return make_float4(f[0], f[1], f[2], f[3]);
#endif
}

template <int MAX_T, bool TRACE>
__global__ void __launch_bounds__(512)
gr_bell_bridge_kernel(KernelParams p) {
#if defined(__CUDA_ARCH__)
    constexpr int kEmbd = 2048;
    constexpr int kHc = 4;
    constexpr int kHcLr = 256;
    constexpr int kNbQ8 = kHcLr >> 5;  // 8
    constexpr int kExperts = 256;
    constexpr int kUsed = 8;

    union SharedMem {
        struct {
            int s_u[MAX_T][kNbQ8 * 8];
            float s_d8[MAX_T][kNbQ8];
            alignas(16) float s_tile[MAX_T][32];
        } stg1;
        struct {
            alignas(16) float s_x[MAX_T][256];
        } stg2;
        struct {
            int32_t s_ids[128];
            float s_wts[128];
            int s_cold_cnt[4];
            uint32_t s_grp_mask[4];
            uint16_t s_grp[128];
            uint16_t s_cnt[128];
            uint16_t s_base[128];
        } stg3;
    };

    __shared__ SharedMem sm;
    __shared__ int s_slice_win;
    __shared__ int s_final_win;
    __shared__ int s_abort;

    pdl_trigger();
    pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blk = static_cast<int>(blockIdx.x);
    const int slice = blk >> 3;  // 0..7 (each slice owns 8 CTAs = 256 contiguous cols)
    const int d0 = blk << 5;
    const int rows = p.rows;

    // ---- Stage 0: Load pre-quantized lo_xq OR inline-quantize lo_f32 into SMEM Q8_1 ----
    if (p.lo_xq != nullptr) {
        const int total_u = rows * (kNbQ8 * 8);
        for (int i = tid; i < total_u; i += 512) {
            const int t = i >> 6;
            const int rem = i & 63;
            const int b = rem >> 3;
            const int q = rem & 7;
            const QB* xb = p.lo_xq + static_cast<size_t>(t) * kNbQ8 + b;
            sm.stg1.s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
            if (q == 0) sm.stg1.s_d8[t][b] = __low2float(xb->ds);
        }
    } else {
        const int total_b = rows * kNbQ8;
        for (int blk_i = warp; blk_i < total_b; blk_i += 16) {
            const int t = blk_i >> 3;
            const int b = blk_i & 7;
            const float xi = p.lo_f32[static_cast<size_t>(t) * kHcLr + static_cast<size_t>((b << 5) + lane)];
            const float amax = warp_max(fabsf(xi));
            const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
            reinterpret_cast<int8_t*>(sm.stg1.s_u[t])[(b << 5) + lane] = q;
            if (lane == 0) sm.stg1.s_d8[t][b] = __half2float(__float2half(d));
        }
    }
    __syncthreads();

    // ---- Stage 1: Exact 0-ULP Q8_0 GR-up + sigmoid gate + stream mean (32 cols/CTA, NO xq_) ----
    const int b_lane = lane >> 2;
    const int iqs_lane = (lane & 3) << 1;
    const int base_lane = (b_lane << 3) + iqs_lane;

#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int col = warp * 2 + q;
        const int d = d0 + col;
        float mix_lane = 0.0f;
        for (int c = 0; c < kHc; ++c) {
            const Q80B* wb = p.w_up + (static_cast<size_t>(c) * kEmbd + static_cast<size_t>(d)) * kNbQ8 + b_lane;
            const int v0 = load_int_b2(wb->qs, iqs_lane);
            const int v1 = load_int_b2(wb->qs, iqs_lane + 1);
            const float dw = __half2float(wb->d);
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    int sumi = STRATA_DP4A(v0, sm.stg1.s_u[t][base_lane], 0);
                    sumi = STRATA_DP4A(v1, sm.stg1.s_u[t][base_lane + 1], sumi);
                    acc[t] += dw * sm.stg1.s_d8[t][b_lane] * float(sumi);
                }
            }
            float g_mine = 0.0f;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const float gt = warp_sum(acc[t]);
                    if (lane == t) g_mine = gt;
                }
            }
            if (lane < rows) {
                const float xv = p.gr_xn[(static_cast<size_t>(lane) * kHc + c) * kEmbd + static_cast<size_t>(d)];
                mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
            }
        }
        if (lane < rows) {
            sm.stg1.s_tile[lane][col] = mix_lane * (1.0f / float(kHc));
        }
    }
    __syncthreads();

    // Stream 128-bit float4 tiles directly to BOTH xn_ (L2) and pinned h_x_ (PCIe).
    const int tile_f4 = rows * 8;
    if (tid < tile_f4) {
        const int t = tid >> 3;
        const int j = tid & 7;
        const float4 v = *reinterpret_cast<const float4*>(&sm.stg1.s_tile[t][j << 2]);
        const size_t dst_f4 = static_cast<size_t>(t) * 512u + static_cast<size_t>(blk << 3) + static_cast<size_t>(j);
        reinterpret_cast<float4*>(p.xn)[dst_f4] = v;
        reinterpret_cast<float4*>(p.hx)[dst_f4] = v;
    }

    // Flush both xn_ (L2) and h_x_ (host PCIe) stores at system scope before signaling slice arrival.
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        uint32_t* sc = p.cnt + slice;
        const uint32_t old = gbb_atomic_inc_acq_rel_gpu(sc);
        if (old == 7u) {
            gbb_store_u32_gpu(sc, 0u);
            s_slice_win = 1;
        } else {
            s_slice_win = 0;
        }
    }
    __syncthreads();
    if (!s_slice_win) return;

    // ---- Stage 2: 8-slice coalesced 0-ULP BF16 Router GEMV (16 warps x 16 experts = 256 experts) ----
    const int slice_f4 = rows * 64;
    for (int idx = tid; idx < slice_f4; idx += 512) {
        const int t = idx >> 6;
        const int j = idx & 63;
        const size_t src_f4 = static_cast<size_t>(t) * 512u + static_cast<size_t>(slice << 6) + static_cast<size_t>(j);
        *reinterpret_cast<float4*>(&sm.stg2.s_x[t][j << 2]) =
            gbb_ld_l2_f4(reinterpret_cast<const float4*>(p.xn) + src_f4);
    }
    __syncthreads();

    const uint4* w_slice = reinterpret_cast<const uint4*>(p.w_gate + static_cast<size_t>(slice) * 256u);
    for (int iter = 0; iter < 16; ++iter) {
        const int e = iter * 16 + warp;
        const uint4 rw = __ldg(w_slice + static_cast<size_t>(e) * 256u + static_cast<size_t>(lane));
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float4* xr = reinterpret_cast<const float4*>(&sm.stg2.s_x[t][lane << 3]);
                const float acc = warp_sum(gbb_bf16_vec8_dot8(rw, xr[0], xr[1]));
                if (lane == 0) {
                    p.part_buf[(static_cast<size_t>(slice) * static_cast<size_t>(rows) + static_cast<size_t>(t)) *
                                   kExperts +
                               static_cast<size_t>(e)] = acc;
                }
            }
        }
    }

    // Flush part_buf writes to GPU L2 before signaling global slice completion.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        uint32_t* dc = p.cnt + 8;
        const uint32_t old = gbb_atomic_inc_acq_rel_gpu(dc);
        if (old == 7u) {
            gbb_store_u32_gpu(dc, 0u);
            s_final_win = 1;
        } else {
            s_final_win = 0;
        }
    }
    __syncthreads();
    if (!s_final_win) return;

    // ---- Stage 3: 8-slice reduction -> rl_ + register-resident 0-ULP route_kernel<8> (up to 16 warps!) ----
    if (tid == 0) {
        s_abort = (bell_peek(&p.bell->abort) != 0) ? 1 : 0;
    }

    if (warp < rows) {
        float pv[8];
        float pick[8];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int e = lane + j * 32;
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s += gbb_ld_l2_f32(p.part_buf +
                                   (static_cast<size_t>(k) * static_cast<size_t>(rows) + static_cast<size_t>(warp)) *
                                       kExperts +
                                   static_cast<size_t>(e));
            }
            p.rl[static_cast<size_t>(warp) * kExperts + static_cast<size_t>(e)] = s;
            pv[j] = s * 1.0f;
            mx = fmaxf(mx, pv[j]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o, 32));
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            pv[j] = expf(pv[j] - mx);
            sum += pv[j];
        }
        const float inv = 1.0f / warp_sum(sum);
#pragma unroll
        for (int j = 0; j < 8; ++j) pv[j] *= inv;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            pick[j] = pv[j] + 0.0f;
            if (!(pick[j] > -INFINITY)) {
                pick[j] = -FLT_MAX;
                pv[j] = 0.0f;
            }
        }
        float sum_w = 0.0f;
        float mine = 0.0f;
        int my_id = 0;
        for (int r = 0; r < kUsed; ++r) {
            float best = -INFINITY;
            int at = kExperts;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (pick[j] > best) {
                    best = pick[j];
                    at = lane + j * 32;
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
            if (at >= kExperts) at = r;
            float pw = 0.0f;
            if (at < kExperts) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (lane + j * 32 == at) {
                        pw = pv[j];
                        pick[j] = -INFINITY;
                    }
                }
                pw = __shfl_sync(0xffffffffu, pw, at & 31, 32);
                if (!isfinite(pw)) pw = 0.0f;
            }
            sum_w += pw;
            if (lane == r) {
                mine = pw;
                my_id = at;
            }
        }
        if (lane < kUsed) {
            const int slot = warp * kUsed + lane;
            if (my_id < 0 || my_id >= kExperts) {
                p.ids[slot] = 0;
                p.wts[slot] = 0.0f;
                sm.stg3.s_ids[slot] = 0;
                sm.stg3.s_wts[slot] = 0.0f;
            } else {
                const float v = mine / fmaxf(sum_w, 6.103515625e-5f);
                p.ids[slot] = my_id;
                p.wts[slot] = v;
                sm.stg3.s_ids[slot] = my_id;
                sm.stg3.s_wts[slot] = v;
            }
        }
    }
    __syncthreads();

    // ---- Inline count_picks + warp-ballot cold job compaction (one bell, up to 128 jobs) ----
    const int rr = rows * kUsed;
    if (tid < rr) {
        const int id = sm.stg3.s_ids[tid];
        if (p.uses != nullptr && id >= 0 && id < kExperts) atomicAdd(p.uses + id, 1);
    }

    const int id = tid < rr ? sm.stg3.s_ids[tid] : -1;
    const bool cold = id >= 0 && id < kExperts && p.slots[id] == nullptr;
    const unsigned mask = __ballot_sync(0xffffffffu, cold);
    if (warp < 4 && lane == 0) sm.stg3.s_cold_cnt[warp] = __popc(mask);
    __syncthreads();

    // Stable row-major order, one prefix per warp. All 16 rows share
    // the same host input and the same acknowledgement sequence.
    int total = 0;
    int dest = __popc(mask & ((1u << lane) - 1u));
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int n = sm.stg3.s_cold_cnt[w];
        if (w < warp) dest += n;
        total += n;
    }
    if (cold && !s_abort) {
        p.bell->e[dest] = id;
        p.bell->row[dest] = tid >> 3;
        p.bell->w[dest] = sm.stg3.s_wts[tid];
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        if (s_abort || total == 0) {
            p.seq[1] = 0u;
        } else {
            p.bell->layer = p.layer;
            p.bell->n = total;
            p.bell->rows = rows;
            __threadfence_system();
            uint32_t seq = ++p.seq[0];
            if (!seq) seq = ++p.seq[0];
            bell_poke(&p.bell->ring, seq);
            __threadfence_system();
            p.seq[1] = seq;
        }
        if constexpr (TRACE) {
            atomicAdd(&g_dev_counters.bridge_execs, 1ull);
            if (s_abort) atomicAdd(&g_dev_counters.aborts, 1ull);
            else if (!total) atomicAdd(&g_dev_counters.empty_rings, 1ull);
            else if (rows <= 8) atomicAdd(&g_dev_counters.short_rings, 1ull);
            else atomicAdd(&g_dev_counters.wide_rings, 1ull);
        }
    }

    // ---- Strictly POST-BELL: populate bit-exact PolyMoeGroups (up to 128 slots, matching poly_moe_group_kernel) ----
    if (p.grp_out != nullptr && rows >= 2) {
        __syncthreads();
        int prev = 0;
        int lead = tid;
        int is_lead = 0;
        const int32_t e = (tid < rr) ? sm.stg3.s_ids[tid] : -1;
        if (tid < rr) {
            for (int k = 0; k < tid; ++k) {
                if (sm.stg3.s_ids[k] == e) {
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
        if (warp < 4 && lane == 0) sm.stg3.s_grp_mask[warp] = wm;
        __syncthreads();

        const int ng = __popc(sm.stg3.s_grp_mask[0]) + __popc(sm.stg3.s_grp_mask[1]) +
                       __popc(sm.stg3.s_grp_mask[2]) + __popc(sm.stg3.s_grp_mask[3]);
        if (tid == 0) {
            p.grp_out->n_groups = ng;
            if constexpr (TRACE) atomicAdd(&g_dev_counters.groups_built, 1ull);
        }
        if (is_lead) {
            int g = 0;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (w < warp) {
                    g += __popc(sm.stg3.s_grp_mask[w]);
                } else if (w == warp) {
                    const uint32_t below = (lane == 0) ? 0u : ((1u << lane) - 1u);
                    g += __popc(sm.stg3.s_grp_mask[w] & below);
                }
            }
            sm.stg3.s_grp[tid] = static_cast<uint16_t>(g);
            int cnt_e = 1;
            for (int k = tid + 1; k < rr; ++k) {
                if (sm.stg3.s_ids[k] == e) ++cnt_e;
            }
            p.grp_out->grp_expert[g] = e;
            sm.stg3.s_cnt[g] = static_cast<uint16_t>(cnt_e);
        }
        __syncthreads();

        if (tid == 0) {
            uint16_t acc = 0;
            for (int g = 0; g < ng; ++g) {
                p.grp_out->grp_start[g] = acc;
                sm.stg3.s_base[g] = acc;
                acc = static_cast<uint16_t>(acc + sm.stg3.s_cnt[g]);
            }
            p.grp_out->grp_start[ng] = acc;
        }
        __syncthreads();

        if (tid < rr) {
            const int g = static_cast<int>(sm.stg3.s_grp[lead]);
            const int pos = static_cast<int>(sm.stg3.s_base[g]) + prev;
            p.grp_out->ent_slot[pos] = static_cast<uint16_t>(tid);
            p.grp_out->ent_tok[pos] = static_cast<uint16_t>(tid >> 3);
        }
    }
#else
    (void) p;
#endif
}

template <bool TRACE>
__global__ void __launch_bounds__(256)
gr_bell_deferred_xq_quant_kernel(const float* __restrict__ x, QB* __restrict__ xq, int n_cols) {
    pdl_trigger();
    pdl_wait();
    const int k = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (k >= n_cols) return;
    const int t = static_cast<int>(blockIdx.y);
    const float y = x[static_cast<size_t>(t) * static_cast<size_t>(n_cols) + static_cast<size_t>(k)];
    q8_put(xq + static_cast<size_t>(t) * static_cast<size_t>(n_cols >> 5), k, y);
    if constexpr (TRACE) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
            atomicAdd(&g_dev_counters.deferred_xq_execs, 1ull);
        }
    }
}

template <int MAX_T, bool TRACE>
__global__ void __launch_bounds__(256)
gr_bell_shgate_bf16_kernel(const uint16_t* __restrict__ w_sh,
                           const float* __restrict__ x,
                           float* __restrict__ sg,
                           int rows) {
#if defined(__CUDA_ARCH__)
    pdl_trigger();
    pdl_wait();
    constexpr int kEmbdF4 = 512;
    __shared__ float s_part[8][MAX_T];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint4 rw = __ldg(reinterpret_cast<const uint4*>(w_sh) + tid);
    const float4* x4 = reinterpret_cast<const float4*>(x) + (tid << 1);
    for (int t = 0; t < rows; ++t) {
        const float4* xr = x4 + static_cast<size_t>(t) * kEmbdF4;
        const float4 xa = __ldg(xr);
        const float4 xb = __ldg(xr + 1);
        const float acc = warp_sum(gbb_bf16_vec8_dot8(rw, xa, xb));
        if (lane == 0) s_part[warp][t] = acc;
    }
    __syncthreads();
    if (tid < rows) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += s_part[k][tid];
        sg[tid] = s;
        if constexpr (TRACE) {
            if (tid == 0) atomicAdd(&g_dev_counters.side_shgate_execs, 1ull);
        }
    }
#else
    (void) w_sh; (void) x; (void) sg; (void) rows;
#endif
}

template <int MAX_T>
bool dispatch_bridge(const KernelParams& kp, bool trace, cudaStream_t s) {
    if (trace) {
        launch_pdl(gr_bell_bridge_kernel<MAX_T, true>, dim3(64u), dim3(512u), 0, s, kp);
    } else {
        launch_pdl(gr_bell_bridge_kernel<MAX_T, false>, dim3(64u), dim3(512u), 0, s, kp);
    }
    // A launch can already have notified the CPU. Never route twice on an error.
    launched("gr_bell_bridge_kernel");
    return true;
}

template <int MAX_T>
bool dispatch_shgate(const uint16_t* w_sh, const float* x, float* sg, int rows, bool trace, cudaStream_t s) {
    if (trace) {
        launch_pdl(gr_bell_shgate_bf16_kernel<MAX_T, true>, dim3(1u), dim3(256u), 0, s, w_sh, x, sg, rows);
    } else {
        launch_pdl(gr_bell_shgate_bf16_kernel<MAX_T, false>, dim3(1u), dim3(256u), 0, s, w_sh, x, sg, rows);
    }
    launched("gr_bell_shgate_bf16_kernel");
    return true;
}

}  // namespace gr_bell_bridge_detail

bool gr_bell_bridge_launch(const GrBellBridgeArgs& a, void* stream) {
    if (a.rows < 1 || a.rows > 16 || !a.w_up || (!a.lo_xq && !a.lo_f32) || !a.gr_xn || !a.w_gate ||
        !a.xn || !a.hx || !a.part_buf || !a.rl || !a.slots || !a.ids || !a.wts || !a.bell || !a.seq || !a.cnt) {
        return false;
    }
    if (a.rows > 8 && !a.lo_xq) return false;
    if (!q4_device_sm80()) return false;

    gr_bell_bridge_detail::KernelParams kp{};
    kp.w_up = static_cast<const Q80B*>(a.w_up);
    kp.lo_xq = static_cast<const QB*>(a.lo_xq);
    kp.lo_f32 = a.lo_f32;
    kp.gr_xn = a.gr_xn;
    kp.w_gate = static_cast<const uint16_t*>(a.w_gate);
    kp.xn = a.xn;
    kp.hx = a.hx;
    kp.part_buf = a.part_buf;
    kp.rl = a.rl;
    kp.slots = a.slots;
    kp.ids = a.ids;
    kp.wts = a.wts;
    kp.bell = a.bell;
    kp.seq = a.seq;
    kp.uses = a.uses;
    kp.cnt = a.cnt;
    kp.grp_out = a.grp_out;
    kp.layer = a.layer;
    kp.rows = a.rows;

    const cudaStream_t s = cs(stream);
    if (a.rows == 1) return gr_bell_bridge_detail::dispatch_bridge<1>(kp, a.trace, s);
    if (a.rows <= 2) return gr_bell_bridge_detail::dispatch_bridge<2>(kp, a.trace, s);
    if (a.rows <= 4) return gr_bell_bridge_detail::dispatch_bridge<4>(kp, a.trace, s);
    if (a.rows <= 8) return gr_bell_bridge_detail::dispatch_bridge<8>(kp, a.trace, s);
    return gr_bell_bridge_detail::dispatch_bridge<16>(kp, a.trace, s);
}

bool gr_bell_deferred_xq_quant_launch(const float* x, void* xq, int n_cols, int rows,
                                      bool trace, void* stream) {
    if (!x || !xq || rows < 1 || n_cols <= 0 || (n_cols & 31) != 0) return false;
    const dim3 grid(static_cast<unsigned>(grid_div(static_cast<size_t>(n_cols), 256)),
                    static_cast<unsigned>(rows));
    const cudaStream_t s = cs(stream);
    if (trace) {
        launch_pdl(gr_bell_bridge_detail::gr_bell_deferred_xq_quant_kernel<true>, grid, dim3(256u), 0, s,
                   x, static_cast<QB*>(xq), n_cols);
    } else {
        launch_pdl(gr_bell_bridge_detail::gr_bell_deferred_xq_quant_kernel<false>, grid, dim3(256u), 0, s,
                   x, static_cast<QB*>(xq), n_cols);
    }
    launched("gr_bell_deferred_xq_quant_kernel");
    return true;
}

bool gr_bell_shgate_bf16_launch(const void* w_sh, const float* x, float* sg, int n_embd, int rows,
                                bool trace, void* stream) {
    if (!w_sh || !x || !sg || n_embd != 2048 || rows < 1 || rows > 16) return false;
    const auto* w16 = static_cast<const uint16_t*>(w_sh);
    const cudaStream_t s = cs(stream);
    if (rows == 1) return gr_bell_bridge_detail::dispatch_shgate<1>(w16, x, sg, rows, trace, s);
    if (rows <= 2) return gr_bell_bridge_detail::dispatch_shgate<2>(w16, x, sg, rows, trace, s);
    if (rows <= 4) return gr_bell_bridge_detail::dispatch_shgate<4>(w16, x, sg, rows, trace, s);
    if (rows <= 8) return gr_bell_bridge_detail::dispatch_shgate<8>(w16, x, sg, rows, trace, s);
    return gr_bell_bridge_detail::dispatch_shgate<16>(w16, x, sg, rows, trace, s);
}

bool gr_bell_bridge_read_device_counters(GrBellBridgeDeviceCounters& out) noexcept {
    gr_bell_bridge_detail::DeviceCounters raw{};
    if (cudaMemcpyFromSymbol(&raw, gr_bell_bridge_detail::g_dev_counters, sizeof(raw)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    out.bridge_execs = static_cast<uint64_t>(raw.bridge_execs);
    out.short_rings = static_cast<uint64_t>(raw.short_rings);
    out.wide_rings = static_cast<uint64_t>(raw.wide_rings);
    out.empty_rings = static_cast<uint64_t>(raw.empty_rings);
    out.aborts = static_cast<uint64_t>(raw.aborts);
    out.groups_built = static_cast<uint64_t>(raw.groups_built);
    out.deferred_xq_execs = static_cast<uint64_t>(raw.deferred_xq_execs);
    out.side_shgate_execs = static_cast<uint64_t>(raw.side_shgate_execs);
    return true;
}

void gr_bell_bridge_reset_device_counters() noexcept {
    const gr_bell_bridge_detail::DeviceCounters zero{};
    if (cudaMemcpyToSymbol(gr_bell_bridge_detail::g_dev_counters, &zero, sizeof(zero)) != cudaSuccess) {
        (void) cudaGetLastError();
    }
}

}  // namespace strata::poly
