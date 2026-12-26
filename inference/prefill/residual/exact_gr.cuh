#pragma once

// Exact CUDA kernels for the large-batch Gated Residual (GR) prefill path.
// Included from qwen4.cu on CUDA builds. All arithmetic/reduction expressions
// are copied from the corresponding baseline kernels in qwen4.cu:
//   - q4_gr_norm_kernel<WRITE_PREV=true, QUANT=false, CUDA_VEC4=false>
//   - q4_gr_silu_kernel / q4_gr_split_silu path
//   - q4_gr_gate_mean_kernel<QUANT=true, HC_FIXED=4>
//   - prefill_q8::quantize_q8_planes_vec4_kernel (8x/32-value q8_planes bytes)

#include "exact_gr_api.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "strata/kernels/q8_1_finite.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace moe_turbo::prefill::residual {

namespace detail {

struct alignas(4) MaskQ81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(MaskQ81) == 36 && alignof(MaskQ81) == 4, "Q8_1 block layout");

__device__ __forceinline__ float mt_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float mt_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float mt_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float mt_block_sum_256(float v, float* part) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    v = mt_warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float s = (tid < 8) ? part[tid] : 0.0f;
    if (warp == 0) {
        s = mt_warp_sum(s);
        if (lane == 0) part[0] = s;
    }
    __syncthreads();
    const float tot = part[0];
    __syncthreads();
    return tot;
}

__device__ __forceinline__ int8_t mt_q8p_quant_clamp(float v, float id) {
    if (isnan(v)) return 0;
    const float qf = fminf(fmaxf(rintf(v * id), -127.0f), 127.0f);
    return static_cast<int8_t>(__float2int_rn(qf));
}

__device__ __forceinline__ void mt_q8_put(MaskQ81* row_q, int elem_idx, float xi) {
    const float amax = mt_warp_max(fabsf(xi));
    const float sum = mt_warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    row_q[elem_idx >> 5].qs[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) row_q[elem_idx >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

__host__ __device__ inline uintptr_t align128_u(uintptr_t n) { return (n + 127u) & ~uintptr_t(127u); }
__host__ __device__ inline uintptr_t align16_u(uintptr_t n) { return (n + 15u) & ~uintptr_t(15u); }

__host__ __device__ inline std::size_t q8p_scale_off(std::size_t rows, std::size_t cols) {
    return static_cast<std::size_t>(align16_u(rows * cols));
}
__host__ __device__ inline std::size_t q8p_scale_ld(std::size_t rows) {
    return static_cast<std::size_t>(align128_u(rows));
}

inline void mt_launch_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace detail

// ---- 1. Token-grouped exact RMSNorm (WRITE_PREV, n_embd=2048, hc=4) ----

__global__ void __launch_bounds__(256)
mt_gr_norm_grouped_2048_kernel(float* r, const float* block_out, const float* prev_inject, const float* w_norm,
                               float* xn, int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float* bo = block_out + (size_t)t * n_embd;
    float boc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) boc[k] = bo[tid + 256 * k];

#pragma unroll 1
    for (int c = 0; c < hc; ++c) {
        const size_t row_off = ((size_t)t * hc + c) * n_embd;
        float* r_row = r + row_off;
        float* xn_row = xn + row_off;
        const float* wn = w_norm + (size_t)c * n_embd;
        const float gw = 2.0f * detail::mt_sigmoid(prev_inject[(size_t)t * hc + c] / float(hc));
        float ss = 0.0f;
        float cached[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = tid + 256 * k;
            float v = r_row[i];
            v = fmaf(boc[k], gw, v);
            r_row[i] = v;
            cached[k] = v;
            ss = fmaf(v, v, ss);
        }
        const float total_ss = detail::mt_block_sum_256(ss, part);
        const float inv = rsqrtf(total_ss / float(n_embd) + eps);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = tid + 256 * k;
            xn_row[i] = cached[k] * inv * __ldg(wn + i);
        }
    }
}

// ---- 2. Exact norm + q8_planes activation (skips xn storage; writes r, rs, q8_act) ----

__global__ void __launch_bounds__(256)
mt_gr_norm_q8act_2048_kernel(float* r, const float* block_out, const float* prev_inject, const float* w_norm,
                             float* rs, void* q8_act, int n_embd, int hc, int rows, float eps) {
    __shared__ float part[8];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* bo = block_out + (size_t)t * n_embd;
    float boc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) boc[k] = bo[tid + 256 * k];

    int8_t* codes = static_cast<int8_t*>(q8_act);
    const size_t cols = (size_t)hc * (size_t)n_embd;
    const size_t sc_off = detail::q8p_scale_off((size_t)rows, cols);
    const size_t sc_ld = detail::q8p_scale_ld((size_t)rows);
    float* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(q8_act) + sc_off);
    const int nb_stream = n_embd >> 5;

#pragma unroll 1
    for (int c = 0; c < hc; ++c) {
        const size_t row_off = ((size_t)t * hc + c) * n_embd;
        float* r_row = r + row_off;
        const float* wn = w_norm + (size_t)c * n_embd;
        const float gw = 2.0f * detail::mt_sigmoid(prev_inject[(size_t)t * hc + c] / float(hc));
        float ss = 0.0f;
        float cached[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = tid + 256 * k;
            float v = r_row[i];
            v = fmaf(boc[k], gw, v);
            r_row[i] = v;
            cached[k] = v;
            ss = fmaf(v, v, ss);
        }
        const float total_ss = detail::mt_block_sum_256(ss, part);
        const float inv = rsqrtf(total_ss / float(n_embd) + eps);
        if (tid == 0) rs[(size_t)t * hc + c] = inv;

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = tid + 256 * k;
            const float xi = cached[k] * inv * __ldg(wn + i);
            const float amax = detail::mt_warp_max(fabsf(xi));
            const float d = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
            const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
            const int8_t q = detail::mt_q8p_quant_clamp(xi, id);
            const int b = warp + 8 * k;
            codes[(size_t)t * cols + (size_t)c * n_embd + (size_t)b * 32 + lane] = q;
            if (lane == 0) scales[(size_t)(c * nb_stream + b) * sc_ld + (size_t)t] = d;
        }
    }

    // Zero the scale tail rows [rows, sc_ld), identical owners to
    // zero_scale_tail_kernel<float> (distinct from all live rows).
    const size_t pad = sc_ld - (size_t)rows;
    if (pad > 0) {
        const size_t total_threads = (size_t)rows * 256u;
        const size_t total = (cols >> 5) * pad;
        for (size_t j = (size_t)blockIdx.x * 256u + (size_t)tid; j < total; j += total_threads)
            scales[(j / pad) * sc_ld + (size_t)rows + (j % pad)] = 0.0f;
    }
}

// ---- 3. Exact SiLU(/split) + q8_planes activation (hc_lr=256) ----

template <bool SPLIT>
__global__ void __launch_bounds__(256)
mt_gr_silu_q8act_256_kernel(const float* __restrict__ src, float* lo, float* inject, int hc, int rows,
                            void* q8_act) {
    constexpr int LR = 256;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int stride = SPLIT ? (LR + hc) : LR;
    const float* srow = src + (size_t)t * stride;
    const float inv_hc = 1.0f / float(hc);
    if constexpr (SPLIT) {
        if (tid < hc && inject != nullptr) inject[(size_t)t * hc + tid] = srow[LR + tid];
    }
    const float v = srow[tid] * inv_hc;
    const float y = v * detail::mt_sigmoid(v);
    if (lo != nullptr) lo[(size_t)t * LR + tid] = y;

    int8_t* codes = static_cast<int8_t*>(q8_act);
    const size_t cols = LR;
    const size_t sc_off = detail::q8p_scale_off((size_t)rows, cols);
    const size_t sc_ld = detail::q8p_scale_ld((size_t)rows);
    float* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(q8_act) + sc_off);
    const float amax = detail::mt_warp_max(fabsf(y));
    const float d = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const int8_t q = detail::mt_q8p_quant_clamp(y, id);
    codes[(size_t)t * cols + (size_t)tid] = q;
    if (lane == 0) scales[(size_t)warp * sc_ld + (size_t)t] = d;

    const size_t pad = sc_ld - (size_t)rows;
    if (pad > 0) {
        const size_t total_threads = (size_t)rows * 256u;
        const size_t total = (cols >> 5) * pad;
        for (size_t j = (size_t)blockIdx.x * 256u + (size_t)tid; j < total; j += total_threads)
            scales[(j / pad) * sc_ld + (size_t)rows + (j % pad)] = 0.0f;
    }
}

// ---- 4. Exact gate_mean with Q8_1 output ----

template <bool RECOMPUTE>
__global__ void __launch_bounds__(256)
mt_gr_gate_mean_vec_2048_kernel(const float* __restrict__ a, const float* __restrict__ rs,
                                const float* __restrict__ w_norm, const float* __restrict__ gate,
                                float* __restrict__ mixed, detail::MaskQ81* __restrict__ mixed_xq,
                                int n_embd) {
    constexpr int H = 4;
    __shared__ __align__(16) float ys[2048];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float inv_hc = 1.0f / float(H);
    const int d0 = 4 * tid, d1 = 1024 + 4 * tid;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int c = 0; c < H; ++c) {
        const size_t base = ((size_t)t * H + c) * n_embd;
        const size_t wbase = (size_t)c * n_embd;
        float inv = 0.0f;
        if constexpr (RECOMPUTE) inv = rs[(size_t)t * H + c];
        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gate + base + d0));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gate + base + d1));
        if constexpr (RECOMPUTE) {
            const float4 r0 = __ldg(reinterpret_cast<const float4*>(a + base + d0));
            const float4 r1 = __ldg(reinterpret_cast<const float4*>(a + base + d1));
            const float4 w0 = __ldg(reinterpret_cast<const float4*>(w_norm + wbase + d0));
            const float4 w1 = __ldg(reinterpret_cast<const float4*>(w_norm + wbase + d1));
            const float x00 = r0.x * inv * w0.x, x01 = r0.y * inv * w0.y;
            const float x02 = r0.z * inv * w0.z, x03 = r0.w * inv * w0.w;
            const float x10 = r1.x * inv * w1.x, x11 = r1.y * inv * w1.y;
            const float x12 = r1.z * inv * w1.z, x13 = r1.w * inv * w1.w;
            acc0[0] = fmaf(x00, detail::mt_sigmoid(g0.x), acc0[0]);
            acc0[1] = fmaf(x01, detail::mt_sigmoid(g0.y), acc0[1]);
            acc0[2] = fmaf(x02, detail::mt_sigmoid(g0.z), acc0[2]);
            acc0[3] = fmaf(x03, detail::mt_sigmoid(g0.w), acc0[3]);
            acc1[0] = fmaf(x10, detail::mt_sigmoid(g1.x), acc1[0]);
            acc1[1] = fmaf(x11, detail::mt_sigmoid(g1.y), acc1[1]);
            acc1[2] = fmaf(x12, detail::mt_sigmoid(g1.z), acc1[2]);
            acc1[3] = fmaf(x13, detail::mt_sigmoid(g1.w), acc1[3]);
        } else {
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(a + base + d0));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(a + base + d1));
            acc0[0] = fmaf(x0.x, detail::mt_sigmoid(g0.x), acc0[0]);
            acc0[1] = fmaf(x0.y, detail::mt_sigmoid(g0.y), acc0[1]);
            acc0[2] = fmaf(x0.z, detail::mt_sigmoid(g0.z), acc0[2]);
            acc0[3] = fmaf(x0.w, detail::mt_sigmoid(g0.w), acc0[3]);
            acc1[0] = fmaf(x1.x, detail::mt_sigmoid(g1.x), acc1[0]);
            acc1[1] = fmaf(x1.y, detail::mt_sigmoid(g1.y), acc1[1]);
            acc1[2] = fmaf(x1.z, detail::mt_sigmoid(g1.z), acc1[2]);
            acc1[3] = fmaf(x1.w, detail::mt_sigmoid(g1.w), acc1[3]);
        }
    }
    const float4 y0 = make_float4(acc0[0] * inv_hc, acc0[1] * inv_hc, acc0[2] * inv_hc, acc0[3] * inv_hc);
    const float4 y1 = make_float4(acc1[0] * inv_hc, acc1[1] * inv_hc, acc1[2] * inv_hc, acc1[3] * inv_hc);
    *reinterpret_cast<float4*>(mixed + (size_t)t * n_embd + d0) = y0;
    *reinterpret_cast<float4*>(mixed + (size_t)t * n_embd + d1) = y1;
    *reinterpret_cast<float4*>(&ys[d0]) = y0;
    *reinterpret_cast<float4*>(&ys[d1]) = y1;
    __syncthreads();

    detail::MaskQ81* qrow = mixed_xq + (size_t)t * (size_t)(n_embd >> 5);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int kb = warp + 8 * i;
        const float yv = ys[kb * 32 + lane];
        detail::mt_q8_put(qrow, kb * 32 + lane, yv);
    }
}

__global__ void __launch_bounds__(256)
mt_gr_gate_mean_recompute_scalar_2048_kernel(const float* __restrict__ r, const float* __restrict__ rs,
                                             const float* __restrict__ w_norm, const float* __restrict__ gate,
                                             float* __restrict__ mixed, detail::MaskQ81* __restrict__ mixed_xq,
                                             int n_embd) {
    constexpr int H = 4;
    const int t = blockIdx.x, tid = threadIdx.x;
    const float inv_hc = 1.0f / float(H);
    detail::MaskQ81* q_out = mixed_xq + (size_t)t * (size_t)(n_embd >> 5);
    float* out = mixed + (size_t)t * n_embd;
    for (int d = tid; d < n_embd; d += 256) {
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < H; ++c) {
            const size_t idx = ((size_t)t * H + c) * (size_t)n_embd + (size_t)d;
            const float inv = rs[(size_t)t * H + c];
            const float xv = r[idx] * inv * __ldg(w_norm + (size_t)c * (size_t)n_embd + (size_t)d);
            acc = fmaf(xv, detail::mt_sigmoid(__ldg(gate + idx)), acc);
        }
        const float y = acc * inv_hc;
        out[d] = y;
        detail::mt_q8_put(q_out, d, y);
    }
}

// ---- Host launch wrappers ----

bool write_norm_grouped_2048(float* r, const float* block_out, const float* prev_inject, const float* w_norm,
                                    float* xn, int rows, float eps, void* stream) {
    if (rows <= 0 || !r || !block_out || !prev_inject || !w_norm || !xn) return false;
    mt_gr_norm_grouped_2048_kernel<<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(
        r, block_out, prev_inject, w_norm, xn, kNormEmbed, kHc, eps);
    detail::mt_launch_check("mt_write_norm_grouped_2048");
    return true;
}

bool norm_q8act_2048(float* r, const float* block_out, const float* prev_inject, const float* w_norm, float* rs,
                            void* q8_act, int rows, float eps, void* stream) {
    if (rows <= 0 || !r || !block_out || !prev_inject || !w_norm || !rs || !q8_act ||
        (reinterpret_cast<uintptr_t>(rs) & 3u) != 0u || (reinterpret_cast<uintptr_t>(q8_act) & 15u) != 0u)
        return false;
    mt_gr_norm_q8act_2048_kernel<<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(
        r, block_out, prev_inject, w_norm, rs, q8_act, kNormEmbed, kHc, rows, eps);
    detail::mt_launch_check("mt_norm_q8act_2048");
    return true;
}

bool silu_q8act_256(const float* src, float* lo, float* inject, int hc, int rows, bool split, void* q8_act,
                           void* stream) {
    if (!src || !q8_act || rows <= 0 || hc <= 0 || hc > 32 || (reinterpret_cast<uintptr_t>(q8_act) & 15u) != 0u)
        return false;
    if (split)
        mt_gr_silu_q8act_256_kernel<true><<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(
            src, lo, inject, hc, rows, q8_act);
    else
        mt_gr_silu_q8act_256_kernel<false><<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(
            src, lo, nullptr, hc, rows, q8_act);
    detail::mt_launch_check("mt_silu_q8act_256");
    return true;
}

bool gate_mean_vector_2048(const float* xn, const float* gate, float* mixed, void* mixed_xq, int rows,
                                  void* stream) {
    if (!xn || !gate || !mixed || !mixed_xq || rows <= 0 || (reinterpret_cast<uintptr_t>(xn) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(gate) & 15u) != 0u || (reinterpret_cast<uintptr_t>(mixed) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(mixed_xq) & 3u) != 0u)
        return false;
    mt_gr_gate_mean_vec_2048_kernel<false><<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(
        xn, nullptr, nullptr, gate, mixed, static_cast<detail::MaskQ81*>(mixed_xq), kNormEmbed);
    detail::mt_launch_check("mt_gate_mean_vector_2048");
    return true;
}

bool gate_mean_recompute_scalar_2048(const float* r, const float* rs, const float* w_norm, const float* gate,
                                            float* mixed, void* mixed_xq, int rows, void* stream) {
    if (!r || !rs || !w_norm || !gate || !mixed || !mixed_xq || rows <= 0 ||
        (reinterpret_cast<uintptr_t>(rs) & 3u) != 0u || (reinterpret_cast<uintptr_t>(mixed_xq) & 3u) != 0u)
        return false;
    mt_gr_gate_mean_recompute_scalar_2048_kernel<<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(
        r, rs, w_norm, gate, mixed, static_cast<detail::MaskQ81*>(mixed_xq), kNormEmbed);
    detail::mt_launch_check("mt_gate_mean_recompute_scalar_2048");
    return true;
}

bool gate_mean_recompute_vector_2048(const float* r, const float* rs, const float* w_norm, const float* gate,
                                            float* mixed, void* mixed_xq, int rows, void* stream) {
    if (!r || !rs || !w_norm || !gate || !mixed || !mixed_xq || rows <= 0 ||
        (reinterpret_cast<uintptr_t>(rs) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(r) & 15u) != 0u || (reinterpret_cast<uintptr_t>(w_norm) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(gate) & 15u) != 0u || (reinterpret_cast<uintptr_t>(mixed) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(mixed_xq) & 3u) != 0u)
        return false;
    mt_gr_gate_mean_vec_2048_kernel<true><<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(
        r, rs, w_norm, gate, mixed, static_cast<detail::MaskQ81*>(mixed_xq), kNormEmbed);
    detail::mt_launch_check("mt_gate_mean_recompute_vector_2048");
    return true;
}

}  // namespace moe_turbo::prefill::residual
