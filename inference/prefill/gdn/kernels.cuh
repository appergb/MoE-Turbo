#pragma once

// Fused CUDA GDN prompt prefill candidate (MOE_TURBO_GDN_PREFILL=1).
//
// This header is included by the existing Qwen4/Qwen3.5 prompt recurrence TU
// (`qwen4_gdn_prompt.cu`). It preserves the baseline per-column arithmetic,
// MMA operand layout, BF16 output rounding and RMSNorm reduction order, while
// changing only the launch/dataflow structure:
//
//   baseline: gates -> prepare -> chunk(DV stripe) -> conv_history -> out_norm
//   fused:    prepare(with gates + q/k history) -> chunk(all 128 columns,
//             BF16 out norm, v history)
//
// Both kernels write identical bits for the supported shapes. The candidate
// uses no extra global scratch beyond the existing seed workspace, and any
// ineligible shape/device/value returns false before launching anything.
//
// Portions adapted from PolyStrata's qwen4_gdn_prompt.cu, itself adapted from
// Infernix / NInfer (Ian Ranson, Neroued, and contributors) and Basalt under
// the Apache-2.0 license.

#include "policy.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace moe_turbo::prefill::gdn {

using std::int64_t;
using std::size_t;

constexpr int kS = kStateDim;
constexpr int kHK = kKeyHeads;
constexpr int kCK = kChunkTokens;
constexpr int kNTH = 256;
constexpr int kST = 4;
constexpr int kDV = kS;
constexpr int kConsumerWarps = kDV / 8;
constexpr int kFusedChunkThreads = (kConsumerWarps + 1) * 32;
constexpr float kLog2E = 1.4426950408889634f;

struct alignas(256) PackedQk {
    __nv_bfloat16 q[kCK * kS];
    __nv_bfloat16 k[kCK * kS];
};
struct alignas(256) PackedControl {
    float solve[kCK * kCK];
    float mqk[kCK * kCK];
    float prefix[kCK];
    float suffix[kCK];
    std::uint32_t pad[32];
};
static_assert(sizeof(PackedQk) == kPackedQkBytes, "packed QK size");
static_assert(sizeof(PackedControl) == kPackedControlBytes, "packed control size");

__host__ __device__ constexpr int vector_index(int row, int col) {
    return row * kS + (col ^ (row * 8));
}
__host__ __device__ constexpr int square_index(int row, int col) {
    return row * kCK + (col ^ (((row >> 1) & 3) * 4));
}
__host__ __device__ constexpr int fragment_index(int row, int col) {
    return (col / 8 * 32 + (row % 8) * 4 + (col % 8) / 2) * 4 + (col % 2) * 2 + row / 8;
}

struct alignas(16) QkTile {
    __nv_bfloat16 q[kCK * kS];
    __nv_bfloat16 k[kCK * kS];
};
struct alignas(16) ControlTile {
    float solve[kCK * kCK];
    float mqk[kCK * kCK];
    float prefix[kCK];
    float suffix[kCK];
};
static_assert(sizeof(QkTile) == sizeof(PackedQk) && sizeof(ControlTile) == 2176, "tile sizes");

template <int DV>
struct alignas(16) FusedStage {
    QkTile qk;
    ControlTile control;
    float value[kCK * DV];
};

template <int DV>
struct alignas(16) FusedShared {
    FusedStage<DV> stage[kST];
    std::uint64_t full[kST];
    std::uint64_t empty[kST];
    alignas(16) __nv_bfloat16 norm_y[kCK * kS];
};
static_assert(sizeof(FusedShared<kDV>) == kFusedChunkSmemBytes, "fused chunk shared-memory size");
static_assert(kFusedChunkThreads == 544, "fused chunk thread count");

template <int DV>
__device__ __forceinline__ int value_index(int row, int col) {
    if constexpr (DV >= 32) return row * DV + (col ^ ((row & 3) * 8));
    else if constexpr (DV == 16) return row * DV + (col ^ (((row >> 1) & 1) * 8));
    else return row * DV + col;
}

__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float sigm_fast(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float conv_silu_f32(float v0, float v1, float v2, float x, const float (&w)[4]) {
    const float s = __fmaf_rn(x, w[3], __fmaf_rn(v2, w[2], __fmaf_rn(v1, w[1], __fmul_rn(v0, w[0]))));
    return s / (1.0f + __expf(-s));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
    std::uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "r"(__float_as_uint(hi)), "r"(__float_as_uint(lo)));
    return out;
}
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_tf32(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_init(std::uint64_t* b, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_wait(std::uint64_t* b, unsigned parity) {
#if __CUDA_ARCH__ >= 900
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
                 "@!done bra wait_%=;\n"
                 "}" ::"r"(smem_addr(b)),
                 "r"(parity)
                 : "memory");
#else
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_%=:\n"
                 "mbarrier.test_wait.parity.shared.b64 done, [%0], %1;\n"
                 "@!done bra wait_%=;\n"
                 "}" ::"r"(smem_addr(b)),
                 "r"(parity)
                 : "memory");
#endif
}
__device__ __forceinline__ void mbar_arrive(std::uint64_t* b) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cp_async(std::uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ unsigned movmatrix_t(unsigned pair) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(pair));
    return v;
}
__device__ __forceinline__ void transpose_fp32(float x, float y, float& lo, float& hi) {
    const unsigned a = __float_as_uint(x), b = __float_as_uint(y);
    const unsigned low = movmatrix_t(__byte_perm(a, b, 0x5410));
    const unsigned high = movmatrix_t(__byte_perm(a, b, 0x7632));
    lo = __uint_as_float(__byte_perm(low, high, 0x5410));
    hi = __uint_as_float(__byte_perm(low, high, 0x7632));
}
__device__ __forceinline__ void load_bf16_a(const __nv_bfloat16* p, int k, int lane, unsigned (&a)[4]) {
    ldsm_x4(a[0], a[1], a[2], a[3],
            smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8)));
}
__device__ __forceinline__ void load_bf16_at(const __nv_bfloat16* p, int key, int lane, unsigned (&a)[4]) {
    ldsm_x4_t(a[0], a[1], a[2], a[3],
              smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8)));
}
__device__ __forceinline__ void matrix_x(float (&acc)[4], const float* m, const float (&x)[4], int lane) {
    float lo0, hi0, lo1, hi1;
    transpose_fp32(x[0], x[1], lo0, hi0);
    transpose_fp32(x[2], x[3], lo1, hi1);
    const uint4 a0 = *reinterpret_cast<const uint4*>(m + lane * 4);
    const uint4 a1 = *reinterpret_cast<const uint4*>(m + (32 + lane) * 4);
    mma_tf32(acc, a0.x, a0.y, a0.z, a0.w, __float_as_uint(lo0), __float_as_uint(hi0));
    mma_tf32(acc, a1.x, a1.y, a1.z, a1.w, __float_as_uint(lo1), __float_as_uint(hi1));
}
__device__ __forceinline__ void consumer_barrier() {
    // 16 consumer warps (512 threads) synchronize on a named barrier; the
    // dedicated producer warp (warp 16) keeps streaming through the mbarriers.
    asm volatile("bar.sync 1, 512;" ::: "memory");
}
#endif

// ---- Fused gates + prepare (and q/k conv history update) ----

template <int G>
struct PrepareShared {
    PackedQk qk;
    PackedControl control[G];
    float gram[2][kCK * kCK];
    float prefix[G][kCK];
    float beta[G][kCK];
    float lower[G][kCK * kCK];
    float inv[G][kCK * kCK];
    float sumsq[kNTH / 32][kCK];
};
static_assert(sizeof(PrepareShared<3>) <= 48 * 1024, "prepare shared memory fits");

template <int HV>
__global__ void __launch_bounds__(kNTH, 2)
gdn_prefill_prepare_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int qkv_stride,
                           const float* __restrict__ conv_w, const float* __restrict__ alpha_in,
                           const float* __restrict__ beta_in, int ab_stride, const float* __restrict__ dt,
                           const float* __restrict__ ssm_a, float eps, int T,
                           PackedQk* __restrict__ qk_out, PackedControl* __restrict__ ctl_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int G = HV / kHK;
    __shared__ PrepareShared<G> sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qh = blockIdx.x % kHK, chunk = blockIdx.x / kHK;
    const int start = chunk * kCK, length = min(kCK, T - start);

    const int col = tid & (kS - 1), ch = (tid < kS ? 0 : kHK * kS) + qh * kS + col;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    auto input = [&](int t) { return t >= 0 ? qkv[(int64_t) t * qkv_stride + ch] : hist[ch * 3 + t + 3]; };
    float x0 = input(start - 3), x1 = input(start - 2), x2 = input(start - 1), v[kCK];
#pragma unroll
    for (int r = 0; r < kCK; ++r) {
        const float x = r < length ? qkv[(int64_t) (start + r) * qkv_stride + ch] : 0.0f;
        v[r] = r < length ? conv_silu_f32(x0, x1, x2, x, w) : 0.0f;
        x0 = x1;
        x1 = x2;
        x2 = x;
    }

#pragma unroll
    for (int r = 0; r < kCK; ++r) {
        float sq = v[r] * v[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) sm.sumsq[warp][r] = sq;
    }
    __syncthreads();
    {
        const int w0 = tid < kS ? 0 : 4;
        __nv_bfloat16* dst = tid < kS ? sm.qk.q : sm.qk.k;
#pragma unroll
        for (int r = 0; r < kCK; ++r) {
            const float inv =
                rsqrtf(sm.sumsq[w0][r] + sm.sumsq[w0 + 1][r] + sm.sumsq[w0 + 2][r] + sm.sumsq[w0 + 3][r] + eps);
            dst[vector_index(r, col)] = __float2bfloat16_rn(v[r] * inv);
        }
    }
    if (tid < 32) {
#pragma unroll
        for (int j = 0; j < G; ++j) sm.control[j].pad[tid] = 0;
    }
    if (tid < kCK * G) {
        const int j = tid / kCK, i = tid % kCK, head = qh + j * kHK;
        const int live = min(32, kCK * G - 32 * warp);
        const unsigned mask = live == 32 ? 0xffffffffu : (1u << live) - 1u;
        float g = 0.0f, b = 0.0f;
        if (i < length) {
            const int64_t in_off = (int64_t) (start + i) * ab_stride + head;
            const float a_val = alpha_in[in_off];
            const float b_val = beta_in[in_off];
            const float vg = a_val + dt[head];
            g = (vg > 20.0f ? vg : log1pf(__expf(vg))) * ssm_a[head];
            b = 1.0f / (1.0f + __expf(-b_val));
        }
        sm.beta[j][i] = b;
#pragma unroll
        for (int o = 1; o < kCK; o <<= 1) {
            const float prev = __shfl_up_sync(mask, g, o, kCK);
            if (i >= o) g += prev;
        }
        sm.prefix[j][i] = g;
        sm.control[j].prefix[i] = ex2_approx(g * kLog2E);
        const float last = __shfl_sync(mask, g, kCK - 1, kCK);
        sm.control[j].suffix[i] = ex2_approx((last - g) * kLog2E);
    }
    __syncthreads();

    if (tid < 64) {
        const __nv_bfloat16* a = tid < 32 ? sm.qk.k : sm.qk.q;
        float acc[2][4] = {};
#pragma unroll
        for (int off = 0; off < kS; off += 16) {
            unsigned af[4];
            ldsm_x4(af[0], af[1], af[2], af[3],
                    smem_addr(a + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, off + (lane >> 4) * 8)));
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                unsigned b[2];
                ldsm_x2(b[0], b[1],
                        smem_addr(sm.qk.k + vector_index(n * 8 + (lane & 7), off + ((lane >> 3) & 1) * 8)));
                mma_bf16(acc[n], af[0], af[1], af[2], af[3], b[0], b[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = lane / 4 + (i / 2) * 8, c = n * 8 + (lane & 3) * 2 + (i & 1);
                sm.gram[warp][r * kCK + c] = acc[n][i];
            }
    }
    __syncthreads();

    for (int e = tid; e < G * kCK * kCK; e += kNTH) {
        const int j = e / (kCK * kCK), r = (e / kCK) % kCK, c = e % kCK;
        const float decay = r >= c ? ex2_approx((sm.prefix[j][r] - sm.prefix[j][c]) * kLog2E) : 0.0f;
        const float kk = r >= c ? sm.gram[0][r * kCK + c] * decay : 0.0f;
        sm.lower[j][r * kCK + c] = r > c ? sm.beta[j][r] * kk : 0.0f;
        sm.control[j].mqk[fragment_index(r, c)] = r >= c ? sm.gram[1][r * kCK + c] * decay : 0.0f;
    }
    __syncthreads();

    if (warp < G) {
        const int c = lane & 15;
        const float* lower = sm.lower[warp];
        float* solve = sm.inv[warp];
#pragma unroll
        for (int r = 0; r < kCK; ++r) {
            float v_val = r == c ? 1.0f : 0.0f;
#pragma unroll
            for (int j = 0; j < r; ++j) v_val = fmaf(-lower[r * kCK + j], solve[square_index(j, c)], v_val);
            if (lane < 16) solve[square_index(r, c)] = v_val;
            __syncwarp();
        }
    }
    __syncthreads();

    for (int e = tid; e < G * kCK * kCK; e += kNTH) {
        const int j = e / (kCK * kCK), r = (e / kCK) % kCK, c = e % kCK;
        sm.control[j].solve[fragment_index(r, c)] = sm.inv[j][square_index(r, c)] * sm.beta[j][c];
    }
    __syncthreads();

    const int chunks = (T + kCK - 1) / kCK;
    constexpr int CW = static_cast<int>(sizeof(PackedControl) / 16);
    for (int e = tid; e < G * CW; e += kNTH) {
        const int j = e / CW;
        reinterpret_cast<uint4*>(ctl_out + (int64_t) (qh + j * kHK) * chunks + chunk)[e % CW] =
            reinterpret_cast<const uint4*>(&sm.control[j])[e % CW];
    }
    uint4* qd = reinterpret_cast<uint4*>(qk_out + (int64_t) qh * chunks + chunk);
    const uint4* qs4 = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
    for (int i = tid; i < static_cast<int>(sizeof(PackedQk) / 16); i += kNTH) qd[i] = qs4[i];

    // Q/K conv history: exactly the per-channel update of gdn_conv_hist_kernel.
    // Only chunk 0 reads hist for its first three inputs and no other chunk
    // reads hist (T >= 1), so overwriting here cannot race another prepare CTA.
    if (chunk == 0) {
        float hv[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int t = T - 3 + k;
            hv[k] = t >= 0 ? qkv[(int64_t) t * qkv_stride + ch] : hist[ch * 3 + (t + 3)];
        }
        hist[ch * 3 + 0] = hv[0];
        hist[ch * 3 + 1] = hv[1];
        hist[ch * 3 + 2] = hv[2];
    }
#endif
}

// ---- Fused chunk scan + output RMSNorm + value conv history update ----

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int HV, int DV>
__device__ __forceinline__ void produce_prefill(FusedShared<DV>& sm, const float* __restrict__ qkv,
                                                int qkv_stride, const PackedQk* __restrict__ qk,
                                                const PackedControl* __restrict__ ctl, int head, int vstart,
                                                int chunks, int T, int lane) {
    constexpr int PER_ROW = (DV * static_cast<int>(sizeof(float))) / 16;
    constexpr int EL = 16 / static_cast<int>(sizeof(float));
    const PackedQk* qsrc = qk + (int64_t) (head % kHK) * chunks;
    const PackedControl* csrc = ctl + (int64_t) head * chunks;
    const float* vsrc = qkv + 2 * kHK * kS + head * kS + vstart;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % kST;
        if (chunk >= kST) {
            const unsigned prev_p = ((chunk / kST) - 1) & 1;
            mbar_wait(&sm.empty[slot], prev_p);
            mbar_wait(&sm.full[slot], prev_p);
        }
        FusedStage<DV>& st = sm.stage[slot];
        const uint4* qs = reinterpret_cast<const uint4*>(qsrc + chunk);
        uint4* qd = reinterpret_cast<uint4*>(&st.qk);
#pragma unroll
        for (int i = lane; i < static_cast<int>(sizeof(QkTile) / 16); i += 32) cp16(qd + i, qs + i, 16);
        const uint4* cs_p = reinterpret_cast<const uint4*>(csrc + chunk);
        uint4* cd = reinterpret_cast<uint4*>(&st.control);
#pragma unroll
        for (int i = lane; i < static_cast<int>(sizeof(ControlTile) / 16); i += 32) cp16(cd + i, cs_p + i, 16);
#pragma unroll
        for (int i = lane; i < kCK * PER_ROW; i += 32) {
            const int row = i / PER_ROW, col = (i % PER_ROW) * EL, t = chunk * kCK + row;
            cp16(st.value + value_index<DV>(row, col), vsrc + (int64_t) (t < T ? t : 0) * qkv_stride + col,
                 t < T ? 16 : 0);
        }
        mbar_arrive_cp_async(&sm.full[slot]);
    }
}

template <int HV, int DV, bool SIGMOID_GATE>
__device__ __forceinline__ void consume_prefill(FusedShared<DV>& sm, float* __restrict__ state,
                                                const float* __restrict__ hist,
                                                const float* __restrict__ conv_w, const float* __restrict__ z,
                                                int z_stride, const float* __restrict__ gamma, float eps,
                                                float* __restrict__ out, int head, int vstart, int chunks, int T,
                                                int warp, int lane) {
    constexpr int MT = kS / 16;
    const int g = lane >> 2, t = lane & 3;
    const float scale = rsqrtf(static_cast<float>(kS));
    const int col = warp * 8 + t * 2;
    const int v0 = vstart + col;
    const int v1 = v0 + 1;

    float* st_col0 = state + ((size_t) head * kS + (size_t) v0) * kS;
    float* st_col1 = state + ((size_t) head * kS + (size_t) v1) * kS;
    float st[MT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int key = m * 16 + g;
        st[m][0] = st_col0[key];
        st[m][1] = st_col1[key];
        st[m][2] = st_col0[key + 8];
        st[m][3] = st_col1[key + 8];
    }

    const int ch = 2 * kHK * kS + head * kS + v0;
    float w0[4], w1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w0[i] = conv_w[ch * 4 + i];
        w1[i] = conv_w[(ch + 1) * 4 + i];
    }
    float2 last = g >= 5 ? make_float2(hist[ch * 3 + g - 5], hist[(ch + 1) * 3 + g - 5]) : make_float2(0.0f, 0.0f);

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % kST;
        float2 prev[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            prev[i] = make_float2(__shfl_sync(0xffffffffu, last.x, (5 + i) * 4 + t),
                                  __shfl_sync(0xffffffffu, last.y, (5 + i) * 4 + t));
        }
        mbar_wait(&sm.full[slot], (chunk / kST) & 1);
        if (lane == 0 && chunk >= kST) mbar_wait(&sm.empty[slot], ((chunk / kST) - 1) & 1);
        const FusedStage<DV>& sg = sm.stage[slot];
        const ControlTile& p = sg.control;

        float hist_acc[4] = {}, pred[4] = {};
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            unsigned ka[4], qa[4];
            load_bf16_a(sg.qk.k, m * 16, lane, ka);
            load_bf16_a(sg.qk.q, m * 16, lane, qa);
            const unsigned b0 = movmatrix_t(pack_bf16x2(st[m][0], st[m][1]));
            const unsigned b1 = movmatrix_t(pack_bf16x2(st[m][2], st[m][3]));
            mma_bf16(pred, ka[0], ka[1], ka[2], ka[3], b0, b1);
            mma_bf16(hist_acc, qa[0], qa[1], qa[2], qa[3], b0, b1);
        }

        float2 x[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = g - 3 + i;
            x[i] = row >= 0 ? *reinterpret_cast<const float2*>(sg.value + value_index<DV>(row, col))
                            : (row == -3 ? prev[0] : (row == -2 ? prev[1] : prev[2]));
            x[4 + i] = *reinterpret_cast<const float2*>(sg.value + value_index<DV>(g + 5 + i, col));
        }
        last = x[7];
        const bool live0 = chunk * kCK + g < T;
        const bool live1 = chunk * kCK + g + 8 < T;
        const float v00 = live0 ? conv_silu_f32(x[0].x, x[1].x, x[2].x, x[3].x, w0) : 0.0f;
        const float v01 = live0 ? conv_silu_f32(x[0].y, x[1].y, x[2].y, x[3].y, w1) : 0.0f;
        const float v10 = live1 ? conv_silu_f32(x[4].x, x[5].x, x[6].x, x[7].x, w0) : 0.0f;
        const float v11 = live1 ? conv_silu_f32(x[4].y, x[5].y, x[6].y, x[7].y, w1) : 0.0f;

        const float r[4] = {v00 - p.prefix[g] * pred[0], v01 - p.prefix[g] * pred[1],
                            v10 - p.prefix[g + 8] * pred[2], v11 - p.prefix[g + 8] * pred[3]};
        float d[4] = {};
        matrix_x(d, p.solve, r, lane);

        hist_acc[0] *= p.prefix[g];
        hist_acc[1] *= p.prefix[g];
        hist_acc[2] *= p.prefix[g + 8];
        hist_acc[3] *= p.prefix[g + 8];
        matrix_x(hist_acc, p.mqk, d, lane);

        {
            const int t0 = chunk * kCK + g;
            if (t0 < T)
                *reinterpret_cast<__nv_bfloat162*>(&sm.norm_y[g * kS + col]) =
                    __floats2bfloat162_rn(hist_acc[0] * scale, hist_acc[1] * scale);
            if (t0 + 8 < T)
                *reinterpret_cast<__nv_bfloat162*>(&sm.norm_y[(g + 8) * kS + col]) =
                    __floats2bfloat162_rn(hist_acc[2] * scale, hist_acc[3] * scale);
        }

        const unsigned db0 = movmatrix_t(pack_bf16x2(d[0] * p.suffix[g], d[1] * p.suffix[g]));
        const unsigned db1 = movmatrix_t(pack_bf16x2(d[2] * p.suffix[g + 8], d[3] * p.suffix[g + 8]));
        const float decay = p.prefix[kCK - 1];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            st[m][0] *= decay;
            st[m][1] *= decay;
            st[m][2] *= decay;
            st[m][3] *= decay;
            unsigned af[4];
            load_bf16_at(sg.qk.k, m * 16, lane, af);
            mma_bf16(st[m], af[0], af[1], af[2], af[3], db0, db1);
        }
        __syncwarp();
        if (lane == 0 && chunk + kST < chunks) mbar_arrive(&sm.empty[slot]);

        consumer_barrier();
        const int out_t = chunk * kCK + warp;
        if (out_t < T) {
            const size_t out_base = (size_t) out_t * HV * kS + (size_t) head * kS;
            const size_t z_base = (size_t) out_t * z_stride + (size_t) head * kS;
            float oc[4], w[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c = lane + 32 * k;
                oc[k] = __bfloat162float(sm.norm_y[warp * kS + c]);
                float sp = oc[k] * oc[k];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
                w[k] = sp;
            }
            const float ss = w[0] + w[1] + w[2] + w[3];
            const float inv = rsqrtf(ss / static_cast<float>(kS) + eps);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c = lane + 32 * k;
                const float zv = z[z_base + c];
                const float gv = SIGMOID_GATE ? sigm_fast(zv) : (zv * sigm_fast(zv));
                out[out_base + c] = oc[k] * inv * gamma[c] * gv;
            }
        }
        consumer_barrier();
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int key = m * 16 + g;
        st_col0[key] = st[m][0];
        st_col1[key] = st[m][1];
        st_col0[key + 8] = st[m][2];
        st_col1[key + 8] = st[m][3];
    }
}
#endif

template <int HV, bool SIGMOID_GATE>
__global__ void __launch_bounds__(kFusedChunkThreads)
gdn_prefill_chunk_kernel(float* __restrict__ state, float* __restrict__ hist, const float* __restrict__ qkv,
                         int qkv_stride, const float* __restrict__ conv_w, const PackedQk* __restrict__ qk,
                         const PackedControl* __restrict__ ctl, const float* __restrict__ z, int z_stride,
                         const float* __restrict__ gamma, float eps, float* __restrict__ out, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int DV = kDV;
    constexpr int NC = kConsumerWarps;
    extern __shared__ __align__(16) unsigned char backing[];
    auto& sm = *reinterpret_cast<FusedShared<DV>*>(backing);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.x;
    const int chunks = (T + kCK - 1) / kCK;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < kST; ++i) {
            mbar_init(&sm.full[i], 32);
            mbar_init(&sm.empty[i], NC);
        }
#if __CUDA_ARCH__ >= 900
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
    __syncthreads();
    if (warp == NC)
        produce_prefill<HV, DV>(sm, qkv, qkv_stride, qk, ctl, head, 0, chunks, T, lane);
    else
        consume_prefill<HV, DV, SIGMOID_GATE>(sm, state, hist, conv_w, z, z_stride, gamma, eps, out, head, 0, chunks, T,
                                             warp, lane);
    __syncthreads();

    // Value conv history: the per-channel update of gdn_conv_hist_kernel.
    if (threadIdx.x < kS) {
        const int c = threadIdx.x;
        const int ch = 2 * kHK * kS + head * kS + c;
        float hv[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int t = T - 3 + k;
            hv[k] = t >= 0 ? qkv[(int64_t) t * qkv_stride + ch] : hist[ch * 3 + (t + 3)];
        }
        hist[ch * 3 + 0] = hv[0];
        hist[ch * 3 + 1] = hv[1];
        hist[ch * 3 + 2] = hv[2];
    }
#endif
}

namespace detail {

template <int HV>
inline bool prefetch_attrs(int dev, bool sigmoid_gate, std::size_t max_optin_smem) {
    static std::atomic<int> attr_state[kMaxDevices][2];
    if (dev < 0 || dev >= kMaxDevices) return false;
    const int gi = sigmoid_gate ? 1 : 0;
    int st = attr_state[dev][gi].load(std::memory_order_acquire);
    if (st == 1) return true;
    if (st < 0) return false;
    if (max_optin_smem < kFusedChunkSmemBytes) return false;
    cudaError_t e;
    if (sigmoid_gate) {
        e = cudaFuncSetAttribute(gdn_prefill_chunk_kernel<HV, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kFusedChunkSmemBytes));
        if (e == cudaSuccess)
            (void) cudaFuncSetAttribute(gdn_prefill_chunk_kernel<HV, true>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    } else {
        e = cudaFuncSetAttribute(gdn_prefill_chunk_kernel<HV, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kFusedChunkSmemBytes));
        if (e == cudaSuccess)
            (void) cudaFuncSetAttribute(gdn_prefill_chunk_kernel<HV, false>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        attr_state[dev][gi].store(-1, std::memory_order_release);
        return false;
    }
    (void) cudaGetLastError();
    attr_state[dev][gi].store(1, std::memory_order_release);
    return true;
}

}  // namespace detail

template <int HV>
inline bool run_prefill(float* state, float* hist, const float* qkv, int qkv_stride, const float* conv_w,
                        const float* z, int z_stride, const float* alpha_in, const float* beta_in, int ab_stride,
                        const float* dt, const float* ssm_a, const float* gamma, float* out, void* work,
                        std::size_t work_bytes, int rows, float eps, bool sigmoid_gate, int dev, cudaStream_t stream) {
    if (!prefill_enabled()) return false;

    int major = 0, max_smem = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        note_fallback(Fallback::DeviceAttribute);
        return false;
    }

    Request req;
    req.env_enabled = true;
    req.rows = rows;
    req.s_dim = kS;
    req.k_heads = kHK;
    req.v_heads = HV;
    req.qkv_stride = qkv_stride;
    req.qkv = qkv;
    req.conv_w = conv_w;
    req.work = work;
    req.work_bytes = work_bytes;
    req.compute_major = major;
    req.max_optin_smem = max_smem > 0 ? static_cast<std::size_t>(max_smem) : 0u;
    const Eligibility eligibility = evaluate(req);
    if (!eligibility.eligible) {
        note_fallback(eligibility.reason);
        return false;
    }

    const WorkLayout layout = layout_work(work, work_bytes, rows, HV);
    if (!layout.ok) {
        note_fallback(Fallback::Workspace);
        return false;
    }
    if (!detail::prefetch_attrs<HV>(dev, sigmoid_gate, req.max_optin_smem)) {
        note_fallback(Fallback::DeviceAttribute);
        return false;
    }

    auto* wbase = static_cast<std::uint8_t*>(work) + layout.pad;
    auto* qk = reinterpret_cast<PackedQk*>(wbase);
    auto* ctl = reinterpret_cast<PackedControl*>(wbase + layout.qk_bytes);
    const int chunks = (rows + kCK - 1) / kCK;

    gdn_prefill_prepare_kernel<HV><<<static_cast<unsigned>(kHK * chunks), kNTH, 0, stream>>>(
        hist, qkv, qkv_stride, conv_w, alpha_in, beta_in, ab_stride, dt, ssm_a, eps, rows, qk, ctl);
    if (sigmoid_gate)
        gdn_prefill_chunk_kernel<HV, true><<<HV, kFusedChunkThreads, kFusedChunkSmemBytes, stream>>>(
            state, hist, qkv, qkv_stride, conv_w, qk, ctl, z, z_stride, gamma, eps, out, rows);
    else
        gdn_prefill_chunk_kernel<HV, false><<<HV, kFusedChunkThreads, kFusedChunkSmemBytes, stream>>>(
            state, hist, qkv, qkv_stride, conv_w, qk, ctl, z, z_stride, gamma, eps, out, rows);

    const cudaError_t launch_error = cudaGetLastError();
    if (launch_error != cudaSuccess)
        throw std::runtime_error(std::string("q4_gdn_prompt_prefill: ") + cudaGetErrorString(launch_error));
    note_fused_launched(rows, HV, 2, kFusedChunkSmemBytes);
    return true;
}

}  // namespace moe_turbo::prefill::gdn
