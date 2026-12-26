#pragma once

// Included inside strata::poly::prefill_q8's anonymous namespace in prefill_q8_gemm.cu.
// Requires moe_turbo_q8_projection_policy.hpp (inference/experts/compute/projection/policy.hpp)
// to be included at global scope beforehand.
// Reuses Q81Block, Q8PMats, Q8PPick, pick_q8p_mat, qc_mma_s8, and strata::kernels PDL helpers.
//
// Zero-SMEM, barrier-free SM80+ INT8 Tensor Core decode projection for ncols = 1..8:
//   - 1 warp (32 threads) per CTA owns 16 output rows (fine grid granularity on n_out = 2048).
//   - Weight codes: coalesced uint2 (8 B/lane = 32 B/row) via __ldcg (L2-cached, L1-bypass)
//     in a rolling 4-block (128 K, 2048 B/warp) register pipeline.
//   - Weight scales: uint2 (4 fp16 scales) via __ldg 1 step ahead, swapped across even/odd
//     lanes via 2x __shfl_xor_sync.
//   - Activations (x_q8_1): loaded via __ldg from the full 128 KiB L1 cache (1 step ahead for
//     scales, 1 block ahead for codes); inactive columns (g >= ncols) issue zero reads.
//   - Bitwise parity: applies the same K-index bijection pi(4t+j)=8t+j, pi(16+4t+j)=8t+4+j
//     to both A and B operands of mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (exact int32
//     dot product), then preserves the identical 4-chain fmaf(__fmul_rn(dw, dx), float(d), acc)
//     order and __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3)) epilogue as q8p_multi_gemv_kernel.

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ float q8p_proj_h16_lo(uint32_t u) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(u & 0xffffu)));
}

__device__ __forceinline__ float q8p_proj_h16_hi(uint32_t u) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(u >> 16)));
}

template <int KB>
__device__ __forceinline__ void q8p_proj_load_x(const Q81Block* xp, int t, bool x_valid,
                                                uint32_t& b0, uint32_t& b1) {
    if (!x_valid) {
        b0 = 0u;
        b1 = 0u;
        return;
    }
    if constexpr ((KB & 1) == 1) {
        // x_q8_1 is 16B aligned and nb is a multiple of 8, so (g*nb + 4*st)*36 is 16B aligned.
        // Odd KB (1, 3) places qs + 8*t at byte offset {40, 112} + 8*t (8B aligned).
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(xp[KB].qs + 8 * t));
        b0 = v.x;
        b1 = v.y;
    } else {
        // Even KB (0, 2) places qs + 8*t at byte offset {4, 76} + 8*t (4B aligned).
        const uint32_t* p = reinterpret_cast<const uint32_t*>(xp[KB].qs + 8 * t);
        b0 = __ldg(p);
        b1 = __ldg(p + 1);
    }
}

__device__ __forceinline__ float q8p_proj_load_dx(const Q81Block* xp, int t, bool x_valid) {
    if (!x_valid) return 0.0f;
    const uint32_t ds_u = __ldg(reinterpret_cast<const uint32_t*>(&xp[t].ds));
    return q8p_proj_h16_lo(ds_u);
}

template <int KB>
__device__ __forceinline__ void q8p_proj_step_mma(float (&acc_k)[4], uint2 wa, uint2 wb, float da, float db,
                                                  uint32_t b0, uint32_t b1, float dx_vec, int t) {
    const float dx0 = __shfl_sync(0xffffffffu, dx_vec, 8 * t + KB);
    const float dx1 = __shfl_sync(0xffffffffu, dx_vec, 8 * t + 4 + KB);
    int d[4];
    qc_mma_s8(d, wa.x, wb.x, wa.y, wb.y, b0, b1);
    acc_k[0] = fmaf(__fmul_rn(da, dx0), static_cast<float>(d[0]), acc_k[0]);
    acc_k[1] = fmaf(__fmul_rn(da, dx1), static_cast<float>(d[1]), acc_k[1]);
    acc_k[2] = fmaf(__fmul_rn(db, dx0), static_cast<float>(d[2]), acc_k[2]);
    acc_k[3] = fmaf(__fmul_rn(db, dx1), static_cast<float>(d[3]), acc_k[3]);
}

__device__ __forceinline__ float q8p_proj_finalize(float c0, float c1, float c2, float c3, float osc) {
    const float v = __fadd_rn(__fadd_rn(c0, c1), __fadd_rn(c2, c3));
    return (osc == 1.0f) ? v : __fmul_rn(v, osc);
}

#endif

__global__ void __launch_bounds__(32, 16)
q8p_multi_tc_reg_kernel(Q8PMats m, const Q81Block* x, int n_in, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const Q8PPick pk = pick_q8p_mat(m, static_cast<int>(blockIdx.x));
    const int k = pk.k;
    const int n_out = m.n_out[k];
    const float osc = m.out_scale[k];

    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int nb = n_in >> 5;
    const int steps = nb >> 2;
    const int row0 = pk.bx * ::moe_turbo::projection::kRowsPerCta;

    const int r_lo = min(row0 + g, n_out - 1);
    const int r_hi = min(row0 + g + 8, n_out - 1);
    const int r_sc = (t & 1) ? r_hi : r_lo;

    const uint2* wp_lo = reinterpret_cast<const uint2*>(m.codes[k] + static_cast<size_t>(r_lo) * n_in) + t;
    const uint2* wp_hi = reinterpret_cast<const uint2*>(m.codes[k] + static_cast<size_t>(r_hi) * n_in) + t;
    const uint2* sp = reinterpret_cast<const uint2*>(m.scales[k] + static_cast<size_t>(r_sc) * nb);

    // Issue step-0 weights and scales before pdl_wait() so SM90+/SM120 PDL overlaps predecessor tail.
    uint2 wa0 = __ldcg(wp_lo + 0);
    uint2 wb0 = __ldcg(wp_hi + 0);
    uint2 wa1 = __ldcg(wp_lo + 4);
    uint2 wb1 = __ldcg(wp_hi + 4);
    uint2 wa2 = __ldcg(wp_lo + 8);
    uint2 wb2 = __ldcg(wp_hi + 8);
    uint2 wa3 = __ldcg(wp_lo + 12);
    uint2 wb3 = __ldcg(wp_hi + 12);
    uint2 ws_cur = __ldg(sp);

    strata::kernels::pdl_trigger();
    strata::kernels::pdl_wait();

    const bool x_valid = (g < ncols);
    const Q81Block* xp = x + static_cast<size_t>(x_valid ? g : 0) * nb;

    float dx_cur = q8p_proj_load_dx(xp, t, x_valid);
    uint32_t bx0, bx1;
    q8p_proj_load_x<0>(xp, t, x_valid, bx0, bx1);

    float acc0[4] = {};
    float acc1[4] = {};
    float acc2[4] = {};
    float acc3[4] = {};

#pragma unroll 1
    for (int st = 0; st < steps - 1; ++st) {
        const uint2 ws_nxt = __ldg(sp + 1);
        const float dx_nxt = q8p_proj_load_dx(xp + 4, t, x_valid);

        const uint32_t ws_other_x = __shfl_xor_sync(0xffffffffu, ws_cur.x, 1);
        const uint32_t ws_other_y = __shfl_xor_sync(0xffffffffu, ws_cur.y, 1);
        const uint32_t a01 = (t & 1) ? ws_other_x : ws_cur.x;
        const uint32_t a23 = (t & 1) ? ws_other_y : ws_cur.y;
        const uint32_t b01 = (t & 1) ? ws_cur.x : ws_other_x;
        const uint32_t b23 = (t & 1) ? ws_cur.y : ws_other_y;

        uint32_t nx0, nx1;

        q8p_proj_load_x<1>(xp, t, x_valid, nx0, nx1);
        q8p_proj_step_mma<0>(acc0, wa0, wb0, q8p_proj_h16_lo(a01), q8p_proj_h16_lo(b01), bx0, bx1, dx_cur, t);
        wa0 = __ldcg(wp_lo + 16);
        wb0 = __ldcg(wp_hi + 16);

        q8p_proj_load_x<2>(xp, t, x_valid, bx0, bx1);
        q8p_proj_step_mma<1>(acc1, wa1, wb1, q8p_proj_h16_hi(a01), q8p_proj_h16_hi(b01), nx0, nx1, dx_cur, t);
        wa1 = __ldcg(wp_lo + 20);
        wb1 = __ldcg(wp_hi + 20);

        q8p_proj_load_x<3>(xp, t, x_valid, nx0, nx1);
        q8p_proj_step_mma<2>(acc2, wa2, wb2, q8p_proj_h16_lo(a23), q8p_proj_h16_lo(b23), bx0, bx1, dx_cur, t);
        wa2 = __ldcg(wp_lo + 24);
        wb2 = __ldcg(wp_hi + 24);

        q8p_proj_load_x<0>(xp + 4, t, x_valid, bx0, bx1);
        q8p_proj_step_mma<3>(acc3, wa3, wb3, q8p_proj_h16_hi(a23), q8p_proj_h16_hi(b23), nx0, nx1, dx_cur, t);
        wa3 = __ldcg(wp_lo + 28);
        wb3 = __ldcg(wp_hi + 28);

        wp_lo += 16;
        wp_hi += 16;
        sp += 1;
        xp += 4;
        ws_cur = ws_nxt;
        dx_cur = dx_nxt;
    }

    {
        const uint32_t ws_other_x = __shfl_xor_sync(0xffffffffu, ws_cur.x, 1);
        const uint32_t ws_other_y = __shfl_xor_sync(0xffffffffu, ws_cur.y, 1);
        const uint32_t a01 = (t & 1) ? ws_other_x : ws_cur.x;
        const uint32_t a23 = (t & 1) ? ws_other_y : ws_cur.y;
        const uint32_t b01 = (t & 1) ? ws_cur.x : ws_other_x;
        const uint32_t b23 = (t & 1) ? ws_cur.y : ws_other_y;

        uint32_t nx0, nx1;
        q8p_proj_load_x<1>(xp, t, x_valid, nx0, nx1);
        q8p_proj_step_mma<0>(acc0, wa0, wb0, q8p_proj_h16_lo(a01), q8p_proj_h16_lo(b01), bx0, bx1, dx_cur, t);

        q8p_proj_load_x<2>(xp, t, x_valid, bx0, bx1);
        q8p_proj_step_mma<1>(acc1, wa1, wb1, q8p_proj_h16_hi(a01), q8p_proj_h16_hi(b01), nx0, nx1, dx_cur, t);

        q8p_proj_load_x<3>(xp, t, x_valid, nx0, nx1);
        q8p_proj_step_mma<2>(acc2, wa2, wb2, q8p_proj_h16_lo(a23), q8p_proj_h16_lo(b23), bx0, bx1, dx_cur, t);

        q8p_proj_step_mma<3>(acc3, wa3, wb3, q8p_proj_h16_hi(a23), q8p_proj_h16_hi(b23), nx0, nx1, dx_cur, t);
    }

    const int row_lo = row0 + g;
    const int row_hi = row0 + g + 8;
    const int col0 = 2 * t;
    const int col1 = 2 * t + 1;
    if (row_lo < n_out) {
        if (col0 < ncols) {
            m.y[k][static_cast<size_t>(col0) * n_out + row_lo] =
                q8p_proj_finalize(acc0[0], acc1[0], acc2[0], acc3[0], osc);
        }
        if (col1 < ncols) {
            m.y[k][static_cast<size_t>(col1) * n_out + row_lo] =
                q8p_proj_finalize(acc0[1], acc1[1], acc2[1], acc3[1], osc);
        }
    }
    if (row_hi < n_out) {
        if (col0 < ncols) {
            m.y[k][static_cast<size_t>(col0) * n_out + row_hi] =
                q8p_proj_finalize(acc0[2], acc1[2], acc2[2], acc3[2], osc);
        }
        if (col1 < ncols) {
            m.y[k][static_cast<size_t>(col1) * n_out + row_hi] =
                q8p_proj_finalize(acc0[3], acc1[3], acc2[3], acc3[3], osc);
        }
    }
#else
    (void) m;
    (void) x;
    (void) n_in;
    (void) ncols;
#endif
}

std::atomic<int8_t> g_q8p_proj_ready[64];

bool ensure_q8p_proj_ready(int dev) noexcept {
    if (dev < 0 || dev >= 64) return false;
    const int8_t cur = g_q8p_proj_ready[dev].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;
    cudaFuncAttributes fa{};
    const cudaError_t err = cudaFuncGetAttributes(&fa, q8p_multi_tc_reg_kernel);
    if (err == cudaErrorStreamCaptureUnsupported) {
        (void) cudaGetLastError();
        return false;
    }
    const bool ok = (err == cudaSuccess && fa.ptxVersion >= 80 && fa.binaryVersion >= 80);
    if (err != cudaSuccess) (void) cudaGetLastError();
    g_q8p_proj_ready[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

void warm_q8p_proj(int dev) noexcept {
    if (::moe_turbo::projection::enabled()) (void) ensure_q8p_proj_ready(dev);
}

void launch_q8p_proj(const Q8PMats& pm, const Q81Block* xb, int n_in, int ncols,
                     int total_cta, cudaStream_t stream) {
    ::moe_turbo::projection::launched.store(true, std::memory_order_relaxed);
    strata::kernels::launch_pdl(q8p_multi_tc_reg_kernel, dim3(static_cast<unsigned>(total_cta)), dim3(32), 0,
                                stream, pm, xb, n_in, ncols);
}
