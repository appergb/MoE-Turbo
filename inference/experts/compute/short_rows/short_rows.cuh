#pragma once

// Included inside strata::poly's anonymous namespace in engine/src/poly/moe_grouped.cu.
// Requires moe_turbo_short_rows_policy.hpp and moe_turbo_short_rows_codec.hpp to be
// included at global scope beforehand.
//
// SM80+ short-row-specialized, zero-dynamic-SMEM Q4_K / Q5_K / Q6_K grouped MoE kernels
// targeting RTX 4070 Laptop 8 GB (sm_89, 36 SMs, 128 KiB unified L1/SMEM, 32 MiB L2):
//
//   1. Zero dynamic SMEM (0 B in DOWN, 256 B..2 KiB static res in GU):
//      Eliminates xq/hq SMEM staging loops and entry __syncthreads() barriers (DOWN is
//      100% barrier-free; GU has 1 barrier total for cn <= 8), leaving 112-128 KiB L1/SM
//      so all n_tok <= 8 activations (<= 18 KiB xq, <= 4.5 KiB hq/group) stay L1-resident.
//   2. DFlash2 short-group fast paths (cn == 1 and cn == 2 are ~77-86% of real hot groups):
//      - GU cn==1: K-outer single pass over all 8 warp rows (4 gate + 4 up interleaved),
//        loading xq and computing dot2 ONCE per step (8x fewer activation loads & dot2 ops).
//      - GU cn==2: K-outer 2 passes of 4 rows (gate then up), 4x fewer xq loads & dot2 ops.
//      - DOWN SingleStep (n_ff == 512): hoists XFrag ONCE in registers across all 8 rows
//        for cn==1 (8 regs) and cn==2 (16 regs), with zero k-loop and next-pair prefetch
//        overlapped across interleaved warp_sum reductions (including Q6_K).
//   3. Zero-spill single-pass handling of cn == 5..8 without MAX_CN register explosion:
//      - GU cn==5..8: 1 row/pass with float s[8] (8 accumulators, not 16), reading weights ONCE.
//      - DOWN SingleStep cn>=3: zero MAX_CN chunking and zero float s[MAX_CN] array — loads
//        & pre-unpacks each row ONCE and streams all cn tokens in register pairs (~36 regs).
//      - No forced __launch_bounds__(256, 4) register cap that caused heavy Q5_K spills.
//   4. L1-cached wide weight loads without warp-shuffle storms or redundant per-token unpack:
//      - Q4_K/Q5_K: 1x LDG.128 (uint4 dm+scales header) + 2/4x LDG.32 (int32), zero shuffles,
//        pre-unpacked into SrQ45W once before multi-token loops.
//      - Q6_K: 2x LDG.32 on even block; 1x LDG.32 + 1x __shfl_down_sync + __funnelshift_r
//        for odd-block ql + L1-cached qh/scales/d (1 shuffle vs 15 in q4-tiles).
//   5. Strict 0-ULP bit-exact parity: identical dp4a terms, ascending k accumulation order,
//      16-8-4-2-1 XOR warp_sum tree, SwiGLU + clamp + Q8_1 quant, and cpu_placeholder behavior.

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)

namespace srp = ::moe_turbo::short_rows;
namespace srl = ::moe_turbo::short_rows::codec;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// ---- Warp reduction helpers (exact 16, 8, 4, 2, 1 XOR butterfly order) ----

__device__ __forceinline__ void sr_warp_sum_2(float& a, float& b) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b += __shfl_xor_sync(0xffffffffu, b, o);
    }
}

__device__ __forceinline__ void sr_warp_sum_4(float& a0, float& a1, float& a2, float& a3) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, o);
        a1 += __shfl_xor_sync(0xffffffffu, a1, o);
        a2 += __shfl_xor_sync(0xffffffffu, a2, o);
        a3 += __shfl_xor_sync(0xffffffffu, a3, o);
    }
}

__device__ __forceinline__ void sr_warp_sum_8(float& a0, float& a1, float& a2, float& a3,
                                              float& b0, float& b1, float& b2, float& b3) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, o);
        a1 += __shfl_xor_sync(0xffffffffu, a1, o);
        a2 += __shfl_xor_sync(0xffffffffu, a2, o);
        a3 += __shfl_xor_sync(0xffffffffu, a3, o);
        b0 += __shfl_xor_sync(0xffffffffu, b0, o);
        b1 += __shfl_xor_sync(0xffffffffu, b1, o);
        b2 += __shfl_xor_sync(0xffffffffu, b2, o);
        b3 += __shfl_xor_sync(0xffffffffu, b3, o);
    }
}

// ---- L1-cached activation fragment loaders ----

struct SrQ45XFrag {
    int u[4];
    int dot2[2];
    float d8[2];
};

__device__ __forceinline__ SrQ45XFrag sr_load_q45_xfrag(const block_q8_1* STRATA_PDL_RESTRICT x_pair, int lane) {
    const int blk_local = srl::q45_blk_local(lane);
    const int bq8_offset = srl::q45_bq8_offset(lane);
    const int l4 = srl::q45_l4(lane);
    const block_q8_1* base = x_pair + blk_local * 8 + bq8_offset;
    SrQ45XFrag xf;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const block_q8_1* bq8i = base + i;
        const uint32_t ds_u = *reinterpret_cast<const uint32_t*>(&bq8i->ds);
        xf.d8[i] = __half2float(__ushort_as_half(static_cast<uint16_t>(ds_u & 0xFFFFu)));
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + l4;
        const int u0 = q8[0];
        const int u1 = q8[4];
        xf.u[2 * i + 0] = u0;
        xf.u[2 * i + 1] = u1;
        xf.dot2[i] = STRATA_DP4A(0x01010101, u1, STRATA_DP4A(0x01010101, u0, 0));
    }
    return xf;
}

struct SrQ6XFrag {
    int u[2];
    float d8[2];
};

__device__ __forceinline__ SrQ6XFrag sr_load_q6_xfrag(const block_q8_1* STRATA_PDL_RESTRICT x_blk, int lane) {
    const int bq8_offset = srl::q6_bq8_offset(lane);
    const int q_word = lane & 7;
    SrQ6XFrag xf;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const block_q8_1* bq8i = x_blk + bq8_offset + 2 * i;
        const uint32_t ds_u = *reinterpret_cast<const uint32_t*>(&bq8i->ds);
        xf.d8[i] = __half2float(__ushort_as_half(static_cast<uint16_t>(ds_u & 0xFFFFu)));
        xf.u[i] = reinterpret_cast<const int*>(bq8i->qs)[q_word];
    }
    return xf;
}

// ---- Pre-unpacked weight structs & exact dot products ----

struct SrQ45W {
    int q00;
    int q10;
    int q01;
    int q11;
    uint32_t scm;  // {sc0, sc1, m0, m1}
    float d;
    float dmin;
};

template <int TY>
__device__ __forceinline__ float sr_q45_dot(const SrQ45W& w, const SrQ45XFrag& xf) {
    const int sc0 = srl::scm_sc0(w.scm);
    const int sc1 = srl::scm_sc1(w.scm);
    const int m0 = srl::scm_m0(w.scm);
    const int m1 = srl::scm_m1(w.scm);
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
    if constexpr (TY == 12) {
        const int dot1_0 = STRATA_DP4A(w.q10, xf.u[1], STRATA_DP4A(w.q00, xf.u[0], 0));
        sumf_d += xf.d8[0] * (dot1_0 * sc0);
        sumf_m += xf.d8[0] * (xf.dot2[0] * m0);
        const int dot1_1 = STRATA_DP4A(w.q11, xf.u[3], STRATA_DP4A(w.q01, xf.u[2], 0));
        sumf_d += xf.d8[1] * (dot1_1 * sc1);
        sumf_m += xf.d8[1] * (xf.dot2[1] * m1);
    } else {
        const int dot1_0 = STRATA_DP4A(w.q00, xf.u[0], STRATA_DP4A(w.q10, xf.u[1], 0));
        sumf_d += xf.d8[0] * (dot1_0 * sc0);
        sumf_m += xf.d8[0] * (xf.dot2[0] * m0);
        const int dot1_1 = STRATA_DP4A(w.q01, xf.u[2], STRATA_DP4A(w.q11, xf.u[3], 0));
        sumf_d += xf.d8[1] * (dot1_1 * sc1);
        sumf_m += xf.d8[1] * (xf.dot2[1] * m1);
    }
    return w.d * sumf_d - w.dmin * sumf_m;
}

struct SrQ6W {
    int vi0;
    int vi1;
    int sc0;
    int sc1;
    float d;
};

__device__ __forceinline__ float sr_q6_dot(const SrQ6W& w, const SrQ6XFrag& xf) {
    float sumf = 0.0f;
    sumf += xf.d8[0] * (STRATA_DP4A(w.vi0, xf.u[0], 0) * w.sc0);
    sumf += xf.d8[1] * (STRATA_DP4A(w.vi1, xf.u[1], 0) * w.sc1);
    return w.d * sumf;
}

// ---- Aligned L1-cached weight loaders (zero shuffles for Q4_K / Q5_K; 1 shuffle for Q6_K odd block) ----

template <int TY>
__device__ __forceinline__ SrQ45W sr_load_q45_aligned(const uint8_t* __restrict__ wrow, int step, int lane) {
    static_assert(TY == 12 || TY == 13);
    constexpr size_t kBlkBytes = (TY == 12) ? sizeof(block_q4_K) : sizeof(block_q5_K);
    const int kbx = (step << 1) + srl::q45_blk_local(lane);
    const int g4 = srl::q45_g4(lane);
    const int l4 = srl::q45_l4(lane);
    const int bq8_offset = g4 << 1;
    const uint8_t* bp = wrow + static_cast<size_t>(kbx) * kBlkBytes;

    // 16-byte aligned header load: dm (hdr.x) + scales[12] (hdr.y, hdr.z, hdr.w) in one LDG.128.
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(bp));
    const half2 dm = make_half2(__ushort_as_half(static_cast<uint16_t>(hdr.x & 0xFFFFu)),
                                __ushort_as_half(static_cast<uint16_t>(hdr.x >> 16)));
    const float2 dmf = __half22float2(dm);
    const srl::ScaleMinPacked sm = srl::unpack_q45_scales_from_hdr(hdr.y, hdr.z, hdr.w, g4);

    srl::Q45UnpackedQuants q{};
    if constexpr (TY == 12) {
        const uint32_t* q4 = reinterpret_cast<const uint32_t*>(bp + 16 + 16 * bq8_offset + 4 * l4);
        const uint32_t v0 = __ldg(q4 + 0);
        const uint32_t v1 = __ldg(q4 + 4);
        q = srl::unpack_q4_quants(v0, v1);
    } else {
        const uint32_t* qh = reinterpret_cast<const uint32_t*>(bp + 16 + 4 * l4);
        const uint32_t* ql = reinterpret_cast<const uint32_t*>(bp + 48 + 16 * bq8_offset + 4 * l4);
        const uint32_t qh0 = __ldg(qh + 0);
        const uint32_t qh1 = __ldg(qh + 4);
        const uint32_t vl0 = __ldg(ql + 0);
        const uint32_t vl1 = __ldg(ql + 4);
        q = srl::unpack_q5_quants(vl0, vl1, qh0, qh1, bq8_offset);
    }

    SrQ45W w;
    w.q00 = q.q00;
    w.q10 = q.q10;
    w.q01 = q.q01;
    w.q11 = q.q11;
    w.scm = sm.scm;
    w.d = dmf.x;
    w.dmin = dmf.y;
    return w;
}

__device__ __forceinline__ SrQ6W sr_pack_q6w(int vl, int vh, int sc0, int sc1, float d) {
    SrQ6W w;
    w.sc0 = sc0;
    w.sc1 = sc1;
    w.d = d;
    w.vi0 = __vsubss4((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030), 0x20202020);
    w.vi1 = __vsubss4(((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030), 0x20202020);
    return w;
}

__device__ __forceinline__ SrQ6W sr_load_q6_b0_aligned(const uint8_t* __restrict__ p_pair, int lane) {
    const int qh_idx = srl::q6_qh_word_index(lane);
    const int vh_shift = srl::q6_vh_shift(lane);
    const int so = srl::q6_scale_offset(lane);
    const int vl = __ldg(reinterpret_cast<const int*>(p_pair) + lane);
    const int vh = __ldg(reinterpret_cast<const int*>(p_pair + 128) + qh_idx) >> vh_shift;
    const int sc0 = static_cast<int>(__ldg(reinterpret_cast<const int8_t*>(p_pair + 192 + so)));
    const int sc1 = static_cast<int>(__ldg(reinterpret_cast<const int8_t*>(p_pair + 192 + so + 4)));
    const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(p_pair + 208))));
    return sr_pack_q6w(vl, vh, sc0, sc1, d);
}

__device__ __forceinline__ SrQ6W sr_load_q6_b1_aligned(const uint8_t* __restrict__ p_pair, int lane) {
    // p_pair is 4B-aligned; p52 points to byte +208 (4B-aligned); b1->ql spans bytes [210..337].
    const uint32_t* p52 = reinterpret_cast<const uint32_t*>(p_pair + 4 * srl::kQ6B1QlAlignedWordBase);
    const uint32_t w_lo = __ldg(p52 + lane);
    const uint32_t w_end = (lane == 31) ? __ldg(p52 + 32) : 0u;
    const uint32_t w_down = __shfl_down_sync(0xffffffffu, w_lo, 1);
    const uint32_t w_hi = (lane == 31) ? w_end : w_down;
    const int vl = static_cast<int>(srl::shift_right_16(w_lo, w_hi));

    const uint8_t* b1 = p_pair + sizeof(block_q6_K);
    const int qh_idx = srl::q6_qh_word_index(lane);
    const int vh_shift = srl::q6_vh_shift(lane);
    const int so = srl::q6_scale_offset(lane);
    const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(b1 + 128) + 2 * qh_idx;
    const uint32_t qh_u = static_cast<uint32_t>(__ldg(qh16)) | (static_cast<uint32_t>(__ldg(qh16 + 1)) << 16);
    const int vh = static_cast<int>(qh_u) >> vh_shift;
    const int sc0 = static_cast<int>(__ldg(reinterpret_cast<const int8_t*>(b1 + 192 + so)));
    const int sc1 = static_cast<int>(__ldg(reinterpret_cast<const int8_t*>(b1 + 192 + so + 4)));
    const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(b1 + 208))));
    return sr_pack_q6w(vl, vh, sc0, sc1, d);
}

// ---- Safe unaligned scalar fallback (handles +2B 16-bit-only and +1B byte-misaligned table[e] blobs) ----

__device__ __forceinline__ uint16_t sr_read_u16_safe(const uint8_t* p, bool half_aligned) {
    if (half_aligned) {
        return __ldg(reinterpret_cast<const uint16_t*>(p));
    }
    return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}

__device__ __forceinline__ uint32_t sr_read_u32_safe(const uint8_t* p, bool half_aligned) {
    const uint32_t lo = sr_read_u16_safe(p, half_aligned);
    const uint32_t hi = sr_read_u16_safe(p + 2, half_aligned);
    return lo | (hi << 16);
}

template <int TY>
__device__ __forceinline__ SrQ45W sr_load_q45_unaligned(const uint8_t* __restrict__ wrow, int step, int lane,
                                                        bool half_aligned) {
    static_assert(TY == 12 || TY == 13);
    constexpr size_t kBlkBytes = (TY == 12) ? sizeof(block_q4_K) : sizeof(block_q5_K);
    const int kbx = (step << 1) + srl::q45_blk_local(lane);
    const int g4 = srl::q45_g4(lane);
    const int l4 = srl::q45_l4(lane);
    const int bq8_offset = g4 << 1;
    const uint8_t* bp = wrow + static_cast<size_t>(kbx) * kBlkBytes;

    // Never issue a 32-bit half2 load on a 2B or 1B misaligned address.
    const uint16_t d_u16 = sr_read_u16_safe(bp + 0, half_aligned);
    const uint16_t m_u16 = sr_read_u16_safe(bp + 2, half_aligned);
    const float2 dmf = __half22float2(make_half2(__ushort_as_half(d_u16), __ushort_as_half(m_u16)));
    const uint32_t h1 = sr_read_u32_safe(bp + 4, half_aligned);
    const uint32_t h2 = sr_read_u32_safe(bp + 8, half_aligned);
    const uint32_t h3 = sr_read_u32_safe(bp + 12, half_aligned);
    const srl::ScaleMinPacked sm = srl::unpack_q45_scales_from_hdr(h1, h2, h3, g4);

    srl::Q45UnpackedQuants q{};
    if constexpr (TY == 12) {
        const uint8_t* qs = bp + 16 + 16 * bq8_offset + 4 * l4;
        const uint32_t v0 = sr_read_u32_safe(qs + 0, half_aligned);
        const uint32_t v1 = sr_read_u32_safe(qs + 16, half_aligned);
        q = srl::unpack_q4_quants(v0, v1);
    } else {
        const uint8_t* qh = bp + 16 + 4 * l4;
        const uint8_t* ql = bp + 48 + 16 * bq8_offset + 4 * l4;
        const uint32_t qh0 = sr_read_u32_safe(qh + 0, half_aligned);
        const uint32_t qh1 = sr_read_u32_safe(qh + 16, half_aligned);
        const uint32_t vl0 = sr_read_u32_safe(ql + 0, half_aligned);
        const uint32_t vl1 = sr_read_u32_safe(ql + 16, half_aligned);
        q = srl::unpack_q5_quants(vl0, vl1, qh0, qh1, bq8_offset);
    }

    SrQ45W w;
    w.q00 = q.q00;
    w.q10 = q.q10;
    w.q01 = q.q01;
    w.q11 = q.q11;
    w.scm = sm.scm;
    w.d = dmf.x;
    w.dmin = dmf.y;
    return w;
}

__device__ __forceinline__ SrQ6W sr_load_q6_block_unaligned(const uint8_t* __restrict__ wrow, int kbx, int lane,
                                                            bool half_aligned) {
    const uint8_t* bp = wrow + static_cast<size_t>(kbx) * sizeof(block_q6_K);
    const int qh_idx = srl::q6_qh_word_index(lane);
    const int vh_shift = srl::q6_vh_shift(lane);
    const int so = srl::q6_scale_offset(lane);
    const int vl = static_cast<int>(sr_read_u32_safe(bp + 4 * lane, half_aligned));
    const int vh = static_cast<int>(sr_read_u32_safe(bp + 128 + 4 * qh_idx, half_aligned)) >> vh_shift;
    const int sc0 = static_cast<int>(static_cast<int8_t>(__ldg(bp + 192 + so)));
    const int sc1 = static_cast<int>(static_cast<int8_t>(__ldg(bp + 192 + so + 4)));
    const float d = __half2float(__ushort_as_half(sr_read_u16_safe(bp + 208, half_aligned)));
    return sr_pack_q6w(vl, vh, sc0, sc1, d);
}

// Scalar unaligned row evaluation (1 row, 1 token, all steps) — tiny register footprint (~20 regs).
template <int TY>
__device__ __forceinline__ float sr_eval_row_unaligned(const uint8_t* __restrict__ wrow, int steps, int lane,
                                                       const block_q8_1* STRATA_PDL_RESTRICT x_row, bool half_aligned) {
    float s = 0.0f;
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        if constexpr (TY == 14) {
            const int kbx0 = step * 2;
            const SrQ6W w0 = sr_load_q6_block_unaligned(wrow, kbx0 + 0, lane, half_aligned);
            s += sr_q6_dot(w0, sr_load_q6_xfrag(x_row + (kbx0 + 0) * 8, lane));
            const SrQ6W w1 = sr_load_q6_block_unaligned(wrow, kbx0 + 1, lane, half_aligned);
            s += sr_q6_dot(w1, sr_load_q6_xfrag(x_row + (kbx0 + 1) * 8, lane));
        } else {
            const SrQ45W w = sr_load_q45_unaligned<TY>(wrow, step, lane, half_aligned);
            s += sr_q45_dot<TY>(w, sr_load_q45_xfrag(x_row + step * 16, lane));
        }
    }
    return warp_sum(s);
}

// Shared K-outer 8-row (4 gate + 4 up interleaved) cn == 1 fast path for GU.
template <int TG>
__device__ __forceinline__ void sr_gu_run_cn1(const uint8_t* __restrict__ g_base, const uint8_t* __restrict__ u_base,
                                              size_t stride8, int steps, int lane, int warp,
                                              const block_q8_1* STRATA_PDL_RESTRICT x0, float (&res_row)[64]) {
    float sg0 = 0.0f, sg1 = 0.0f, sg2 = 0.0f, sg3 = 0.0f;
    float su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f;

#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        if constexpr (TG == 14) {
            const SrQ6XFrag xf0 = sr_load_q6_xfrag(x0 + (step * 2 + 0) * 8, lane);
            const SrQ6XFrag xf1 = sr_load_q6_xfrag(x0 + (step * 2 + 1) * 8, lane);
            const size_t pair_off = static_cast<size_t>(step) * srl::kQ6PairBytes;
            auto accum_q6_pair = [&](size_t row_off, float& ag, float& au) {
                const uint8_t* pg = g_base + row_off + pair_off;
                const uint8_t* pu = u_base + row_off + pair_off;
                const SrQ6W wg0 = sr_load_q6_b0_aligned(pg, lane);
                const SrQ6W wu0 = sr_load_q6_b0_aligned(pu, lane);
                ag += sr_q6_dot(wg0, xf0);
                au += sr_q6_dot(wu0, xf0);
                const SrQ6W wg1 = sr_load_q6_b1_aligned(pg, lane);
                const SrQ6W wu1 = sr_load_q6_b1_aligned(pu, lane);
                ag += sr_q6_dot(wg1, xf1);
                au += sr_q6_dot(wu1, xf1);
            };
            accum_q6_pair(0 * stride8, sg0, su0);
            accum_q6_pair(1 * stride8, sg1, su1);
            accum_q6_pair(2 * stride8, sg2, su2);
            accum_q6_pair(3 * stride8, sg3, su3);
        } else {
            const SrQ45XFrag xf = sr_load_q45_xfrag(x0 + step * 16, lane);
            auto accum_q45_pair = [&](size_t row_off, float& ag, float& au) {
                const SrQ45W wg = sr_load_q45_aligned<TG>(g_base + row_off, step, lane);
                const SrQ45W wu = sr_load_q45_aligned<TG>(u_base + row_off, step, lane);
                ag += sr_q45_dot<TG>(wg, xf);
                au += sr_q45_dot<TG>(wu, xf);
            };
            accum_q45_pair(0 * stride8, sg0, su0);
            accum_q45_pair(1 * stride8, sg1, su1);
            accum_q45_pair(2 * stride8, sg2, su2);
            accum_q45_pair(3 * stride8, sg3, su3);
        }
    }

    sr_warp_sum_8(sg0, sg1, sg2, sg3, su0, su1, su2, su3);
    if (lane == 0) {
        res_row[warp + 0] = sg0;
        res_row[warp + 8] = sg1;
        res_row[warp + 16] = sg2;
        res_row[warp + 24] = sg3;
        res_row[32 + warp + 0] = su0;
        res_row[32 + warp + 8] = su1;
        res_row[32 + warp + 16] = su2;
        res_row[32 + warp + 24] = su3;
    }
}

// Shared SingleStep (n_ff == 512) cn == 1 fast path for DOWN with next-pair load overlapped across warp_sum_2.
template <int TD>
__device__ __forceinline__ void sr_down_single_cn1(const uint8_t* __restrict__ down_base, size_t d_row,
                                                   int row_base, int n_embd, int warp, int lane,
                                                   const block_q8_1* STRATA_PDL_RESTRICT h0, float* __restrict__ out_row) {
    if constexpr (TD == 14) {
        const SrQ6XFrag xf0 = sr_load_q6_xfrag(h0 + 0, lane);
        const SrQ6XFrag xf1 = sr_load_q6_xfrag(h0 + 8, lane);
        int r0 = row_base + warp;
        if (r0 >= n_embd) return;
        int r1 = r0 + 8;
        bool has_r1 = (r1 < n_embd);
        const uint8_t* p0 = down_base + static_cast<size_t>(r0) * d_row;
        const uint8_t* p1 = has_r1 ? (down_base + static_cast<size_t>(r1) * d_row) : p0;
        SrQ6W w0a = sr_load_q6_b0_aligned(p0, lane);
        SrQ6W w1a{};
        if (has_r1) w1a = sr_load_q6_b0_aligned(p1, lane);

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float v0 = 0.0f;
            float v1 = 0.0f;
            v0 += sr_q6_dot(w0a, xf0);
            if (has_r1) v1 += sr_q6_dot(w1a, xf0);

            const SrQ6W w0b = sr_load_q6_b1_aligned(p0, lane);
            const SrQ6W w1b = has_r1 ? sr_load_q6_b1_aligned(p1, lane) : SrQ6W{};
            v0 += sr_q6_dot(w0b, xf1);
            if (has_r1) v1 += sr_q6_dot(w1b, xf1);

            // w0a / w1a are dead: issue next-pair block-0 loads before warp_sum_2 + global stores.
            const int nr0 = r0 + 16;
            const int nr1 = r1 + 16;
            const bool next_valid = (p + 1 < 4) && (nr0 < n_embd);
            const bool next_has_r1 = next_valid && (nr1 < n_embd);
            const uint8_t* np0 = next_valid ? (down_base + static_cast<size_t>(nr0) * d_row) : p0;
            const uint8_t* np1 = next_has_r1 ? (down_base + static_cast<size_t>(nr1) * d_row) : np0;
            if (next_valid) {
                w0a = sr_load_q6_b0_aligned(np0, lane);
                if (next_has_r1) w1a = sr_load_q6_b0_aligned(np1, lane);
            }

            sr_warp_sum_2(v0, v1);
            if (lane == 0) {
                out_row[r0] = v0;
                if (has_r1) out_row[r1] = v1;
            }
            if (!next_valid) break;
            r0 = nr0;
            r1 = nr1;
            has_r1 = next_has_r1;
            p0 = np0;
            p1 = np1;
        }
    } else {
        const SrQ45XFrag xf = sr_load_q45_xfrag(h0, lane);
        int r0 = row_base + warp;
        if (r0 >= n_embd) return;
        int r1 = r0 + 8;
        bool has_r1 = (r1 < n_embd);
        SrQ45W cur0 = sr_load_q45_aligned<TD>(down_base + static_cast<size_t>(r0) * d_row, 0, lane);
        SrQ45W cur1{};
        if (has_r1) cur1 = sr_load_q45_aligned<TD>(down_base + static_cast<size_t>(r1) * d_row, 0, lane);

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float v0 = 0.0f;
            float v1 = 0.0f;
            v0 += sr_q45_dot<TD>(cur0, xf);
            if (has_r1) v1 += sr_q45_dot<TD>(cur1, xf);

            const int nr0 = r0 + 16;
            const int nr1 = r1 + 16;
            const bool next_valid = (p + 1 < 4) && (nr0 < n_embd);
            const bool next_has_r1 = next_valid && (nr1 < n_embd);
            if (next_valid) {
                cur0 = sr_load_q45_aligned<TD>(down_base + static_cast<size_t>(nr0) * d_row, 0, lane);
                if (next_has_r1) {
                    cur1 = sr_load_q45_aligned<TD>(down_base + static_cast<size_t>(nr1) * d_row, 0, lane);
                }
            }

            sr_warp_sum_2(v0, v1);
            if (lane == 0) {
                out_row[r0] = v0;
                if (has_r1) out_row[r1] = v1;
            }
            if (!next_valid) break;
            r0 = nr0;
            r1 = nr1;
            has_r1 = next_has_r1;
        }
    }
}

// Shared multi-step (n_ff > 512) cn == 1 fast path for DOWN (0 B SMEM, 0 barriers).
template <int TD>
__device__ __forceinline__ void sr_down_multi_cn1(const uint8_t* __restrict__ down_base, size_t d_row,
                                                  int row_base, int n_embd, int steps, int warp, int lane,
                                                  const block_q8_1* STRATA_PDL_RESTRICT h0, float* __restrict__ out_row) {
    const size_t st8 = static_cast<size_t>(8) * d_row;
    for (int half = 0; half < 2; ++half) {
        const int r_base = row_base + half * 32 + warp;
        if (r_base >= n_embd) break;
        const bool ok1 = (r_base + 8 < n_embd);
        const bool ok2 = (r_base + 16 < n_embd);
        const bool ok3 = (r_base + 24 < n_embd);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const uint8_t* w0 = down_base + static_cast<size_t>(r_base) * d_row;
#pragma unroll 1
        for (int step = 0; step < steps; ++step) {
            if constexpr (TD == 14) {
                const SrQ6XFrag xf0 = sr_load_q6_xfrag(h0 + (step * 2 + 0) * 8, lane);
                const SrQ6XFrag xf1 = sr_load_q6_xfrag(h0 + (step * 2 + 1) * 8, lane);
                const size_t po = static_cast<size_t>(step) * srl::kQ6PairBytes;
                auto do_r = [&](size_t ro, float& acc) {
                    acc += sr_q6_dot(sr_load_q6_b0_aligned(w0 + ro + po, lane), xf0);
                    acc += sr_q6_dot(sr_load_q6_b1_aligned(w0 + ro + po, lane), xf1);
                };
                do_r(0 * st8, a0);
                if (ok1) do_r(1 * st8, a1);
                if (ok2) do_r(2 * st8, a2);
                if (ok3) do_r(3 * st8, a3);
            } else {
                const SrQ45XFrag xf = sr_load_q45_xfrag(h0 + step * 16, lane);
                a0 += sr_q45_dot<TD>(sr_load_q45_aligned<TD>(w0 + 0 * st8, step, lane), xf);
                if (ok1) a1 += sr_q45_dot<TD>(sr_load_q45_aligned<TD>(w0 + 1 * st8, step, lane), xf);
                if (ok2) a2 += sr_q45_dot<TD>(sr_load_q45_aligned<TD>(w0 + 2 * st8, step, lane), xf);
                if (ok3) a3 += sr_q45_dot<TD>(sr_load_q45_aligned<TD>(w0 + 3 * st8, step, lane), xf);
            }
        }
        sr_warp_sum_4(a0, a1, a2, a3);
        if (lane == 0) {
            out_row[r_base] = a0;
            if (ok1) out_row[r_base + 8] = a1;
            if (ok2) out_row[r_base + 16] = a2;
            if (ok3) out_row[r_base + 24] = a3;
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

// ---- Kernel 1: Zero-Dynamic-SMEM, Short-Row-Specialized Fused Gate + Up + SwiGLU + Q8_1 ----

template <int TG, bool kGrouped>
__global__ void __launch_bounds__(srp::kThreadsPerBlock)
short_rows_gu_kernel(DispatchTable table_, const int32_t* ids_, const PolyMoeGroups* grp_,
                     size_t up_off, size_t gu_row, const block_q8_1* xq_, block_q8_1* hq_,
                     const float* gate_scale_, const float* up_scale_,
                     float limit, int rr, int n_used, int n_embd, int n_ff) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    pdl_trigger();
    pdl_wait();
    const void* const* STRATA_PDL_RESTRICT table = table_.slots;
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    const PolyMoeGroups* STRATA_PDL_RESTRICT grp = grp_;
    const block_q8_1* STRATA_PDL_RESTRICT xq = xq_;
    block_q8_1* __restrict__ hq = hq_;
    const float* STRATA_PDL_RESTRICT gate_scale = gate_scale_;
    const float* STRATA_PDL_RESTRICT up_scale = up_scale_;

    constexpr int kMaxChunk = kGrouped ? srp::kMaxGuChunk : 1;
    __shared__ float res[kMaxChunk][64];

    const int g = static_cast<int>(blockIdx.y);
    int e0, e1, expert;
    if constexpr (!kGrouped) {
        if (g >= rr) return;
        e0 = g;
        e1 = g + 1;
        expert = ids[g];
    } else {
        if (g >= grp->n_groups) return;
        e0 = static_cast<int>(grp->grp_start[g]);
        e1 = static_cast<int>(grp->grp_start[g + 1]);
        if (e0 >= e1) return;
        expert = grp->grp_expert[g];
    }

    const uint8_t* blob = static_cast<const uint8_t*>(table[expert]);
    if (table_.cpu_placeholder && blob == table_.cpu_placeholder) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float s_gate = gate_scale ? __ldg(gate_scale + expert) : 1.0f;
    const float s_up = up_scale ? __ldg(up_scale + expert) : 1.0f;
    const int steps = n_embd >> 9;  // nb / 2 (n_embd % 512 == 0)
    const int xb = n_embd >> 5;
    const int hb = n_ff >> 5;
    const int r0 = static_cast<int>(blockIdx.x) * 32;

    const uintptr_t blob_addr = reinterpret_cast<uintptr_t>(blob);
    const bool fast_aligned = srp::blob_fast_aligned(blob_addr, TG);
    const bool half_aligned = srp::blob_half_aligned(blob_addr);

    const size_t stride8 = static_cast<size_t>(8) * gu_row;
    const uint8_t* g_base = blob + static_cast<size_t>(r0 + warp) * gu_row;
    const uint8_t* u_base = g_base + up_off;

    for (int c0 = e0; c0 < e1; c0 += kMaxChunk) {
        const int cn = kGrouped ? min(kMaxChunk, e1 - c0) : 1;
        if constexpr (kGrouped) {
            if (c0 > e0) __syncthreads();
        }

        if (!fast_aligned) {
            for (int j = 0; j < cn; ++j) {
                const int tok = kGrouped ? static_cast<int>(grp->ent_tok[c0 + j]) : ((c0 + j) / n_used);
                const block_q8_1* x_row = xq + static_cast<size_t>(tok) * xb;
                for (int k = 0; k < 4; ++k) {
                    const float ag = sr_eval_row_unaligned<TG>(g_base + static_cast<size_t>(k) * stride8, steps, lane, x_row, half_aligned);
                    const float au = sr_eval_row_unaligned<TG>(u_base + static_cast<size_t>(k) * stride8, steps, lane, x_row, half_aligned);
                    if (lane == 0) {
                        res[j][warp + 8 * k] = ag;
                        res[j][32 + warp + 8 * k] = au;
                    }
                }
            }
        } else if constexpr (!kGrouped) {
            const int tok0 = c0 / n_used;
            sr_gu_run_cn1<TG>(g_base, u_base, stride8, steps, lane, warp, xq + static_cast<size_t>(tok0) * xb, res[0]);
        } else {
            if (cn == 1) {
                const int tok0 = static_cast<int>(grp->ent_tok[c0]);
                sr_gu_run_cn1<TG>(g_base, u_base, stride8, steps, lane, warp, xq + static_cast<size_t>(tok0) * xb, res[0]);
            } else if (cn == 2) {
                // Fast Path 2 (cn == 2): K-outer 2 passes of 4 rows (gate pass, then up pass).
                const int tok0 = static_cast<int>(grp->ent_tok[c0 + 0]);
                const int tok1 = static_cast<int>(grp->ent_tok[c0 + 1]);
                const block_q8_1* x0 = xq + static_cast<size_t>(tok0) * xb;
                const block_q8_1* x1 = xq + static_cast<size_t>(tok1) * xb;

                auto run_half = [&](const uint8_t* base, int res_off) {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll 1
                    for (int step = 0; step < steps; ++step) {
                        if constexpr (TG == 14) {
                            const size_t pair_off = static_cast<size_t>(step) * srl::kQ6PairBytes;
                            {
                                const SrQ6XFrag xf0 = sr_load_q6_xfrag(x0 + (step * 2 + 0) * 8, lane);
                                const SrQ6XFrag xf1 = sr_load_q6_xfrag(x1 + (step * 2 + 0) * 8, lane);
                                auto do_b0 = [&](size_t ro, float& sa, float& sb) {
                                    const SrQ6W w = sr_load_q6_b0_aligned(base + ro + pair_off, lane);
                                    sa += sr_q6_dot(w, xf0);
                                    sb += sr_q6_dot(w, xf1);
                                };
                                do_b0(0 * stride8, a0, b0);
                                do_b0(1 * stride8, a1, b1);
                                do_b0(2 * stride8, a2, b2);
                                do_b0(3 * stride8, a3, b3);
                            }
                            {
                                const SrQ6XFrag xf0 = sr_load_q6_xfrag(x0 + (step * 2 + 1) * 8, lane);
                                const SrQ6XFrag xf1 = sr_load_q6_xfrag(x1 + (step * 2 + 1) * 8, lane);
                                auto do_b1 = [&](size_t ro, float& sa, float& sb) {
                                    const SrQ6W w = sr_load_q6_b1_aligned(base + ro + pair_off, lane);
                                    sa += sr_q6_dot(w, xf0);
                                    sb += sr_q6_dot(w, xf1);
                                };
                                do_b1(0 * stride8, a0, b0);
                                do_b1(1 * stride8, a1, b1);
                                do_b1(2 * stride8, a2, b2);
                                do_b1(3 * stride8, a3, b3);
                            }
                        } else {
                            const SrQ45XFrag xf0 = sr_load_q45_xfrag(x0 + step * 16, lane);
                            const SrQ45XFrag xf1 = sr_load_q45_xfrag(x1 + step * 16, lane);
                            auto do_row = [&](size_t ro, float& sa, float& sb) {
                                const SrQ45W w = sr_load_q45_aligned<TG>(base + ro, step, lane);
                                sa += sr_q45_dot<TG>(w, xf0);
                                sb += sr_q45_dot<TG>(w, xf1);
                            };
                            do_row(0 * stride8, a0, b0);
                            do_row(1 * stride8, a1, b1);
                            do_row(2 * stride8, a2, b2);
                            do_row(3 * stride8, a3, b3);
                        }
                    }
                    sr_warp_sum_8(a0, a1, a2, a3, b0, b1, b2, b3);
                    if (lane == 0) {
                        res[0][res_off + warp + 0] = a0;
                        res[0][res_off + warp + 8] = a1;
                        res[0][res_off + warp + 16] = a2;
                        res[0][res_off + warp + 24] = a3;
                        res[1][res_off + warp + 0] = b0;
                        res[1][res_off + warp + 8] = b1;
                        res[1][res_off + warp + 16] = b2;
                        res[1][res_off + warp + 24] = b3;
                    }
                };
                run_half(g_base, 0);
                run_half(u_base, 32);
            } else if (cn <= 4) {
                // Mid Path (cn == 3..4): 4 passes x 2 paired rows (gate[k] + up[k]).
                const int tok0 = static_cast<int>(grp->ent_tok[c0 + 0]);
                const int tok1 = static_cast<int>(grp->ent_tok[c0 + 1]);
                const int tok2 = static_cast<int>(grp->ent_tok[c0 + 2]);
                const int tok3 = (cn == 4) ? static_cast<int>(grp->ent_tok[c0 + 3]) : 0;

                for (int k = 0; k < 4; ++k) {
                    const uint8_t* wg_row = g_base + static_cast<size_t>(k) * stride8;
                    const uint8_t* wu_row = u_base + static_cast<size_t>(k) * stride8;
                    float sg0 = 0.0f, sg1 = 0.0f, sg2 = 0.0f, sg3 = 0.0f;
                    float su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f;

#pragma unroll 1
                    for (int step = 0; step < steps; ++step) {
                        if constexpr (TG == 14) {
                            const uint8_t* pg = wg_row + static_cast<size_t>(step) * srl::kQ6PairBytes;
                            const uint8_t* pu = wu_row + static_cast<size_t>(step) * srl::kQ6PairBytes;
                            auto apply_b = [&](const SrQ6W& wg, const SrQ6W& wu, int kbx) {
                                const int xoff = kbx * 8;
                                {
                                    const SrQ6XFrag xf = sr_load_q6_xfrag(xq + static_cast<size_t>(tok0) * xb + xoff, lane);
                                    sg0 += sr_q6_dot(wg, xf);
                                    su0 += sr_q6_dot(wu, xf);
                                }
                                {
                                    const SrQ6XFrag xf = sr_load_q6_xfrag(xq + static_cast<size_t>(tok1) * xb + xoff, lane);
                                    sg1 += sr_q6_dot(wg, xf);
                                    su1 += sr_q6_dot(wu, xf);
                                }
                                {
                                    const SrQ6XFrag xf = sr_load_q6_xfrag(xq + static_cast<size_t>(tok2) * xb + xoff, lane);
                                    sg2 += sr_q6_dot(wg, xf);
                                    su2 += sr_q6_dot(wu, xf);
                                }
                                if (cn == 4) {
                                    const SrQ6XFrag xf = sr_load_q6_xfrag(xq + static_cast<size_t>(tok3) * xb + xoff, lane);
                                    sg3 += sr_q6_dot(wg, xf);
                                    su3 += sr_q6_dot(wu, xf);
                                }
                            };
                            apply_b(sr_load_q6_b0_aligned(pg, lane), sr_load_q6_b0_aligned(pu, lane), step * 2 + 0);
                            apply_b(sr_load_q6_b1_aligned(pg, lane), sr_load_q6_b1_aligned(pu, lane), step * 2 + 1);
                        } else {
                            const SrQ45W wg = sr_load_q45_aligned<TG>(wg_row, step, lane);
                            const SrQ45W wu = sr_load_q45_aligned<TG>(wu_row, step, lane);
                            const int xoff = step * 16;
                            {
                                const SrQ45XFrag xf = sr_load_q45_xfrag(xq + static_cast<size_t>(tok0) * xb + xoff, lane);
                                sg0 += sr_q45_dot<TG>(wg, xf);
                                su0 += sr_q45_dot<TG>(wu, xf);
                            }
                            {
                                const SrQ45XFrag xf = sr_load_q45_xfrag(xq + static_cast<size_t>(tok1) * xb + xoff, lane);
                                sg1 += sr_q45_dot<TG>(wg, xf);
                                su1 += sr_q45_dot<TG>(wu, xf);
                            }
                            {
                                const SrQ45XFrag xf = sr_load_q45_xfrag(xq + static_cast<size_t>(tok2) * xb + xoff, lane);
                                sg2 += sr_q45_dot<TG>(wg, xf);
                                su2 += sr_q45_dot<TG>(wu, xf);
                            }
                            if (cn == 4) {
                                const SrQ45XFrag xf = sr_load_q45_xfrag(xq + static_cast<size_t>(tok3) * xb + xoff, lane);
                                sg3 += sr_q45_dot<TG>(wg, xf);
                                su3 += sr_q45_dot<TG>(wu, xf);
                            }
                        }
                    }

                    sr_warp_sum_2(sg0, su0);
                    sr_warp_sum_2(sg1, su1);
                    sr_warp_sum_2(sg2, su2);
                    if (cn == 4) sr_warp_sum_2(sg3, su3);
                    if (lane == 0) {
                        const int gi = warp + 8 * k;
                        const int ui = 32 + gi;
                        res[0][gi] = sg0; res[0][ui] = su0;
                        res[1][gi] = sg1; res[1][ui] = su1;
                        res[2][gi] = sg2; res[2][ui] = su2;
                        if (cn == 4) { res[3][gi] = sg3; res[3][ui] = su3; }
                    }
                }
            } else {
                // Wide Path (cn == 5..8): 8 passes x 1 row, single weight read, 8 accumulators (0 spills).
                // Pack 8 uint16_t token indices into 4 uint32_t registers outside the row/step loops.
                const uint32_t t01 = static_cast<uint32_t>(grp->ent_tok[c0 + 0]) |
                                     (static_cast<uint32_t>(grp->ent_tok[c0 + 1]) << 16);
                const uint32_t t23 = static_cast<uint32_t>(grp->ent_tok[c0 + 2]) |
                                     (static_cast<uint32_t>(grp->ent_tok[c0 + 3]) << 16);
                const uint32_t t45 = static_cast<uint32_t>(grp->ent_tok[c0 + 4]) |
                                     ((cn > 5 ? static_cast<uint32_t>(grp->ent_tok[c0 + 5]) : 0u) << 16);
                const uint32_t t67 = (cn > 6 ? static_cast<uint32_t>(grp->ent_tok[c0 + 6]) : 0u) |
                                     ((cn > 7 ? static_cast<uint32_t>(grp->ent_tok[c0 + 7]) : 0u) << 16);

                for (int p = 0; p < 8; ++p) {
                    const int is_up = p & 1;
                    const int k = p >> 1;
                    const uint8_t* wrow = (is_up ? u_base : g_base) + static_cast<size_t>(k) * stride8;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

#pragma unroll 1
                    for (int step = 0; step < steps; ++step) {
                        if constexpr (TG == 14) {
                            const uint8_t* pp = wrow + static_cast<size_t>(step) * srl::kQ6PairBytes;
                            auto apply_q6_8 = [&](const SrQ6W& w, int kbx) {
                                const int xoff = kbx * 8;
                                s0 += sr_q6_dot(w, sr_load_q6_xfrag(xq + static_cast<size_t>(t01 & 0xFFFFu) * xb + xoff, lane));
                                s1 += sr_q6_dot(w, sr_load_q6_xfrag(xq + static_cast<size_t>(t01 >> 16) * xb + xoff, lane));
                                s2 += sr_q6_dot(w, sr_load_q6_xfrag(xq + static_cast<size_t>(t23 & 0xFFFFu) * xb + xoff, lane));
                                s3 += sr_q6_dot(w, sr_load_q6_xfrag(xq + static_cast<size_t>(t23 >> 16) * xb + xoff, lane));
                                s4 += sr_q6_dot(w, sr_load_q6_xfrag(xq + static_cast<size_t>(t45 & 0xFFFFu) * xb + xoff, lane));
                                if (cn > 5) s5 += sr_q6_dot(w, sr_load_q6_xfrag(xq + static_cast<size_t>(t45 >> 16) * xb + xoff, lane));
                                if (cn > 6) s6 += sr_q6_dot(w, sr_load_q6_xfrag(xq + static_cast<size_t>(t67 & 0xFFFFu) * xb + xoff, lane));
                                if (cn > 7) s7 += sr_q6_dot(w, sr_load_q6_xfrag(xq + static_cast<size_t>(t67 >> 16) * xb + xoff, lane));
                            };
                            apply_q6_8(sr_load_q6_b0_aligned(pp, lane), step * 2 + 0);
                            apply_q6_8(sr_load_q6_b1_aligned(pp, lane), step * 2 + 1);
                        } else {
                            const SrQ45W w = sr_load_q45_aligned<TG>(wrow, step, lane);
                            const int xoff = step * 16;
                            s0 += sr_q45_dot<TG>(w, sr_load_q45_xfrag(xq + static_cast<size_t>(t01 & 0xFFFFu) * xb + xoff, lane));
                            s1 += sr_q45_dot<TG>(w, sr_load_q45_xfrag(xq + static_cast<size_t>(t01 >> 16) * xb + xoff, lane));
                            s2 += sr_q45_dot<TG>(w, sr_load_q45_xfrag(xq + static_cast<size_t>(t23 & 0xFFFFu) * xb + xoff, lane));
                            s3 += sr_q45_dot<TG>(w, sr_load_q45_xfrag(xq + static_cast<size_t>(t23 >> 16) * xb + xoff, lane));
                            s4 += sr_q45_dot<TG>(w, sr_load_q45_xfrag(xq + static_cast<size_t>(t45 & 0xFFFFu) * xb + xoff, lane));
                            if (cn > 5) s5 += sr_q45_dot<TG>(w, sr_load_q45_xfrag(xq + static_cast<size_t>(t45 >> 16) * xb + xoff, lane));
                            if (cn > 6) s6 += sr_q45_dot<TG>(w, sr_load_q45_xfrag(xq + static_cast<size_t>(t67 & 0xFFFFu) * xb + xoff, lane));
                            if (cn > 7) s7 += sr_q45_dot<TG>(w, sr_load_q45_xfrag(xq + static_cast<size_t>(t67 >> 16) * xb + xoff, lane));
                        }
                    }

                    sr_warp_sum_4(s0, s1, s2, s3);
                    s4 = warp_sum(s4);
                    if (cn > 5) s5 = warp_sum(s5);
                    if (cn > 6) s6 = warp_sum(s6);
                    if (cn > 7) s7 = warp_sum(s7);
                    if (lane == 0) {
                        const int ri = is_up * 32 + warp + 8 * k;
                        res[0][ri] = s0;
                        res[1][ri] = s1;
                        res[2][ri] = s2;
                        res[3][ri] = s3;
                        res[4][ri] = s4;
                        if (cn > 5) res[5][ri] = s5;
                        if (cn > 6) res[6][ri] = s6;
                        if (cn > 7) res[7][ri] = s7;
                    }
                }
            }
        }

        __syncthreads();
        if (warp < cn) {
            const float gg = fminf(res[warp][lane] * s_gate, limit);
            const float uu = fminf(fmaxf(res[warp][32 + lane] * s_up, -limit), limit);
            const float xi = gg / (1.0f + expf(-gg)) * uu;
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, moe_dpp_xor_f(amax, o));
                sum += moe_dpp_xor_f(sum, o);
            }
            const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + static_cast<size_t>(c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = strata::kernels::q8_1_ds(d, sum);
        }
    }
#else
    (void) table_;
    (void) ids_;
    (void) grp_;
    (void) up_off;
    (void) gu_row;
    (void) xq_;
    (void) hq_;
    (void) gate_scale_;
    (void) up_scale_;
    (void) limit;
    (void) rr;
    (void) n_used;
    (void) n_embd;
    (void) n_ff;
#endif
}

// ---- Kernel 2: Zero-SMEM, Barrier-Free Short-Row Down Projection ----

template <int TD, bool kGrouped, bool kSingleStep>
__global__ void __launch_bounds__(srp::kThreadsPerBlock)
short_rows_down_kernel(DispatchTable table_, const int32_t* ids_, const PolyMoeGroups* grp_,
                       size_t down_off, size_t d_row, const block_q8_1* hq_, float* out_,
                       int rr, int n_ff, int n_embd) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    pdl_trigger();
    pdl_wait();
    const void* const* STRATA_PDL_RESTRICT table = table_.slots;
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    const PolyMoeGroups* STRATA_PDL_RESTRICT grp = grp_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;

    const int g = static_cast<int>(blockIdx.y);
    int e0, e1, expert;
    if constexpr (!kGrouped) {
        if (g >= rr) return;
        e0 = g;
        e1 = g + 1;
        expert = ids[g];
    } else {
        if (g >= grp->n_groups) return;
        e0 = static_cast<int>(grp->grp_start[g]);
        e1 = static_cast<int>(grp->grp_start[g + 1]);
        if (e0 >= e1) return;
        expert = grp->grp_expert[g];
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint8_t* blob = static_cast<const uint8_t*>(table[expert]);
    if (table_.cpu_placeholder && blob == table_.cpu_placeholder) {
        const int row = static_cast<int>(blockIdx.x) * kLdsRb + (tid % kLdsRb);
        if (row < n_embd) {
            for (int i = e0 + tid / kLdsRb; i < e1; i += srp::kThreadsPerBlock / kLdsRb) {
                const int dst = kGrouped ? static_cast<int>(grp->ent_slot[i]) : i;
                out[static_cast<size_t>(dst) * n_embd + row] = 0.0f;
            }
        }
        return;
    }

    const int row_base = static_cast<int>(blockIdx.x) * kLdsRb;
    if (row_base >= n_embd) return;

    const int steps = kSingleStep ? 1 : (n_ff >> 9);
    const int hb = kSingleStep ? 16 : (n_ff >> 5);
    const uint8_t* down_base = blob + down_off;
    const uintptr_t blob_addr = reinterpret_cast<uintptr_t>(blob);
    const bool fast_aligned = srp::blob_fast_aligned(blob_addr, TD);
    const bool half_aligned = srp::blob_half_aligned(blob_addr);

    if (!fast_aligned) {
        for (int p = 0; p < 8; ++p) {
            const int r = row_base + p * 8 + warp;
            if (r >= n_embd) break;
            const uint8_t* wrow = down_base + static_cast<size_t>(r) * d_row;
            for (int i = e0; i < e1; ++i) {
                const float v = sr_eval_row_unaligned<TD>(wrow, steps, lane, hq + static_cast<size_t>(i) * hb, half_aligned);
                if (lane == 0) {
                    const int dst = kGrouped ? static_cast<int>(grp->ent_slot[i]) : i;
                    out[static_cast<size_t>(dst) * n_embd + r] = v;
                }
            }
        }
        return;
    }

    if constexpr (kSingleStep) {
        // ---- Production n_ff == 512 single-step fast paths (0 B SMEM, 0 barriers, 0 k-loop) ----
        if constexpr (!kGrouped) {
            sr_down_single_cn1<TD>(down_base, d_row, row_base, n_embd, warp, lane,
                                   hq + static_cast<size_t>(e0) * hb,
                                   out + static_cast<size_t>(e0) * n_embd);
        } else {
            const int total_cn = e1 - e0;
            if (total_cn == 1) {
                const int dst = static_cast<int>(grp->ent_slot[e0]);
                sr_down_single_cn1<TD>(down_base, d_row, row_base, n_embd, warp, lane,
                                       hq + static_cast<size_t>(e0) * hb,
                                       out + static_cast<size_t>(dst) * n_embd);
            } else if (total_cn == 2) {
                // Fast Path 2 (cn == 2): Hoist BOTH tokens' XFrag ONCE across all 8 rows.
                const int dst0 = static_cast<int>(grp->ent_slot[e0 + 0]);
                const int dst1 = static_cast<int>(grp->ent_slot[e0 + 1]);
                float* out0 = out + static_cast<size_t>(dst0) * n_embd;
                float* out1 = out + static_cast<size_t>(dst1) * n_embd;
                const block_q8_1* h0 = hq + static_cast<size_t>(e0 + 0) * hb;
                const block_q8_1* h1 = hq + static_cast<size_t>(e0 + 1) * hb;

                if constexpr (TD == 14) {
                    const SrQ6XFrag xf0_b0 = sr_load_q6_xfrag(h0 + 0, lane);
                    const SrQ6XFrag xf0_b1 = sr_load_q6_xfrag(h0 + 8, lane);
                    const SrQ6XFrag xf1_b0 = sr_load_q6_xfrag(h1 + 0, lane);
                    const SrQ6XFrag xf1_b1 = sr_load_q6_xfrag(h1 + 8, lane);
                    int r = row_base + warp;
                    if (r >= n_embd) return;
                    const uint8_t* pp = down_base + static_cast<size_t>(r) * d_row;
                    SrQ6W wb0 = sr_load_q6_b0_aligned(pp, lane);
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        float v0 = 0.0f, v1 = 0.0f;
                        v0 += sr_q6_dot(wb0, xf0_b0);
                        v1 += sr_q6_dot(wb0, xf1_b0);
                        const SrQ6W wb1 = sr_load_q6_b1_aligned(pp, lane);
                        v0 += sr_q6_dot(wb1, xf0_b1);
                        v1 += sr_q6_dot(wb1, xf1_b1);

                        const int nr = r + 8;
                        const bool next_valid = (p + 1 < 8) && (nr < n_embd);
                        const uint8_t* npp = next_valid ? (down_base + static_cast<size_t>(nr) * d_row) : pp;
                        if (next_valid) {
                            wb0 = sr_load_q6_b0_aligned(npp, lane);
                        }
                        sr_warp_sum_2(v0, v1);
                        if (lane == 0) {
                            out0[r] = v0;
                            out1[r] = v1;
                        }
                        if (!next_valid) break;
                        r = nr;
                        pp = npp;
                    }
                } else {
                    const SrQ45XFrag xf0 = sr_load_q45_xfrag(h0, lane);
                    const SrQ45XFrag xf1 = sr_load_q45_xfrag(h1, lane);
                    int r = row_base + warp;
                    if (r >= n_embd) return;
                    SrQ45W cur = sr_load_q45_aligned<TD>(down_base + static_cast<size_t>(r) * d_row, 0, lane);
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        float v0 = 0.0f, v1 = 0.0f;
                        v0 += sr_q45_dot<TD>(cur, xf0);
                        v1 += sr_q45_dot<TD>(cur, xf1);
                        const int nr = r + 8;
                        const bool next_valid = (p + 1 < 8) && (nr < n_embd);
                        if (next_valid) {
                            cur = sr_load_q45_aligned<TD>(down_base + static_cast<size_t>(nr) * d_row, 0, lane);
                        }
                        sr_warp_sum_2(v0, v1);
                        if (lane == 0) {
                            out0[r] = v0;
                            out1[r] = v1;
                        }
                        if (!next_valid) break;
                        r = nr;
                    }
                }
            } else {
                // General SingleStep path (total_cn >= 3, arbitrary cn up to 512):
                // Zero MAX_CN chunking, zero float s[MAX_CN] array, single weight read across ALL cn tokens!
                for (int p = 0; p < 8; ++p) {
                    const int r = row_base + p * 8 + warp;
                    if (r >= n_embd) break;
                    const uint8_t* wrow = down_base + static_cast<size_t>(r) * d_row;

                    if constexpr (TD == 14) {
                        const SrQ6W wb0 = sr_load_q6_b0_aligned(wrow, lane);
                        const SrQ6W wb1 = sr_load_q6_b1_aligned(wrow, lane);
                        int j = 0;
                        for (; j + 1 < total_cn; j += 2) {
                            const block_q8_1* ha = hq + static_cast<size_t>(e0 + j + 0) * hb;
                            const block_q8_1* hb_p = hq + static_cast<size_t>(e0 + j + 1) * hb;
                            float v0 = 0.0f;
                            v0 += sr_q6_dot(wb0, sr_load_q6_xfrag(ha + 0, lane));
                            v0 += sr_q6_dot(wb1, sr_load_q6_xfrag(ha + 8, lane));
                            float v1 = 0.0f;
                            v1 += sr_q6_dot(wb0, sr_load_q6_xfrag(hb_p + 0, lane));
                            v1 += sr_q6_dot(wb1, sr_load_q6_xfrag(hb_p + 8, lane));
                            sr_warp_sum_2(v0, v1);
                            if (lane == 0) {
                                const int dst0 = static_cast<int>(grp->ent_slot[e0 + j + 0]);
                                const int dst1 = static_cast<int>(grp->ent_slot[e0 + j + 1]);
                                out[static_cast<size_t>(dst0) * n_embd + r] = v0;
                                out[static_cast<size_t>(dst1) * n_embd + r] = v1;
                            }
                        }
                        if (j < total_cn) {
                            const block_q8_1* ha = hq + static_cast<size_t>(e0 + j) * hb;
                            float v0 = 0.0f;
                            v0 += sr_q6_dot(wb0, sr_load_q6_xfrag(ha + 0, lane));
                            v0 += sr_q6_dot(wb1, sr_load_q6_xfrag(ha + 8, lane));
                            v0 = warp_sum(v0);
                            if (lane == 0) {
                                const int dst0 = static_cast<int>(grp->ent_slot[e0 + j]);
                                out[static_cast<size_t>(dst0) * n_embd + r] = v0;
                            }
                        }
                    } else {
                        const SrQ45W w = sr_load_q45_aligned<TD>(wrow, 0, lane);
                        int j = 0;
                        for (; j + 1 < total_cn; j += 2) {
                            const SrQ45XFrag xf0 = sr_load_q45_xfrag(hq + static_cast<size_t>(e0 + j + 0) * hb, lane);
                            const SrQ45XFrag xf1 = sr_load_q45_xfrag(hq + static_cast<size_t>(e0 + j + 1) * hb, lane);
                            float v0 = 0.0f;
                            float v1 = 0.0f;
                            v0 += sr_q45_dot<TD>(w, xf0);
                            v1 += sr_q45_dot<TD>(w, xf1);
                            sr_warp_sum_2(v0, v1);
                            if (lane == 0) {
                                const int dst0 = static_cast<int>(grp->ent_slot[e0 + j + 0]);
                                const int dst1 = static_cast<int>(grp->ent_slot[e0 + j + 1]);
                                out[static_cast<size_t>(dst0) * n_embd + r] = v0;
                                out[static_cast<size_t>(dst1) * n_embd + r] = v1;
                            }
                        }
                        if (j < total_cn) {
                            const SrQ45XFrag xf0 = sr_load_q45_xfrag(hq + static_cast<size_t>(e0 + j) * hb, lane);
                            float v0 = 0.0f;
                            v0 += sr_q45_dot<TD>(w, xf0);
                            v0 = warp_sum(v0);
                            if (lane == 0) {
                                const int dst0 = static_cast<int>(grp->ent_slot[e0 + j]);
                                out[static_cast<size_t>(dst0) * n_embd + r] = v0;
                            }
                        }
                    }
                }
            }
        }
    } else {
        // ---- General Multi-Step Down Path (n_ff > 512, still 0 B SMEM & 0 barriers) ----
        if constexpr (!kGrouped) {
            sr_down_multi_cn1<TD>(down_base, d_row, row_base, n_embd, steps, warp, lane,
                                  hq + static_cast<size_t>(e0) * hb,
                                  out + static_cast<size_t>(e0) * n_embd);
        } else {
            for (int c0 = e0; c0 < e1; c0 += srp::kMaxGuChunk) {
                const int cn = min(srp::kMaxGuChunk, e1 - c0);
                if (cn == 1) {
                    const int dst = static_cast<int>(grp->ent_slot[c0]);
                    sr_down_multi_cn1<TD>(down_base, d_row, row_base, n_embd, steps, warp, lane,
                                          hq + static_cast<size_t>(c0) * hb,
                                          out + static_cast<size_t>(dst) * n_embd);
                } else if (cn == 2) {
                    const int dst0 = static_cast<int>(grp->ent_slot[c0 + 0]);
                    const int dst1 = static_cast<int>(grp->ent_slot[c0 + 1]);
                    float* out0 = out + static_cast<size_t>(dst0) * n_embd;
                    float* out1 = out + static_cast<size_t>(dst1) * n_embd;
                    const block_q8_1* h0 = hq + static_cast<size_t>(c0 + 0) * hb;
                    const block_q8_1* h1 = hq + static_cast<size_t>(c0 + 1) * hb;
                    const size_t st8 = static_cast<size_t>(8) * d_row;
                    for (int half = 0; half < 2; ++half) {
                        const int r_base = row_base + half * 32 + warp;
                        if (r_base >= n_embd) break;
                        const bool ok1 = (r_base + 8 < n_embd);
                        const bool ok2 = (r_base + 16 < n_embd);
                        const bool ok3 = (r_base + 24 < n_embd);
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                        const uint8_t* w0 = down_base + static_cast<size_t>(r_base) * d_row;
#pragma unroll 1
                        for (int step = 0; step < steps; ++step) {
                            if constexpr (TD == 14) {
                                const size_t po = static_cast<size_t>(step) * srl::kQ6PairBytes;
                                {
                                    const SrQ6XFrag xf0 = sr_load_q6_xfrag(h0 + (step * 2 + 0) * 8, lane);
                                    const SrQ6XFrag xf1 = sr_load_q6_xfrag(h1 + (step * 2 + 0) * 8, lane);
                                    auto do_b0 = [&](size_t ro, float& sa, float& sb) {
                                        const SrQ6W w = sr_load_q6_b0_aligned(w0 + ro + po, lane);
                                        sa += sr_q6_dot(w, xf0);
                                        sb += sr_q6_dot(w, xf1);
                                    };
                                    do_b0(0 * st8, a0, b0);
                                    if (ok1) do_b0(1 * st8, a1, b1);
                                    if (ok2) do_b0(2 * st8, a2, b2);
                                    if (ok3) do_b0(3 * st8, a3, b3);
                                }
                                {
                                    const SrQ6XFrag xf0 = sr_load_q6_xfrag(h0 + (step * 2 + 1) * 8, lane);
                                    const SrQ6XFrag xf1 = sr_load_q6_xfrag(h1 + (step * 2 + 1) * 8, lane);
                                    auto do_b1 = [&](size_t ro, float& sa, float& sb) {
                                        const SrQ6W w = sr_load_q6_b1_aligned(w0 + ro + po, lane);
                                        sa += sr_q6_dot(w, xf0);
                                        sb += sr_q6_dot(w, xf1);
                                    };
                                    do_b1(0 * st8, a0, b0);
                                    if (ok1) do_b1(1 * st8, a1, b1);
                                    if (ok2) do_b1(2 * st8, a2, b2);
                                    if (ok3) do_b1(3 * st8, a3, b3);
                                }
                            } else {
                                const SrQ45XFrag xf0 = sr_load_q45_xfrag(h0 + step * 16, lane);
                                const SrQ45XFrag xf1 = sr_load_q45_xfrag(h1 + step * 16, lane);
                                auto do_r = [&](size_t ro, float& sa, float& sb) {
                                    const SrQ45W w = sr_load_q45_aligned<TD>(w0 + ro, step, lane);
                                    sa += sr_q45_dot<TD>(w, xf0);
                                    sb += sr_q45_dot<TD>(w, xf1);
                                };
                                do_r(0 * st8, a0, b0);
                                if (ok1) do_r(1 * st8, a1, b1);
                                if (ok2) do_r(2 * st8, a2, b2);
                                if (ok3) do_r(3 * st8, a3, b3);
                            }
                        }
                        sr_warp_sum_8(a0, a1, a2, a3, b0, b1, b2, b3);
                        if (lane == 0) {
                            out0[r_base] = a0; out1[r_base] = b0;
                            if (ok1) { out0[r_base + 8] = a1; out1[r_base + 8] = b1; }
                            if (ok2) { out0[r_base + 16] = a2; out1[r_base + 16] = b2; }
                            if (ok3) { out0[r_base + 24] = a3; out1[r_base + 24] = b3; }
                        }
                    }
                } else {
                    // Multi-step cn == 3..8: 1 row at a time with 8 scalar accumulators (0 spills, 1 weight pass).
                    for (int p = 0; p < 8; ++p) {
                        const int r = row_base + p * 8 + warp;
                        if (r >= n_embd) break;
                        const uint8_t* wrow = down_base + static_cast<size_t>(r) * d_row;
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#pragma unroll 1
                        for (int step = 0; step < steps; ++step) {
                            if constexpr (TD == 14) {
                                const uint8_t* pp = wrow + static_cast<size_t>(step) * srl::kQ6PairBytes;
                                auto apply_b = [&](const SrQ6W& w, int kbx) {
                                    const int xoff = kbx * 8;
                                    s0 += sr_q6_dot(w, sr_load_q6_xfrag(hq + static_cast<size_t>(c0 + 0) * hb + xoff, lane));
                                    s1 += sr_q6_dot(w, sr_load_q6_xfrag(hq + static_cast<size_t>(c0 + 1) * hb + xoff, lane));
                                    s2 += sr_q6_dot(w, sr_load_q6_xfrag(hq + static_cast<size_t>(c0 + 2) * hb + xoff, lane));
                                    if (cn > 3) s3 += sr_q6_dot(w, sr_load_q6_xfrag(hq + static_cast<size_t>(c0 + 3) * hb + xoff, lane));
                                    if (cn > 4) s4 += sr_q6_dot(w, sr_load_q6_xfrag(hq + static_cast<size_t>(c0 + 4) * hb + xoff, lane));
                                    if (cn > 5) s5 += sr_q6_dot(w, sr_load_q6_xfrag(hq + static_cast<size_t>(c0 + 5) * hb + xoff, lane));
                                    if (cn > 6) s6 += sr_q6_dot(w, sr_load_q6_xfrag(hq + static_cast<size_t>(c0 + 6) * hb + xoff, lane));
                                    if (cn > 7) s7 += sr_q6_dot(w, sr_load_q6_xfrag(hq + static_cast<size_t>(c0 + 7) * hb + xoff, lane));
                                };
                                apply_b(sr_load_q6_b0_aligned(pp, lane), step * 2 + 0);
                                apply_b(sr_load_q6_b1_aligned(pp, lane), step * 2 + 1);
                            } else {
                                const SrQ45W w = sr_load_q45_aligned<TD>(wrow, step, lane);
                                const int xoff = step * 16;
                                s0 += sr_q45_dot<TD>(w, sr_load_q45_xfrag(hq + static_cast<size_t>(c0 + 0) * hb + xoff, lane));
                                s1 += sr_q45_dot<TD>(w, sr_load_q45_xfrag(hq + static_cast<size_t>(c0 + 1) * hb + xoff, lane));
                                s2 += sr_q45_dot<TD>(w, sr_load_q45_xfrag(hq + static_cast<size_t>(c0 + 2) * hb + xoff, lane));
                                if (cn > 3) s3 += sr_q45_dot<TD>(w, sr_load_q45_xfrag(hq + static_cast<size_t>(c0 + 3) * hb + xoff, lane));
                                if (cn > 4) s4 += sr_q45_dot<TD>(w, sr_load_q45_xfrag(hq + static_cast<size_t>(c0 + 4) * hb + xoff, lane));
                                if (cn > 5) s5 += sr_q45_dot<TD>(w, sr_load_q45_xfrag(hq + static_cast<size_t>(c0 + 5) * hb + xoff, lane));
                                if (cn > 6) s6 += sr_q45_dot<TD>(w, sr_load_q45_xfrag(hq + static_cast<size_t>(c0 + 6) * hb + xoff, lane));
                                if (cn > 7) s7 += sr_q45_dot<TD>(w, sr_load_q45_xfrag(hq + static_cast<size_t>(c0 + 7) * hb + xoff, lane));
                            }
                        }
                        sr_warp_sum_2(s0, s1);
                        s2 = warp_sum(s2);
                        if (cn > 3) s3 = warp_sum(s3);
                        if (cn > 4) s4 = warp_sum(s4);
                        if (cn > 5) s5 = warp_sum(s5);
                        if (cn > 6) s6 = warp_sum(s6);
                        if (cn > 7) s7 = warp_sum(s7);
                        if (lane == 0) {
                            out[static_cast<size_t>(grp->ent_slot[c0 + 0]) * n_embd + r] = s0;
                            out[static_cast<size_t>(grp->ent_slot[c0 + 1]) * n_embd + r] = s1;
                            out[static_cast<size_t>(grp->ent_slot[c0 + 2]) * n_embd + r] = s2;
                            if (cn > 3) out[static_cast<size_t>(grp->ent_slot[c0 + 3]) * n_embd + r] = s3;
                            if (cn > 4) out[static_cast<size_t>(grp->ent_slot[c0 + 4]) * n_embd + r] = s4;
                            if (cn > 5) out[static_cast<size_t>(grp->ent_slot[c0 + 5]) * n_embd + r] = s5;
                            if (cn > 6) out[static_cast<size_t>(grp->ent_slot[c0 + 6]) * n_embd + r] = s6;
                            if (cn > 7) out[static_cast<size_t>(grp->ent_slot[c0 + 7]) * n_embd + r] = s7;
                        }
                    }
                }
            }
        }
    }
#else
    (void) table_;
    (void) ids_;
    (void) grp_;
    (void) down_off;
    (void) d_row;
    (void) hq_;
    (void) out_;
    (void) rr;
    (void) n_ff;
    (void) n_embd;
#endif
}

// ---- Per-device SM80+ readiness probe & decoupled dispatchers ----

std::atomic<int8_t> g_short_rows_ready[64];

bool ensure_short_rows_ready() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    const int8_t cur = g_short_rows_ready[dev].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;

    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!srp::arch_eligible(major)) {
        g_short_rows_ready[dev].store(-1, std::memory_order_release);
        return false;
    }

    cudaFuncAttributes fa{};
    cudaError_t err = cudaFuncGetAttributes(&fa, short_rows_gu_kernel<12, true>);
    if (err == cudaErrorStreamCaptureUnsupported) {
        (void) cudaGetLastError();
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) {
            err = cudaFuncGetAttributes(&fa, short_rows_gu_kernel<12, true>);
            (void) cudaThreadExchangeStreamCaptureMode(&mode);
        }
    }
    if (err == cudaErrorStreamCaptureUnsupported) {
        (void) cudaGetLastError();
        return false;
    }
    const bool ok = (err == cudaSuccess && fa.ptxVersion >= 80 && fa.binaryVersion >= 80);
    if (err != cudaSuccess) (void) cudaGetLastError();
    g_short_rows_ready[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

template <bool kGrouped>
void sr_launch_gu_mode(int gu_type, dim3 grid, cudaStream_t s,
                       DispatchTable table, const int32_t* ids, const PolyMoeGroups* grp,
                       size_t up_off, size_t gu_row, const block_q8_1* xq, block_q8_1* hq,
                       const float* gate_scale, const float* up_scale,
                       float limit, int rr, int n_used, int n_embd, int n_ff) {
    switch (gu_type) {
        case 12:
            launch_pdl(short_rows_gu_kernel<12, kGrouped>, grid, dim3(srp::kThreadsPerBlock), 0, s,
                       table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
            break;
        case 13:
            launch_pdl(short_rows_gu_kernel<13, kGrouped>, grid, dim3(srp::kThreadsPerBlock), 0, s,
                       table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
            break;
        case 14:
            launch_pdl(short_rows_gu_kernel<14, kGrouped>, grid, dim3(srp::kThreadsPerBlock), 0, s,
                       table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
            break;
        default:
            break;
    }
}

template <bool kGrouped, bool kSingleStep>
void sr_launch_down_mode(int d_type, dim3 grid, cudaStream_t s,
                         DispatchTable table, const int32_t* ids, const PolyMoeGroups* grp,
                         size_t down_off, size_t d_row, const block_q8_1* hq, float* out,
                         int rr, int n_ff, int n_embd) {
    switch (d_type) {
        case 12:
            launch_pdl(short_rows_down_kernel<12, kGrouped, kSingleStep>, grid, dim3(srp::kThreadsPerBlock), 0, s,
                       table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
            break;
        case 13:
            launch_pdl(short_rows_down_kernel<13, kGrouped, kSingleStep>, grid, dim3(srp::kThreadsPerBlock), 0, s,
                       table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
            break;
        case 14:
            launch_pdl(short_rows_down_kernel<14, kGrouped, kSingleStep>, grid, dim3(srp::kThreadsPerBlock), 0, s,
                       table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
            break;
        default:
            break;
    }
}

void sr_launch_baseline_gu_fallback(int gu_type, dim3 grid, size_t sh, cudaStream_t s,
                                    DispatchTable slots, const PolyMoeFusedArgs& a, const PolyMoeGroups* grp,
                                    size_t up_off, size_t gu_row, int rr, int chunk_nt,
                                    bool nt512, bool use_tile8, bool q3_opt) {
    const auto* xq = static_cast<const block_q8_1*>(a.xq);
    auto* hq = static_cast<block_q8_1*>(a.hq);
    if (q3_opt) {
        if (use_tile8) {
            if (nt512) launch_gu_q3<512, 8>(gu_type, grid, sh, s, slots, a.ids, grp, up_off, gu_row, xq, hq, a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            else       launch_gu_q3<256, 8>(gu_type, grid, sh, s, slots, a.ids, grp, up_off, gu_row, xq, hq, a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        } else if (nt512) {
            launch_gu_q3<512, kLdsNt>(gu_type, grid, sh, s, slots, a.ids, grp, up_off, gu_row, xq, hq, a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        } else if (chunk_nt == 1) {
            launch_gu_q3<256, 1>(gu_type, grid, sh, s, slots, a.ids, grp, up_off, gu_row, xq, hq, a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        } else {
            launch_gu_q3<256, kLdsNt>(gu_type, grid, sh, s, slots, a.ids, grp, up_off, gu_row, xq, hq, a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        }
        check_launch("poly_gu_fused_kernel(short_rows fallback q3)");
        return;
    }
    if (use_tile8) {
        if (nt512) launch_gu<512, 8>(gu_type, grid, sh, s, slots, a.ids, grp, up_off, gu_row, xq, hq, a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        else       launch_gu<256, 8>(gu_type, grid, sh, s, slots, a.ids, grp, up_off, gu_row, xq, hq, a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
    } else if (nt512) {
        launch_gu<512, kLdsNt>(gu_type, grid, sh, s, slots, a.ids, grp, up_off, gu_row, xq, hq, a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
    } else if (chunk_nt == 1) {
        launch_gu<256, 1>(gu_type, grid, sh, s, slots, a.ids, grp, up_off, gu_row, xq, hq, a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
    } else if (chunk_nt == 2) {
        launch_gu<256, 2>(gu_type, grid, sh, s, slots, a.ids, grp, up_off, gu_row, xq, hq, a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
    } else {
        launch_gu<256, 4>(gu_type, grid, sh, s, slots, a.ids, grp, up_off, gu_row, xq, hq, a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
    }
    check_launch("poly_gu_fused_kernel(short_rows fallback)");
}

void sr_launch_baseline_down_fallback(int d_type, dim3 grid, size_t sh, cudaStream_t s,
                                      DispatchTable slots, const PolyMoeFusedArgs& a, const PolyMoeGroups* grp,
                                      size_t d_row, int rr, int chunk_nt,
                                      bool nt512, bool use_tile8, bool q3_opt) {
    const auto* hq = static_cast<const block_q8_1*>(a.hq);
    if (q3_opt) {
        if (use_tile8) {
            if (nt512 && a.n_tok < 48) launch_down_q3<512, 8>(d_type, grid, sh, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out, rr, a.n_ff, a.n_embd);
            else                       launch_down_q3<256, 8>(d_type, grid, sh, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out, rr, a.n_ff, a.n_embd);
        } else if (nt512) {
            launch_down_q3<512, kLdsNt>(d_type, grid, sh, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out, rr, a.n_ff, a.n_embd);
        } else if (chunk_nt == 1) {
            launch_down_q3<256, 1>(d_type, grid, sh, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out, rr, a.n_ff, a.n_embd);
        } else {
            launch_down_q3<256, kLdsNt>(d_type, grid, sh, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out, rr, a.n_ff, a.n_embd);
        }
        check_launch("poly_down_lds_kernel(short_rows fallback q3)");
        return;
    }
    if (use_tile8) {
        if (nt512 && a.n_tok < 48) launch_down<512, 8>(d_type, grid, sh, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out, rr, a.n_ff, a.n_embd);
        else                       launch_down<256, 8>(d_type, grid, sh, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out, rr, a.n_ff, a.n_embd);
    } else if (nt512) {
        launch_down<512, kLdsNt>(d_type, grid, sh, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out, rr, a.n_ff, a.n_embd);
    } else if (chunk_nt == 1) {
        launch_down<256, 1>(d_type, grid, sh, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out, rr, a.n_ff, a.n_embd);
    } else if (chunk_nt == 2) {
        launch_down<256, 2>(d_type, grid, sh, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out, rr, a.n_ff, a.n_embd);
    } else {
        launch_down<256, 4>(d_type, grid, sh, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out, rr, a.n_ff, a.n_embd);
    }
    check_launch("poly_down_lds_kernel(short_rows fallback)");
}

bool try_launch_short_rows(int gu_type, int d_type, DispatchTable slots, const PolyMoeFusedArgs& a,
                           const PolyMoeGroups* grp, bool use_grp, size_t up_off, size_t gu_row, size_t d_row,
                           int rr, dim3 grid_gu, dim3 grid_dn, size_t sh_gu_base, size_t sh_dn_base,
                           int chunk_nt_base, bool use_tile8, bool tiled, cudaStream_t s) {
    const bool is_active = srp::active();
    if (!is_active) return false;

    const bool sm_ok = ensure_short_rows_ready();
    const bool want_gu = srp::gu_eligible(is_active, sm_ok, gu_type, a.n_embd, a.n_ff, a.n_tok, a.n_used,
                                          up_off, reinterpret_cast<uintptr_t>(a.xq), reinterpret_cast<uintptr_t>(a.hq));
    const bool want_dn = srp::down_eligible(is_active, sm_ok, d_type, a.n_embd, a.n_ff, a.n_tok, a.n_used,
                                            a.down_off, reinterpret_cast<uintptr_t>(a.hq));
    if (!want_gu && !want_dn) {
        srp::fallback_gu_launches.fetch_add(1, std::memory_order_relaxed);
        srp::fallback_down_launches.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    const bool grouped = (use_grp && grp != nullptr);
    const bool q3_opt = poly_moe_fused_q3_opt_enabled();
    auto baseline_nt512 = [&](int ty) -> bool {
        if (!q3_opt) return use_nt512_now(a.n_embd, a.n_ff);
        const int nt512_ov = g_nt512_override.load(std::memory_order_relaxed);
        if (nt512_ov >= 0) return nt512_ov == 1;
        const int tier = (a.n_embd == 2048 && a.n_ff == 512) ? sm_nt512_tier() : 1;
        if (tier == 3) return true;
        if (tier == 2) {
            if (!is_sm89_nt256_fmt(ty)) return true;
            if (!tiled && a.n_tok >= 12 && (ty == 12 || ty == 18 || ty == 21)) return true;
        }
        return false;
    };

    if (want_gu) {
        const auto* xq = static_cast<const block_q8_1*>(a.xq);
        auto* hq = static_cast<block_q8_1*>(a.hq);
        srp::gu_launches.fetch_add(1, std::memory_order_relaxed);
        if (grouped) {
            srp::gu_grouped_launches.fetch_add(1, std::memory_order_relaxed);
            sr_launch_gu_mode<true>(gu_type, grid_gu, s, slots, a.ids, grp, up_off, gu_row, xq, hq,
                                    a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        } else {
            srp::gu_single_launches.fetch_add(1, std::memory_order_relaxed);
            sr_launch_gu_mode<false>(gu_type, grid_gu, s, slots, a.ids, grp, up_off, gu_row, xq, hq,
                                     a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        }
        check_launch("short_rows_gu_kernel");
    } else {
        srp::fallback_gu_launches.fetch_add(1, std::memory_order_relaxed);
        sr_launch_baseline_gu_fallback(gu_type, grid_gu, sh_gu_base, s, slots, a, grp, up_off, gu_row, rr,
                                       chunk_nt_base, baseline_nt512(gu_type), use_tile8, q3_opt);
    }

    if (want_dn) {
        const auto* hq = static_cast<const block_q8_1*>(a.hq);
        const bool single_step = srp::down_single_step(a.n_ff);
        srp::down_launches.fetch_add(1, std::memory_order_relaxed);
        if (single_step) {
            srp::down_single_step_launches.fetch_add(1, std::memory_order_relaxed);
            if (grouped) {
                sr_launch_down_mode<true, true>(d_type, grid_dn, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out,
                                                rr, a.n_ff, a.n_embd);
            } else {
                sr_launch_down_mode<false, true>(d_type, grid_dn, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out,
                                                 rr, a.n_ff, a.n_embd);
            }
        } else {
            srp::down_multi_step_launches.fetch_add(1, std::memory_order_relaxed);
            if (grouped) {
                sr_launch_down_mode<true, false>(d_type, grid_dn, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out,
                                                 rr, a.n_ff, a.n_embd);
            } else {
                sr_launch_down_mode<false, false>(d_type, grid_dn, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out,
                                                  rr, a.n_ff, a.n_embd);
            }
        }
        check_launch("short_rows_down_kernel");
    } else {
        srp::fallback_down_launches.fetch_add(1, std::memory_order_relaxed);
        sr_launch_baseline_down_fallback(d_type, grid_dn, sh_dn_base, s, slots, a, grp, d_row, rr,
                                         chunk_nt_base, baseline_nt512(d_type), use_tile8, q3_opt);
    }

    return true;
}

#endif  // !__HIPCC__ && !STRATA_USE_HIP
