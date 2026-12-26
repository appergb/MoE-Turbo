#pragma once

// Included inside strata::poly's anonymous namespace in engine/src/poly/moe_grouped.cu.
// Requires moe_turbo_q4_tiles_policy.hpp and moe_turbo_q4_tiles_layout.hpp to be included
// at global scope beforehand.
//
// SM80+ vectorized, software-pipelined, register-tiled Q4_K / Q5_K / Q6_K grouped MoE kernels:
//   - Replaces 8..14 narrow 8/16-bit scalar LDG instructions per row (get_int_b2 / k_scale_min /
//     Q6_K scales) with 100% sector-coalesced LDG.64 / LDG.32 (__ldcg, L2-cached / L1-bypass)
//     and warp-cooperative shuffles (2 loads/row for Q4_K, 3 for Q5_K, 4 for 2-block Q6_K pairs).
//   - Pre-loads activation Q8_1 fragments and computes weight-independent dot2 sums once per
//     (step, token) and shares them across both rows processed per warp pass.
//   - Software-pipelines weight prefetch across k-steps, across row passes p -> p+1 (eliminating
//     exposed DRAM stalls in 2-block n_ff=512 down projections), and overlaps pass-0 step-0 loads
//     with vectorized int4 shared-memory activation staging.
//   - Uses MAX_CN=8 for n_tok >= 5 (when dynamic SMEM <= 20 KiB, e.g. n_embd=2048 / n_ff=512),
//     eliminating double-pass weight re-reads and hot-expert stragglers on DFlash2 window 5..8,
//     while keeping __launch_bounds__(256, 4) register-compact (no 4/8-way switch bloat).
//   - Coalesces down-projection stores through a compact s_out[MAX_CN][64] SMEM tile (2x 128B
//     coalesced transactions per token instead of 64 scalar lane-0 stores).
//   - Strictly preserves baseline formulas, k-accumulation order, warp_sum XOR tree, SwiGLU +
//     clamp + Q8_1 quantization, and CPU zero-placeholder semantics (0-ULP bit-for-bit parity).

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)

namespace q4t = ::moe_turbo::tiles;
namespace q4l = ::moe_turbo::tiles::layout;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// ---- Cooperative vectorized loaders + exact dot helpers (12=Q4_K, 13=Q5_K, 14=Q6_K) ----

struct Q45XFrag {
    int u[4];
    int dot2[2];
    float d8[2];
};

__device__ __forceinline__ Q45XFrag load_q45_xfrag(const block_q8_1* __restrict__ x_pair, int lane) {
    const int blk_local = lane >> 4;
    const int t16 = lane & 15;
    const int bq8_offset = 2 * (t16 >> 2);
    const int q4_lane = t16 & 3;
    const block_q8_1* base = x_pair + blk_local * 8 + bq8_offset;
    Q45XFrag xf;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const block_q8_1* bq8i = base + i;
        xf.d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + q4_lane;
        const int u0 = q8[0];
        const int u1 = q8[4];
        xf.u[2 * i + 0] = u0;
        xf.u[2 * i + 1] = u1;
        xf.dot2[i] = STRATA_DP4A(0x01010101, u1, STRATA_DP4A(0x01010101, u0, 0));
    }
    return xf;
}

__device__ __forceinline__ float q4k_dot_with_xfrag(const Split<12>::W& rw, const Q45XFrag& xf) {
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(rw.aux);
    const uint8_t* m = sc + 2;
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (rw.v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (rw.v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = STRATA_DP4A(v1i, xf.u[2 * i + 1], STRATA_DP4A(v0i, xf.u[2 * i + 0], 0));
        sumf_d += xf.d8[i] * (dot1 * sc[i]);
        sumf_m += xf.d8[i] * (xf.dot2[i] * m[i]);
    }
    const float2 dm4f = __half22float2(rw.dm);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float q5k_dot_with_xfrag(const Split<13>::W& rw, const Q45XFrag& xf) {
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(rw.aux);
    const uint8_t* m = sc + 2;
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (rw.vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (rw.vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((rw.vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((rw.vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = STRATA_DP4A(v0i, xf.u[2 * i + 0], STRATA_DP4A(v1i, xf.u[2 * i + 1], 0));
        sumf_d += xf.d8[i] * (dot1 * sc[i]);
        sumf_m += xf.d8[i] * (xf.dot2[i] * m[i]);
    }
    const float2 dm5f = __half22float2(rw.dm);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

struct Q6XFrag {
    int u[2];
    float d8[2];
};

__device__ __forceinline__ Q6XFrag load_q6_xfrag(const block_q8_1* __restrict__ x_blk, int lane) {
    const int bq8_offset = q4l::q6k_bq8_offset(lane);
    const int q_word = lane & 7;
    Q6XFrag xf;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const block_q8_1* bq8i = x_blk + bq8_offset + 2 * i;
        xf.u[i] = get_int_b4(bq8i->qs, q_word);
        xf.d8[i] = __low2float(bq8i->ds);
    }
    return xf;
}

__device__ __forceinline__ float q6k_dot_with_xfrag(const Split<14>::W& rw, const Q6XFrag& xf) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        sumf += xf.d8[i] * (STRATA_DP4A(rw.vi[i], xf.u[i], 0) * rw.sc[i]);
    }
    return rw.d * sumf;
}

// ---- Raw load + unpack traits for each format ----

template <int TY>
struct TileCodec;

template <>
struct TileCodec<12> {
    struct RawRow {
        uint2 qp;
        uint32_t h_lane;
    };
    struct RawPair {
        RawRow r0;
        RawRow r1;
    };

    __device__ __forceinline__ static RawRow load_row_aligned(const uint8_t* __restrict__ wrow, int step, int lane) {
        const int kbx = (step << 1) + (lane >> 4);
        const int t16 = lane & 15;
        const int g4 = t16 >> 2;
        const int l4 = t16 & 3;
        const uint8_t* bp = wrow + static_cast<size_t>(kbx) * sizeof(block_q4_K);
        RawRow r;
        r.h_lane = __ldcg(reinterpret_cast<const uint32_t*>(bp) + l4);
        r.qp = __ldcg(reinterpret_cast<const uint2*>(bp + 16) + q4l::q45k_qs_vec2_index(g4, l4));
        return r;
    }

    __device__ __forceinline__ static RawPair load_pair(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                                                        int step, int lane) {
        return RawPair{load_row_aligned(w0, step, lane), load_row_aligned(w1, step, lane)};
    }

    __device__ __forceinline__ static Split<12>::W unpack_row(const RawRow& raw, int lane) {
        const int t16 = lane & 15;
        const int g4 = t16 >> 2;
        const int l4 = t16 & 3;
        const uint32_t dm_u32 = __shfl_sync(0xffffffffu, raw.h_lane, 0, 4);
        const uint32_t h1 = __shfl_sync(0xffffffffu, raw.h_lane, 1, 4);
        const uint32_t h2 = __shfl_sync(0xffffffffu, raw.h_lane, 2, 4);
        const uint32_t h3 = __shfl_sync(0xffffffffu, raw.h_lane, 3, 4);
        const q4l::ScaleMinPair sm = q4l::k_scale_min_from_words(h1, h2, h3, g4);
        const uint32_t send = (l4 & 1) ? raw.qp.x : raw.qp.y;
        const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 1);
        Split<12>::W r;
        r.v[0] = static_cast<int>((l4 & 1) ? recv : raw.qp.x);
        r.v[1] = static_cast<int>((l4 & 1) ? raw.qp.y : recv);
        r.aux[0] = sm.aux0;
        r.aux[1] = sm.aux1;
        r.dm = make_half2(__ushort_as_half(static_cast<uint16_t>(dm_u32 & 0xFFFFu)),
                          __ushort_as_half(static_cast<uint16_t>(dm_u32 >> 16)));
        return r;
    }

    template <int MAX_CN>
    __device__ __forceinline__ static void compute_step(const Split<12>::W& rw0, const Split<12>::W& rw1,
                                                        const block_q8_1* __restrict__ sx, int xb, int step,
                                                        int cn, int lane, float (&s0)[MAX_CN], float (&s1)[MAX_CN]) {
        const int x_off = step * 16;
#pragma unroll
        for (int j = 0; j < MAX_CN; ++j) {
            if (j >= cn) break;
            const Q45XFrag xf = load_q45_xfrag(sx + static_cast<size_t>(j) * xb + x_off, lane);
            s0[j] += q4k_dot_with_xfrag(rw0, xf);
            s1[j] += q4k_dot_with_xfrag(rw1, xf);
        }
    }
};

template <>
struct TileCodec<13> {
    struct RawRow {
        uint2 qp;
        uint2 qhp;
        uint32_t h_lane;
    };
    struct RawPair {
        RawRow r0;
        RawRow r1;
    };

    __device__ __forceinline__ static RawRow load_row_aligned(const uint8_t* __restrict__ wrow, int step, int lane) {
        const int kbx = (step << 1) + (lane >> 4);
        const int t16 = lane & 15;
        const int g4 = t16 >> 2;
        const int l4 = t16 & 3;
        const uint8_t* bp = wrow + static_cast<size_t>(kbx) * sizeof(block_q5_K);
        RawRow r;
        r.h_lane = __ldcg(reinterpret_cast<const uint32_t*>(bp) + l4);
        r.qhp = __ldcg(reinterpret_cast<const uint2*>(bp + 16) + q4l::q5k_qh_vec2_index(l4));
        r.qp = __ldcg(reinterpret_cast<const uint2*>(bp + 48) + q4l::q45k_qs_vec2_index(g4, l4));
        return r;
    }

    __device__ __forceinline__ static RawPair load_pair(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                                                        int step, int lane) {
        return RawPair{load_row_aligned(w0, step, lane), load_row_aligned(w1, step, lane)};
    }

    __device__ __forceinline__ static Split<13>::W unpack_row(const RawRow& raw, int lane) {
        const int t16 = lane & 15;
        const int g4 = t16 >> 2;
        const int l4 = t16 & 3;
        const int bq8_offset = g4 << 1;
        const uint32_t dm_u32 = __shfl_sync(0xffffffffu, raw.h_lane, 0, 4);
        const uint32_t h1 = __shfl_sync(0xffffffffu, raw.h_lane, 1, 4);
        const uint32_t h2 = __shfl_sync(0xffffffffu, raw.h_lane, 2, 4);
        const uint32_t h3 = __shfl_sync(0xffffffffu, raw.h_lane, 3, 4);
        const q4l::ScaleMinPair sm = q4l::k_scale_min_from_words(h1, h2, h3, g4);
        const uint32_t send = (l4 & 1) ? raw.qp.x : raw.qp.y;
        const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 1);
        const uint32_t hsend = (l4 & 1) ? raw.qhp.x : raw.qhp.y;
        const uint32_t hrecv = __shfl_xor_sync(0xffffffffu, hsend, 1);
        Split<13>::W r;
        r.vl[0] = static_cast<int>((l4 & 1) ? recv : raw.qp.x);
        r.vl[1] = static_cast<int>((l4 & 1) ? raw.qp.y : recv);
        r.vh[0] = static_cast<int>((l4 & 1) ? hrecv : raw.qhp.x) >> bq8_offset;
        r.vh[1] = static_cast<int>((l4 & 1) ? raw.qhp.y : hrecv) >> bq8_offset;
        r.aux[0] = sm.aux0;
        r.aux[1] = sm.aux1;
        r.dm = make_half2(__ushort_as_half(static_cast<uint16_t>(dm_u32 & 0xFFFFu)),
                          __ushort_as_half(static_cast<uint16_t>(dm_u32 >> 16)));
        return r;
    }

    template <int MAX_CN>
    __device__ __forceinline__ static void compute_step(const Split<13>::W& rw0, const Split<13>::W& rw1,
                                                        const block_q8_1* __restrict__ sx, int xb, int step,
                                                        int cn, int lane, float (&s0)[MAX_CN], float (&s1)[MAX_CN]) {
        const int x_off = step * 16;
#pragma unroll
        for (int j = 0; j < MAX_CN; ++j) {
            if (j >= cn) break;
            const Q45XFrag xf = load_q45_xfrag(sx + static_cast<size_t>(j) * xb + x_off, lane);
            s0[j] += q5k_dot_with_xfrag(rw0, xf);
            s1[j] += q5k_dot_with_xfrag(rw1, xf);
        }
    }
};

template <>
struct TileCodec<14> {
    struct RawRow {
        uint32_t w0;
        uint32_t w1;
        uint32_t w2;
        uint32_t w3;
    };
    struct RawPair {
        RawRow r0;
        RawRow r1;
    };

    __device__ __forceinline__ static RawRow load_row_aligned(const uint8_t* __restrict__ wrow, int step, int lane) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(step) * (2u * sizeof(block_q6_K)));
        RawRow r;
        r.w0 = __ldcg(p32 + lane);
        r.w1 = __ldcg(p32 + 32 + lane);
        r.w2 = __ldcg(p32 + 64 + lane);
        r.w3 = (lane < 9) ? __ldcg(p32 + 96 + lane) : 0u;
        return r;
    }

    __device__ __forceinline__ static RawPair load_pair(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                                                        int step, int lane) {
        return RawPair{load_row_aligned(w0, step, lane), load_row_aligned(w1, step, lane)};
    }

    __device__ __forceinline__ static Split<14>::W unpack_b0(const RawRow& raw, int lane) {
        const int qh_idx = q4l::q6k_qh_word_index(lane);
        const int vh_shift = q4l::q6k_vh_shift(lane);
        const int byte_pos = q4l::q6k_scale_byte_pos(lane);
        const int vl = static_cast<int>(raw.w0);
        const int vh = static_cast<int>(__shfl_sync(0xffffffffu, raw.w1, qh_idx)) >> vh_shift;
        const int sc_lane_base = 16 + 2 * (lane >> 4);
        const uint32_t sc0_w = __shfl_sync(0xffffffffu, raw.w1, sc_lane_base);
        const uint32_t sc1_w = __shfl_sync(0xffffffffu, raw.w1, sc_lane_base + 1);
        const uint32_t d0_w = __shfl_sync(0xffffffffu, raw.w1, 20);
        Split<14>::W r;
        r.sc[0] = q4l::q6k_extract_s8(sc0_w, byte_pos);
        r.sc[1] = q4l::q6k_extract_s8(sc1_w, byte_pos);
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
            r.vi[i] = __vsubss4(vil | vih, 0x20202020);
        }
        r.d = __half2float(__ushort_as_half(static_cast<uint16_t>(d0_w & 0xFFFFu)));
        return r;
    }

    __device__ __forceinline__ static Split<14>::W unpack_b1(const RawRow& raw, int lane) {
        const int qh_idx = q4l::q6k_qh_word_index(lane);
        const int vh_shift = q4l::q6k_vh_shift(lane);
        const int byte_pos = q4l::q6k_scale_byte_pos(lane);

        const uint32_t ql1_lo_a = __shfl_sync(0xffffffffu, raw.w1, q4l::q6k_b1_ql_w1_lane(lane));
        const uint32_t ql1_lo_b = __shfl_sync(0xffffffffu, raw.w2, q4l::q6k_b1_ql_w2_lane(lane));
        const uint32_t ql1_lo = (lane < 12) ? ql1_lo_a : ql1_lo_b;
        const uint32_t ql1_w84 = __shfl_sync(0xffffffffu, raw.w2, 20);
        const uint32_t ql1_down = __shfl_down_sync(0xffffffffu, ql1_lo, 1);
        const uint32_t ql1_hi = (lane == 31) ? ql1_w84 : ql1_down;
        const int vl = static_cast<int>(q4l::shift_right_16(ql1_lo, ql1_hi));

        const uint32_t qh_w2_lo = __shfl_sync(0xffffffffu, raw.w2, q4l::q6k_b1_qh_w2_lo_lane(qh_idx));
        const uint32_t qh_w3_lo = __shfl_sync(0xffffffffu, raw.w3, q4l::q6k_b1_qh_w3_lo_lane(qh_idx));
        const uint32_t qh_lo = (qh_idx < 12) ? qh_w2_lo : qh_w3_lo;
        const uint32_t qh_w2_hi = __shfl_sync(0xffffffffu, raw.w2, q4l::q6k_b1_qh_w2_hi_lane(qh_idx));
        const uint32_t qh_w3_hi = __shfl_sync(0xffffffffu, raw.w3, q4l::q6k_b1_qh_w3_hi_lane(qh_idx));
        const uint32_t qh_hi = (qh_idx < 11) ? qh_w2_hi : qh_w3_hi;
        const int vh = static_cast<int>(q4l::shift_right_16(qh_lo, qh_hi)) >> vh_shift;

        const int s_base = 4 + 2 * (lane >> 4);
        const uint32_t s_a = __shfl_sync(0xffffffffu, raw.w3, s_base);
        const uint32_t s_b = __shfl_sync(0xffffffffu, raw.w3, s_base + 1);
        const uint32_t s_c = __shfl_sync(0xffffffffu, raw.w3, s_base + 2);
        const uint32_t sc0_w = q4l::shift_right_16(s_a, s_b);
        const uint32_t sc1_w = q4l::shift_right_16(s_b, s_c);
        const uint32_t d1_w = __shfl_sync(0xffffffffu, raw.w3, 8);

        Split<14>::W r;
        r.sc[0] = q4l::q6k_extract_s8(sc0_w, byte_pos);
        r.sc[1] = q4l::q6k_extract_s8(sc1_w, byte_pos);
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
            r.vi[i] = __vsubss4(vil | vih, 0x20202020);
        }
        r.d = __half2float(__ushort_as_half(static_cast<uint16_t>(d1_w >> 16)));
        return r;
    }

    template <int MAX_CN>
    __device__ __forceinline__ static void compute_block(const Split<14>::W& rw0, const Split<14>::W& rw1,
                                                         const block_q8_1* __restrict__ sx, int xb, int kbx,
                                                         int cn, int lane, float (&s0)[MAX_CN], float (&s1)[MAX_CN]) {
        const int x_off = kbx * 8;
#pragma unroll
        for (int j = 0; j < MAX_CN; ++j) {
            if (j >= cn) break;
            const Q6XFrag xf = load_q6_xfrag(sx + static_cast<size_t>(j) * xb + x_off, lane);
            s0[j] += q6k_dot_with_xfrag(rw0, xf);
            s1[j] += q6k_dot_with_xfrag(rw1, xf);
        }
    }
};

// Safe scalar loader fallback for an unexpectedly misaligned per-expert blob pointer in table[].
// Never takes the address of s0/s1 so accumulators stay in SSA scalar registers on the fast path.
template <int TY>
__device__ __forceinline__ typename Split<TY>::W load_unaligned_item(const uint8_t* __restrict__ wrow,
                                                                     int step, int lane) {
    if constexpr (TY == 14) {
        return Split<14>::load(wrow, step, lane, nullptr);
    } else {
        // The ordinary Q4/Q5 loader accesses block::dm as half2, which
        // requires four-byte alignment even on the scalar path.
        static_assert(TY == 12 || TY == 13);
        static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q5_K) == 176);
        constexpr size_t bytes = TY == 12 ? sizeof(block_q4_K) : sizeof(block_q5_K);
        constexpr int qs_offset = TY == 12 ? 16 : 48;
        const int kbx = (step << 1) + (lane >> 4);
        const uint8_t* block = wrow + bytes * kbx;
        const int offset = 2 * ((lane & 15) >> 2);
        const int column = 4 * (lane & 3);
        const uint8_t* qs = block + qs_offset + 16 * offset + column;
        const auto* scale = reinterpret_cast<const uint16_t*>(block);
        typename Split<TY>::W w;
        w.dm = make_half2(__ushort_as_half(scale[0]), __ushort_as_half(scale[1]));
        k_scale_min(block + 4, offset, w.aux);
        if constexpr (TY == 12) {
            w.v[0] = get_int_b2(qs, 0);
            w.v[1] = get_int_b2(qs, 4);
        } else {
            const uint8_t* qh = block + 16 + column;
            w.vl[0] = get_int_b2(qs, 0);
            w.vl[1] = get_int_b2(qs, 4);
            w.vh[0] = get_int_b2(qh, 0) >> offset;
            w.vh[1] = get_int_b2(qh, 4) >> offset;
        }
        return w;
    }
}

#endif  // __CUDA_ARCH__ >= 800

// ---- Kernel 1: Vectorized & Pipelined Fused Gate + Up + SwiGLU + Clamp + Q8_1 ----

template <int TG, int MAX_CN>
__global__ void __launch_bounds__(q4t::kThreadsPerBlock, q4t::kMinBlocksPerSm)
q4_tiles_gu_kernel(DispatchTable table_, const int32_t* ids_, const PolyMoeGroups* grp_,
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

    constexpr int kThreads = q4t::kThreadsPerBlock;
    constexpr int kWarps = q4t::kWarpsPerBlock;
    constexpr int kPasses = 32 / kWarps;  // 4 passes x 2 rows = 8 rows/warp = 64 rows/CTA (32 gate + 32 up)
    __shared__ float res[MAX_CN][64];
    extern __shared__ int4 sx_raw4[];

    const int g = static_cast<int>(blockIdx.y);
    int e0, e1, expert;
    if constexpr (MAX_CN == 1) {
        if (g >= rr) return;
        e0 = g;
        e1 = g + 1;
        expert = ids[g];
    } else if (grp != nullptr) {
        if (g >= grp->n_groups) return;
        e0 = static_cast<int>(grp->grp_start[g]);
        e1 = static_cast<int>(grp->grp_start[g + 1]);
        if (e0 >= e1) return;
        expert = grp->grp_expert[g];
    } else {
        if (g >= rr) return;
        e0 = g;
        e1 = g + 1;
        expert = ids[g];
    }

    const uint8_t* blob = static_cast<const uint8_t*>(table[expert]);
    if (table_.cpu_placeholder && blob == table_.cpu_placeholder) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float s_gate = gate_scale ? gate_scale[expert] : 1.0f;
    const float s_up = up_scale ? up_scale[expert] : 1.0f;
    const int nb = n_embd >> 8;
    const int steps = nb >> 1;
    const int xb = n_embd >> 5;
    const int hb = n_ff >> 5;
    const int row_vec4 = (xb >> 2) * 9;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(sx_raw4);
    const bool aligned = ((reinterpret_cast<uintptr_t>(blob) & (q4t::weight_offset_align(TG) - 1u)) == 0u);

    auto wrow = [&](int i) -> const uint8_t* {
        return blob + (i < 32 ? size_t(0) : up_off) + static_cast<size_t>(r0 + (i & 31)) * gu_row;
    };

    for (int c0 = e0; c0 < e1; c0 += MAX_CN) {
        const int cn = (MAX_CN == 1) ? 1 : min(MAX_CN, e1 - c0);
        if (c0 > e0) __syncthreads();

        // Issue pass-0 step-0 weight loads before staging xq into SMEM so DRAM latency overlaps the copy + barrier.
        typename TileCodec<TG>::RawPair raw_cur{};
        if (aligned) {
            raw_cur = TileCodec<TG>::load_pair(wrow(warp), wrow(warp + kWarps), 0, lane);
        }

        for (int j = 0; j < cn; ++j) {
            const int tok =
                (MAX_CN > 1 && grp != nullptr) ? static_cast<int>(grp->ent_tok[c0 + j]) : ((c0 + j) / n_used);
            const int4* src4 = reinterpret_cast<const int4*>(xq + static_cast<size_t>(tok) * xb);
            int4* dst4 = sx_raw4 + static_cast<size_t>(j) * row_vec4;
            for (int i = tid; i < row_vec4; i += kThreads) dst4[i] = src4[i];
        }
        __syncthreads();

        for (int p = 0; p < kPasses; ++p) {
            const int i0 = p * (2 * kWarps) + warp;
            const int i1 = i0 + kWarps;
            const uint8_t* w0 = wrow(i0);
            const uint8_t* w1 = wrow(i1);
            float s0[MAX_CN], s1[MAX_CN];
#pragma unroll
            for (int j = 0; j < MAX_CN; ++j) {
                s0[j] = 0.0f;
                s1[j] = 0.0f;
            }

            if (aligned) {
                const uint8_t* w0_nxt_p = (p + 1 < kPasses) ? wrow(i0 + 2 * kWarps) : w0;
                const uint8_t* w1_nxt_p = (p + 1 < kPasses) ? wrow(i1 + 2 * kWarps) : w1;
#pragma unroll 1
                for (int step = 0; step < steps; ++step) {
                    if constexpr (TG == 14) {
                        const auto b0_r0 = TileCodec<14>::unpack_b0(raw_cur.r0, lane);
                        const auto b0_r1 = TileCodec<14>::unpack_b0(raw_cur.r1, lane);
                        TileCodec<14>::compute_block<MAX_CN>(b0_r0, b0_r1, sx, xb, step * 2 + 0, cn, lane, s0, s1);
                        const auto b1_r0 = TileCodec<14>::unpack_b1(raw_cur.r0, lane);
                        const auto b1_r1 = TileCodec<14>::unpack_b1(raw_cur.r1, lane);
                        if (step + 1 < steps) {
                            raw_cur = TileCodec<14>::load_pair(w0, w1, step + 1, lane);
                        } else if (p + 1 < kPasses) {
                            raw_cur = TileCodec<14>::load_pair(w0_nxt_p, w1_nxt_p, 0, lane);
                        }
                        TileCodec<14>::compute_block<MAX_CN>(b1_r0, b1_r1, sx, xb, step * 2 + 1, cn, lane, s0, s1);
                    } else {
                        const auto rw0 = TileCodec<TG>::unpack_row(raw_cur.r0, lane);
                        const auto rw1 = TileCodec<TG>::unpack_row(raw_cur.r1, lane);
                        if (step + 1 < steps) {
                            raw_cur = TileCodec<TG>::load_pair(w0, w1, step + 1, lane);
                        } else if (p + 1 < kPasses) {
                            raw_cur = TileCodec<TG>::load_pair(w0_nxt_p, w1_nxt_p, 0, lane);
                        }
                        TileCodec<TG>::template compute_step<MAX_CN>(rw0, rw1, sx, xb, step, cn, lane, s0, s1);
                    }
                }
            } else {
#pragma unroll 1
                for (int step = 0; step < steps; ++step) {
                    if constexpr (TG == 14) {
                        const auto b0_r0 = load_unaligned_item<14>(w0, step * 2 + 0, lane);
                        const auto b0_r1 = load_unaligned_item<14>(w1, step * 2 + 0, lane);
                        TileCodec<14>::compute_block<MAX_CN>(b0_r0, b0_r1, sx, xb, step * 2 + 0, cn, lane, s0, s1);
                        const auto b1_r0 = load_unaligned_item<14>(w0, step * 2 + 1, lane);
                        const auto b1_r1 = load_unaligned_item<14>(w1, step * 2 + 1, lane);
                        TileCodec<14>::compute_block<MAX_CN>(b1_r0, b1_r1, sx, xb, step * 2 + 1, cn, lane, s0, s1);
                    } else {
                        const auto rw0 = load_unaligned_item<TG>(w0, step, lane);
                        const auto rw1 = load_unaligned_item<TG>(w1, step, lane);
                        TileCodec<TG>::template compute_step<MAX_CN>(rw0, rw1, sx, xb, step, cn, lane, s0, s1);
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < MAX_CN; ++j) {
                if (j >= cn) break;
                const float a = warp_sum(s0[j]);
                const float b = warp_sum(s1[j]);
                if (lane == 0) {
                    res[j][i0] = a;
                    res[j][i1] = b;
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

// ---- Kernel 2: Vectorized, Pipelined & Coalesced-Store Down Projection ----

template <int TD, int MAX_CN>
__global__ void __launch_bounds__(q4t::kThreadsPerBlock, q4t::kMinBlocksPerSm)
q4_tiles_down_kernel(DispatchTable table_, const int32_t* ids_, const PolyMoeGroups* grp_,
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

    constexpr int kThreads = q4t::kThreadsPerBlock;
    constexpr int kWarps = q4t::kWarpsPerBlock;
    constexpr int kPasses = kLdsRb / (2 * kWarps);  // 4 passes x 2 rows = 8 rows/warp = 64 rows/CTA
    __shared__ float s_out[MAX_CN][kLdsRb];
    extern __shared__ int4 sh_raw4[];

    const int g = static_cast<int>(blockIdx.y);
    int e0, e1, expert;
    if constexpr (MAX_CN == 1) {
        if (g >= rr) return;
        e0 = g;
        e1 = g + 1;
        expert = ids[g];
    } else if (grp != nullptr) {
        if (g >= grp->n_groups) return;
        e0 = static_cast<int>(grp->grp_start[g]);
        e1 = static_cast<int>(grp->grp_start[g + 1]);
        if (e0 >= e1) return;
        expert = grp->grp_expert[g];
    } else {
        if (g >= rr) return;
        e0 = g;
        e1 = g + 1;
        expert = ids[g];
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint8_t* blob = static_cast<const uint8_t*>(table[expert]);
    if (table_.cpu_placeholder && blob == table_.cpu_placeholder) {
        const int row = static_cast<int>(blockIdx.x) * kLdsRb + (tid % kLdsRb);
        if (row < n_embd) {
            for (int i = e0 + tid / kLdsRb; i < e1; i += kThreads / kLdsRb) {
                const int dst = MAX_CN > 1 && grp ? static_cast<int>(grp->ent_slot[i]) : i;
                out[static_cast<size_t>(dst) * n_embd + row] = 0.0f;
            }
        }
        return;
    }

    const int row_base = static_cast<int>(blockIdx.x) * kLdsRb;
    if (row_base >= n_embd) return;

    const int nb = n_ff >> 8;
    const int steps = nb >> 1;
    const int hb = n_ff >> 5;
    const int row_vec4 = (hb >> 2) * 9;
    const block_q8_1* sh = reinterpret_cast<const block_q8_1*>(sh_raw4);
    const uint8_t* down_base = blob + down_off;
    const bool aligned = ((reinterpret_cast<uintptr_t>(blob) & (q4t::weight_offset_align(TD) - 1u)) == 0u);

    auto wrow_safe = [&](int row) -> const uint8_t* {
        const int clamped = min(row, n_embd - 1);
        return down_base + static_cast<size_t>(clamped) * d_row;
    };

    for (int c0 = e0; c0 < e1; c0 += MAX_CN) {
        const int cn = (MAX_CN == 1) ? 1 : min(MAX_CN, e1 - c0);
        if (c0 > e0) __syncthreads();

        // Issue pass-0 step-0 weight loads before staging hq into SMEM so DRAM latency overlaps the copy + barrier.
        typename TileCodec<TD>::RawPair raw_cur{};
        if (aligned) {
            raw_cur = TileCodec<TD>::load_pair(wrow_safe(row_base + warp),
                                               wrow_safe(row_base + warp + kWarps), 0, lane);
        }

        {
            const int n_vec4 = cn * row_vec4;
            const int4* src4 = reinterpret_cast<const int4*>(hq + static_cast<size_t>(c0) * hb);
            for (int i = tid; i < n_vec4; i += kThreads) sh_raw4[i] = src4[i];
        }
        __syncthreads();

        for (int p = 0; p < kPasses; ++p) {
            const int local0 = p * (2 * kWarps) + warp;
            const int local1 = local0 + kWarps;
            const int r0 = row_base + local0;
            const int r1 = row_base + local1;
            const uint8_t* w0 = wrow_safe(r0);
            const uint8_t* w1 = wrow_safe(r1);
            float s0[MAX_CN], s1[MAX_CN];
#pragma unroll
            for (int j = 0; j < MAX_CN; ++j) {
                s0[j] = 0.0f;
                s1[j] = 0.0f;
            }

            if (aligned) {
                const uint8_t* w0_nxt_p = (p + 1 < kPasses) ? wrow_safe(r0 + 2 * kWarps) : w0;
                const uint8_t* w1_nxt_p = (p + 1 < kPasses) ? wrow_safe(r1 + 2 * kWarps) : w1;
#pragma unroll 1
                for (int step = 0; step < steps; ++step) {
                    if constexpr (TD == 14) {
                        const auto b0_r0 = TileCodec<14>::unpack_b0(raw_cur.r0, lane);
                        const auto b0_r1 = TileCodec<14>::unpack_b0(raw_cur.r1, lane);
                        TileCodec<14>::compute_block<MAX_CN>(b0_r0, b0_r1, sh, hb, step * 2 + 0, cn, lane, s0, s1);
                        const auto b1_r0 = TileCodec<14>::unpack_b1(raw_cur.r0, lane);
                        const auto b1_r1 = TileCodec<14>::unpack_b1(raw_cur.r1, lane);
                        if (step + 1 < steps) {
                            raw_cur = TileCodec<14>::load_pair(w0, w1, step + 1, lane);
                        } else if (p + 1 < kPasses) {
                            raw_cur = TileCodec<14>::load_pair(w0_nxt_p, w1_nxt_p, 0, lane);
                        }
                        TileCodec<14>::compute_block<MAX_CN>(b1_r0, b1_r1, sh, hb, step * 2 + 1, cn, lane, s0, s1);
                    } else {
                        const auto rw0 = TileCodec<TD>::unpack_row(raw_cur.r0, lane);
                        const auto rw1 = TileCodec<TD>::unpack_row(raw_cur.r1, lane);
                        if (step + 1 < steps) {
                            raw_cur = TileCodec<TD>::load_pair(w0, w1, step + 1, lane);
                        } else if (p + 1 < kPasses) {
                            raw_cur = TileCodec<TD>::load_pair(w0_nxt_p, w1_nxt_p, 0, lane);
                        }
                        TileCodec<TD>::template compute_step<MAX_CN>(rw0, rw1, sh, hb, step, cn, lane, s0, s1);
                    }
                }
            } else {
#pragma unroll 1
                for (int step = 0; step < steps; ++step) {
                    if constexpr (TD == 14) {
                        const auto b0_r0 = load_unaligned_item<14>(w0, step * 2 + 0, lane);
                        const auto b0_r1 = load_unaligned_item<14>(w1, step * 2 + 0, lane);
                        TileCodec<14>::compute_block<MAX_CN>(b0_r0, b0_r1, sh, hb, step * 2 + 0, cn, lane, s0, s1);
                        const auto b1_r0 = load_unaligned_item<14>(w0, step * 2 + 1, lane);
                        const auto b1_r1 = load_unaligned_item<14>(w1, step * 2 + 1, lane);
                        TileCodec<14>::compute_block<MAX_CN>(b1_r0, b1_r1, sh, hb, step * 2 + 1, cn, lane, s0, s1);
                    } else {
                        const auto rw0 = load_unaligned_item<TD>(w0, step, lane);
                        const auto rw1 = load_unaligned_item<TD>(w1, step, lane);
                        TileCodec<TD>::template compute_step<MAX_CN>(rw0, rw1, sh, hb, step, cn, lane, s0, s1);
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < MAX_CN; ++j) {
                if (j >= cn) break;
                const float a = warp_sum(s0[j]);
                const float b = warp_sum(s1[j]);
                if (lane == 0) {
                    if (r0 < n_embd) s_out[j][local0] = a;
                    if (r1 < n_embd) s_out[j][local1] = b;
                }
            }
        }

        __syncthreads();
        // Coalesced epilogue: 64 contiguous threads write 64 contiguous floats (2x 128B sectors) per token.
        const int r_off = tid & (kLdsRb - 1);
        const int j_start = tid / kLdsRb;
        if (row_base + r_off < n_embd) {
            for (int j = j_start; j < cn; j += kThreads / kLdsRb) {
                const int dst = (MAX_CN > 1 && grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + j]) : (c0 + j);
                out[static_cast<size_t>(dst) * n_embd + row_base + r_off] = s_out[j][r_off];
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

// ---- Per-device SM80+ readiness check & dispatchers ----

std::atomic<int8_t> g_q4_tiles_ready[64];

bool ensure_q4_tiles_ready() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    const int8_t cur = g_q4_tiles_ready[dev].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;

    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!q4t::arch_eligible(major)) {
        g_q4_tiles_ready[dev].store(-1, std::memory_order_release);
        return false;
    }

    cudaFuncAttributes fa{};
    cudaError_t err = cudaFuncGetAttributes(&fa, q4_tiles_gu_kernel<12, 4>);
    if (err == cudaErrorStreamCaptureUnsupported) {
        (void) cudaGetLastError();
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) {
            err = cudaFuncGetAttributes(&fa, q4_tiles_gu_kernel<12, 4>);
            (void) cudaThreadExchangeStreamCaptureMode(&mode);
        }
    }
    if (err == cudaErrorStreamCaptureUnsupported) {
        (void) cudaGetLastError();
        return false;
    }
    const bool ok = (err == cudaSuccess && fa.ptxVersion >= 80 && fa.binaryVersion >= 80);
    if (err != cudaSuccess) (void) cudaGetLastError();
    g_q4_tiles_ready[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

template <int MAX_CN>
void launch_q4_tiles_gu_cn(int gu_type, dim3 grid, size_t sh, cudaStream_t s,
                           DispatchTable table, const int32_t* ids, const PolyMoeGroups* grp,
                           size_t up_off, size_t gu_row, const block_q8_1* xq, block_q8_1* hq,
                           const float* gate_scale, const float* up_scale,
                           float limit, int rr, int n_used, int n_embd, int n_ff) {
    switch (gu_type) {
        case 12:
            launch_pdl(q4_tiles_gu_kernel<12, MAX_CN>, grid, dim3(q4t::kThreadsPerBlock), sh, s,
                       table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
            break;
        case 13:
            launch_pdl(q4_tiles_gu_kernel<13, MAX_CN>, grid, dim3(q4t::kThreadsPerBlock), sh, s,
                       table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
            break;
        case 14:
            launch_pdl(q4_tiles_gu_kernel<14, MAX_CN>, grid, dim3(q4t::kThreadsPerBlock), sh, s,
                       table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
            break;
        default:
            break;
    }
}

template <int MAX_CN>
void launch_q4_tiles_down_cn(int d_type, dim3 grid, size_t sh, cudaStream_t s,
                             DispatchTable table, const int32_t* ids, const PolyMoeGroups* grp,
                             size_t down_off, size_t d_row, const block_q8_1* hq, float* out,
                             int rr, int n_ff, int n_embd) {
    switch (d_type) {
        case 12:
            launch_pdl(q4_tiles_down_kernel<12, MAX_CN>, grid, dim3(q4t::kThreadsPerBlock), sh, s,
                       table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
            break;
        case 13:
            launch_pdl(q4_tiles_down_kernel<13, MAX_CN>, grid, dim3(q4t::kThreadsPerBlock), sh, s,
                       table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
            break;
        case 14:
            launch_pdl(q4_tiles_down_kernel<14, MAX_CN>, grid, dim3(q4t::kThreadsPerBlock), sh, s,
                       table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
            break;
        default:
            break;
    }
}

void launch_baseline_gu_fallback(int gu_type, dim3 grid, size_t sh, cudaStream_t s,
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
        check_launch("poly_gu_fused_kernel(q4_tiles fallback q3)");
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
    check_launch("poly_gu_fused_kernel(q4_tiles fallback)");
}

void launch_baseline_down_fallback(int d_type, dim3 grid, size_t sh, cudaStream_t s,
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
        check_launch("poly_down_lds_kernel(q4_tiles fallback q3)");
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
    check_launch("poly_down_lds_kernel(q4_tiles fallback)");
}

bool try_launch_q4_tiles(int gu_type, int d_type, DispatchTable slots, const PolyMoeFusedArgs& a,
                         const PolyMoeGroups* grp, bool use_grp, size_t up_off, size_t gu_row, size_t d_row,
                         int rr, dim3 grid_gu, dim3 grid_dn, size_t sh_gu_base, size_t sh_dn_base,
                         int chunk_nt_base, bool use_tile8, bool tiled, cudaStream_t s) {
    const bool is_active = q4t::active();
    if (!is_active) return false;

    const bool sm_ok = ensure_q4_tiles_ready();
    const bool want_gu = q4t::gu_eligible(is_active, sm_ok, gu_type, a.n_embd, a.n_ff, a.n_tok, a.n_used,
                                          up_off, reinterpret_cast<uintptr_t>(a.xq), use_grp);
    const bool want_dn = q4t::down_eligible(is_active, sm_ok, d_type, a.n_embd, a.n_ff, a.n_tok, a.n_used,
                                            a.down_off, reinterpret_cast<uintptr_t>(a.hq), use_grp);
    if (!want_gu && !want_dn) {
        q4t::fallback_gu_launches.fetch_add(1, std::memory_order_relaxed);
        q4t::fallback_down_launches.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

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
        const int cn = q4t::select_chunk_nt(use_grp, a.n_tok, a.n_embd);
        const size_t sh = q4t::dynamic_smem_bytes(cn, a.n_embd);
        const auto* xq = static_cast<const block_q8_1*>(a.xq);
        auto* hq = static_cast<block_q8_1*>(a.hq);
        q4t::gu_launches.fetch_add(1, std::memory_order_relaxed);
        if (cn == 1) {
            launch_q4_tiles_gu_cn<1>(gu_type, grid_gu, sh, s, slots, a.ids, grp, up_off, gu_row, xq, hq,
                                     a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        } else if (cn == 4) {
            launch_q4_tiles_gu_cn<4>(gu_type, grid_gu, sh, s, slots, a.ids, grp, up_off, gu_row, xq, hq,
                                     a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        } else {
            launch_q4_tiles_gu_cn<8>(gu_type, grid_gu, sh, s, slots, a.ids, grp, up_off, gu_row, xq, hq,
                                     a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        }
        check_launch("q4_tiles_gu_kernel");
    } else {
        q4t::fallback_gu_launches.fetch_add(1, std::memory_order_relaxed);
        launch_baseline_gu_fallback(gu_type, grid_gu, sh_gu_base, s, slots, a, grp, up_off, gu_row, rr,
                                    chunk_nt_base, baseline_nt512(gu_type), use_tile8, q3_opt);
    }

    if (want_dn) {
        const int cn = q4t::select_chunk_nt(use_grp, a.n_tok, a.n_ff);
        const size_t sh = q4t::dynamic_smem_bytes(cn, a.n_ff);
        const auto* hq = static_cast<const block_q8_1*>(a.hq);
        q4t::down_launches.fetch_add(1, std::memory_order_relaxed);
        if (cn == 1) {
            launch_q4_tiles_down_cn<1>(d_type, grid_dn, sh, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out,
                                       rr, a.n_ff, a.n_embd);
        } else if (cn == 4) {
            launch_q4_tiles_down_cn<4>(d_type, grid_dn, sh, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out,
                                       rr, a.n_ff, a.n_embd);
        } else {
            launch_q4_tiles_down_cn<8>(d_type, grid_dn, sh, s, slots, a.ids, grp, a.down_off, d_row, hq, a.out,
                                       rr, a.n_ff, a.n_embd);
        }
        check_launch("q4_tiles_down_kernel");
    } else {
        q4t::fallback_down_launches.fetch_add(1, std::memory_order_relaxed);
        launch_baseline_down_fallback(d_type, grid_dn, sh_dn_base, s, slots, a, grp, d_row, rr,
                                      chunk_nt_base, baseline_nt512(d_type), use_tile8, q3_opt);
    }

    return true;
}

#endif  // !__HIPCC__ && !STRATA_USE_HIP
