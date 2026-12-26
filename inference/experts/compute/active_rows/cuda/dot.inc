#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// ---- Exact 16-8-4-2-1 XOR butterfly warp reductions ----

__device__ __forceinline__ void ar_warp_sum_2(float& a, float& b) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b += __shfl_xor_sync(0xffffffffu, b, o);
    }
}

__device__ __forceinline__ void ar_warp_sum_4(float& a0, float& a1, float& a2, float& a3) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, o);
        a1 += __shfl_xor_sync(0xffffffffu, a1, o);
        a2 += __shfl_xor_sync(0xffffffffu, a2, o);
        a3 += __shfl_xor_sync(0xffffffffu, a3, o);
    }
}

__device__ __forceinline__ void ar_warp_sum_8(float& a0, float& a1, float& a2, float& a3,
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

// ---- L1-cached Q8_1 activation fragment loaders ----

struct ArQ45XFrag {
    int u[4];
    int dot2[2];
    float d8[2];
};

__device__ __forceinline__ ArQ45XFrag ar_load_q45_xfrag(const block_q8_1* STRATA_PDL_RESTRICT x_pair, int lane) {
    const int blk_local = arl::q45_blk_local(lane);
    const int bq8_offset = arl::q45_bq8_offset(lane);
    const int l4 = arl::q45_l4(lane);
    const block_q8_1* base = x_pair + blk_local * 8 + bq8_offset;
    ArQ45XFrag xf;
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

struct ArQ6XFrag {
    int u[2];
    float d8[2];
};

__device__ __forceinline__ ArQ6XFrag ar_load_q6_xfrag(const block_q8_1* STRATA_PDL_RESTRICT x_blk, int lane) {
    const int bq8_offset = arl::q6_bq8_offset(lane);
    const int q_word = lane & 7;
    ArQ6XFrag xf;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const block_q8_1* bq8i = x_blk + bq8_offset + 2 * i;
        const uint32_t ds_u = *reinterpret_cast<const uint32_t*>(&bq8i->ds);
        xf.d8[i] = __half2float(__ushort_as_half(static_cast<uint16_t>(ds_u & 0xFFFFu)));
        xf.u[i] = reinterpret_cast<const int*>(bq8i->qs)[q_word];
    }
    return xf;
}

// ---- Pre-unpacked weight structs & exact 0-ULP dot products ----

struct ArQ45W {
    int q00;
    int q10;
    int q01;
    int q11;
    uint32_t scm;
    float d;
    float dmin;
};

template <int TY>
__device__ __forceinline__ float ar_q45_dot(const ArQ45W& w, const ArQ45XFrag& xf) {
    const int sc0 = arl::scm_sc0(w.scm);
    const int sc1 = arl::scm_sc1(w.scm);
    const int m0 = arl::scm_m0(w.scm);
    const int m1 = arl::scm_m1(w.scm);
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
    if constexpr (TY == arp::kTypeQ4K) {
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

struct ArQ6W {
    int vi0;
    int vi1;
    int sc0;
    int sc1;
    float d;
};

// Explicit FMA accumulation preserving baseline Split<14> loop-carried `acc += w.d * sumf`
// contraction order across unrolled SingleStep/MultiStep super-block pairs.
__device__ __forceinline__ float ar_q6_accum(float acc, const ArQ6W& w, const ArQ6XFrag& xf) {
    float sumf = __fmaf_rn(xf.d8[0], static_cast<float>(STRATA_DP4A(w.vi0, xf.u[0], 0) * w.sc0), 0.0f);
    sumf = __fmaf_rn(xf.d8[1], static_cast<float>(STRATA_DP4A(w.vi1, xf.u[1], 0) * w.sc1), sumf);
    return __fmaf_rn(w.d, sumf, acc);
}

// ---- Aligned wide weight loaders + safe scalar unaligned fallback ----

template <int TY>
__device__ __forceinline__ ArQ45W ar_load_q45_aligned(const uint8_t* __restrict__ wrow, int step, int lane) {
    static_assert(TY == arp::kTypeQ4K || TY == arp::kTypeQ5K);
    constexpr size_t kBlkBytes = (TY == arp::kTypeQ4K) ? sizeof(block_q4_K) : sizeof(block_q5_K);
    const int kbx = (step << 1) + arl::q45_blk_local(lane);
    const int g4 = arl::q45_g4(lane);
    const int l4 = arl::q45_l4(lane);
    const int bq8_offset = g4 << 1;
    const uint8_t* bp = wrow + static_cast<size_t>(kbx) * kBlkBytes;

    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(bp));
    const half2 dm = make_half2(__ushort_as_half(static_cast<uint16_t>(hdr.x & 0xFFFFu)),
                                __ushort_as_half(static_cast<uint16_t>(hdr.x >> 16)));
    const float2 dmf = __half22float2(dm);
    const arl::ScaleMinPacked sm = arl::unpack_q45_scales_from_hdr(hdr.y, hdr.z, hdr.w, g4);

    arl::Q45UnpackedQuants q{};
    if constexpr (TY == arp::kTypeQ4K) {
        const uint32_t* q4 = reinterpret_cast<const uint32_t*>(bp + 16 + 16 * bq8_offset + 4 * l4);
        q = arl::unpack_q4_quants(__ldg(q4 + 0), __ldg(q4 + 4));
    } else {
        const uint32_t* qh = reinterpret_cast<const uint32_t*>(bp + 16 + 4 * l4);
        const uint32_t* ql = reinterpret_cast<const uint32_t*>(bp + 48 + 16 * bq8_offset + 4 * l4);
        q = arl::unpack_q5_quants(__ldg(ql + 0), __ldg(ql + 4), __ldg(qh + 0), __ldg(qh + 4), bq8_offset);
    }

    ArQ45W w;
    w.q00 = q.q00;
    w.q10 = q.q10;
    w.q01 = q.q01;
    w.q11 = q.q11;
    w.scm = sm.scm;
    w.d = dmf.x;
    w.dmin = dmf.y;
    return w;
}

__device__ __forceinline__ ArQ6W ar_pack_q6w(int vl, int vh, int sc0, int sc1, float d) {
    ArQ6W w;
    w.sc0 = sc0;
    w.sc1 = sc1;
    w.d = d;
    w.vi0 = __vsubss4((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030), 0x20202020);
    w.vi1 = __vsubss4(((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030), 0x20202020);
    return w;
}

__device__ __forceinline__ ArQ6W ar_load_q6_b0_aligned(const uint8_t* __restrict__ p_pair, int lane) {
    const int qh_idx = arl::q6_qh_word_index(lane);
    const int vh_shift = arl::q6_vh_shift(lane);
    const int so = arl::q6_scale_offset(lane);
    const int vl = __ldg(reinterpret_cast<const int*>(p_pair) + lane);
    const int vh = __ldg(reinterpret_cast<const int*>(p_pair + 128) + qh_idx) >> vh_shift;
    const int sc0 = static_cast<int>(__ldg(reinterpret_cast<const int8_t*>(p_pair + 192 + so)));
    const int sc1 = static_cast<int>(__ldg(reinterpret_cast<const int8_t*>(p_pair + 192 + so + 4)));
    const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(p_pair + 208))));
    return ar_pack_q6w(vl, vh, sc0, sc1, d);
}

__device__ __forceinline__ ArQ6W ar_load_q6_b1_aligned(const uint8_t* __restrict__ p_pair, int lane) {
    const uint32_t* p52 = reinterpret_cast<const uint32_t*>(p_pair + 4 * arl::kQ6B1QlAlignedWordBase);
    const uint32_t w_lo = __ldg(p52 + lane);
    const uint32_t w_end = (lane == 31) ? __ldg(p52 + 32) : 0u;
    const uint32_t w_down = __shfl_down_sync(0xffffffffu, w_lo, 1);
    const uint32_t w_hi = (lane == 31) ? w_end : w_down;
    const int vl = static_cast<int>(arl::shift_right_16(w_lo, w_hi));

    const uint8_t* b1 = p_pair + sizeof(block_q6_K);
    const int qh_idx = arl::q6_qh_word_index(lane);
    const int vh_shift = arl::q6_vh_shift(lane);
    const int so = arl::q6_scale_offset(lane);
    const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(b1 + 128) + 2 * qh_idx;
    const uint32_t qh_u = static_cast<uint32_t>(__ldg(qh16)) | (static_cast<uint32_t>(__ldg(qh16 + 1)) << 16);
    const int vh = static_cast<int>(qh_u) >> vh_shift;
    const int sc0 = static_cast<int>(__ldg(reinterpret_cast<const int8_t*>(b1 + 192 + so)));
    const int sc1 = static_cast<int>(__ldg(reinterpret_cast<const int8_t*>(b1 + 192 + so + 4)));
    const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(b1 + 208))));
    return ar_pack_q6w(vl, vh, sc0, sc1, d);
}

__device__ __forceinline__ uint16_t ar_read_u16_safe(const uint8_t* p, bool half_aligned) {
    if (half_aligned) return __ldg(reinterpret_cast<const uint16_t*>(p));
    return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}

__device__ __forceinline__ uint32_t ar_read_u32_safe(const uint8_t* p, bool half_aligned) {
    const uint32_t lo = ar_read_u16_safe(p, half_aligned);
    const uint32_t hi = ar_read_u16_safe(p + 2, half_aligned);
    return lo | (hi << 16);
}

template <int TY>
__device__ __forceinline__ ArQ45W ar_load_q45_unaligned(const uint8_t* __restrict__ wrow, int step, int lane,
                                                        bool half_aligned) {
    static_assert(TY == arp::kTypeQ4K || TY == arp::kTypeQ5K);
    constexpr size_t kBlkBytes = (TY == arp::kTypeQ4K) ? sizeof(block_q4_K) : sizeof(block_q5_K);
    const int kbx = (step << 1) + arl::q45_blk_local(lane);
    const int g4 = arl::q45_g4(lane);
    const int l4 = arl::q45_l4(lane);
    const int bq8_offset = g4 << 1;
    const uint8_t* bp = wrow + static_cast<size_t>(kbx) * kBlkBytes;

    const uint16_t d_u16 = ar_read_u16_safe(bp + 0, half_aligned);
    const uint16_t m_u16 = ar_read_u16_safe(bp + 2, half_aligned);
    const float2 dmf = __half22float2(make_half2(__ushort_as_half(d_u16), __ushort_as_half(m_u16)));
    const arl::ScaleMinPacked sm = arl::unpack_q45_scales_from_hdr(
        ar_read_u32_safe(bp + 4, half_aligned),
        ar_read_u32_safe(bp + 8, half_aligned),
        ar_read_u32_safe(bp + 12, half_aligned), g4);

    arl::Q45UnpackedQuants q{};
    if constexpr (TY == arp::kTypeQ4K) {
        const uint8_t* qs = bp + 16 + 16 * bq8_offset + 4 * l4;
        q = arl::unpack_q4_quants(ar_read_u32_safe(qs + 0, half_aligned),
                                  ar_read_u32_safe(qs + 16, half_aligned));
    } else {
        const uint8_t* qh = bp + 16 + 4 * l4;
        const uint8_t* ql = bp + 48 + 16 * bq8_offset + 4 * l4;
        q = arl::unpack_q5_quants(ar_read_u32_safe(ql + 0, half_aligned),
                                  ar_read_u32_safe(ql + 16, half_aligned),
                                  ar_read_u32_safe(qh + 0, half_aligned),
                                  ar_read_u32_safe(qh + 16, half_aligned), bq8_offset);
    }

    ArQ45W w;
    w.q00 = q.q00;
    w.q10 = q.q10;
    w.q01 = q.q01;
    w.q11 = q.q11;
    w.scm = sm.scm;
    w.d = dmf.x;
    w.dmin = dmf.y;
    return w;
}

__device__ __forceinline__ ArQ6W ar_load_q6_block_unaligned(const uint8_t* __restrict__ wrow, int kbx, int lane,
                                                            bool half_aligned) {
    const uint8_t* bp = wrow + static_cast<size_t>(kbx) * sizeof(block_q6_K);
    const int qh_idx = arl::q6_qh_word_index(lane);
    const int vh_shift = arl::q6_vh_shift(lane);
    const int so = arl::q6_scale_offset(lane);
    const int vl = static_cast<int>(ar_read_u32_safe(bp + 4 * lane, half_aligned));
    const int vh = static_cast<int>(ar_read_u32_safe(bp + 128 + 4 * qh_idx, half_aligned)) >> vh_shift;
    const int sc0 = static_cast<int>(static_cast<int8_t>(__ldg(bp + 192 + so)));
    const int sc1 = static_cast<int>(static_cast<int8_t>(__ldg(bp + 192 + so + 4)));
    const float d = __half2float(__ushort_as_half(ar_read_u16_safe(bp + 208, half_aligned)));
    return ar_pack_q6w(vl, vh, sc0, sc1, d);
}

template <int TY>
__device__ __forceinline__ float ar_eval_row_unaligned(const uint8_t* __restrict__ wrow, int steps, int lane,
                                                       const block_q8_1* STRATA_PDL_RESTRICT x_row,
                                                       bool half_aligned) {
    float s = 0.0f;
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        if constexpr (TY == arp::kTypeQ6K) {
            const int kbx0 = step * 2;
            s = ar_q6_accum(s, ar_load_q6_block_unaligned(wrow, kbx0 + 0, lane, half_aligned),
                            ar_load_q6_xfrag(x_row + (kbx0 + 0) * 8, lane));
            s = ar_q6_accum(s, ar_load_q6_block_unaligned(wrow, kbx0 + 1, lane, half_aligned),
                            ar_load_q6_xfrag(x_row + (kbx0 + 1) * 8, lane));
        } else {
            s += ar_q45_dot<TY>(ar_load_q45_unaligned<TY>(wrow, step, lane, half_aligned),
                                ar_load_q45_xfrag(x_row + step * 16, lane));
        }
    }
    return warp_sum(s);
}

#endif
