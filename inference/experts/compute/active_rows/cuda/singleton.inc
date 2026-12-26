#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// ---- GU cn==1 fast path (8 rows/warp per K-step) ----

template <int TG>
__device__ __forceinline__ void ar_gu_run_cn1(const uint8_t* __restrict__ g_base,
                                              const uint8_t* __restrict__ u_base,
                                              size_t stride8, int steps, int lane, int warp,
                                              const block_q8_1* STRATA_PDL_RESTRICT x0,
                                              float (&res_row)[64]) {
    float sg0 = 0.0f, sg1 = 0.0f, sg2 = 0.0f, sg3 = 0.0f;
    float su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f;

#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        if constexpr (TG == arp::kTypeQ6K) {
            const ArQ6XFrag xf0 = ar_load_q6_xfrag(x0 + (step * 2 + 0) * 8, lane);
            const ArQ6XFrag xf1 = ar_load_q6_xfrag(x0 + (step * 2 + 1) * 8, lane);
            const size_t pair_off = static_cast<size_t>(step) * arl::kQ6PairBytes;
            auto accum = [&](size_t row_off, float& ag, float& au) {
                const uint8_t* pg = g_base + row_off + pair_off;
                const uint8_t* pu = u_base + row_off + pair_off;
                ag = ar_q6_accum(ag, ar_load_q6_b0_aligned(pg, lane), xf0);
                au = ar_q6_accum(au, ar_load_q6_b0_aligned(pu, lane), xf0);
                ag = ar_q6_accum(ag, ar_load_q6_b1_aligned(pg, lane), xf1);
                au = ar_q6_accum(au, ar_load_q6_b1_aligned(pu, lane), xf1);
            };
            accum(0 * stride8, sg0, su0);
            accum(1 * stride8, sg1, su1);
            accum(2 * stride8, sg2, su2);
            accum(3 * stride8, sg3, su3);
        } else {
            const ArQ45XFrag xf = ar_load_q45_xfrag(x0 + step * 16, lane);
            auto accum = [&](size_t row_off, float& ag, float& au) {
                ag += ar_q45_dot<TG>(ar_load_q45_aligned<TG>(g_base + row_off, step, lane), xf);
                au += ar_q45_dot<TG>(ar_load_q45_aligned<TG>(u_base + row_off, step, lane), xf);
            };
            accum(0 * stride8, sg0, su0);
            accum(1 * stride8, sg1, su1);
            accum(2 * stride8, sg2, su2);
            accum(3 * stride8, sg3, su3);
        }
    }

    ar_warp_sum_8(sg0, sg1, sg2, sg3, su0, su1, su2, su3);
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

// ---- DOWN SingleStep (n_ff == 512) cn==1 fast path (pipelined 2 rows/iter, safe tail guard) ----

template <int TD>
__device__ __forceinline__ void ar_down_single_cn1(const uint8_t* __restrict__ down_base, size_t d_row,
                                                   int row_base, int n_embd, int warp, int lane,
                                                   const block_q8_1* STRATA_PDL_RESTRICT h0,
                                                   float* __restrict__ out_row) {
    int r0 = row_base + warp;
    if (r0 >= n_embd) return;
    int r1 = r0 + 8;
    bool has_r1 = (r1 < n_embd);

    if constexpr (TD == arp::kTypeQ6K) {
        const ArQ6XFrag xf0 = ar_load_q6_xfrag(h0 + 0, lane);
        const ArQ6XFrag xf1 = ar_load_q6_xfrag(h0 + 8, lane);
        const uint8_t* p0 = down_base + static_cast<size_t>(r0) * d_row;
        const uint8_t* p1 = has_r1 ? (down_base + static_cast<size_t>(r1) * d_row) : p0;
        ArQ6W w0a = ar_load_q6_b0_aligned(p0, lane);
        ArQ6W w1a{};
        if (has_r1) w1a = ar_load_q6_b0_aligned(p1, lane);

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float v0 = 0.0f;
            float v1 = 0.0f;
            v0 = ar_q6_accum(v0, w0a, xf0);
            if (has_r1) v1 = ar_q6_accum(v1, w1a, xf0);
            const ArQ6W w0b = ar_load_q6_b1_aligned(p0, lane);
            const ArQ6W w1b = has_r1 ? ar_load_q6_b1_aligned(p1, lane) : ArQ6W{};
            v0 = ar_q6_accum(v0, w0b, xf1);
            if (has_r1) v1 = ar_q6_accum(v1, w1b, xf1);

            const int nr0 = r0 + 16;
            const int nr1 = r1 + 16;
            const bool next_valid = (p + 1 < 4) && (nr0 < n_embd);
            const bool next_has_r1 = next_valid && (nr1 < n_embd);
            const uint8_t* np0 = next_valid ? (down_base + static_cast<size_t>(nr0) * d_row) : p0;
            const uint8_t* np1 = next_has_r1 ? (down_base + static_cast<size_t>(nr1) * d_row) : np0;
            if (next_valid) {
                w0a = ar_load_q6_b0_aligned(np0, lane);
                if (next_has_r1) w1a = ar_load_q6_b0_aligned(np1, lane);
            }

            ar_warp_sum_2(v0, v1);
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
        const ArQ45XFrag xf = ar_load_q45_xfrag(h0, lane);
        ArQ45W cur0 = ar_load_q45_aligned<TD>(down_base + static_cast<size_t>(r0) * d_row, 0, lane);
        ArQ45W cur1{};
        if (has_r1) cur1 = ar_load_q45_aligned<TD>(down_base + static_cast<size_t>(r1) * d_row, 0, lane);

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float v0 = 0.0f;
            float v1 = 0.0f;
            v0 += ar_q45_dot<TD>(cur0, xf);
            if (has_r1) v1 += ar_q45_dot<TD>(cur1, xf);

            const int nr0 = r0 + 16;
            const int nr1 = r1 + 16;
            const bool next_valid = (p + 1 < 4) && (nr0 < n_embd);
            const bool next_has_r1 = next_valid && (nr1 < n_embd);
            if (next_valid) {
                cur0 = ar_load_q45_aligned<TD>(down_base + static_cast<size_t>(nr0) * d_row, 0, lane);
                if (next_has_r1) {
                    cur1 = ar_load_q45_aligned<TD>(down_base + static_cast<size_t>(nr1) * d_row, 0, lane);
                }
            }

            ar_warp_sum_2(v0, v1);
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

// ---- DOWN MultiStep (n_ff > 512) cn==1 fast path ----

template <int TD>
__device__ __forceinline__ void ar_down_multi_cn1(const uint8_t* __restrict__ down_base, size_t d_row,
                                                  int row_base, int n_embd, int steps, int warp, int lane,
                                                  const block_q8_1* STRATA_PDL_RESTRICT h0,
                                                  float* __restrict__ out_row) {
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
            if constexpr (TD == arp::kTypeQ6K) {
                const ArQ6XFrag xf0 = ar_load_q6_xfrag(h0 + (step * 2 + 0) * 8, lane);
                const ArQ6XFrag xf1 = ar_load_q6_xfrag(h0 + (step * 2 + 1) * 8, lane);
                const size_t po = static_cast<size_t>(step) * arl::kQ6PairBytes;
                auto do_r = [&](size_t ro, float& acc) {
                    acc = ar_q6_accum(acc, ar_load_q6_b0_aligned(w0 + ro + po, lane), xf0);
                    acc = ar_q6_accum(acc, ar_load_q6_b1_aligned(w0 + ro + po, lane), xf1);
                };
                do_r(0 * st8, a0);
                if (ok1) do_r(1 * st8, a1);
                if (ok2) do_r(2 * st8, a2);
                if (ok3) do_r(3 * st8, a3);
            } else {
                const ArQ45XFrag xf = ar_load_q45_xfrag(h0 + step * 16, lane);
                a0 += ar_q45_dot<TD>(ar_load_q45_aligned<TD>(w0 + 0 * st8, step, lane), xf);
                if (ok1) a1 += ar_q45_dot<TD>(ar_load_q45_aligned<TD>(w0 + 1 * st8, step, lane), xf);
                if (ok2) a2 += ar_q45_dot<TD>(ar_load_q45_aligned<TD>(w0 + 2 * st8, step, lane), xf);
                if (ok3) a3 += ar_q45_dot<TD>(ar_load_q45_aligned<TD>(w0 + 3 * st8, step, lane), xf);
            }
        }
        ar_warp_sum_4(a0, a1, a2, a3);
        if (lane == 0) {
            out_row[r_base] = a0;
            if (ok1) out_row[r_base + 8] = a1;
            if (ok2) out_row[r_base + 16] = a2;
            if (ok3) out_row[r_base + 24] = a3;
        }
    }
}
#endif
