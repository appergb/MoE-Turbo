// ---- Kernel 1: Persistent Active-Tile Gate + Up + SwiGLU + Q8_1 ----

template <int TG, bool kWorkSteal>
__global__ void __launch_bounds__(arp::kThreadsPerBlock)
active_rows_gu_kernel(ArDispatchTable table_, arp::ActiveRowsPlan* plan_,
                      size_t up_off, size_t gu_row, const block_q8_1* xq_, block_q8_1* hq_,
                      const float* gate_scale_, const float* up_scale_,
                      float limit, int n_embd, int n_ff, bool trace) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    pdl_trigger();
    pdl_wait();
    const void* const* STRATA_PDL_RESTRICT table = table_.slots;
    const block_q8_1* STRATA_PDL_RESTRICT xq = xq_;
    block_q8_1* __restrict__ hq = hq_;
    const float* STRATA_PDL_RESTRICT gate_scale = gate_scale_;
    const float* STRATA_PDL_RESTRICT up_scale = up_scale_;
    arp::ActiveRowsPlan* plan = plan_;

    const int n_hot_groups = plan->n_hot_groups;
    const int tiles_x = n_ff >> 5;  // n_ff / 32
    const int total_tasks = n_hot_groups * tiles_x;

    const int tid = static_cast<int>(threadIdx.x);
    if (trace && blockIdx.x == 0 && tid == 0) {
        atomicAdd(&g_dev_counters.gu_active_tiles, static_cast<unsigned long long>(total_tasks));
    }
    if (total_tasks <= 0) return;

    __shared__ float res[arp::kMaxGuChunk][64];
    __shared__ int s_next_task;

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int steps = n_embd >> 9;
    const int xb = n_embd >> 5;
    const int hb = tiles_x;
    const size_t stride8 = static_cast<size_t>(8) * gu_row;
    const int grid_ctas = static_cast<int>(gridDim.x);

    int task = static_cast<int>(blockIdx.x);
    while (task < total_tasks) {
        const int g = task / tiles_x;
        const int tx = task - g * tiles_x;
        const int e0 = static_cast<int>(plan->hot_start[g]);
        const int e1 = static_cast<int>(plan->hot_start[g + 1]);
        const int expert = plan->hot_expert[g];
        const uint8_t* blob = static_cast<const uint8_t*>(table[expert]);

        if (e0 < e1 && blob != nullptr &&
            !(table_.cpu_placeholder != nullptr && blob == table_.cpu_placeholder)) {
            const float s_gate = gate_scale ? __ldg(gate_scale + expert) : 1.0f;
            const float s_up = up_scale ? __ldg(up_scale + expert) : 1.0f;
            const int r0 = tx * 32;
            const uintptr_t blob_addr = reinterpret_cast<uintptr_t>(blob);
            const bool fast_aligned = arl::blob_fast_aligned(blob_addr, TG);
            const bool half_aligned = arl::blob_half_aligned(blob_addr);
            const uint8_t* g_base = blob + static_cast<size_t>(r0 + warp) * gu_row;
            const uint8_t* u_base = g_base + up_off;

            for (int c0 = e0; c0 < e1; c0 += arp::kMaxGuChunk) {
                const int cn = min(arp::kMaxGuChunk, e1 - c0);
                if (c0 > e0) __syncthreads();

                if (!fast_aligned) {
                    for (int j = 0; j < cn; ++j) {
                        const int tok = static_cast<int>(plan->hot_tok[c0 + j]);
                        const block_q8_1* x_row = xq + static_cast<size_t>(tok) * xb;
                        for (int k = 0; k < 4; ++k) {
                            const float ag = ar_eval_row_unaligned<TG>(
                                g_base + static_cast<size_t>(k) * stride8, steps, lane, x_row, half_aligned);
                            const float au = ar_eval_row_unaligned<TG>(
                                u_base + static_cast<size_t>(k) * stride8, steps, lane, x_row, half_aligned);
                            if (lane == 0) {
                                res[j][warp + 8 * k] = ag;
                                res[j][32 + warp + 8 * k] = au;
                            }
                        }
                    }
                } else if (cn == 1) {
                    const int tok0 = static_cast<int>(plan->hot_tok[c0]);
                    ar_gu_run_cn1<TG>(g_base, u_base, stride8, steps, lane, warp,
                                      xq + static_cast<size_t>(tok0) * xb, res[0]);
                } else if (cn == 2) {
                    const int tok0 = static_cast<int>(plan->hot_tok[c0 + 0]);
                    const int tok1 = static_cast<int>(plan->hot_tok[c0 + 1]);
                    const block_q8_1* x0 = xq + static_cast<size_t>(tok0) * xb;
                    const block_q8_1* x1 = xq + static_cast<size_t>(tok1) * xb;
                    auto run_half = [&](const uint8_t* base, int res_off) {
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll 1
                        for (int step = 0; step < steps; ++step) {
                            if constexpr (TG == arp::kTypeQ6K) {
                                const size_t po = static_cast<size_t>(step) * arl::kQ6PairBytes;
                                {
                                    const ArQ6XFrag xf0 = ar_load_q6_xfrag(x0 + (step * 2 + 0) * 8, lane);
                                    const ArQ6XFrag xf1 = ar_load_q6_xfrag(x1 + (step * 2 + 0) * 8, lane);
                                    auto do_b0 = [&](size_t ro, float& sa, float& sb) {
                                        const ArQ6W w = ar_load_q6_b0_aligned(base + ro + po, lane);
                                        sa = ar_q6_accum(sa, w, xf0);
                                        sb = ar_q6_accum(sb, w, xf1);
                                    };
                                    do_b0(0 * stride8, a0, b0);
                                    do_b0(1 * stride8, a1, b1);
                                    do_b0(2 * stride8, a2, b2);
                                    do_b0(3 * stride8, a3, b3);
                                }
                                {
                                    const ArQ6XFrag xf0 = ar_load_q6_xfrag(x0 + (step * 2 + 1) * 8, lane);
                                    const ArQ6XFrag xf1 = ar_load_q6_xfrag(x1 + (step * 2 + 1) * 8, lane);
                                    auto do_b1 = [&](size_t ro, float& sa, float& sb) {
                                        const ArQ6W w = ar_load_q6_b1_aligned(base + ro + po, lane);
                                        sa = ar_q6_accum(sa, w, xf0);
                                        sb = ar_q6_accum(sb, w, xf1);
                                    };
                                    do_b1(0 * stride8, a0, b0);
                                    do_b1(1 * stride8, a1, b1);
                                    do_b1(2 * stride8, a2, b2);
                                    do_b1(3 * stride8, a3, b3);
                                }
                            } else {
                                const ArQ45XFrag xf0 = ar_load_q45_xfrag(x0 + step * 16, lane);
                                const ArQ45XFrag xf1 = ar_load_q45_xfrag(x1 + step * 16, lane);
                                auto do_r = [&](size_t ro, float& sa, float& sb) {
                                    const ArQ45W w = ar_load_q45_aligned<TG>(base + ro, step, lane);
                                    sa += ar_q45_dot<TG>(w, xf0);
                                    sb += ar_q45_dot<TG>(w, xf1);
                                };
                                do_r(0 * stride8, a0, b0);
                                do_r(1 * stride8, a1, b1);
                                do_r(2 * stride8, a2, b2);
                                do_r(3 * stride8, a3, b3);
                            }
                        }
                        ar_warp_sum_8(a0, a1, a2, a3, b0, b1, b2, b3);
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
                    const int tok0 = static_cast<int>(plan->hot_tok[c0 + 0]);
                    const int tok1 = static_cast<int>(plan->hot_tok[c0 + 1]);
                    const int tok2 = static_cast<int>(plan->hot_tok[c0 + 2]);
                    const int tok3 = (cn == 4) ? static_cast<int>(plan->hot_tok[c0 + 3]) : 0;
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t* wg_row = g_base + static_cast<size_t>(k) * stride8;
                        const uint8_t* wu_row = u_base + static_cast<size_t>(k) * stride8;
                        float sg0 = 0.0f, sg1 = 0.0f, sg2 = 0.0f, sg3 = 0.0f;
                        float su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f;
#pragma unroll 1
                        for (int step = 0; step < steps; ++step) {
                            if constexpr (TG == arp::kTypeQ6K) {
                                const uint8_t* pg = wg_row + static_cast<size_t>(step) * arl::kQ6PairBytes;
                                const uint8_t* pu = wu_row + static_cast<size_t>(step) * arl::kQ6PairBytes;
                                auto apply_b = [&](const ArQ6W& wg, const ArQ6W& wu, int kbx) {
                                    const int xo = kbx * 8;
                                    {
                                        const ArQ6XFrag xf = ar_load_q6_xfrag(xq + static_cast<size_t>(tok0) * xb + xo, lane);
                                        sg0 = ar_q6_accum(sg0, wg, xf); su0 = ar_q6_accum(su0, wu, xf);
                                    }
                                    {
                                        const ArQ6XFrag xf = ar_load_q6_xfrag(xq + static_cast<size_t>(tok1) * xb + xo, lane);
                                        sg1 = ar_q6_accum(sg1, wg, xf); su1 = ar_q6_accum(su1, wu, xf);
                                    }
                                    {
                                        const ArQ6XFrag xf = ar_load_q6_xfrag(xq + static_cast<size_t>(tok2) * xb + xo, lane);
                                        sg2 = ar_q6_accum(sg2, wg, xf); su2 = ar_q6_accum(su2, wu, xf);
                                    }
                                    if (cn == 4) {
                                        const ArQ6XFrag xf = ar_load_q6_xfrag(xq + static_cast<size_t>(tok3) * xb + xo, lane);
                                        sg3 = ar_q6_accum(sg3, wg, xf); su3 = ar_q6_accum(su3, wu, xf);
                                    }
                                };
                                apply_b(ar_load_q6_b0_aligned(pg, lane), ar_load_q6_b0_aligned(pu, lane), step * 2 + 0);
                                apply_b(ar_load_q6_b1_aligned(pg, lane), ar_load_q6_b1_aligned(pu, lane), step * 2 + 1);
                            } else {
                                const ArQ45W wg = ar_load_q45_aligned<TG>(wg_row, step, lane);
                                const ArQ45W wu = ar_load_q45_aligned<TG>(wu_row, step, lane);
                                const int xo = step * 16;
                                {
                                    const ArQ45XFrag xf = ar_load_q45_xfrag(xq + static_cast<size_t>(tok0) * xb + xo, lane);
                                    sg0 += ar_q45_dot<TG>(wg, xf); su0 += ar_q45_dot<TG>(wu, xf);
                                }
                                {
                                    const ArQ45XFrag xf = ar_load_q45_xfrag(xq + static_cast<size_t>(tok1) * xb + xo, lane);
                                    sg1 += ar_q45_dot<TG>(wg, xf); su1 += ar_q45_dot<TG>(wu, xf);
                                }
                                {
                                    const ArQ45XFrag xf = ar_load_q45_xfrag(xq + static_cast<size_t>(tok2) * xb + xo, lane);
                                    sg2 += ar_q45_dot<TG>(wg, xf); su2 += ar_q45_dot<TG>(wu, xf);
                                }
                                if (cn == 4) {
                                    const ArQ45XFrag xf = ar_load_q45_xfrag(xq + static_cast<size_t>(tok3) * xb + xo, lane);
                                    sg3 += ar_q45_dot<TG>(wg, xf); su3 += ar_q45_dot<TG>(wu, xf);
                                }
                            }
                        }
                        ar_warp_sum_2(sg0, su0);
                        ar_warp_sum_2(sg1, su1);
                        ar_warp_sum_2(sg2, su2);
                        if (cn == 4) ar_warp_sum_2(sg3, su3);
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
                    const uint32_t t01 = static_cast<uint32_t>(plan->hot_tok[c0 + 0]) |
                                         (static_cast<uint32_t>(plan->hot_tok[c0 + 1]) << 16);
                    const uint32_t t23 = static_cast<uint32_t>(plan->hot_tok[c0 + 2]) |
                                         (static_cast<uint32_t>(plan->hot_tok[c0 + 3]) << 16);
                    const uint32_t t45 = static_cast<uint32_t>(plan->hot_tok[c0 + 4]) |
                                         ((cn > 5 ? static_cast<uint32_t>(plan->hot_tok[c0 + 5]) : 0u) << 16);
                    const uint32_t t67 = (cn > 6 ? static_cast<uint32_t>(plan->hot_tok[c0 + 6]) : 0u) |
                                         ((cn > 7 ? static_cast<uint32_t>(plan->hot_tok[c0 + 7]) : 0u) << 16);
                    for (int p = 0; p < 8; ++p) {
                        const int is_up = p & 1;
                        const int k = p >> 1;
                        const uint8_t* wrow = (is_up ? u_base : g_base) + static_cast<size_t>(k) * stride8;
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#pragma unroll 1
                        for (int step = 0; step < steps; ++step) {
                            if constexpr (TG == arp::kTypeQ6K) {
                                const uint8_t* pp = wrow + static_cast<size_t>(step) * arl::kQ6PairBytes;
                                auto apply_8 = [&](const ArQ6W& w, int kbx) {
                                    const int xo = kbx * 8;
                                    s0 = ar_q6_accum(s0, w, ar_load_q6_xfrag(xq + static_cast<size_t>(t01 & 0xFFFFu) * xb + xo, lane));
                                    s1 = ar_q6_accum(s1, w, ar_load_q6_xfrag(xq + static_cast<size_t>(t01 >> 16) * xb + xo, lane));
                                    s2 = ar_q6_accum(s2, w, ar_load_q6_xfrag(xq + static_cast<size_t>(t23 & 0xFFFFu) * xb + xo, lane));
                                    s3 = ar_q6_accum(s3, w, ar_load_q6_xfrag(xq + static_cast<size_t>(t23 >> 16) * xb + xo, lane));
                                    s4 = ar_q6_accum(s4, w, ar_load_q6_xfrag(xq + static_cast<size_t>(t45 & 0xFFFFu) * xb + xo, lane));
                                    if (cn > 5) s5 = ar_q6_accum(s5, w, ar_load_q6_xfrag(xq + static_cast<size_t>(t45 >> 16) * xb + xo, lane));
                                    if (cn > 6) s6 = ar_q6_accum(s6, w, ar_load_q6_xfrag(xq + static_cast<size_t>(t67 & 0xFFFFu) * xb + xo, lane));
                                    if (cn > 7) s7 = ar_q6_accum(s7, w, ar_load_q6_xfrag(xq + static_cast<size_t>(t67 >> 16) * xb + xo, lane));
                                };
                                apply_8(ar_load_q6_b0_aligned(pp, lane), step * 2 + 0);
                                apply_8(ar_load_q6_b1_aligned(pp, lane), step * 2 + 1);
                            } else {
                                const ArQ45W w = ar_load_q45_aligned<TG>(wrow, step, lane);
                                const int xo = step * 16;
                                s0 += ar_q45_dot<TG>(w, ar_load_q45_xfrag(xq + static_cast<size_t>(t01 & 0xFFFFu) * xb + xo, lane));
                                s1 += ar_q45_dot<TG>(w, ar_load_q45_xfrag(xq + static_cast<size_t>(t01 >> 16) * xb + xo, lane));
                                s2 += ar_q45_dot<TG>(w, ar_load_q45_xfrag(xq + static_cast<size_t>(t23 & 0xFFFFu) * xb + xo, lane));
                                s3 += ar_q45_dot<TG>(w, ar_load_q45_xfrag(xq + static_cast<size_t>(t23 >> 16) * xb + xo, lane));
                                s4 += ar_q45_dot<TG>(w, ar_load_q45_xfrag(xq + static_cast<size_t>(t45 & 0xFFFFu) * xb + xo, lane));
                                if (cn > 5) s5 += ar_q45_dot<TG>(w, ar_load_q45_xfrag(xq + static_cast<size_t>(t45 >> 16) * xb + xo, lane));
                                if (cn > 6) s6 += ar_q45_dot<TG>(w, ar_load_q45_xfrag(xq + static_cast<size_t>(t67 & 0xFFFFu) * xb + xo, lane));
                                if (cn > 7) s7 += ar_q45_dot<TG>(w, ar_load_q45_xfrag(xq + static_cast<size_t>(t67 >> 16) * xb + xo, lane));
                            }
                        }
                        ar_warp_sum_4(s0, s1, s2, s3);
                        s4 = warp_sum(s4);
                        if (cn > 5) s5 = warp_sum(s5);
                        if (cn > 6) s6 = warp_sum(s6);
                        if (cn > 7) s7 = warp_sum(s7);
                        if (lane == 0) {
                            const int ri = is_up * 32 + warp + 8 * k;
                            res[0][ri] = s0; res[1][ri] = s1; res[2][ri] = s2; res[3][ri] = s3;
                            res[4][ri] = s4;
                            if (cn > 5) res[5][ri] = s5;
                            if (cn > 6) res[6][ri] = s6;
                            if (cn > 7) res[7][ri] = s7;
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
                    block_q8_1* y = hq + static_cast<size_t>(c0 + warp) * hb + tx;
                    y->qs[lane] = q;
                    if (lane == 0) y->ds = strata::kernels::q8_1_ds(d, sum);
                }
            }
        }

        if (total_tasks <= grid_ctas) break;
        __syncthreads();
        if constexpr (kWorkSteal) {
            if (tid == 0) {
                s_next_task = grid_ctas + static_cast<int>(atomicAdd(&plan->gu_cursor, 1u));
            }
            __syncthreads();
            task = s_next_task;
        } else {
            task += grid_ctas;
        }
    }
#else
    (void) table_; (void) plan_; (void) up_off; (void) gu_row;
    (void) xq_; (void) hq_; (void) gate_scale_; (void) up_scale_;
    (void) limit; (void) n_embd; (void) n_ff; (void) trace;
#endif
}
