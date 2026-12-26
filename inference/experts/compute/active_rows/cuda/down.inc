// ---- Kernel 2: Persistent Active-Tile Down Projection + Tail-Shadow float4 Cold Zeroing ----

template <int TD, bool kSingleStep, bool kWorkSteal>
__global__ void __launch_bounds__(arp::kThreadsPerBlock)
active_rows_down_kernel(ArDispatchTable table_, arp::ActiveRowsPlan* plan_,
                        size_t down_off, size_t d_row, const block_q8_1* hq_, float* out_,
                        int n_ff, int n_embd, bool trace) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    pdl_trigger();
    pdl_wait();
    const void* const* STRATA_PDL_RESTRICT table = table_.slots;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;
    arp::ActiveRowsPlan* plan = plan_;

    const int n_hot_groups = plan->n_hot_groups;
    const int n_cold_slots = plan->n_cold_slots;
    const int tiles_x = (n_embd + arp::kDownTileRows - 1) / arp::kDownTileRows;
    const int total_hot_tasks = n_hot_groups * tiles_x;
    const int total_tasks = total_hot_tasks + n_cold_slots;

    const int tid = static_cast<int>(threadIdx.x);
    if (trace && blockIdx.x == 0 && tid == 0) {
        atomicAdd(&g_dev_counters.dn_active_tiles, static_cast<unsigned long long>(total_hot_tasks));
    }
    if (total_tasks <= 0) return;

    __shared__ int s_next_task;

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int steps = kSingleStep ? 1 : (n_ff >> 9);
    const int hb = kSingleStep ? 16 : (n_ff >> 5);
    const int grid_ctas = static_cast<int>(gridDim.x);
    const bool vec4_zero_ok =
        ((n_embd & 3) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    const int n_embd4 = n_embd >> 2;

    int task = static_cast<int>(blockIdx.x);
    while (task < total_tasks) {
        if (task >= total_hot_tasks) {
            // Tail-shadow coalesced zeroing: 1 CTA clears 1 full cold/invalid slot row.
            const int cidx = task - total_hot_tasks;
            const int dst = static_cast<int>(plan->cold_slot[cidx]);
            float* dst_row = out + static_cast<size_t>(dst) * n_embd;
            if (vec4_zero_ok) {
                float4* dst4 = reinterpret_cast<float4*>(dst_row);
                const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int col = tid; col < n_embd4; col += arp::kThreadsPerBlock) {
                    dst4[col] = z;
                }
            } else {
                for (int col = tid; col < n_embd; col += arp::kThreadsPerBlock) {
                    dst_row[col] = 0.0f;
                }
            }
        } else {
            const int g = task / tiles_x;
            const int tx = task - g * tiles_x;
            const int e0 = static_cast<int>(plan->hot_start[g]);
            const int e1 = static_cast<int>(plan->hot_start[g + 1]);
            const int expert = plan->hot_expert[g];
            const int row_base = tx * arp::kDownTileRows;
            const uint8_t* blob = static_cast<const uint8_t*>(table[expert]);

            if (e0 < e1 && row_base < n_embd && blob != nullptr &&
                !(table_.cpu_placeholder != nullptr && blob == table_.cpu_placeholder)) {
                const uint8_t* down_base = blob + down_off;
                const uintptr_t blob_addr = reinterpret_cast<uintptr_t>(blob);
                const bool fast_aligned = arl::blob_fast_aligned(blob_addr, TD);
                const bool half_aligned = arl::blob_half_aligned(blob_addr);

                if (!fast_aligned) {
                    for (int p = 0; p < 8; ++p) {
                        const int r = row_base + p * 8 + warp;
                        if (r >= n_embd) break;
                        const uint8_t* wrow = down_base + static_cast<size_t>(r) * d_row;
                        for (int i = e0; i < e1; ++i) {
                            const float v = ar_eval_row_unaligned<TD>(
                                wrow, steps, lane, hq + static_cast<size_t>(i) * hb, half_aligned);
                            if (lane == 0) {
                                const int dst = static_cast<int>(plan->hot_slot[i]);
                                out[static_cast<size_t>(dst) * n_embd + r] = v;
                            }
                        }
                    }
                } else if constexpr (kSingleStep) {
                    const int total_cn = e1 - e0;
                    if (total_cn == 1) {
                        const int dst = static_cast<int>(plan->hot_slot[e0]);
                        ar_down_single_cn1<TD>(down_base, d_row, row_base, n_embd, warp, lane,
                                               hq + static_cast<size_t>(e0) * hb,
                                               out + static_cast<size_t>(dst) * n_embd);
                    } else if (total_cn == 2) {
                        int r = row_base + warp;
                        if (r < n_embd) {
                            const int dst0 = static_cast<int>(plan->hot_slot[e0 + 0]);
                            const int dst1 = static_cast<int>(plan->hot_slot[e0 + 1]);
                            float* out0 = out + static_cast<size_t>(dst0) * n_embd;
                            float* out1 = out + static_cast<size_t>(dst1) * n_embd;
                            const block_q8_1* h0 = hq + static_cast<size_t>(e0 + 0) * hb;
                            const block_q8_1* h1 = hq + static_cast<size_t>(e0 + 1) * hb;
                            if constexpr (TD == arp::kTypeQ6K) {
                                const ArQ6XFrag xf0_b0 = ar_load_q6_xfrag(h0 + 0, lane);
                                const ArQ6XFrag xf0_b1 = ar_load_q6_xfrag(h0 + 8, lane);
                                const ArQ6XFrag xf1_b0 = ar_load_q6_xfrag(h1 + 0, lane);
                                const ArQ6XFrag xf1_b1 = ar_load_q6_xfrag(h1 + 8, lane);
                                const uint8_t* pp = down_base + static_cast<size_t>(r) * d_row;
                                ArQ6W wb0 = ar_load_q6_b0_aligned(pp, lane);
#pragma unroll
                                for (int p = 0; p < 8; ++p) {
                                    float v0 = 0.0f, v1 = 0.0f;
                                    v0 = ar_q6_accum(v0, wb0, xf0_b0);
                                    v1 = ar_q6_accum(v1, wb0, xf1_b0);
                                    const ArQ6W wb1 = ar_load_q6_b1_aligned(pp, lane);
                                    v0 = ar_q6_accum(v0, wb1, xf0_b1);
                                    v1 = ar_q6_accum(v1, wb1, xf1_b1);

                                    const int nr = r + 8;
                                    const bool next_valid = (p + 1 < 8) && (nr < n_embd);
                                    const uint8_t* npp = next_valid ? (down_base + static_cast<size_t>(nr) * d_row) : pp;
                                    if (next_valid) wb0 = ar_load_q6_b0_aligned(npp, lane);

                                    ar_warp_sum_2(v0, v1);
                                    if (lane == 0) {
                                        out0[r] = v0;
                                        out1[r] = v1;
                                    }
                                    if (!next_valid) break;
                                    r = nr;
                                    pp = npp;
                                }
                            } else {
                                const ArQ45XFrag xf0 = ar_load_q45_xfrag(h0, lane);
                                const ArQ45XFrag xf1 = ar_load_q45_xfrag(h1, lane);
                                ArQ45W cur = ar_load_q45_aligned<TD>(down_base + static_cast<size_t>(r) * d_row, 0, lane);
#pragma unroll
                                for (int p = 0; p < 8; ++p) {
                                    float v0 = 0.0f, v1 = 0.0f;
                                    v0 += ar_q45_dot<TD>(cur, xf0);
                                    v1 += ar_q45_dot<TD>(cur, xf1);
                                    const int nr = r + 8;
                                    const bool next_valid = (p + 1 < 8) && (nr < n_embd);
                                    if (next_valid) {
                                        cur = ar_load_q45_aligned<TD>(down_base + static_cast<size_t>(nr) * d_row, 0, lane);
                                    }
                                    ar_warp_sum_2(v0, v1);
                                    if (lane == 0) {
                                        out0[r] = v0;
                                        out1[r] = v1;
                                    }
                                    if (!next_valid) break;
                                    r = nr;
                                }
                            }
                        }
                    } else {
                        // Software-pipelined SingleStep path for total_cn >= 3 (arbitrary cn up to 128):
                        // Prefetches row p+1 weights across the final token-pair reduction & store of row p.
                        int r = row_base + warp;
                        if (r < n_embd) {
                            if constexpr (TD == arp::kTypeQ6K) {
                                const uint8_t* pp = down_base + static_cast<size_t>(r) * d_row;
                                ArQ6W wb0 = ar_load_q6_b0_aligned(pp, lane);
#pragma unroll 1
                                for (int p = 0; p < 8; ++p) {
                                    const ArQ6W wb1 = ar_load_q6_b1_aligned(pp, lane);
                                    const int nr = r + 8;
                                    const bool next_valid = (p + 1 < 8) && (nr < n_embd);
                                    const uint8_t* npp = next_valid ? (down_base + static_cast<size_t>(nr) * d_row) : pp;
                                    int j = 0;
                                    for (; j + 1 < total_cn; j += 2) {
                                        const block_q8_1* ha = hq + static_cast<size_t>(e0 + j + 0) * hb;
                                        const block_q8_1* hb_p = hq + static_cast<size_t>(e0 + j + 1) * hb;
                                        float v0 = 0.0f;
                                        v0 = ar_q6_accum(v0, wb0, ar_load_q6_xfrag(ha + 0, lane));
                                        v0 = ar_q6_accum(v0, wb1, ar_load_q6_xfrag(ha + 8, lane));
                                        float v1 = 0.0f;
                                        v1 = ar_q6_accum(v1, wb0, ar_load_q6_xfrag(hb_p + 0, lane));
                                        v1 = ar_q6_accum(v1, wb1, ar_load_q6_xfrag(hb_p + 8, lane));
                                        if (j + 2 >= total_cn && next_valid) {
                                            wb0 = ar_load_q6_b0_aligned(npp, lane);
                                        }
                                        ar_warp_sum_2(v0, v1);
                                        if (lane == 0) {
                                            const int dst0 = static_cast<int>(plan->hot_slot[e0 + j + 0]);
                                            const int dst1 = static_cast<int>(plan->hot_slot[e0 + j + 1]);
                                            out[static_cast<size_t>(dst0) * n_embd + r] = v0;
                                            out[static_cast<size_t>(dst1) * n_embd + r] = v1;
                                        }
                                    }
                                    if (j < total_cn) {
                                        const block_q8_1* ha = hq + static_cast<size_t>(e0 + j) * hb;
                                        float v0 = 0.0f;
                                        v0 = ar_q6_accum(v0, wb0, ar_load_q6_xfrag(ha + 0, lane));
                                        v0 = ar_q6_accum(v0, wb1, ar_load_q6_xfrag(ha + 8, lane));
                                        if (next_valid) wb0 = ar_load_q6_b0_aligned(npp, lane);
                                        v0 = warp_sum(v0);
                                        if (lane == 0) {
                                            const int dst0 = static_cast<int>(plan->hot_slot[e0 + j]);
                                            out[static_cast<size_t>(dst0) * n_embd + r] = v0;
                                        }
                                    }
                                    if (!next_valid) break;
                                    r = nr;
                                    pp = npp;
                                }
                            } else {
                                ArQ45W cur = ar_load_q45_aligned<TD>(down_base + static_cast<size_t>(r) * d_row, 0, lane);
#pragma unroll 1
                                for (int p = 0; p < 8; ++p) {
                                    const int nr = r + 8;
                                    const bool next_valid = (p + 1 < 8) && (nr < n_embd);
                                    int j = 0;
                                    for (; j + 1 < total_cn; j += 2) {
                                        const ArQ45XFrag xf0 = ar_load_q45_xfrag(hq + static_cast<size_t>(e0 + j + 0) * hb, lane);
                                        const ArQ45XFrag xf1 = ar_load_q45_xfrag(hq + static_cast<size_t>(e0 + j + 1) * hb, lane);
                                        float v0 = 0.0f, v1 = 0.0f;
                                        v0 += ar_q45_dot<TD>(cur, xf0);
                                        v1 += ar_q45_dot<TD>(cur, xf1);
                                        if (j + 2 >= total_cn && next_valid) {
                                            cur = ar_load_q45_aligned<TD>(down_base + static_cast<size_t>(nr) * d_row, 0, lane);
                                        }
                                        ar_warp_sum_2(v0, v1);
                                        if (lane == 0) {
                                            const int dst0 = static_cast<int>(plan->hot_slot[e0 + j + 0]);
                                            const int dst1 = static_cast<int>(plan->hot_slot[e0 + j + 1]);
                                            out[static_cast<size_t>(dst0) * n_embd + r] = v0;
                                            out[static_cast<size_t>(dst1) * n_embd + r] = v1;
                                        }
                                    }
                                    if (j < total_cn) {
                                        const ArQ45XFrag xf0 = ar_load_q45_xfrag(hq + static_cast<size_t>(e0 + j) * hb, lane);
                                        float v0 = 0.0f;
                                        v0 += ar_q45_dot<TD>(cur, xf0);
                                        if (next_valid) {
                                            cur = ar_load_q45_aligned<TD>(down_base + static_cast<size_t>(nr) * d_row, 0, lane);
                                        }
                                        v0 = warp_sum(v0);
                                        if (lane == 0) {
                                            const int dst0 = static_cast<int>(plan->hot_slot[e0 + j]);
                                            out[static_cast<size_t>(dst0) * n_embd + r] = v0;
                                        }
                                    }
                                    if (!next_valid) break;
                                    r = nr;
                                }
                            }
                        }
                    }
                } else {
                    // MultiStep DOWN (n_ff > 512, 0 B dynamic SMEM).
                    for (int c0 = e0; c0 < e1; c0 += arp::kMaxGuChunk) {
                        const int cn = min(arp::kMaxGuChunk, e1 - c0);
                        if (cn == 1) {
                            const int dst = static_cast<int>(plan->hot_slot[c0]);
                            ar_down_multi_cn1<TD>(down_base, d_row, row_base, n_embd, steps, warp, lane,
                                                  hq + static_cast<size_t>(c0) * hb,
                                                  out + static_cast<size_t>(dst) * n_embd);
                        } else if (cn == 2) {
                            const int dst0 = static_cast<int>(plan->hot_slot[c0 + 0]);
                            const int dst1 = static_cast<int>(plan->hot_slot[c0 + 1]);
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
                                    if constexpr (TD == arp::kTypeQ6K) {
                                        const size_t po = static_cast<size_t>(step) * arl::kQ6PairBytes;
                                        {
                                            const ArQ6XFrag xf0 = ar_load_q6_xfrag(h0 + (step * 2 + 0) * 8, lane);
                                            const ArQ6XFrag xf1 = ar_load_q6_xfrag(h1 + (step * 2 + 0) * 8, lane);
                                            auto do_b0 = [&](size_t ro, float& sa, float& sb) {
                                                const ArQ6W w = ar_load_q6_b0_aligned(w0 + ro + po, lane);
                                                sa = ar_q6_accum(sa, w, xf0); sb = ar_q6_accum(sb, w, xf1);
                                            };
                                            do_b0(0 * st8, a0, b0);
                                            if (ok1) do_b0(1 * st8, a1, b1);
                                            if (ok2) do_b0(2 * st8, a2, b2);
                                            if (ok3) do_b0(3 * st8, a3, b3);
                                        }
                                        {
                                            const ArQ6XFrag xf0 = ar_load_q6_xfrag(h0 + (step * 2 + 1) * 8, lane);
                                            const ArQ6XFrag xf1 = ar_load_q6_xfrag(h1 + (step * 2 + 1) * 8, lane);
                                            auto do_b1 = [&](size_t ro, float& sa, float& sb) {
                                                const ArQ6W w = ar_load_q6_b1_aligned(w0 + ro + po, lane);
                                                sa = ar_q6_accum(sa, w, xf0); sb = ar_q6_accum(sb, w, xf1);
                                            };
                                            do_b1(0 * st8, a0, b0);
                                            if (ok1) do_b1(1 * st8, a1, b1);
                                            if (ok2) do_b1(2 * st8, a2, b2);
                                            if (ok3) do_b1(3 * st8, a3, b3);
                                        }
                                    } else {
                                        const ArQ45XFrag xf0 = ar_load_q45_xfrag(h0 + step * 16, lane);
                                        const ArQ45XFrag xf1 = ar_load_q45_xfrag(h1 + step * 16, lane);
                                        auto do_r = [&](size_t ro, float& sa, float& sb) {
                                            const ArQ45W w = ar_load_q45_aligned<TD>(w0 + ro, step, lane);
                                            sa += ar_q45_dot<TD>(w, xf0); sb += ar_q45_dot<TD>(w, xf1);
                                        };
                                        do_r(0 * st8, a0, b0);
                                        if (ok1) do_r(1 * st8, a1, b1);
                                        if (ok2) do_r(2 * st8, a2, b2);
                                        if (ok3) do_r(3 * st8, a3, b3);
                                    }
                                }
                                ar_warp_sum_8(a0, a1, a2, a3, b0, b1, b2, b3);
                                if (lane == 0) {
                                    out0[r_base] = a0; out1[r_base] = b0;
                                    if (ok1) { out0[r_base + 8] = a1; out1[r_base + 8] = b1; }
                                    if (ok2) { out0[r_base + 16] = a2; out1[r_base + 16] = b2; }
                                    if (ok3) { out0[r_base + 24] = a3; out1[r_base + 24] = b3; }
                                }
                            }
                        } else {
                            for (int p = 0; p < 8; ++p) {
                                const int r = row_base + p * 8 + warp;
                                if (r >= n_embd) break;
                                const uint8_t* wrow = down_base + static_cast<size_t>(r) * d_row;
                                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                                float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#pragma unroll 1
                                for (int step = 0; step < steps; ++step) {
                                    if constexpr (TD == arp::kTypeQ6K) {
                                        const uint8_t* pp = wrow + static_cast<size_t>(step) * arl::kQ6PairBytes;
                                        auto apply_b = [&](const ArQ6W& w, int kbx) {
                                            const int xo = kbx * 8;
                                            s0 = ar_q6_accum(s0, w, ar_load_q6_xfrag(hq + static_cast<size_t>(c0 + 0) * hb + xo, lane));
                                            s1 = ar_q6_accum(s1, w, ar_load_q6_xfrag(hq + static_cast<size_t>(c0 + 1) * hb + xo, lane));
                                            s2 = ar_q6_accum(s2, w, ar_load_q6_xfrag(hq + static_cast<size_t>(c0 + 2) * hb + xo, lane));
                                            if (cn > 3) s3 = ar_q6_accum(s3, w, ar_load_q6_xfrag(hq + static_cast<size_t>(c0 + 3) * hb + xo, lane));
                                            if (cn > 4) s4 = ar_q6_accum(s4, w, ar_load_q6_xfrag(hq + static_cast<size_t>(c0 + 4) * hb + xo, lane));
                                            if (cn > 5) s5 = ar_q6_accum(s5, w, ar_load_q6_xfrag(hq + static_cast<size_t>(c0 + 5) * hb + xo, lane));
                                            if (cn > 6) s6 = ar_q6_accum(s6, w, ar_load_q6_xfrag(hq + static_cast<size_t>(c0 + 6) * hb + xo, lane));
                                            if (cn > 7) s7 = ar_q6_accum(s7, w, ar_load_q6_xfrag(hq + static_cast<size_t>(c0 + 7) * hb + xo, lane));
                                        };
                                        apply_b(ar_load_q6_b0_aligned(pp, lane), step * 2 + 0);
                                        apply_b(ar_load_q6_b1_aligned(pp, lane), step * 2 + 1);
                                    } else {
                                        const ArQ45W w = ar_load_q45_aligned<TD>(wrow, step, lane);
                                        const int xo = step * 16;
                                        s0 += ar_q45_dot<TD>(w, ar_load_q45_xfrag(hq + static_cast<size_t>(c0 + 0) * hb + xo, lane));
                                        s1 += ar_q45_dot<TD>(w, ar_load_q45_xfrag(hq + static_cast<size_t>(c0 + 1) * hb + xo, lane));
                                        s2 += ar_q45_dot<TD>(w, ar_load_q45_xfrag(hq + static_cast<size_t>(c0 + 2) * hb + xo, lane));
                                        if (cn > 3) s3 += ar_q45_dot<TD>(w, ar_load_q45_xfrag(hq + static_cast<size_t>(c0 + 3) * hb + xo, lane));
                                        if (cn > 4) s4 += ar_q45_dot<TD>(w, ar_load_q45_xfrag(hq + static_cast<size_t>(c0 + 4) * hb + xo, lane));
                                        if (cn > 5) s5 += ar_q45_dot<TD>(w, ar_load_q45_xfrag(hq + static_cast<size_t>(c0 + 5) * hb + xo, lane));
                                        if (cn > 6) s6 += ar_q45_dot<TD>(w, ar_load_q45_xfrag(hq + static_cast<size_t>(c0 + 6) * hb + xo, lane));
                                        if (cn > 7) s7 += ar_q45_dot<TD>(w, ar_load_q45_xfrag(hq + static_cast<size_t>(c0 + 7) * hb + xo, lane));
                                    }
                                }
                                ar_warp_sum_2(s0, s1);
                                s2 = warp_sum(s2);
                                if (cn > 3) s3 = warp_sum(s3);
                                if (cn > 4) s4 = warp_sum(s4);
                                if (cn > 5) s5 = warp_sum(s5);
                                if (cn > 6) s6 = warp_sum(s6);
                                if (cn > 7) s7 = warp_sum(s7);
                                if (lane == 0) {
                                    out[static_cast<size_t>(plan->hot_slot[c0 + 0]) * n_embd + r] = s0;
                                    out[static_cast<size_t>(plan->hot_slot[c0 + 1]) * n_embd + r] = s1;
                                    out[static_cast<size_t>(plan->hot_slot[c0 + 2]) * n_embd + r] = s2;
                                    if (cn > 3) out[static_cast<size_t>(plan->hot_slot[c0 + 3]) * n_embd + r] = s3;
                                    if (cn > 4) out[static_cast<size_t>(plan->hot_slot[c0 + 4]) * n_embd + r] = s4;
                                    if (cn > 5) out[static_cast<size_t>(plan->hot_slot[c0 + 5]) * n_embd + r] = s5;
                                    if (cn > 6) out[static_cast<size_t>(plan->hot_slot[c0 + 6]) * n_embd + r] = s6;
                                    if (cn > 7) out[static_cast<size_t>(plan->hot_slot[c0 + 7]) * n_embd + r] = s7;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (total_tasks <= grid_ctas) break;
        if constexpr (kWorkSteal) {
            __syncthreads();
            if (tid == 0) {
                s_next_task = grid_ctas + static_cast<int>(atomicAdd(&plan->dn_cursor, 1u));
            }
            __syncthreads();
            task = s_next_task;
        } else {
            task += grid_ctas;
        }
    }
#else
    (void) table_; (void) plan_; (void) down_off; (void) d_row;
    (void) hq_; (void) out_; (void) n_ff; (void) n_embd; (void) trace;
#endif
}
