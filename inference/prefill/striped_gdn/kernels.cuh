#pragma once

// Second-generation striped GDN prompt prefill orchestration.
//
// This header is intentionally included inside the anonymous namespace of
// engine/src/poly/qwen4_gdn_prompt.cu, after the baseline helpers/kernels and
// align256(), so that it can reuse the existing bit-exact striped recurrence
// kernel (`gdn_chunk_kernel` via `launch_chunk_dv`, plus baseline
// `pick_stripe`) without copying or changing its mbarrier/cp.async pipeline.
//
// Launch sequence (3 instead of 5):
//   1. striped_gdn_prepare_kernel  : baseline prepare + inline gate/beta
//                                    (same arithmetic, no gate/beta temp arrays)
//   2. existing gdn_chunk_kernel   : untouched DV=8/16/32/64 striped recurrence
//   3. striped_gdn_out_norm_hist_kernel : baseline output RMSNorm (same block
//                                    shape, lane/k/XOR order) plus the unique
//                                    per-channel conv-history update.
//
// The striped policy header is included at file scope by the patch; the
// namespace alias below refers to the global policy namespace.

namespace mt_striped_gdn = moe_turbo::prefill::striped_gdn;

// ---- 1. Prepare: baseline body verbatim, gates computed inline ----

template <int HV>
__global__ void __launch_bounds__(NTH, 2)
striped_gdn_prepare_kernel(const float* __restrict__ hist, const float* __restrict__ qkv, int qkv_stride,
                           const float* __restrict__ conv_w, const float* __restrict__ alpha_in,
                           const float* __restrict__ beta_in, int ab_stride, const float* __restrict__ dt,
                           const float* __restrict__ ssm_a, float eps, int T,
                           QkChunk* __restrict__ qk_out, Control* __restrict__ ctl_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int G = HV / HK;
    __shared__ PrepareShared<G> sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qh = blockIdx.x % HK, chunk = blockIdx.x / HK;
    const int start = chunk * CK, length = min(CK, T - start);

    const int col = tid & (S - 1), ch = (tid < S ? 0 : HK * S) + qh * S + col;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    auto input = [&](int t) { return t >= 0 ? qkv[(int64_t) t * qkv_stride + ch] : hist[ch * 3 + t + 3]; };
    float x0 = input(start - 3), x1 = input(start - 2), x2 = input(start - 1), v[CK];
#pragma unroll
    for (int r = 0; r < CK; ++r) {
        const float x = r < length ? qkv[(int64_t) (start + r) * qkv_stride + ch] : 0.0f;
        v[r] = r < length ? conv_silu_f32(x0, x1, x2, x, w) : 0.0f;
        x0 = x1;
        x1 = x2;
        x2 = x;
    }

#pragma unroll
    for (int r = 0; r < CK; ++r) {
        float sq = v[r] * v[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) sm.sumsq[warp][r] = sq;
    }
    __syncthreads();
    {
        const int w0 = tid < S ? 0 : 4;
        __nv_bfloat16* dst = tid < S ? sm.qk.q : sm.qk.k;
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            const float inv =
                rsqrtf(sm.sumsq[w0][r] + sm.sumsq[w0 + 1][r] + sm.sumsq[w0 + 2][r] + sm.sumsq[w0 + 3][r] + eps);
            dst[vector_index(r, col)] = __float2bfloat16_rn(v[r] * inv);
        }
    }
    if (tid < 32) {
#pragma unroll
        for (int j = 0; j < G; ++j) sm.control[j].pad[tid] = 0;
    }
    if (tid < CK * G) {
        const int j = tid / CK, i = tid % CK, head = qh + j * HK;
        const int live = min(32, CK * G - 32 * warp);
        const unsigned mask = live == 32 ? 0xffffffffu : (1u << live) - 1u;
        float g = 0.0f;
        if (i < length) {
            const int64_t in_off = (int64_t) (start + i) * ab_stride + head;
            const float a_val = alpha_in[in_off];
            const float b_val = beta_in[in_off];
            const float vg = a_val + dt[head];
            g = (vg > 20.0f ? vg : log1pf(__expf(vg))) * ssm_a[head];
            sm.beta[j][i] = 1.0f / (1.0f + __expf(-b_val));
        } else {
            sm.beta[j][i] = 0.0f;
        }
#pragma unroll
        for (int o = 1; o < CK; o <<= 1) {
            const float prev = __shfl_up_sync(mask, g, o, CK);
            if (i >= o) g += prev;
        }
        sm.prefix[j][i] = g;
        sm.control[j].prefix[i] = ex2_approx(g * kLog2E);
        const float last = __shfl_sync(mask, g, CK - 1, CK);
        sm.control[j].suffix[i] = ex2_approx((last - g) * kLog2E);
    }
    __syncthreads();

    if (tid < 64) {
        const __nv_bfloat16* a = tid < 32 ? sm.qk.k : sm.qk.q;
        float acc[2][4] = {};
#pragma unroll
        for (int off = 0; off < S; off += 16) {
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
                sm.gram[warp][r * CK + c] = acc[n][i];
            }
    }
    __syncthreads();

    for (int e = tid; e < G * CK * CK; e += NTH) {
        const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
        const float decay = r >= c ? ex2_approx((sm.prefix[j][r] - sm.prefix[j][c]) * kLog2E) : 0.0f;
        const float kk = r >= c ? sm.gram[0][r * CK + c] * decay : 0.0f;
        sm.lower[j][r * CK + c] = r > c ? sm.beta[j][r] * kk : 0.0f;
        sm.control[j].mqk[fragment_index(r, c)] = r >= c ? sm.gram[1][r * CK + c] * decay : 0.0f;
    }
    __syncthreads();

    if (warp < G) {
        const int c = lane & 15;
        const float* lower = sm.lower[warp];
        float* solve = sm.inv[warp];
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            float v_val = r == c ? 1.0f : 0.0f;
#pragma unroll
            for (int j = 0; j < r; ++j) v_val = fmaf(-lower[r * CK + j], solve[square_index(j, c)], v_val);
            if (lane < 16) solve[square_index(r, c)] = v_val;
            __syncwarp();
        }
    }
    __syncthreads();

    for (int e = tid; e < G * CK * CK; e += NTH) {
        const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
        sm.control[j].solve[fragment_index(r, c)] = sm.inv[j][square_index(r, c)] * sm.beta[j][c];
    }
    __syncthreads();

    const int chunks = (T + CK - 1) / CK;
    constexpr int CW = (int) (sizeof(Control) / 16);
    for (int e = tid; e < G * CW; e += NTH) {
        const int j = e / CW;
        reinterpret_cast<uint4*>(ctl_out + (int64_t) (qh + j * HK) * chunks + chunk)[e % CW] =
            reinterpret_cast<const uint4*>(&sm.control[j])[e % CW];
    }
    uint4* qd = reinterpret_cast<uint4*>(qk_out + (int64_t) qh * chunks + chunk);
    const uint4* qs4 = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
    for (int i = tid; i < (int) (sizeof(QkChunk) / 16); i += NTH) qd[i] = qs4[i];
#endif
}

// ---- 2. Output RMSNorm (baseline reduction verbatim) + unique history update ----

template <int HV, bool SIGMOID_GATE>
__global__ void __launch_bounds__(kNormWarps * 32)
striped_gdn_out_norm_hist_kernel(const float* __restrict__ z, int z_stride, const float* __restrict__ gamma,
                                 float eps, const __nv_bfloat16* __restrict__ y, float* __restrict__ out,
                                 float* __restrict__ hist, const float* __restrict__ qkv, int qkv_stride, int T) {
    constexpr int kNormHeads = (HV + kNormWarps - 1) / kNormWarps;
    const int64_t t = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < kNormHeads; ++i) {
        const int head = warp + i * kNormWarps;
        if (head >= HV) break;
        const size_t y_base = (size_t) t * HV * S + (size_t) head * S;
        const size_t z_base = (size_t) t * z_stride + (size_t) head * S;
        float oc[4], w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            oc[k] = __bfloat162float(y[y_base + lane + 32 * k]);
            float sp = oc[k] * oc[k];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
            w[k] = sp;
        }
        const float ss = w[0] + w[1] + w[2] + w[3];
        const float inv = rsqrtf(ss / (float) S + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = lane + 32 * k;
            const float zv = z[z_base + col];
            const float g = SIGMOID_GATE ? sigm_fast(zv) : (zv * sigm_fast(zv));
            out[y_base + col] = oc[k] * inv * gamma[col] * g;
        }
    }

    // Baseline gdn_conv_hist_kernel, with each channel `c` owned by exactly one
    // thread of the flattened grid (no concurrent writer for any channel).
    // This kernel runs after prepare and gdn_chunk_kernel on the same stream,
    // so all prior history reads have completed; for T < 3 each owner loads
    // all three old values before storing any of them.
    constexpr int C = conv_channels<HV>();
    const int64_t total = (int64_t) gridDim.x * blockDim.x;
    for (int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; c < C; c += total) {
        float v[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int64_t tt = (int64_t) T - 3 + k;
            v[k] = tt >= 0 ? qkv[tt * qkv_stride + c] : hist[c * 3 + (int) (tt + 3)];
        }
        hist[c * 3 + 0] = v[0];
        hist[c * 3 + 1] = v[1];
        hist[c * 3 + 2] = v[2];
    }
}

// ---- 3. Orchestration: reuse baseline striped chunk kernel untouched ----

template <int HV>
bool striped_gdn_run_prefill(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                             const float* alpha_in, const float* beta_in, int ab_stride,
                             const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                             float* state, const float* o_norm, float* out, void* work, size_t work_bytes,
                             int rows, float eps, bool sigmoid_gate, int dev, cudaStream_t s) {
    if (!mt_striped_gdn::prefill_requested()) return false;
    if (mt_striped_gdn::legacy_enabled()) {
        mt_striped_gdn::note_fallback(mt_striped_gdn::Fallback::LegacyConflict);
        return false;
    }
    if (rows <= 0) {
        mt_striped_gdn::note_fallback(mt_striped_gdn::Fallback::Rows);
        return false;
    }
    if (dev < 0 || dev >= mt_striped_gdn::kMaxDevices) {
        mt_striped_gdn::note_fallback(mt_striped_gdn::Fallback::Device);
        return false;
    }

    const mt_striped_gdn::WorkLayout layout = mt_striped_gdn::layout_work(work, work_bytes, rows, HV);
    if (!layout.ok) {
        mt_striped_gdn::note_fallback(mt_striped_gdn::Fallback::Workspace);
        return false;
    }

    const int chunks = (rows + CK - 1) / CK;
    uint8_t* wbase = static_cast<uint8_t*>(work) + layout.pad;
    QkChunk* qk = reinterpret_cast<QkChunk*>(wbase);
    Control* ctl = reinterpret_cast<Control*>(wbase + layout.qk_bytes);
    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(wbase + layout.qk_bytes + layout.ctl_bytes);

    static std::atomic<int> sms_cache[mt_striped_gdn::kMaxDevices];
    int sms = sms_cache[dev].load(std::memory_order_relaxed);
    if (sms == 0) {
        int queried = 0;
        if (cudaDeviceGetAttribute(&queried, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            cudaGetLastError();
            queried = 0;
        }
        sms = queried > 0 ? queried : 32;
        sms_cache[dev].store(sms, std::memory_order_relaxed);
    }

    // Launch 1: fused gates + baseline prepare body (history is read-only here).
    striped_gdn_prepare_kernel<HV><<<(unsigned) (HK * chunks), NTH, 0, s>>>(
        hist, qkv_in, qkv_stride, conv_w, alpha_in, beta_in, ab_stride, dt, ssm_a, eps, rows, qk, ctl);

    // Launch 2: baseline striped recurrence kernel, selected by its own
    // occupancy/head heuristic (DV = 8/16/32/64). No state/history ordering is
    // changed; history is only read here.
    const int dv = pick_stripe(HV, sms);
    int used_dv = dv;
    bool ok = false;
    if (dv == 8) ok = launch_chunk_dv<HV, 8>(state, hist, qkv_in, qkv_stride, conv_w, qk, ctl, y, rows, dev, s);
    else if (dv == 16) ok = launch_chunk_dv<HV, 16>(state, hist, qkv_in, qkv_stride, conv_w, qk, ctl, y, rows, dev, s);
    else if (dv == 32) ok = launch_chunk_dv<HV, 32>(state, hist, qkv_in, qkv_stride, conv_w, qk, ctl, y, rows, dev, s);
    else ok = launch_chunk_dv<HV, 64>(state, hist, qkv_in, qkv_stride, conv_w, qk, ctl, y, rows, dev, s);
    if (!ok) {
        // Same fallback as the baseline path; only workspace scratch has been
        // touched by launch 1, so returning false lets the original path rerun
        // safely if this fallback also cannot launch.
        used_dv = 16;
        ok = launch_chunk_dv<HV, 16>(state, hist, qkv_in, qkv_stride, conv_w, qk, ctl, y, rows, dev, s);
        if (!ok) {
            mt_striped_gdn::note_fallback(mt_striped_gdn::Fallback::ChunkLaunch);
            return false;
        }
    }

    // Launch 3: completed-output load precedes all history writes, which are
    // uniquely owned per channel across this grid.
    if (sigmoid_gate) {
        striped_gdn_out_norm_hist_kernel<HV, true><<<(unsigned) rows, kNormWarps * 32, 0, s>>>(
            z_in, z_stride, o_norm, eps, y, out, hist, qkv_in, qkv_stride, rows);
    } else {
        striped_gdn_out_norm_hist_kernel<HV, false><<<(unsigned) rows, kNormWarps * 32, 0, s>>>(
            z_in, z_stride, o_norm, eps, y, out, hist, qkv_in, qkv_stride, rows);
    }
    checked_launch("q4_gdn_prompt_fused");
    mt_striped_gdn::note_fused_launched(rows, HV, used_dv, mt_striped_gdn::kStripedLaunches, chunks);
    return true;
}
