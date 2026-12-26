// Standalone CUDA device verification for MOE_TURBO_Q4_TILES=1 (NVCC / LANGUAGES CUDA).
// 1. Directly validates GPU warp-cooperative Q4_K / Q5_K / Q6_K loaders (layout.hpp + __ldcg +
//    __shfl_sync + __funnelshift_r) lane-by-lane against scalar baseline loads on device.
// 2. Validates the in-kernel misaligned-blob safety path (+2 byte offset in table[e]).
// 3. Exercises end-to-end poly_moe_fused_run + moe_sum + CUDA Graph replay with strict hit checks.
#include "fixture.hpp"
#include "moe_grouped.hpp"
#include "moe_turbo_q4_tiles_layout.hpp"
#include "moe_turbo_q4_tiles_policy.hpp"
#include "strata/poly/kernels.hpp"

#define GGML_COMMON_DECL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace moe::check;
namespace poly = strata::poly;
namespace q4t = moe_turbo::tiles;
namespace q4l = moe_turbo::tiles::layout;

__device__ __forceinline__ int ref_get_int_b2(const void* x, int i32) {
    const uint16_t* x16 = static_cast<const uint16_t*>(x);
    int x32 = static_cast<int>(x16[2 * i32 + 0]);
    x32 |= static_cast<int>(x16[2 * i32 + 1]) << 16;
    return x32;
}

__device__ __forceinline__ void ref_k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

__global__ void verify_q4k_loader_kernel(const uint8_t* __restrict__ w, int n_pairs, uint32_t* __restrict__ errors) {
    const int pair = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (pair >= n_pairs || lane >= 32) return;

    const int kbx = (pair << 1) + (lane >> 4);
    const int t16 = lane & 15;
    const int g4 = t16 >> 2;
    const int l4 = t16 & 3;
    const int bq8_offset = g4 << 1;

    const block_q4_K* b = reinterpret_cast<const block_q4_K*>(w) + kbx;
    const uint8_t* q4 = b->qs + 16 * bq8_offset + 4 * l4;
    const int ref_v0 = ref_get_int_b2(q4, 0);
    const int ref_v1 = ref_get_int_b2(q4, 4);
    uint16_t ref_aux[2];
    ref_k_scale_min(b->scales, bq8_offset, ref_aux);
    const uint32_t ref_dm = *reinterpret_cast<const uint32_t*>(&b->dm);

    const uint8_t* bp = reinterpret_cast<const uint8_t*>(b);
    const uint32_t h_lane = __ldcg(reinterpret_cast<const uint32_t*>(bp) + l4);
    const uint2 qp = __ldcg(reinterpret_cast<const uint2*>(bp + 16) + q4l::q45k_qs_vec2_index(g4, l4));
    const uint32_t dm_u32 = __shfl_sync(0xffffffffu, h_lane, 0, 4);
    const uint32_t h1 = __shfl_sync(0xffffffffu, h_lane, 1, 4);
    const uint32_t h2 = __shfl_sync(0xffffffffu, h_lane, 2, 4);
    const uint32_t h3 = __shfl_sync(0xffffffffu, h_lane, 3, 4);
    const q4l::ScaleMinPair sm = q4l::k_scale_min_from_words(h1, h2, h3, g4);
    const uint32_t send = (l4 & 1) ? qp.x : qp.y;
    const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 1);
    const int tile_v0 = static_cast<int>((l4 & 1) ? recv : qp.x);
    const int tile_v1 = static_cast<int>((l4 & 1) ? qp.y : recv);

    if (tile_v0 != ref_v0 || tile_v1 != ref_v1 || sm.aux0 != ref_aux[0] || sm.aux1 != ref_aux[1] || dm_u32 != ref_dm) {
        atomicAdd(errors, 1u);
    }
}

__global__ void verify_q5k_loader_kernel(const uint8_t* __restrict__ w, int n_pairs, uint32_t* __restrict__ errors) {
    const int pair = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (pair >= n_pairs || lane >= 32) return;

    const int kbx = (pair << 1) + (lane >> 4);
    const int t16 = lane & 15;
    const int g4 = t16 >> 2;
    const int l4 = t16 & 3;
    const int bq8_offset = g4 << 1;

    const block_q5_K* b = reinterpret_cast<const block_q5_K*>(w) + kbx;
    const uint8_t* ql = b->qs + 16 * bq8_offset + 4 * l4;
    const uint8_t* qh = b->qh + 4 * l4;
    const int ref_vl0 = ref_get_int_b2(ql, 0);
    const int ref_vl1 = ref_get_int_b2(ql, 4);
    const int ref_vh0 = ref_get_int_b2(qh, 0) >> bq8_offset;
    const int ref_vh1 = ref_get_int_b2(qh, 4) >> bq8_offset;
    uint16_t ref_aux[2];
    ref_k_scale_min(b->scales, bq8_offset, ref_aux);
    const uint32_t ref_dm = *reinterpret_cast<const uint32_t*>(&b->dm);

    const uint8_t* bp = reinterpret_cast<const uint8_t*>(b);
    const uint32_t h_lane = __ldcg(reinterpret_cast<const uint32_t*>(bp) + l4);
    const uint2 qhp = __ldcg(reinterpret_cast<const uint2*>(bp + 16) + q4l::q5k_qh_vec2_index(l4));
    const uint2 qp = __ldcg(reinterpret_cast<const uint2*>(bp + 48) + q4l::q45k_qs_vec2_index(g4, l4));
    const uint32_t dm_u32 = __shfl_sync(0xffffffffu, h_lane, 0, 4);
    const uint32_t h1 = __shfl_sync(0xffffffffu, h_lane, 1, 4);
    const uint32_t h2 = __shfl_sync(0xffffffffu, h_lane, 2, 4);
    const uint32_t h3 = __shfl_sync(0xffffffffu, h_lane, 3, 4);
    const q4l::ScaleMinPair sm = q4l::k_scale_min_from_words(h1, h2, h3, g4);
    const uint32_t send = (l4 & 1) ? qp.x : qp.y;
    const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 1);
    const uint32_t hsend = (l4 & 1) ? qhp.x : qhp.y;
    const uint32_t hrecv = __shfl_xor_sync(0xffffffffu, hsend, 1);
    const int tile_vl0 = static_cast<int>((l4 & 1) ? recv : qp.x);
    const int tile_vl1 = static_cast<int>((l4 & 1) ? qp.y : recv);
    const int tile_vh0 = static_cast<int>((l4 & 1) ? hrecv : qhp.x) >> bq8_offset;
    const int tile_vh1 = static_cast<int>((l4 & 1) ? qhp.y : hrecv) >> bq8_offset;

    if (tile_vl0 != ref_vl0 || tile_vl1 != ref_vl1 || tile_vh0 != ref_vh0 || tile_vh1 != ref_vh1 ||
        sm.aux0 != ref_aux[0] || sm.aux1 != ref_aux[1] || dm_u32 != ref_dm) {
        atomicAdd(errors, 1u);
    }
}

__global__ void verify_q6k_loader_kernel(const uint8_t* __restrict__ w, int n_pairs, uint32_t* __restrict__ errors) {
    const int pair = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (pair >= n_pairs || lane >= 32) return;

    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(pair) * 420u);
    const uint32_t w0 = __ldcg(p32 + lane);
    const uint32_t w1 = __ldcg(p32 + 32 + lane);
    const uint32_t w2 = __ldcg(p32 + 64 + lane);
    const uint32_t w3 = (lane < 9) ? __ldcg(p32 + 96 + lane) : 0u;

    const int qh_idx = q4l::q6k_qh_word_index(lane);
    const int vh_shift = q4l::q6k_vh_shift(lane);
    const int byte_pos = q4l::q6k_scale_byte_pos(lane);

    // Block 0 check
    {
        const block_q6_K* b0 = reinterpret_cast<const block_q6_K*>(w) + (pair * 2 + 0);
        const int scale_offset = 8 * (lane / 16) + (lane % 16) / 4;
        const int ref_vl = ref_get_int_b2(b0->ql, lane);
        const int ref_vh = ref_get_int_b2(b0->qh, qh_idx) >> vh_shift;
        const int ref_sc0 = b0->scales[scale_offset + 0];
        const int ref_sc1 = b0->scales[scale_offset + 4];
        const uint16_t ref_d = __half_as_ushort(b0->d);

        const int tile_vl = static_cast<int>(w0);
        const int tile_vh = static_cast<int>(__shfl_sync(0xffffffffu, w1, qh_idx)) >> vh_shift;
        const int sc_base = 16 + 2 * (lane >> 4);
        const int tile_sc0 = q4l::q6k_extract_s8(__shfl_sync(0xffffffffu, w1, sc_base), byte_pos);
        const int tile_sc1 = q4l::q6k_extract_s8(__shfl_sync(0xffffffffu, w1, sc_base + 1), byte_pos);
        const uint16_t tile_d = static_cast<uint16_t>(__shfl_sync(0xffffffffu, w1, 20) & 0xFFFFu);
        if (tile_vl != ref_vl || tile_vh != ref_vh || tile_sc0 != ref_sc0 || tile_sc1 != ref_sc1 || tile_d != ref_d) {
            atomicAdd(errors, 1u);
        }
    }

    // Block 1 check
    {
        const block_q6_K* b1 = reinterpret_cast<const block_q6_K*>(w) + (pair * 2 + 1);
        const int scale_offset = 8 * (lane / 16) + (lane % 16) / 4;
        const int ref_vl = ref_get_int_b2(b1->ql, lane);
        const int ref_vh = ref_get_int_b2(b1->qh, qh_idx) >> vh_shift;
        const int ref_sc0 = b1->scales[scale_offset + 0];
        const int ref_sc1 = b1->scales[scale_offset + 4];
        const uint16_t ref_d = __half_as_ushort(b1->d);

        const uint32_t ql1_lo_a = __shfl_sync(0xffffffffu, w1, q4l::q6k_b1_ql_w1_lane(lane));
        const uint32_t ql1_lo_b = __shfl_sync(0xffffffffu, w2, q4l::q6k_b1_ql_w2_lane(lane));
        const uint32_t ql1_lo = (lane < 12) ? ql1_lo_a : ql1_lo_b;
        const uint32_t ql1_w84 = __shfl_sync(0xffffffffu, w2, 20);
        const uint32_t ql1_down = __shfl_down_sync(0xffffffffu, ql1_lo, 1);
        const uint32_t ql1_hi = (lane == 31) ? ql1_w84 : ql1_down;
        const int tile_vl = static_cast<int>(q4l::shift_right_16(ql1_lo, ql1_hi));

        const uint32_t qh_w2_lo = __shfl_sync(0xffffffffu, w2, q4l::q6k_b1_qh_w2_lo_lane(qh_idx));
        const uint32_t qh_w3_lo = __shfl_sync(0xffffffffu, w3, q4l::q6k_b1_qh_w3_lo_lane(qh_idx));
        const uint32_t qh_lo = (qh_idx < 12) ? qh_w2_lo : qh_w3_lo;
        const uint32_t qh_w2_hi = __shfl_sync(0xffffffffu, w2, q4l::q6k_b1_qh_w2_hi_lane(qh_idx));
        const uint32_t qh_w3_hi = __shfl_sync(0xffffffffu, w3, q4l::q6k_b1_qh_w3_hi_lane(qh_idx));
        const uint32_t qh_hi = (qh_idx < 11) ? qh_w2_hi : qh_w3_hi;
        const int tile_vh = static_cast<int>(q4l::shift_right_16(qh_lo, qh_hi)) >> vh_shift;

        const int s_base = 4 + 2 * (lane >> 4);
        const uint32_t s_a = __shfl_sync(0xffffffffu, w3, s_base);
        const uint32_t s_b = __shfl_sync(0xffffffffu, w3, s_base + 1);
        const uint32_t s_c = __shfl_sync(0xffffffffu, w3, s_base + 2);
        const int tile_sc0 = q4l::q6k_extract_s8(q4l::shift_right_16(s_a, s_b), byte_pos);
        const int tile_sc1 = q4l::q6k_extract_s8(q4l::shift_right_16(s_b, s_c), byte_pos);
        const uint16_t tile_d = static_cast<uint16_t>(__shfl_sync(0xffffffffu, w3, 8) >> 16);

        if (tile_vl != ref_vl || tile_vh != ref_vh || tile_sc0 != ref_sc0 || tile_sc1 != ref_sc1 || tile_d != ref_d) {
            atomicAdd(errors, 1u);
        }
    }
}

void test_device_loaders(std::mt19937& rng, const Stream& stream) {
    constexpr int kPairs = 256;
    std::uniform_int_distribution<int> bdist(0, 255);
    Device<uint32_t> d_err(1);

    auto run_one = [&](const char* name, size_t pair_bytes, auto launch) {
        std::printf("device loader: %s\n", name);
        std::vector<uint8_t> h(static_cast<size_t>(kPairs) * pair_bytes);
        for (uint8_t& c : h) c = static_cast<uint8_t>(bdist(rng));
        Device<uint8_t> d_w(h.size());
        d_w.put(h.data(), h.size());
        check(cudaMemsetAsync(d_err.ptr, 0, sizeof(uint32_t), stream.value));
        launch(d_w.ptr, kPairs, d_err.ptr);
        check(cudaGetLastError());
        stream.sync();
        if (d_err.get(1)[0] != 0u) {
            throw std::runtime_error(std::string("device loader parity mismatch: ") + name);
        }
    };

    run_one("Q4_K", 2u * sizeof(block_q4_K), [&](const uint8_t* p, int n, uint32_t* e) {
        verify_q4k_loader_kernel<<<n, 32, 0, stream.value>>>(p, n, e);
    });
    run_one("Q5_K", 2u * sizeof(block_q5_K), [&](const uint8_t* p, int n, uint32_t* e) {
        verify_q5k_loader_kernel<<<n, 32, 0, stream.value>>>(p, n, e);
    });
    run_one("Q6_K", 2u * sizeof(block_q6_K), [&](const uint8_t* p, int n, uint32_t* e) {
        verify_q6k_loader_kernel<<<n, 32, 0, stream.value>>>(p, n, e);
    });
}

void fill_valid_scales(std::vector<uint8_t>& buf, int type, std::mt19937& rng) {
    const size_t blk = (type == 12) ? sizeof(block_q4_K) : (type == 13 ? sizeof(block_q5_K) : sizeof(block_q6_K));
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> sdist(-6e-3f, 6e-3f);
    for (uint8_t& c : buf) c = static_cast<uint8_t>(bdist(rng));
    for (size_t off = 0; off < buf.size(); off += blk) {
        const __half h0 = __float2half(sdist(rng));
        const __half h1 = __float2half(sdist(rng));
        if (type == 14) {
            std::memcpy(buf.data() + off + 208, &h0, 2);
        } else {
            std::memcpy(buf.data() + off + 0, &h0, 2);
            std::memcpy(buf.data() + off + 2, &h1, 2);
        }
    }
}

void test_end_to_end_and_misaligned_blob(int gu_type, int d_type, bool misalign_blob,
                                         bool use_env_path, int sm_major, std::mt19937& rng) {
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 256, n_tok = 8;
    const int rr = n_tok * n_used;
    const size_t gu_blk = (gu_type == 12) ? sizeof(block_q4_K) : (gu_type == 13 ? sizeof(block_q5_K) : sizeof(block_q6_K));
    const size_t dn_blk = (d_type == 12) ? sizeof(block_q4_K) : (d_type == 13 ? sizeof(block_q5_K) : sizeof(block_q6_K));
    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * gu_blk;
    const size_t dn_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * dn_blk;
    const size_t total = 2u * gu_bytes + dn_bytes;
    const size_t lead_pad = misalign_blob ? 2u : 0u;
    std::printf("graph gu=%d down=%d leading_bytes=%zu\n", gu_type, d_type, lead_pad);

    Stream stream;
    Inputs x(n_embd, n_tok, rng, stream);
    std::vector<uint8_t> wg(gu_bytes), wu(gu_bytes), wd(dn_bytes);
    fill_valid_scales(wg, gu_type, rng);
    fill_valid_scales(wu, gu_type, rng);
    fill_valid_scales(wd, d_type, rng);
    std::vector<uint8_t> blob(lead_pad + total, 0);
    std::memcpy(blob.data() + lead_pad, wg.data(), gu_bytes);
    std::memcpy(blob.data() + lead_pad + gu_bytes, wu.data(), gu_bytes);
    std::memcpy(blob.data() + lead_pad + 2u * gu_bytes, wd.data(), dn_bytes);

    Device<uint8_t> d_hot(blob.size());
    Device<uint8_t> d_aligned(total);
    Device<uint8_t> d_zero(total);
    d_hot.put(blob.data(), blob.size());
    d_aligned.put(blob.data() + lead_pad, total);
    check(cudaMemsetAsync(d_zero.ptr, 0, total, stream.value));
    const uint8_t* hot_ptr = d_hot.ptr + lead_pad;

    std::vector<int32_t> h_ids(static_cast<size_t>(rr));
    for (int t = 0; t < n_tok; ++t) {
        for (int u = 0; u < n_used; ++u) {
            h_ids[static_cast<size_t>(t * n_used + u)] = (u < 2) ? u : (2 + ((t * 11 + u * 19) % (n_expert - 2)));
        }
    }
    Device<int32_t> d_ids(h_ids.size());
    d_ids.put(h_ids.data(), h_ids.size());

    const auto h_wts = random_values(static_cast<size_t>(rr), rng);
    const auto h_res = random_values(static_cast<size_t>(n_tok) * n_embd, rng);
    Device<float> d_wts(h_wts.size());
    d_wts.put(h_wts.data(), h_wts.size());

    Device<const void*> d_table(static_cast<size_t>(n_expert));
    Device<uint8_t> d_hq(strata::kernels::native_q8_1_bytes(n_ff, 1) * static_cast<size_t>(rr));
    Device<uint8_t> d_grp(poly::kPolyMoeGroupBytes);
    Device<float> d_out_ref(static_cast<size_t>(rr) * n_embd);
    Device<float> d_out_got(static_cast<size_t>(rr) * n_embd);
    Device<float> d_sum_ref(static_cast<size_t>(n_tok) * n_embd);
    Device<float> d_sum_got(static_cast<size_t>(n_tok) * n_embd);

    poly::PolyMoeFusedArgs a{};
    a.table = d_table.ptr;
    a.ids = d_ids.ptr;
    a.up_off = gu_bytes;
    a.down_off = 2u * gu_bytes;
    a.xq = x.quantized.ptr;
    a.hq = d_hq.ptr;
    a.out = d_out_got.ptr;
    a.grp_buf = d_grp.ptr;
    a.grp_bytes = poly::kPolyMoeGroupBytes;
    a.clamp_limit = std::numeric_limits<float>::infinity();
    a.n_tok = n_tok;
    a.n_used = n_used;
    a.n_embd = n_embd;
    a.n_ff = n_ff;
    a.cpu_placeholder = d_zero.ptr;

    q4t::set_override(use_env_path ? -1 : 1);
    q4t::reset_stats();
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    if (!poly::poly_moe_fused_run(gu_type, d_type, a, stream.value)) {
        throw std::runtime_error("tiles_check.cu: graph capture poly_moe_fused_run failed");
    }
    poly::moe_sum(d_out_got.ptr, d_wts.ptr, d_sum_got.ptr, n_embd, n_used, n_tok, stream.value);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));

    const q4t::Stats st = q4t::snapshot_stats();
    const uint64_t expected = q4t::arch_eligible(sm_major) ? 1u : 0u;
    if (st.gu_launches != expected || st.down_launches != expected) {
        throw std::runtime_error("tiles_check.cu: tiled kernel was not captured (silent fallback)");
    }

    for (int mode : {0, 1, 2}) {
        std::vector<const void*> h_tbl(static_cast<size_t>(n_expert));
        for (int e = 0; e < n_expert; ++e) {
            if (mode == 0) h_tbl[static_cast<size_t>(e)] = hot_ptr;
            else if (mode == 1) h_tbl[static_cast<size_t>(e)] = (e % 3 != 0) ? hot_ptr : d_zero.ptr;
            else h_tbl[static_cast<size_t>(e)] = d_zero.ptr;
        }
        d_table.put(h_tbl.data(), h_tbl.size());

        check(cudaMemsetAsync(d_hq.ptr, 0xff, d_hq.capacity, stream.value));
        check(cudaMemsetAsync(d_out_got.ptr, 0xff, d_out_got.capacity * sizeof(float), stream.value));
        d_sum_got.put(h_res.data(), h_res.size());
        check(cudaGraphLaunch(exec, stream.value));
        stream.sync();
        const auto got_out = d_out_got.get(d_out_got.capacity);
        const auto got_sum = d_sum_got.get(d_sum_got.capacity);

        q4t::set_override(0);
        // The reference reads a naturally aligned half2. Only the candidate
        // must handle a blob starting two bytes after an aligned boundary.
        for (auto& slot : h_tbl) {
            if (slot == hot_ptr) slot = d_aligned.ptr;
        }
        d_table.put(h_tbl.data(), h_tbl.size());
        poly::PolyMoeFusedArgs a_ref = a;
        a_ref.out = d_out_ref.ptr;
        check(cudaMemsetAsync(d_hq.ptr, 0xff, d_hq.capacity, stream.value));
        check(cudaMemsetAsync(d_out_ref.ptr, 0xff, d_out_ref.capacity * sizeof(float), stream.value));
        d_sum_ref.put(h_res.data(), h_res.size());
        if (!poly::poly_moe_fused_run(gu_type, d_type, a_ref, stream.value)) {
            throw std::runtime_error("tiles_check.cu: baseline run failed");
        }
        poly::moe_sum(d_out_ref.ptr, d_wts.ptr, d_sum_ref.ptr, n_embd, n_used, n_tok, stream.value);
        stream.sync();
        const auto ref_out = d_out_ref.get(d_out_ref.capacity);
        const auto ref_sum = d_sum_ref.get(d_sum_ref.capacity);

        if (std::memcmp(ref_out.data(), got_out.data(), ref_out.size() * sizeof(float)) != 0 ||
            std::memcmp(ref_sum.data(), got_sum.data(), ref_sum.size() * sizeof(float)) != 0) {
            throw std::runtime_error("tiles_check.cu: bitwise mismatch on replay mode " + std::to_string(mode));
        }
    }

    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    q4t::set_override(-1);
}

}  // namespace

int main() try {
    int dev = 0;
    check(cudaGetDevice(&dev));
    int major = 0, minor = 0;
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    const bool env_on = q4t::enabled();
    std::printf("tiles_check.cu: device=%d sm=%d.%d MOE_TURBO_Q4_TILES=%d\n", dev, major, minor, env_on ? 1 : 0);

    std::mt19937 rng(0xC0DA711Eu);
    Stream stream;
    test_device_loaders(rng, stream);

    test_end_to_end_and_misaligned_blob(12, 14, false, env_on, major, rng);
    test_end_to_end_and_misaligned_blob(13, 13, false, env_on, major, rng);
    test_end_to_end_and_misaligned_blob(12, 12, false, env_on, major, rng);
    test_end_to_end_and_misaligned_blob(12, 14, true,  env_on, major, rng);
    test_end_to_end_and_misaligned_blob(13, 13, true,  env_on, major, rng);

    std::puts("tiles_check.cu: PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "tiles_check.cu FAIL: %s\n", e.what());
    return 1;
}
