// Standalone CUDA device verification for MOE_TURBO_SHORT_ROWS=1 (NVCC / LANGUAGES CUDA).
// 1. Directly validates GPU Q4_K / Q5_K / Q6_K loaders (codec.hpp + LDG.128/LDG.32 + 1x shfl_down
//    + __funnelshift_r) lane-by-lane against scalar baseline loads on device.
// 2. Validates the in-kernel misaligned-blob safety path for BOTH +2B (16-bit aligned only)
//    AND +1B (sub-16-bit byte-misaligned!) pointers in table[e].
// 3. Exercises end-to-end poly_moe_fused_run + moe_sum + CUDA Graph replay with strict hit checks.
#include "../../../gpu/device/fixture.hpp"
#include "moe_grouped.hpp"
#include "moe_turbo_short_rows_codec.hpp"
#include "moe_turbo_short_rows_policy.hpp"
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
namespace srp = moe_turbo::short_rows;
namespace srl = moe_turbo::short_rows::codec;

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

__global__ void verify_sr_q4k_loader_kernel(const uint8_t* __restrict__ w, int n_pairs, uint32_t* __restrict__ errors) {
    const int pair = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (pair >= n_pairs || lane >= 32) return;

    const int kbx = (pair << 1) + srl::q45_blk_local(lane);
    const int g4 = srl::q45_g4(lane);
    const int l4 = srl::q45_l4(lane);
    const int bq8_offset = g4 << 1;

    const block_q4_K* b = reinterpret_cast<const block_q4_K*>(w) + kbx;
    const uint8_t* q4 = b->qs + 16 * bq8_offset + 4 * l4;
    const int ref_v0 = ref_get_int_b2(q4, 0);
    const int ref_v1 = ref_get_int_b2(q4, 4);
    uint16_t ref_aux[2];
    ref_k_scale_min(b->scales, bq8_offset, ref_aux);
    const uint32_t ref_dm = *reinterpret_cast<const uint32_t*>(&b->dm);

    const uint8_t* bp = reinterpret_cast<const uint8_t*>(b);
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(bp));
    const srl::ScaleMinPacked sm = srl::unpack_q45_scales_from_hdr(hdr.y, hdr.z, hdr.w, g4);
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(bp + 16 + srl::q45_qs_byte_offset(lane));
    const auto q = srl::unpack_q4_quants(__ldg(p32 + 0), __ldg(p32 + 4));

    const int ref_q00 = ref_v0 & 0x0F0F0F0F;
    const int ref_q10 = ref_v1 & 0x0F0F0F0F;
    const int ref_q01 = (ref_v0 >> 4) & 0x0F0F0F0F;
    const int ref_q11 = (ref_v1 >> 4) & 0x0F0F0F0F;
    const uint32_t ref_scm = static_cast<uint32_t>(ref_aux[0]) | (static_cast<uint32_t>(ref_aux[1]) << 16);

    if (q.q00 != ref_q00 || q.q10 != ref_q10 || q.q01 != ref_q01 || q.q11 != ref_q11 ||
        sm.scm != ref_scm || hdr.x != ref_dm) {
        atomicAdd(errors, 1u);
    }
}

__global__ void verify_sr_q5k_loader_kernel(const uint8_t* __restrict__ w, int n_pairs, uint32_t* __restrict__ errors) {
    const int pair = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (pair >= n_pairs || lane >= 32) return;

    const int kbx = (pair << 1) + srl::q45_blk_local(lane);
    const int g4 = srl::q45_g4(lane);
    const int l4 = srl::q45_l4(lane);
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
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(bp));
    const srl::ScaleMinPacked sm = srl::unpack_q45_scales_from_hdr(hdr.y, hdr.z, hdr.w, g4);
    const uint32_t* qhp = reinterpret_cast<const uint32_t*>(bp + 16 + 4 * l4);
    const uint32_t* qlp = reinterpret_cast<const uint32_t*>(bp + 48 + srl::q45_qs_byte_offset(lane));
    const auto q = srl::unpack_q5_quants(__ldg(qlp + 0), __ldg(qlp + 4), __ldg(qhp + 0), __ldg(qhp + 4), bq8_offset);

    const int ref_q00 = (ref_vl0 & 0x0F0F0F0F) | (((ref_vh0 >> 0) << 4) & 0x10101010);
    const int ref_q10 = (ref_vl1 & 0x0F0F0F0F) | (((ref_vh1 >> 0) << 4) & 0x10101010);
    const int ref_q01 = ((ref_vl0 >> 4) & 0x0F0F0F0F) | (((ref_vh0 >> 1) << 4) & 0x10101010);
    const int ref_q11 = ((ref_vl1 >> 4) & 0x0F0F0F0F) | (((ref_vh1 >> 1) << 4) & 0x10101010);
    const uint32_t ref_scm = static_cast<uint32_t>(ref_aux[0]) | (static_cast<uint32_t>(ref_aux[1]) << 16);

    if (q.q00 != ref_q00 || q.q10 != ref_q10 || q.q01 != ref_q01 || q.q11 != ref_q11 ||
        sm.scm != ref_scm || hdr.x != ref_dm) {
        atomicAdd(errors, 1u);
    }
}

__global__ void verify_sr_q6k_loader_kernel(const uint8_t* __restrict__ w, int n_pairs, uint32_t* __restrict__ errors) {
    const int pair = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (pair >= n_pairs || lane >= 32) return;

    const uint8_t* p_pair = w + static_cast<size_t>(pair) * srl::kQ6PairBytes;
    const int qh_idx = srl::q6_qh_word_index(lane);
    const int vh_shift = srl::q6_vh_shift(lane);
    const int so = srl::q6_scale_offset(lane);

    // Block 0 check (4B aligned)
    {
        const block_q6_K* b0 = reinterpret_cast<const block_q6_K*>(p_pair);
        const int ref_vl = ref_get_int_b2(b0->ql, lane);
        const int ref_vh = ref_get_int_b2(b0->qh, qh_idx) >> vh_shift;
        const int ref_sc0 = b0->scales[so + 0];
        const int ref_sc1 = b0->scales[so + 4];
        const uint16_t ref_d = __half_as_ushort(b0->d);

        const int got_vl = __ldg(reinterpret_cast<const int*>(p_pair) + lane);
        const int got_vh = __ldg(reinterpret_cast<const int*>(p_pair + 128) + qh_idx) >> vh_shift;
        const int got_sc0 = static_cast<int>(__ldg(reinterpret_cast<const int8_t*>(p_pair + 192 + so)));
        const int got_sc1 = static_cast<int>(__ldg(reinterpret_cast<const int8_t*>(p_pair + 192 + so + 4)));
        const uint16_t got_d = __ldg(reinterpret_cast<const uint16_t*>(p_pair + 208));
        if (got_vl != ref_vl || got_vh != ref_vh || got_sc0 != ref_sc0 || got_sc1 != ref_sc1 || got_d != ref_d) {
            atomicAdd(errors, 1u);
        }
    }

    // Block 1 check (coalesced p52 + 1x __shfl_down_sync + __funnelshift_r)
    {
        const block_q6_K* b1 = reinterpret_cast<const block_q6_K*>(p_pair) + 1;
        const int ref_vl = ref_get_int_b2(b1->ql, lane);
        const int ref_vh = ref_get_int_b2(b1->qh, qh_idx) >> vh_shift;
        const int ref_sc0 = b1->scales[so + 0];
        const int ref_sc1 = b1->scales[so + 4];
        const uint16_t ref_d = __half_as_ushort(b1->d);

        const uint32_t* p52 = reinterpret_cast<const uint32_t*>(p_pair + 4 * srl::kQ6B1QlAlignedWordBase);
        const uint32_t w_lo = __ldg(p52 + lane);
        const uint32_t w_end = (lane == 31) ? __ldg(p52 + 32) : 0u;
        const uint32_t w_down = __shfl_down_sync(0xffffffffu, w_lo, 1);
        const uint32_t w_hi = (lane == 31) ? w_end : w_down;
        const int got_vl = static_cast<int>(srl::shift_right_16(w_lo, w_hi));

        const uint8_t* b1p = p_pair + sizeof(block_q6_K);
        const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(b1p + 128) + 2 * qh_idx;
        const uint32_t qh_u = static_cast<uint32_t>(__ldg(qh16)) | (static_cast<uint32_t>(__ldg(qh16 + 1)) << 16);
        const int got_vh = static_cast<int>(qh_u) >> vh_shift;
        const int got_sc0 = static_cast<int>(__ldg(reinterpret_cast<const int8_t*>(b1p + 192 + so)));
        const int got_sc1 = static_cast<int>(__ldg(reinterpret_cast<const int8_t*>(b1p + 192 + so + 4)));
        const uint16_t got_d = __ldg(reinterpret_cast<const uint16_t*>(b1p + 208));

        if (got_vl != ref_vl || got_vh != ref_vh || got_sc0 != ref_sc0 || got_sc1 != ref_sc1 || got_d != ref_d) {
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
        verify_sr_q4k_loader_kernel<<<n, 32, 0, stream.value>>>(p, n, e);
    });
    run_one("Q5_K", 2u * sizeof(block_q5_K), [&](const uint8_t* p, int n, uint32_t* e) {
        verify_sr_q5k_loader_kernel<<<n, 32, 0, stream.value>>>(p, n, e);
    });
    run_one("Q6_K", 2u * sizeof(block_q6_K), [&](const uint8_t* p, int n, uint32_t* e) {
        verify_sr_q6k_loader_kernel<<<n, 32, 0, stream.value>>>(p, n, e);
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

// Tests aligned (+0B), 16-bit-only (+2B), and sub-16-bit byte-misaligned (+1B) table[e] blobs
// with CUDA Graph capture + multi-mode cold/hot/empty replay.
void test_end_to_end_and_misaligned_blob(int gu_type, int d_type, size_t lead_pad,
                                         bool use_env_path, int sm_major, std::mt19937& rng) {
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 256, n_tok = 8;
    const int rr = n_tok * n_used;
    const size_t gu_blk = (gu_type == 12) ? sizeof(block_q4_K) : (gu_type == 13 ? sizeof(block_q5_K) : sizeof(block_q6_K));
    const size_t dn_blk = (d_type == 12) ? sizeof(block_q4_K) : (d_type == 13 ? sizeof(block_q5_K) : sizeof(block_q6_K));
    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * gu_blk;
    const size_t dn_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * dn_blk;
    const size_t total = 2u * gu_bytes + dn_bytes;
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

    srp::set_override(use_env_path ? -1 : 1);
    srp::reset_stats();
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    if (!poly::poly_moe_fused_run(gu_type, d_type, a, stream.value)) {
        throw std::runtime_error("short_rows_check.cu: graph capture failed");
    }
    poly::moe_sum(d_out_got.ptr, d_wts.ptr, d_sum_got.ptr, n_embd, n_used, n_tok, stream.value);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));

    const srp::Stats st = srp::snapshot_stats();
    const uint64_t expected = srp::arch_eligible(sm_major) ? 1u : 0u;
    if (st.gu_launches != expected || st.down_launches != expected) {
        throw std::runtime_error("short_rows_check.cu: short_rows kernel was not captured (silent fallback)");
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

        // Reference runs against the naturally aligned copy; candidate handles +0B, +2B, and +1B safely.
        srp::set_override(0);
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
            throw std::runtime_error("short_rows_check.cu: baseline run failed");
        }
        poly::moe_sum(d_out_ref.ptr, d_wts.ptr, d_sum_ref.ptr, n_embd, n_used, n_tok, stream.value);
        stream.sync();
        const auto ref_out = d_out_ref.get(d_out_ref.capacity);
        const auto ref_sum = d_sum_ref.get(d_sum_ref.capacity);

        if (std::memcmp(ref_out.data(), got_out.data(), ref_out.size() * sizeof(float)) != 0 ||
            std::memcmp(ref_sum.data(), got_sum.data(), ref_sum.size() * sizeof(float)) != 0) {
            throw std::runtime_error("short_rows_check.cu: bitwise mismatch on replay mode " + std::to_string(mode));
        }
    }

    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    srp::set_override(-1);
}

}  // namespace

int main() try {
    int dev = 0;
    check(cudaGetDevice(&dev));
    int major = 0, minor = 0;
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    const bool env_on = srp::enabled();
    std::printf("short_rows_check.cu: device=%d sm=%d.%d MOE_TURBO_SHORT_ROWS=%d\n", dev, major, minor, env_on ? 1 : 0);

    std::mt19937 rng(0xC0DA5408u);
    Stream stream;
    test_device_loaders(rng, stream);

    // Aligned (+0B)
    test_end_to_end_and_misaligned_blob(12, 14, 0u, env_on, major, rng);
    test_end_to_end_and_misaligned_blob(13, 13, 0u, env_on, major, rng);
    test_end_to_end_and_misaligned_blob(12, 12, 0u, env_on, major, rng);
    // 16-bit aligned only (+2B)
    test_end_to_end_and_misaligned_blob(12, 14, 2u, env_on, major, rng);
    test_end_to_end_and_misaligned_blob(13, 13, 2u, env_on, major, rng);
    // Sub-16-bit byte-misaligned (+1B)
    test_end_to_end_and_misaligned_blob(12, 14, 1u, env_on, major, rng);
    test_end_to_end_and_misaligned_blob(13, 13, 1u, env_on, major, rng);

    std::puts("short_rows_check.cu: PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "short_rows_check.cu FAIL: %s\n", e.what());
    return 1;
}
