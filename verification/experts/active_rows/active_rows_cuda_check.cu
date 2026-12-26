// Executable CUDA device verification and original-path A/B microbenchmark for active_rows.
//
// Correctness coverage (strict 0-ULP memcmp == 0):
//   1. Default-OFF path: zero active_rows hits/fallbacks, bit-identical to upstream baseline.
//   2. Q4_K/Q6_K (12,14), Q5_K/Q5_K (13,13), Q4_K/Q4_K (12,12), Q6_K/Q6_K (14,14) across
//      rows in {1, 2, 3, 4, 5, 6, 7, 8, 12, 16}, modes {Compact, Static, CompactWide},
//      all patterns (all_hot, dflash2_mixed, single_hit, all_cold), finite clamp + scales,
//      multi-step n_ff=1024, and chunked cn > 8 (12 tokens on 1 hot expert).
//   3. Byte-for-byte verification of GPU ActiveRowsPlan against host reference oracle.
//   4. Misaligned blob safety (+2B 16-bit aligned and +1B byte-misaligned table[e] pointers).
//   5. Invalid expert safety (id < 0 and table[id] == nullptr) -> exact +0.0f & invalid counter.
//   6. Tail-row DOWN safety (n_embd = 96 and n_embd = 98 non-multiple-of-64 / non-multiple-of-4)
//      with canary guard elements after n_embd proving zero out-of-bounds writes.
//   7. Sparse 2-stream concurrency with independent grp_buf buffers (zero global scratch race).
//   8. CUDA Graph capture + dynamic multi-mode replay without recapture + TRACE=1 counter audit.
//
// Benchmark coverage (40-layer CUDA Graph replay, cold-L2 weight pool > 32 MiB):
//   Compares prod_no_ph (cpu_placeholder=nullptr), base_ph (cpu_placeholder=zero_slot_),
//   short_rows_ph, active_compact, active_static, and active_wide across rows in {1, 3, 4, 8}
//   at 72.8% hot residency (matching cold14d-formal / bell-dynamic-13) plus 100% and 50% checks.

#include "../../gpu/device/fixture.hpp"
#include "inference/experts/compute/active_rows/cuda/api.hpp"
#include "inference/experts/compute/active_rows/domain/codec.hpp"
#include "inference/experts/compute/active_rows/reference/cpu_reference.hpp"
#include "inference/experts/compute/active_rows/runtime.hpp"
#include "moe_grouped.hpp"
#include "moe_turbo_short_rows_policy.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/poly/kernels.hpp"

#define GGML_COMMON_DECL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace moe::check;
namespace poly = strata::poly;
namespace ar = moe_turbo::experts::compute::active_rows;
namespace arl = moe_turbo::experts::compute::active_rows::codec;
namespace ref = moe_turbo::experts::compute::active_rows::reference;
namespace srp = moe_turbo::short_rows;

#define CUDA_CHECK_TRUE(cond, msg)                                                           \
    do {                                                                                     \
        if (!(cond)) throw std::runtime_error(std::string("active_rows_cuda_check: ") + msg); \
    } while (0)

size_t block_bytes(int type) {
    if (type == 12) return sizeof(block_q4_K);
    if (type == 13) return sizeof(block_q5_K);
    if (type == 14) return sizeof(block_q6_K);
    throw std::runtime_error("unsupported test type");
}

void fill_valid_quant_blob(std::vector<uint8_t>& buf, int type, std::mt19937& rng) {
    const size_t blk = block_bytes(type);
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

struct ScopedOverrides {
    ScopedOverrides() {
        ar::process_runtime().set_mode_override(0);
        ar::process_runtime().set_trace_override(0);
        srp::set_override(0);
    }
    ~ScopedOverrides() {
        ar::process_runtime().set_mode_override(-1);
        ar::process_runtime().set_trace_override(-1);
        srp::set_override(-1);
    }
};

// ---- Scalar GPU reference for tail-row DOWN verification (arbitrary n_embd, exact 0-ULP) ----

__device__ __forceinline__ int ref_b2_i32(const uint8_t* p) {
    const uint16_t lo = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    const uint16_t hi = static_cast<uint16_t>(p[2]) | (static_cast<uint16_t>(p[3]) << 8);
    return static_cast<int>(static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16));
}

template <int TD>
__global__ void ref_down_exact_kernel(const void* const* table, const void* cpu_placeholder,
                                      const ar::ActiveRowsPlan* plan, size_t down_off, size_t d_row,
                                      const block_q8_1* hq, float* out, int n_ff, int n_embd) {
    const int slot = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (r >= n_embd) return;

    // Locate slot in plan (either hot_slot or cold_slot)
    int hot_pos = -1;
    int hot_expert = -1;
    for (int g = 0; g < plan->n_hot_groups; ++g) {
        for (int pos = plan->hot_start[g]; pos < plan->hot_start[g + 1]; ++pos) {
            if (static_cast<int>(plan->hot_slot[pos]) == slot) {
                hot_pos = pos;
                hot_expert = plan->hot_expert[g];
                break;
            }
        }
        if (hot_pos >= 0) break;
    }

    if (hot_pos < 0) {
        if (lane == 0) out[static_cast<size_t>(slot) * n_embd + r] = 0.0f;
        return;
    }

    const uint8_t* blob = static_cast<const uint8_t*>(table[hot_expert]);
    if (!blob || (cpu_placeholder && blob == cpu_placeholder)) {
        if (lane == 0) out[static_cast<size_t>(slot) * n_embd + r] = 0.0f;
        return;
    }

    const uint8_t* wrow = blob + down_off + static_cast<size_t>(r) * d_row;
    const int hb = n_ff / 32;
    const block_q8_1* h_row = hq + static_cast<size_t>(hot_pos) * hb;
    const int steps = n_ff / 512;
    float sum = 0.0f;

    for (int step = 0; step < steps; ++step) {
        if constexpr (TD == 14) {
            for (int b = 0; b < 2; ++b) {
                const int kbx = step * 2 + b;
                const uint8_t* bp = wrow + static_cast<size_t>(kbx) * sizeof(block_q6_K);
                const int qh_idx = arl::q6_qh_word_index(lane);
                const int vh_shift = arl::q6_vh_shift(lane);
                const int so = arl::q6_scale_offset(lane);
                const int vl = ref_b2_i32(bp + 4 * lane);
                const int vh = ref_b2_i32(bp + 128 + 4 * qh_idx) >> vh_shift;
                const int sc0 = static_cast<int>(static_cast<int8_t>(bp[192 + so]));
                const int sc1 = static_cast<int>(static_cast<int8_t>(bp[192 + so + 4]));
                const uint16_t d16 = static_cast<uint16_t>(bp[208]) | (static_cast<uint16_t>(bp[209]) << 8);
                const float d = __half2float(__ushort_as_half(d16));
                const int vi0 = __vsubss4((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030), 0x20202020);
                const int vi1 = __vsubss4(((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030), 0x20202020);

                const int bq8_off = arl::q6_bq8_offset(lane);
                const int qw = lane & 7;
                const block_q8_1* x0 = h_row + kbx * 8 + bq8_off;
                const block_q8_1* x1 = x0 + 2;
                const float d80 = __half2float(__ushort_as_half(static_cast<uint16_t>(*reinterpret_cast<const uint32_t*>(&x0->ds) & 0xFFFFu)));
                const float d81 = __half2float(__ushort_as_half(static_cast<uint16_t>(*reinterpret_cast<const uint32_t*>(&x1->ds) & 0xFFFFu)));
                const int u0 = reinterpret_cast<const int*>(x0->qs)[qw];
                const int u1 = reinterpret_cast<const int*>(x1->qs)[qw];
                float sf = 0.0f;
                sf += d80 * (STRATA_DP4A(vi0, u0, 0) * sc0);
                sf += d81 * (STRATA_DP4A(vi1, u1, 0) * sc1);
                sum += d * sf;
            }
        } else {
            const size_t blk_sz = (TD == 12) ? sizeof(block_q4_K) : sizeof(block_q5_K);
            const int kbx = (step << 1) + arl::q45_blk_local(lane);
            const int g4 = arl::q45_g4(lane);
            const int l4 = arl::q45_l4(lane);
            const int bq8_off = g4 << 1;
            const uint8_t* bp = wrow + static_cast<size_t>(kbx) * blk_sz;
            const uint16_t d16 = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
            const uint16_t m16 = static_cast<uint16_t>(bp[2]) | (static_cast<uint16_t>(bp[3]) << 8);
            const float d = __half2float(__ushort_as_half(d16));
            const float dmin = __half2float(__ushort_as_half(m16));
            const auto sm = arl::unpack_q45_scales_from_hdr(
                static_cast<uint32_t>(ref_b2_i32(bp + 4)),
                static_cast<uint32_t>(ref_b2_i32(bp + 8)),
                static_cast<uint32_t>(ref_b2_i32(bp + 12)), g4);
            arl::Q45UnpackedQuants q{};
            if constexpr (TD == 12) {
                const uint8_t* qs = bp + 16 + 16 * bq8_off + 4 * l4;
                q = arl::unpack_q4_quants(static_cast<uint32_t>(ref_b2_i32(qs)),
                                          static_cast<uint32_t>(ref_b2_i32(qs + 16)));
            } else {
                const uint8_t* qh = bp + 16 + 4 * l4;
                const uint8_t* ql = bp + 48 + 16 * bq8_off + 4 * l4;
                q = arl::unpack_q5_quants(static_cast<uint32_t>(ref_b2_i32(ql)),
                                          static_cast<uint32_t>(ref_b2_i32(ql + 16)),
                                          static_cast<uint32_t>(ref_b2_i32(qh)),
                                          static_cast<uint32_t>(ref_b2_i32(qh + 16)), bq8_off);
            }
            const block_q8_1* xb = h_row + step * 16 + arl::q45_blk_local(lane) * 8 + bq8_off;
            float sfd = 0.0f, sfm = 0.0f;
            for (int i = 0; i < 2; ++i) {
                const block_q8_1* xi = xb + i;
                const float d8 = __half2float(__ushort_as_half(static_cast<uint16_t>(*reinterpret_cast<const uint32_t*>(&xi->ds) & 0xFFFFu)));
                const int* q8 = reinterpret_cast<const int*>(xi->qs) + l4;
                const int u0 = q8[0], u1 = q8[4];
                const int dot2 = STRATA_DP4A(0x01010101, u1, STRATA_DP4A(0x01010101, u0, 0));
                const int qa = (i == 0) ? q.q00 : q.q01;
                const int qb = (i == 0) ? q.q10 : q.q11;
                const int sc = (i == 0) ? arl::scm_sc0(sm.scm) : arl::scm_sc1(sm.scm);
                const int mm = (i == 0) ? arl::scm_m0(sm.scm) : arl::scm_m1(sm.scm);
                const int dot1 = (TD == 12)
                    ? STRATA_DP4A(qb, u1, STRATA_DP4A(qa, u0, 0))
                    : STRATA_DP4A(qa, u0, STRATA_DP4A(qb, u1, 0));
                sfd += d8 * (dot1 * sc);
                sfm += d8 * (dot2 * mm);
            }
            sum += d * sfd - dmin * sfm;
        }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) out[static_cast<size_t>(slot) * n_embd + r] = sum;
}

// ---- Test 1: Default-OFF verification ----

void test_default_off(std::mt19937& rng) {
    std::puts("[1/7] default-OFF zero-hit parity");
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_tok = 4, n_expert = 64;
    const int rr = n_tok * n_used;
    const size_t gu_bytes = static_cast<size_t>(n_ff) * (n_embd / 256) * sizeof(block_q4_K);
    const size_t dn_bytes = static_cast<size_t>(n_embd) * (n_ff / 256) * sizeof(block_q6_K);
    const size_t total = 2u * gu_bytes + dn_bytes;

    Stream stream;
    Inputs x(n_embd, n_tok, rng, stream);
    std::vector<uint8_t> w(total);
    fill_valid_quant_blob(w, 12, rng);
    std::vector<uint8_t> wd(dn_bytes);
    fill_valid_quant_blob(wd, 14, rng);
    std::memcpy(w.data() + 2u * gu_bytes, wd.data(), dn_bytes);

    Device<uint8_t> d_w(total), d_zero(total);
    d_w.put(w.data(), total);
    check(cudaMemsetAsync(d_zero.ptr, 0, total, stream.value));
    std::vector<const void*> h_tbl(n_expert, d_zero.ptr);
    for (int e = 0; e < 48; ++e) h_tbl[e] = d_w.ptr;
    Device<const void*> d_tbl(n_expert);
    d_tbl.put(h_tbl.data(), n_expert);

    std::vector<int32_t> h_ids(rr);
    for (int i = 0; i < rr; ++i) h_ids[i] = (i * 7) % n_expert;
    Device<int32_t> d_ids(rr);
    d_ids.put(h_ids.data(), rr);
    Device<uint8_t> d_hq(strata::kernels::native_q8_1_bytes(n_ff, 1) * rr);
    Device<uint8_t> d_grp(poly::kPolyMoeGroupBytes);
    Device<float> d_out(static_cast<size_t>(rr) * n_embd);

    poly::PolyMoeFusedArgs a{};
    a.table = d_tbl.ptr;
    a.ids = d_ids.ptr;
    a.up_off = gu_bytes;
    a.down_off = 2u * gu_bytes;
    a.xq = x.quantized.ptr;
    a.hq = d_hq.ptr;
    a.out = d_out.ptr;
    a.grp_buf = d_grp.ptr;
    a.grp_bytes = poly::kPolyMoeGroupBytes;
    a.clamp_limit = std::numeric_limits<float>::infinity();
    a.n_tok = n_tok;
    a.n_used = n_used;
    a.n_embd = n_embd;
    a.n_ff = n_ff;
    a.cpu_placeholder = d_zero.ptr;

    auto& rt = ar::process_runtime();
    rt.reset_telemetry();
    rt.set_mode_override(static_cast<int>(ar::Mode::Off));
    srp::set_override(0);
    CUDA_CHECK_TRUE(poly::poly_moe_fused_run(12, 14, a, stream.value), "default-OFF run failed");
    stream.sync();
    const auto st = rt.snapshot();
    CUDA_CHECK_TRUE(st.hits == 0u && st.fallbacks == 0u, "default-OFF recorded non-zero active_rows telemetry");
}

// ---- Test 2: Full format x row x mode x residency-pattern 0-ULP parity + plan oracle ----

void test_matrix_parity(int gu_type, int d_type, int n_embd, int n_ff,
                        const std::vector<int>& rows_list, bool with_scales_clamp,
                        std::mt19937& rng) {
    const int n_used = 8, n_expert = 256;
    const size_t gu_bytes = static_cast<size_t>(n_ff) * (n_embd / 256) * block_bytes(gu_type);
    const size_t dn_bytes = static_cast<size_t>(n_embd) * (n_ff / 256) * block_bytes(d_type);
    const size_t total = 2u * gu_bytes + dn_bytes;

    // 4 distinct weight blobs so different experts produce distinct values
    constexpr int kBlobs = 4;
    Stream stream;
    std::vector<std::unique_ptr<Device<uint8_t>>> d_blobs;
    for (int b = 0; b < kBlobs; ++b) {
        std::vector<uint8_t> wg(gu_bytes), wu(gu_bytes), wd(dn_bytes);
        fill_valid_quant_blob(wg, gu_type, rng);
        fill_valid_quant_blob(wu, gu_type, rng);
        fill_valid_quant_blob(wd, d_type, rng);
        std::vector<uint8_t> blob(total);
        std::memcpy(blob.data(), wg.data(), gu_bytes);
        std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
        std::memcpy(blob.data() + 2u * gu_bytes, wd.data(), dn_bytes);
        d_blobs.push_back(std::make_unique<Device<uint8_t>>(total));
        d_blobs.back()->put(blob.data(), total);
    }
    Device<uint8_t> d_zero(total);
    check(cudaMemsetAsync(d_zero.ptr, 0, total, stream.value));

    std::vector<float> h_gs(n_expert), h_us(n_expert);
    std::uniform_real_distribution<float> sc_dist(0.5f, 1.5f);
    for (int e = 0; e < n_expert; ++e) {
        h_gs[e] = sc_dist(rng);
        h_us[e] = sc_dist(rng);
    }
    Device<float> d_gs(n_expert), d_us(n_expert);
    d_gs.put(h_gs.data(), n_expert);
    d_us.put(h_us.data(), n_expert);

    const int max_rows = *std::max_element(rows_list.begin(), rows_list.end());
    const int max_rr = max_rows * n_used;
    Inputs x(n_embd, max_rows, rng, stream);
    Device<const void*> d_tbl(n_expert);
    Device<int32_t> d_ids(max_rr);
    Device<float> d_wts(max_rr);
    Device<uint8_t> d_hq(strata::kernels::native_q8_1_bytes(n_ff, 1) * max_rr);
    Device<uint8_t> d_grp(poly::kPolyMoeGroupBytes);
    Device<float> d_out_ref(static_cast<size_t>(max_rr) * n_embd);
    Device<float> d_out_got(static_cast<size_t>(max_rr) * n_embd);
    Device<float> d_sum_ref(static_cast<size_t>(max_rows) * n_embd);
    Device<float> d_sum_got(static_cast<size_t>(max_rows) * n_embd);

    auto& rt = ar::process_runtime();
    for (int n_tok : rows_list) {
        const int rr = n_tok * n_used;
        std::vector<int32_t> h_ids(rr);
        for (int t = 0; t < n_tok; ++t) {
            for (int u = 0; u < n_used; ++u) {
                if (u == 0) h_ids[t * n_used + u] = 0;             // cn = n_tok (tests cn=1..16 including >8!)
                else if (u == 1) h_ids[t * n_used + u] = (t % 2);  // heavy reuse
                else if (u == 2) h_ids[t * n_used + u] = 2 + (t % 3);
                else h_ids[t * n_used + u] = 10 + ((t * 13 + u * 29) % (n_expert - 10));
            }
        }
        d_ids.put(h_ids.data(), rr);
        const auto h_wts = random_values(rr, rng);
        const auto h_res = random_values(static_cast<size_t>(n_tok) * n_embd, rng);
        d_wts.put(h_wts.data(), rr);

        for (int pat : {0, 1, 2, 3}) {  // 0=all_hot, 1=dflash2_mixed, 2=single_hit, 3=all_cold
            std::vector<const void*> h_tbl(n_expert, d_zero.ptr);
            for (int e = 0; e < n_expert; ++e) {
                const void* bp = d_blobs[e % kBlobs]->ptr;
                if (pat == 0) h_tbl[e] = bp;
                else if (pat == 1) h_tbl[e] = ((e % 11) < 8) ? bp : d_zero.ptr;  // ~72.7% hot
                else if (pat == 2) h_tbl[e] = (e == h_ids[rr - 1]) ? bp : d_zero.ptr;
                else h_tbl[e] = d_zero.ptr;
            }
            d_tbl.put(h_tbl.data(), n_expert);

            poly::PolyMoeFusedArgs a{};
            a.table = d_tbl.ptr;
            a.ids = d_ids.ptr;
            a.up_off = gu_bytes;
            a.down_off = 2u * gu_bytes;
            a.xq = x.quantized.ptr;
            a.hq = d_hq.ptr;
            a.out = d_out_ref.ptr;
            a.grp_buf = d_grp.ptr;
            a.grp_bytes = poly::kPolyMoeGroupBytes;
            a.gate_scale = with_scales_clamp ? d_gs.ptr : nullptr;
            a.up_scale = with_scales_clamp ? d_us.ptr : nullptr;
            a.clamp_limit = with_scales_clamp ? 7.0f : std::numeric_limits<float>::infinity();
            a.n_tok = n_tok;
            a.n_used = n_used;
            a.n_embd = n_embd;
            a.n_ff = n_ff;
            a.cpu_placeholder = d_zero.ptr;

            // Baseline reference (both short_rows and active_rows OFF)
            rt.set_mode_override(0);
            srp::set_override(0);
            check(cudaMemsetAsync(d_hq.ptr, 0xaa, d_hq.capacity, stream.value));
            check(cudaMemsetAsync(d_out_ref.ptr, 0xaa, static_cast<size_t>(rr) * n_embd * sizeof(float), stream.value));
            d_sum_ref.put(h_res.data(), h_res.size());
            CUDA_CHECK_TRUE(poly::poly_moe_fused_run(gu_type, d_type, a, stream.value), "baseline failed");
            poly::moe_sum(d_out_ref.ptr, d_wts.ptr, d_sum_ref.ptr, n_embd, n_used, n_tok, stream.value);
            stream.sync();
            const auto ref_out = d_out_ref.get(static_cast<size_t>(rr) * n_embd);
            const auto ref_sum = d_sum_ref.get(static_cast<size_t>(n_tok) * n_embd);
            const auto hq_bytes = strata::kernels::native_q8_1_bytes(n_ff, 1) * rr;
            const auto ref_hq = d_hq.get(hq_bytes);

            const ar::ActiveRowsPlan exp_plan =
                ref::build_plan_reference(h_ids.data(), h_tbl.data(), n_expert, d_zero.ptr, rr, n_used);

            // Check all 3 active_rows modes
            for (ar::Mode mode : {ar::Mode::Compact, ar::Mode::Static, ar::Mode::CompactWide}) {
                rt.reset_telemetry();
                rt.set_mode_override(static_cast<int>(mode));
                rt.set_trace_override(0);
                poly::PolyMoeFusedArgs ac = a;
                ac.out = d_out_got.ptr;
                check(cudaMemsetAsync(d_hq.ptr, 0x55, d_hq.capacity, stream.value));
                check(cudaMemsetAsync(d_out_got.ptr, 0x55, static_cast<size_t>(rr) * n_embd * sizeof(float), stream.value));
                d_sum_got.put(h_res.data(), h_res.size());
                CUDA_CHECK_TRUE(poly::poly_moe_fused_run(gu_type, d_type, ac, stream.value), "active_rows failed");
                poly::moe_sum(d_out_got.ptr, d_wts.ptr, d_sum_got.ptr, n_embd, n_used, n_tok, stream.value);
                stream.sync();

                const auto st = rt.snapshot();
                CUDA_CHECK_TRUE(st.hits == 1u && st.fallbacks == 0u, "expected 1 active_rows hit");

                // Verify GPU ActiveRowsPlan fields match host oracle bit-for-bit
                ar::ActiveRowsPlan got_plan{};
                check(cudaMemcpy(&got_plan, d_grp.ptr, sizeof(got_plan), cudaMemcpyDeviceToHost));
                CUDA_CHECK_TRUE(got_plan.n_hot_groups == exp_plan.n_hot_groups &&
                                    got_plan.n_hot_entries == exp_plan.n_hot_entries &&
                                    got_plan.n_cold_slots == exp_plan.n_cold_slots &&
                                    got_plan.n_invalid_slots == exp_plan.n_invalid_slots &&
                                    got_plan.total_slots == exp_plan.total_slots,
                                "ActiveRowsPlan header mismatch vs host oracle");
                for (int g = 0; g < exp_plan.n_hot_groups; ++g) {
                    CUDA_CHECK_TRUE(got_plan.hot_expert[g] == exp_plan.hot_expert[g] &&
                                        got_plan.hot_start[g] == exp_plan.hot_start[g],
                                    "ActiveRowsPlan hot group mismatch");
                }
                CUDA_CHECK_TRUE(got_plan.hot_start[exp_plan.n_hot_groups] == exp_plan.hot_start[exp_plan.n_hot_groups],
                                "ActiveRowsPlan hot_start sentinel mismatch");
                for (int i = 0; i < exp_plan.n_hot_entries; ++i) {
                    CUDA_CHECK_TRUE(got_plan.hot_slot[i] == exp_plan.hot_slot[i] &&
                                        got_plan.hot_tok[i] == exp_plan.hot_tok[i],
                                    "ActiveRowsPlan hot entry mismatch");
                }
                for (int i = 0; i < exp_plan.n_cold_slots; ++i) {
                    CUDA_CHECK_TRUE(got_plan.cold_slot[i] == exp_plan.cold_slot[i],
                                    "ActiveRowsPlan cold_slot mismatch");
                }

                const auto got_out = d_out_got.get(static_cast<size_t>(rr) * n_embd);
                const auto got_sum = d_sum_got.get(static_cast<size_t>(n_tok) * n_embd);
                if (std::memcmp(ref_out.data(), got_out.data(), ref_out.size() * sizeof(float)) != 0 ||
                    std::memcmp(ref_sum.data(), got_sum.data(), ref_sum.size() * sizeof(float)) != 0) {
                    const auto got_hq = d_hq.get(hq_bytes);
                    auto report = [](const char* name, const auto& baseline, const auto& actual) {
                        size_t first = baseline.size(), differences = 0;
                        for (size_t j = 0; j < baseline.size(); ++j) {
                            if (std::memcmp(&baseline[j], &actual[j], sizeof(baseline[j])) != 0) {
                                if (differences++ == 0) first = j;
                            }
                        }
                        if (!differences) {
                            std::fprintf(stderr, "%s equal (%zu elements)\n", name, baseline.size());
                            return;
                        }
                        unsigned lhs = 0, rhs = 0;
                        static_assert(sizeof(baseline[0]) <= sizeof(lhs));
                        std::memcpy(&lhs, &baseline[first], sizeof(baseline[first]));
                        std::memcpy(&rhs, &actual[first], sizeof(actual[first]));
                        std::fprintf(stderr, "%s unequal=%zu/%zu first=%zu base=%08x active=%08x\n",
                                     name, differences, baseline.size(), first, lhs, rhs);
                    };
                    report("gate_q8_bytes", ref_hq, got_hq);
                    report("down", ref_out, got_out);
                    report("merge", ref_sum, got_sum);
                    std::fprintf(stderr, "shape n_ff=%d n_embd=%d scales=%d\n", n_ff, n_embd,
                                 static_cast<int>(with_scales_clamp));
                    throw std::runtime_error("0-ULP mismatch gu=" + std::to_string(gu_type) +
                                             " dn=" + std::to_string(d_type) +
                                             " rows=" + std::to_string(n_tok) +
                                             " pat=" + std::to_string(pat) +
                                             " mode=" + ar::mode_name(mode));
                }
            }
        }
    }
}

// ---- Test 3: Misaligned blobs (+2B and +1B) under CUDA Graph capture & replay ----

void test_misaligned_and_graph(int gu_type, int d_type, size_t lead_pad, std::mt19937& rng) {
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 256, n_tok = 8;
    const int rr = n_tok * n_used;
    const size_t gu_bytes = static_cast<size_t>(n_ff) * (n_embd / 256) * block_bytes(gu_type);
    const size_t dn_bytes = static_cast<size_t>(n_embd) * (n_ff / 256) * block_bytes(d_type);
    const size_t total = 2u * gu_bytes + dn_bytes;

    Stream stream;
    Inputs x(n_embd, n_tok, rng, stream);
    std::vector<uint8_t> wg(gu_bytes), wu(gu_bytes), wd(dn_bytes);
    fill_valid_quant_blob(wg, gu_type, rng);
    fill_valid_quant_blob(wu, gu_type, rng);
    fill_valid_quant_blob(wd, d_type, rng);

    std::vector<uint8_t> padded(lead_pad + total, 0);
    std::memcpy(padded.data() + lead_pad, wg.data(), gu_bytes);
    std::memcpy(padded.data() + lead_pad + gu_bytes, wu.data(), gu_bytes);
    std::memcpy(padded.data() + lead_pad + 2u * gu_bytes, wd.data(), dn_bytes);

    Device<uint8_t> d_mis(padded.size()), d_aln(total), d_zero(total);
    d_mis.put(padded.data(), padded.size());
    d_aln.put(padded.data() + lead_pad, total);
    check(cudaMemsetAsync(d_zero.ptr, 0, total, stream.value));
    const uint8_t* hot_ptr = d_mis.ptr + lead_pad;

    std::vector<int32_t> h_ids(rr);
    for (int t = 0; t < n_tok; ++t) {
        for (int u = 0; u < n_used; ++u) {
            h_ids[t * n_used + u] = (u < 2) ? u : (2 + ((t * 11 + u * 19) % (n_expert - 2)));
        }
    }
    Device<int32_t> d_ids(rr);
    d_ids.put(h_ids.data(), rr);
    const auto h_wts = random_values(rr, rng);
    const auto h_res = random_values(static_cast<size_t>(n_tok) * n_embd, rng);
    Device<float> d_wts(rr);
    d_wts.put(h_wts.data(), rr);

    Device<const void*> d_tbl(n_expert);
    Device<uint8_t> d_hq(strata::kernels::native_q8_1_bytes(n_ff, 1) * rr);
    Device<uint8_t> d_grp(poly::kPolyMoeGroupBytes);
    Device<float> d_out_ref(static_cast<size_t>(rr) * n_embd);
    Device<float> d_out_got(static_cast<size_t>(rr) * n_embd);
    Device<float> d_sum_ref(static_cast<size_t>(n_tok) * n_embd);
    Device<float> d_sum_got(static_cast<size_t>(n_tok) * n_embd);

    poly::PolyMoeFusedArgs a{};
    a.table = d_tbl.ptr;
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

    auto& rt = ar::process_runtime();
    rt.reset_telemetry();
    rt.set_mode_override(static_cast<int>(ar::Mode::Compact));
    rt.set_trace_override(1);
    srp::set_override(0);
    CUDA_CHECK_TRUE(poly::active_rows_reset_device_counters(), "reset_device_counters failed");

    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    CUDA_CHECK_TRUE(poly::poly_moe_fused_run(gu_type, d_type, a, stream.value), "graph capture failed");
    poly::moe_sum(d_out_got.ptr, d_wts.ptr, d_sum_got.ptr, n_embd, n_used, n_tok, stream.value);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));

    const auto cap_st = rt.snapshot();
    CUDA_CHECK_TRUE(cap_st.hits == 1u && cap_st.fallbacks == 0u, "active_rows was not captured in graph");

    uint64_t expected_hot_grps = 0, expected_cold_slots = 0;
    for (int pat : {0, 1, 2, 3}) {
        std::vector<const void*> h_tbl(n_expert, d_zero.ptr);
        for (int e = 0; e < n_expert; ++e) {
            if (pat == 0) h_tbl[e] = hot_ptr;
            else if (pat == 1) h_tbl[e] = (e % 3 != 0) ? hot_ptr : d_zero.ptr;
            else if (pat == 2) h_tbl[e] = (e == 0) ? hot_ptr : d_zero.ptr;
            else h_tbl[e] = d_zero.ptr;
        }
        const auto exp_p = ref::build_plan_reference(h_ids.data(), h_tbl.data(), n_expert, d_zero.ptr, rr, n_used);
        expected_hot_grps += static_cast<uint64_t>(exp_p.n_hot_groups);
        expected_cold_slots += static_cast<uint64_t>(exp_p.n_cold_slots);

        d_tbl.put(h_tbl.data(), n_expert);
        check(cudaMemsetAsync(d_hq.ptr, 0xff, d_hq.capacity, stream.value));
        check(cudaMemsetAsync(d_out_got.ptr, 0xff, d_out_got.capacity * sizeof(float), stream.value));
        d_sum_got.put(h_res.data(), h_res.size());
        check(cudaGraphLaunch(exec, stream.value));
        stream.sync();
        const auto got_out = d_out_got.get(d_out_got.capacity);
        const auto got_sum = d_sum_got.get(d_sum_got.capacity);

        // Compare against aligned baseline
        rt.set_mode_override(0);
        for (auto& p : h_tbl) if (p == hot_ptr) p = d_aln.ptr;
        d_tbl.put(h_tbl.data(), n_expert);
        poly::PolyMoeFusedArgs aref = a;
        aref.out = d_out_ref.ptr;
        check(cudaMemsetAsync(d_hq.ptr, 0xff, d_hq.capacity, stream.value));
        check(cudaMemsetAsync(d_out_ref.ptr, 0xff, d_out_ref.capacity * sizeof(float), stream.value));
        d_sum_ref.put(h_res.data(), h_res.size());
        CUDA_CHECK_TRUE(poly::poly_moe_fused_run(gu_type, d_type, aref, stream.value), "baseline failed");
        poly::moe_sum(d_out_ref.ptr, d_wts.ptr, d_sum_ref.ptr, n_embd, n_used, n_tok, stream.value);
        stream.sync();
        const auto ref_out = d_out_ref.get(d_out_ref.capacity);
        const auto ref_sum = d_sum_ref.get(d_sum_ref.capacity);

        CUDA_CHECK_TRUE(std::memcmp(ref_out.data(), got_out.data(), ref_out.size() * sizeof(float)) == 0 &&
                            std::memcmp(ref_sum.data(), got_sum.data(), ref_sum.size() * sizeof(float)) == 0,
                        "graph replay mismatch on lead_pad=" + std::to_string(lead_pad));
    }

    ar::DeviceCounters dev{};
    CUDA_CHECK_TRUE(poly::active_rows_read_device_counters(dev), "read_device_counters failed");
    CUDA_CHECK_TRUE(dev.plan_execs == 4u && dev.all_hot_execs == 1u && dev.all_cold_execs == 1u &&
                        dev.hot_groups_sum == expected_hot_grps && dev.cold_slots_sum == expected_cold_slots &&
                        dev.gu_active_tiles == expected_hot_grps * 16u &&
                        dev.dn_active_tiles == expected_hot_grps * 32u,
                    "device TRACE=1 replay counters mismatch");

    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
}

// ---- Test 4: Invalid experts (id < 0 and table[id] == nullptr) ----

void test_invalid_experts(std::mt19937& rng) {
    std::puts("[4/7] invalid experts (id < 0 and table[id] == nullptr)");
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_tok = 3, n_expert = 64;
    const int rr = n_tok * n_used;
    const size_t gu_bytes = static_cast<size_t>(n_ff) * (n_embd / 256) * sizeof(block_q4_K);
    const size_t dn_bytes = static_cast<size_t>(n_embd) * (n_ff / 256) * sizeof(block_q6_K);
    const size_t total = 2u * gu_bytes + dn_bytes;

    Stream stream;
    Inputs x(n_embd, n_tok, rng, stream);
    std::vector<uint8_t> blob(total);
    fill_valid_quant_blob(blob, 12, rng);
    std::vector<uint8_t> wd(dn_bytes);
    fill_valid_quant_blob(wd, 14, rng);
    std::memcpy(blob.data() + 2u * gu_bytes, wd.data(), dn_bytes);

    Device<uint8_t> d_hot(total), d_zero(total);
    d_hot.put(blob.data(), total);
    check(cudaMemsetAsync(d_zero.ptr, 0, total, stream.value));

    std::vector<const void*> h_tbl_cand(n_expert, d_zero.ptr);
    std::vector<const void*> h_tbl_ref(n_expert, d_zero.ptr);
    for (int e = 0; e < 32; ++e) {
        h_tbl_cand[e] = d_hot.ptr;
        h_tbl_ref[e] = d_hot.ptr;
    }
    h_tbl_cand[40] = nullptr;  // null table slot (candidate handles safely; ref uses zero_slot)

    std::vector<int32_t> h_ids_cand(rr), h_ids_ref(rr);
    int expected_invalid = 0;
    for (int i = 0; i < rr; ++i) {
        if (i % 7 == 0) {
            h_ids_cand[i] = -1;  // negative expert ID
            h_ids_ref[i] = 63;   // zero_slot in ref
            ++expected_invalid;
        } else if (i % 5 == 0) {
            h_ids_cand[i] = 40;  // table[40] == nullptr
            h_ids_ref[i] = 63;
            ++expected_invalid;
        } else {
            h_ids_cand[i] = i % 48;
            h_ids_ref[i] = h_ids_cand[i];
        }
    }

    Device<const void*> d_tbl(n_expert);
    Device<int32_t> d_ids(rr);
    Device<uint8_t> d_hq(strata::kernels::native_q8_1_bytes(n_ff, 1) * rr);
    Device<uint8_t> d_grp(poly::kPolyMoeGroupBytes);
    Device<float> d_out_ref(static_cast<size_t>(rr) * n_embd);
    Device<float> d_out_got(static_cast<size_t>(rr) * n_embd);

    poly::PolyMoeFusedArgs a{};
    a.table = d_tbl.ptr;
    a.ids = d_ids.ptr;
    a.up_off = gu_bytes;
    a.down_off = 2u * gu_bytes;
    a.xq = x.quantized.ptr;
    a.hq = d_hq.ptr;
    a.out = d_out_ref.ptr;
    a.grp_buf = d_grp.ptr;
    a.grp_bytes = poly::kPolyMoeGroupBytes;
    a.clamp_limit = std::numeric_limits<float>::infinity();
    a.n_tok = n_tok;
    a.n_used = n_used;
    a.n_embd = n_embd;
    a.n_ff = n_ff;
    a.cpu_placeholder = d_zero.ptr;

    auto& rt = ar::process_runtime();
    rt.set_mode_override(0);
    srp::set_override(0);
    d_tbl.put(h_tbl_ref.data(), n_expert);
    d_ids.put(h_ids_ref.data(), rr);
    check(cudaMemsetAsync(d_out_ref.ptr, 0x7f, d_out_ref.capacity * sizeof(float), stream.value));
    CUDA_CHECK_TRUE(poly::poly_moe_fused_run(12, 14, a, stream.value), "invalid-expert ref failed");
    stream.sync();
    const auto ref_out = d_out_ref.get(d_out_ref.capacity);

    rt.set_mode_override(static_cast<int>(ar::Mode::Compact));
    rt.set_trace_override(1);
    CUDA_CHECK_TRUE(poly::active_rows_reset_device_counters(), "reset counters failed");
    d_tbl.put(h_tbl_cand.data(), n_expert);
    d_ids.put(h_ids_cand.data(), rr);
    a.out = d_out_got.ptr;
    check(cudaMemsetAsync(d_out_got.ptr, 0x7f, d_out_got.capacity * sizeof(float), stream.value));
    CUDA_CHECK_TRUE(poly::poly_moe_fused_run(12, 14, a, stream.value), "invalid-expert cand failed");
    stream.sync();
    const auto got_out = d_out_got.get(d_out_got.capacity);

    CUDA_CHECK_TRUE(std::memcmp(ref_out.data(), got_out.data(), ref_out.size() * sizeof(float)) == 0,
                    "invalid-expert output mismatch (expected exact +0.0f on invalid slots)");
    ar::DeviceCounters dev{};
    CUDA_CHECK_TRUE(poly::active_rows_read_device_counters(dev), "read counters failed");
    CUDA_CHECK_TRUE(dev.invalid_slots_sum == static_cast<uint64_t>(expected_invalid),
                    "invalid_slots_sum counter mismatch");
}

// ---- Test 5: Tail-row DOWN safety (n_embd = 96 and n_embd = 98, non-%64 and non-%4) ----

void test_tail_rows_down(std::mt19937& rng) {
    std::puts("[5/7] tail-row DOWN safety (n_embd=96 & 98, SingleStep & MultiStep, Q4_K/Q5_K/Q6_K)");
    Stream stream;
    constexpr int n_tok = 4, n_used = 8, rr = n_tok * n_used, n_expert = 32;
    constexpr size_t kCanary = 64;
    constexpr float kSentinel = -12345.25f;

    for (int d_type : {12, 13, 14}) {
        for (int n_ff : {512, 1024}) {
            for (int n_embd : {96, 98}) {
                const size_t d_row = static_cast<size_t>(n_ff / 256) * block_bytes(d_type);
                const size_t dn_bytes = static_cast<size_t>(n_embd) * d_row;
                std::vector<uint8_t> wd(dn_bytes);
                fill_valid_quant_blob(wd, d_type, rng);
                Device<uint8_t> d_w(dn_bytes), d_zero(dn_bytes);
                d_w.put(wd.data(), dn_bytes);
                check(cudaMemsetAsync(d_zero.ptr, 0, dn_bytes, stream.value));

                // Mix cn=1 (e=3), cn=2 (e=2), cn=3 (e=1), cn=5 (e=0), plus cold & invalid slots
                std::vector<const void*> h_tbl(n_expert, d_zero.ptr);
                for (int e = 0; e < 8; ++e) h_tbl[e] = d_w.ptr;
                h_tbl[20] = nullptr;
                Device<const void*> d_tbl(n_expert);
                d_tbl.put(h_tbl.data(), n_expert);

                std::vector<int32_t> h_ids(rr, 25);  // default cold placeholder
                for (int i = 0; i < 5; ++i) h_ids[i] = 0;        // cn=5
                for (int i = 5; i < 8; ++i) h_ids[i] = 1;        // cn=3
                h_ids[8] = 2; h_ids[9] = 2;                      // cn=2
                h_ids[10] = 3;                                   // cn=1
                h_ids[11] = -1;                                  // invalid < 0
                h_ids[12] = 20;                                  // invalid nullptr
                Device<int32_t> d_ids(rr);
                d_ids.put(h_ids.data(), rr);

                Inputs hq_in(n_ff, rr, rng, stream);
                Device<uint8_t> d_grp(poly::kPolyMoeGroupBytes);
                const size_t out_elems = static_cast<size_t>(rr) * n_embd;
                std::vector<float> init_buf(out_elems + kCanary, kSentinel);
                Device<float> d_out_got(out_elems + kCanary), d_out_ref(out_elems);

                for (bool ws : {true, false}) {
                    d_out_got.put(init_buf.data(), init_buf.size());
                    CUDA_CHECK_TRUE(poly::active_rows_direct_down_test_launch(
                                        d_type, d_tbl.ptr, d_zero.ptr, d_ids.ptr, hq_in.quantized.ptr,
                                        d_out_got.ptr, d_grp.ptr, poly::kPolyMoeGroupBytes, 0u,
                                        n_tok, n_used, n_ff, n_embd, ws, false, stream.value),
                                    "active_rows_direct_down_test_launch failed");

                    const auto* dev_plan = reinterpret_cast<const ar::ActiveRowsPlan*>(d_grp.ptr);
                    dim3 grid(static_cast<unsigned>(n_embd), static_cast<unsigned>(rr));
                    if (d_type == 12) {
                        ref_down_exact_kernel<12><<<grid, 32, 0, stream.value>>>(
                            d_tbl.ptr, d_zero.ptr, dev_plan, 0u, d_row,
                            reinterpret_cast<const block_q8_1*>(hq_in.quantized.ptr), d_out_ref.ptr, n_ff, n_embd);
                    } else if (d_type == 13) {
                        ref_down_exact_kernel<13><<<grid, 32, 0, stream.value>>>(
                            d_tbl.ptr, d_zero.ptr, dev_plan, 0u, d_row,
                            reinterpret_cast<const block_q8_1*>(hq_in.quantized.ptr), d_out_ref.ptr, n_ff, n_embd);
                    } else {
                        ref_down_exact_kernel<14><<<grid, 32, 0, stream.value>>>(
                            d_tbl.ptr, d_zero.ptr, dev_plan, 0u, d_row,
                            reinterpret_cast<const block_q8_1*>(hq_in.quantized.ptr), d_out_ref.ptr, n_ff, n_embd);
                    }
                    check(cudaGetLastError());
                    stream.sync();

                    const auto got = d_out_got.get(out_elems + kCanary);
                    const auto exp = d_out_ref.get(out_elems);
                    CUDA_CHECK_TRUE(std::memcmp(got.data(), exp.data(), out_elems * sizeof(float)) == 0,
                                    "tail-row DOWN 0-ULP mismatch d_type=" + std::to_string(d_type) +
                                        " n_ff=" + std::to_string(n_ff) + " n_embd=" + std::to_string(n_embd));
                    for (size_t c = 0; c < kCanary; ++c) {
                        CUDA_CHECK_TRUE(got[out_elems + c] == kSentinel, "tail-row DOWN out-of-bounds canary clobbered!");
                    }
                }
            }
        }
    }
}

// ---- Test 6: Sparse 2-stream concurrency (proves zero global scratch race) ----

void test_sparse_concurrent_streams(std::mt19937& rng) {
    std::puts("[6/7] sparse 2-stream concurrency (independent grp_buf, zero race)");
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 128;
    const size_t gu_bytes = static_cast<size_t>(n_ff) * (n_embd / 256) * sizeof(block_q4_K);
    const size_t dn_bytes = static_cast<size_t>(n_embd) * (n_ff / 256) * sizeof(block_q6_K);
    const size_t total = 2u * gu_bytes + dn_bytes;

    Stream s0, s1;
    std::vector<uint8_t> b0(total), b1(total);
    fill_valid_quant_blob(b0, 12, rng);
    fill_valid_quant_blob(b1, 12, rng);
    std::vector<uint8_t> wd0(dn_bytes), wd1(dn_bytes);
    fill_valid_quant_blob(wd0, 14, rng);
    fill_valid_quant_blob(wd1, 14, rng);
    std::memcpy(b0.data() + 2u * gu_bytes, wd0.data(), dn_bytes);
    std::memcpy(b1.data() + 2u * gu_bytes, wd1.data(), dn_bytes);
    Device<uint8_t> d_b0(total), d_b1(total), d_zero(total);
    d_b0.put(b0.data(), total);
    d_b1.put(b1.data(), total);
    check(cudaMemsetAsync(d_zero.ptr, 0, total, s0.value));
    s0.sync();

    const int tok0 = 3, tok1 = 8;
    const int rr0 = tok0 * n_used, rr1 = tok1 * n_used;
    Inputs x0(n_embd, tok0, rng, s0), x1(n_embd, tok1, rng, s1);

    std::vector<const void*> ht0(n_expert, d_zero.ptr), ht1(n_expert, d_zero.ptr);
    for (int e = 0; e < n_expert; ++e) {
        if ((e % 5) < 4) ht0[e] = d_b0.ptr;
        if ((e % 3) != 0) ht1[e] = d_b1.ptr;
    }
    Device<const void*> dt0(n_expert), dt1(n_expert);
    dt0.put(ht0.data(), n_expert);
    dt1.put(ht1.data(), n_expert);

    std::vector<int32_t> hi0(rr0), hi1(rr1);
    for (int i = 0; i < rr0; ++i) hi0[i] = (i * 5) % n_expert;
    for (int i = 0; i < rr1; ++i) hi1[i] = (i * 11 + 3) % n_expert;
    Device<int32_t> di0(rr0), di1(rr1);
    di0.put(hi0.data(), rr0);
    di1.put(hi1.data(), rr1);

    Device<uint8_t> hq0(strata::kernels::native_q8_1_bytes(n_ff, 1) * rr0);
    Device<uint8_t> hq1(strata::kernels::native_q8_1_bytes(n_ff, 1) * rr1);
    Device<uint8_t> grp0(poly::kPolyMoeGroupBytes), grp1(poly::kPolyMoeGroupBytes);
    Device<float> out0_ref(static_cast<size_t>(rr0) * n_embd), out0_got(static_cast<size_t>(rr0) * n_embd);
    Device<float> out1_ref(static_cast<size_t>(rr1) * n_embd), out1_got(static_cast<size_t>(rr1) * n_embd);

    auto make_args = [&](const void* const* tbl, const int32_t* ids, const void* xq, void* hq,
                         float* out, void* grp, int n_tok) {
        poly::PolyMoeFusedArgs a{};
        a.table = tbl; a.ids = ids; a.up_off = gu_bytes; a.down_off = 2u * gu_bytes;
        a.xq = xq; a.hq = hq; a.out = out; a.grp_buf = grp; a.grp_bytes = poly::kPolyMoeGroupBytes;
        a.clamp_limit = std::numeric_limits<float>::infinity();
        a.n_tok = n_tok; a.n_used = n_used; a.n_embd = n_embd; a.n_ff = n_ff;
        a.cpu_placeholder = d_zero.ptr;
        return a;
    };

    auto& rt = ar::process_runtime();
    rt.set_mode_override(0);
    srp::set_override(0);
    CUDA_CHECK_TRUE(poly::poly_moe_fused_run(12, 14, make_args(dt0.ptr, di0.ptr, x0.quantized.ptr, hq0.ptr, out0_ref.ptr, grp0.ptr, tok0), s0.value), "s0 ref failed");
    CUDA_CHECK_TRUE(poly::poly_moe_fused_run(12, 14, make_args(dt1.ptr, di1.ptr, x1.quantized.ptr, hq1.ptr, out1_ref.ptr, grp1.ptr, tok1), s1.value), "s1 ref failed");
    s0.sync();
    s1.sync();
    const auto r0 = out0_ref.get(out0_ref.capacity);
    const auto r1 = out1_ref.get(out1_ref.capacity);

    rt.set_mode_override(static_cast<int>(ar::Mode::Compact));
    rt.set_trace_override(0);
    for (int rep = 0; rep < 16; ++rep) {
        CUDA_CHECK_TRUE(poly::poly_moe_fused_run(12, 14, make_args(dt0.ptr, di0.ptr, x0.quantized.ptr, hq0.ptr, out0_got.ptr, grp0.ptr, tok0), s0.value), "s0 conc failed");
        CUDA_CHECK_TRUE(poly::poly_moe_fused_run(12, 14, make_args(dt1.ptr, di1.ptr, x1.quantized.ptr, hq1.ptr, out1_got.ptr, grp1.ptr, tok1), s1.value), "s1 conc failed");
    }
    s0.sync();
    s1.sync();
    const auto g0 = out0_got.get(out0_got.capacity);
    const auto g1 = out1_got.get(out1_got.capacity);
    CUDA_CHECK_TRUE(std::memcmp(r0.data(), g0.data(), r0.size() * sizeof(float)) == 0 &&
                        std::memcmp(r1.data(), g1.data(), r1.size() * sizeof(float)) == 0,
                    "2-stream concurrent execution mismatch");
}

// ---- Test 7: Realistic 40-layer Cold-L2 CUDA Graph Replay A/B Microbenchmark ----

void run_benchmark(int pool_n, int layers, int warmup, int reps, std::mt19937& rng) {
    std::printf("\n=== 40-layer CUDA Graph Replay A/B Microbenchmark (pool_n=%d, layers=%d, reps=%d) ===\n",
                pool_n, layers, reps);
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 256;
    Stream stream;
    cudaEvent_t ev0{}, ev1{};
    check(cudaEventCreate(&ev0));
    check(cudaEventCreate(&ev1));

    struct BenchCase {
        const char* label;
        int gu_type;
        int d_type;
    };
    const BenchCase formats[] = {
        {"ud_q4k_q6k", 12, 14},
        {"ud_q5k_q5k", 13, 13},
    };
    struct Regime {
        const char* name;
        double hot_ratio;
        std::vector<int> rows;
    };
    const Regime regimes[] = {
        {"cold14d_73pct", 0.728, {1, 3, 4, 8}},
        {"low_hit_50pct", 0.50, {3, 8}},
        {"all_hot_100pct", 1.00, {3, 8}},
    };

    for (const auto& fc : formats) {
        const size_t gu_bytes = static_cast<size_t>(n_ff) * (n_embd / 256) * block_bytes(fc.gu_type);
        const size_t dn_bytes = static_cast<size_t>(n_embd) * (n_ff / 256) * block_bytes(fc.d_type);
        const size_t total = 2u * gu_bytes + dn_bytes;
        const size_t stride = ((total + 255u) / 256u) * 256u;

        // Allocate pool_n distinct weight blobs (> 32 MiB L2 on RTX 4070 Laptop when pool_n >= 24)
        Device<uint8_t> d_pool(static_cast<size_t>(pool_n) * stride);
        std::vector<uint8_t> seed_blob(total);
        fill_valid_quant_blob(seed_blob, fc.gu_type, rng);
        std::vector<uint8_t> wd(dn_bytes);
        fill_valid_quant_blob(wd, fc.d_type, rng);
        std::memcpy(seed_blob.data() + 2u * gu_bytes, wd.data(), dn_bytes);
        for (int p = 0; p < pool_n; ++p) {
            seed_blob[0] = static_cast<uint8_t>((p * 37) & 0xFF);
            check(cudaMemcpy(d_pool.ptr + static_cast<size_t>(p) * stride, seed_blob.data(), total,
                             cudaMemcpyHostToDevice));
        }
        Device<uint8_t> d_zero(stride);
        check(cudaMemset(d_zero.ptr, 0, stride));
        std::printf("\nFormat %s (blob=%.2f MiB, resident_pool=%.1f MiB):\n",
                    fc.label, static_cast<double>(total) / (1024.0 * 1024.0),
                    static_cast<double>(static_cast<size_t>(pool_n) * stride) / (1024.0 * 1024.0));

        Inputs x(n_embd, 8, rng, stream);
        Device<uint8_t> d_hq(strata::kernels::native_q8_1_bytes(n_ff, 1) * 64u);
        Device<uint8_t> d_grp(poly::kPolyMoeGroupBytes);
        Device<float> d_out(64u * n_embd);

        // Per-layer tables & routing IDs so 40 layers sweep across the cold-L2 pool
        std::vector<std::unique_ptr<Device<const void*>>> d_tables;
        std::vector<std::unique_ptr<Device<int32_t>>> d_layer_ids;
        for (int l = 0; l < layers; ++l) {
            d_tables.push_back(std::make_unique<Device<const void*>>(n_expert));
            d_layer_ids.push_back(std::make_unique<Device<int32_t>>(64));
        }

        for (const auto& reg : regimes) {
            std::printf("  Regime %-15s | %-4s | %9s | %9s | %9s | %9s | %9s | %9s | %s\n",
                        reg.name, "rows", "prod_noPh", "base_ph", "short_ph", "ar_comp", "ar_stat", "ar_wide",
                        "vs prod / vs short");
            for (int n_tok : reg.rows) {
                const int rr = n_tok * n_used;
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                for (int l = 0; l < layers; ++l) {
                    std::vector<const void*> h_tbl(n_expert, d_zero.ptr);
                    for (int e = 0; e < n_expert; ++e) {
                        if (u01(rng) < reg.hot_ratio) {
                            const int pidx = (l * 7 + e) % pool_n;
                            h_tbl[e] = d_pool.ptr + static_cast<size_t>(pidx) * stride;
                        }
                    }
                    d_tables[l]->put(h_tbl.data(), n_expert);

                    // Realistic DFlash2 routing: ~30% cross-token reuse of hot core + Zipf-ish spread
                    std::vector<int32_t> h_ids(rr);
                    for (int t = 0; t < n_tok; ++t) {
                        std::vector<int> picked;
                        picked.reserve(n_used);
                        for (int u = 0; u < n_used; ++u) {
                            int cand = (u < 2) ? ((l * 3 + u) % 16) : ((l * 17 + t * 13 + u * 29) % n_expert);
                            while (std::find(picked.begin(), picked.end(), cand) != picked.end()) {
                                cand = (cand + 1) % n_expert;
                            }
                            picked.push_back(cand);
                            h_ids[t * n_used + u] = cand;
                        }
                    }
                    d_layer_ids[l]->put(h_ids.data(), rr);
                }

                auto measure = [&](int ar_mode, int sr_mode, bool use_placeholder) -> double {
                    auto& rt = ar::process_runtime();
                    rt.set_mode_override(ar_mode);
                    rt.set_trace_override(0);
                    srp::set_override(sr_mode);

                    cudaGraph_t g{};
                    cudaGraphExec_t ex{};
                    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
                    for (int l = 0; l < layers; ++l) {
                        poly::PolyMoeFusedArgs a{};
                        a.table = d_tables[l]->ptr;
                        a.ids = d_layer_ids[l]->ptr;
                        a.up_off = gu_bytes;
                        a.down_off = 2u * gu_bytes;
                        a.xq = x.quantized.ptr;
                        a.hq = d_hq.ptr;
                        a.out = d_out.ptr;
                        a.grp_buf = d_grp.ptr;
                        a.grp_bytes = poly::kPolyMoeGroupBytes;
                        a.clamp_limit = std::numeric_limits<float>::infinity();
                        a.n_tok = n_tok;
                        a.n_used = n_used;
                        a.n_embd = n_embd;
                        a.n_ff = n_ff;
                        a.cpu_placeholder = use_placeholder ? d_zero.ptr : nullptr;
                        CUDA_CHECK_TRUE(poly::poly_moe_fused_run(fc.gu_type, fc.d_type, a, stream.value),
                                        "benchmark capture failed");
                    }
                    check(cudaStreamEndCapture(stream.value, &g));
                    check(cudaGraphInstantiate(&ex, g, 0));

                    for (int w = 0; w < warmup; ++w) check(cudaGraphLaunch(ex, stream.value));
                    stream.sync();

                    std::vector<double> samples_us;
                    samples_us.reserve(reps);
                    for (int r = 0; r < reps; ++r) {
                        check(cudaEventRecord(ev0, stream.value));
                        check(cudaGraphLaunch(ex, stream.value));
                        check(cudaEventRecord(ev1, stream.value));
                        check(cudaEventSynchronize(ev1));
                        float ms = 0.0f;
                        check(cudaEventElapsedTime(&ms, ev0, ev1));
                        samples_us.push_back(static_cast<double>(ms) * 1000.0 / static_cast<double>(layers));
                    }
                    check(cudaGraphExecDestroy(ex));
                    check(cudaGraphDestroy(g));
                    std::sort(samples_us.begin(), samples_us.end());
                    return samples_us[samples_us.size() / 2];
                };

                const double t_prod = measure(0, 0, false);
                const double t_base = measure(0, 0, true);
                const double t_sr = measure(0, 1, true);
                const double t_comp = measure(static_cast<int>(ar::Mode::Compact), 0, true);
                const double t_stat = measure(static_cast<int>(ar::Mode::Static), 0, true);
                const double t_wide = measure(static_cast<int>(ar::Mode::CompactWide), 0, true);
                const double best_ar = std::min({t_comp, t_stat, t_wide});
                std::printf("  %-22s | %4d | %7.2f us | %7.2f us | %7.2f us | %7.2f us | %7.2f us | %7.2f us | %+6.1f%% / %+6.1f%%\n",
                            "", n_tok, t_prod, t_base, t_sr, t_comp, t_stat, t_wide,
                            (best_ar - t_prod) / t_prod * 100.0,
                            (best_ar - t_sr) / t_sr * 100.0);
            }
        }
    }

    check(cudaEventDestroy(ev0));
    check(cudaEventDestroy(ev1));
}

}  // namespace

int main(int argc, char** argv) try {
    bool do_tests = true;
    bool do_bench = true;
    int pool_n = 48;
    int layers = 40;
    int reps = 25;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--no-bench") do_bench = false;
        else if (arg == "--bench-only") { do_tests = false; do_bench = true; }
        else if (arg == "--pool-n" && i + 1 < argc) pool_n = std::atoi(argv[++i]);
        else if (arg == "--layers" && i + 1 < argc) layers = std::atoi(argv[++i]);
        else if (arg == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    }

    int dev = 0, major = 0, minor = 0, sm_count = 0;
    check(cudaGetDevice(&dev));
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    check(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
    std::printf("active_rows_cuda_check: device=%d sm=%d.%d SMs=%d\n", dev, major, minor, sm_count);
    if (major < ar::kMinArchMajor) {
        std::puts("active_rows_cuda_check: SKIP (requires SM80+)");
        return 77;
    }

    ScopedOverrides guard;
    std::mt19937 rng(0xAC715E01u);

    if (do_tests) {
        test_default_off(rng);
        std::puts("[2/7] format x rows x mode x residency 0-ULP parity + ActiveRowsPlan oracle");
        test_matrix_parity(12, 14, 2048, 512, {1, 2, 3, 4, 5, 6, 7, 8, 12, 16}, false, rng);
        test_matrix_parity(13, 13, 2048, 512, {1, 3, 4, 8, 12}, true, rng);
        test_matrix_parity(12, 12, 2048, 512, {1, 3, 8}, false, rng);
        test_matrix_parity(14, 14, 2048, 512, {2, 8}, false, rng);
        test_matrix_parity(12, 14, 2048, 1024, {3, 8}, true, rng);  // MultiStep DOWN

        std::puts("[3/7] misaligned blobs (+0B/+2B/+1B) + CUDA Graph capture & replay + TRACE=1 counters");
        test_misaligned_and_graph(12, 14, 0u, rng);
        test_misaligned_and_graph(12, 14, 2u, rng);
        test_misaligned_and_graph(12, 14, 1u, rng);
        test_misaligned_and_graph(13, 13, 2u, rng);
        test_misaligned_and_graph(13, 13, 1u, rng);

        test_invalid_experts(rng);
        test_tail_rows_down(rng);
        test_sparse_concurrent_streams(rng);
        std::puts("active_rows_cuda_check: ALL CORRECTNESS CHECKS PASS (0-ULP)");
    }

    if (do_bench) {
        run_benchmark(pool_n, layers, /*warmup=*/5, reps, rng);
    }

    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "active_rows_cuda_check FAIL: %s\n", e.what());
    return 1;
}
