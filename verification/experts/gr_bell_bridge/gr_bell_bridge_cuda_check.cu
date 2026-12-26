// Real Windows/Linux NVIDIA CUDA device regression & 40-layer CUDA Graph A/B microbenchmark
// for the gr_bell_bridge vertical slice (MOE_TURBO_GR_BELL_BRIDGE).
//
// Verifies on real RTX 4070 Laptop (sm_89) / SM80+ hardware:
//  1. Counter reset prior to the first device launch.
//  2. Strict 0-ULP bit-exact parity (memcmp == 0) of gr_bell_bridge_launch() +
//     gr_bell_deferred_xq_quant_launch() + gr_bell_shgate_bf16_launch() against the exact
//     real native baseline sequences:
//       - rows = 1..8 (single bell):
//           q4_gr_down_silu_quant(lo_xq=gr_lo_q8) -> q4_gr_up_gate_mean_quant ->
//           gemv_pair(BF16) -> route_rows -> count_picks -> bell_ring -> poly_moe_group_run
//         vs:
//           q4_gr_down_silu_quant(lo_xq=nullptr) -> gr_bell_bridge_launch(inline lo quant) ->
//           gr_bell_deferred_xq_quant_launch + gr_bell_shgate_bf16_launch
//       - rows = 9..16 (one 128-job bell):
//           q4_gr_down_q8_mma(lo_xq=gr_lo_q8) -> wide_mmvq::run(Q8_0) -> q4_gr_gate_mean_quant ->
//           gemv_pair(BF16) -> route_rows -> count_picks -> bell_ring -> poly_moe_group_run
//         vs:
//           q4_gr_down_q8_mma(lo_xq=gr_lo_q8) -> gr_bell_bridge_launch(prequantized input) ->
//           gr_bell_deferred_xq_quant_launch + gr_bell_shgate_bf16_launch
//     covering mixed (~72% hot), all-hot (0 cold), all-cold (max cold + uint32 wrap 0xffffffff -> 1),
//     abort == 1 suppression, exact routing ties,
//     and degenerate NaN row sanitation.
//  3. Live 40-layer CUDA Graph capture & 3x replay with live host doorbell thread:
//       - rows = 8 short rows + multi-stream side_st_ CUDA Graph fork/join DAG (120 rings verified)
//       - rows = 15 and 16 + multi-stream side_st_ CUDA Graph fork/join DAG (240 bell rings verified)
//  4. Concurrent 2-stream multi-instance isolation (independent counter blocks, zero cross-stream race).
//  5. Synthetic 40-layer CUDA Graph timing A/B (rows = 1, 4, 8, 12, 15, 16) comparing:
//       - Baseline (un-fused GR-up + router + bell)
//       - 15A early_dispatch (rows = 1..8)
//       - gr_bell_bridge (kernel completion and total with deferred xq + side_st_ sh_gate)
//
// Pass --no-bench to run correctness checks only.

#include "inference/experts/early_dispatch/cuda/api.hpp"
#include "inference/experts/early_dispatch/policy/gate.hpp"
#include "inference/experts/gr_bell_bridge/cuda/api.hpp"
#include "inference/experts/gr_bell_bridge/policy/gate.hpp"
#include "inference/experts/gr_bell_bridge/reference/cpu_reference.hpp"
#include "moe_grouped.hpp"
#include "qwen4_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "wide_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace poly = strata::poly;
namespace gbb = moe_turbo::experts::gr_bell_bridge;
namespace ed = moe_turbo::experts::early_dispatch;
namespace ref = moe_turbo::experts::gr_bell_bridge::ref;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("CHECK FAILED: ") + msg);
}

struct CudaStream {
    cudaStream_t s{};
    CudaStream() { ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate"); }
    ~CudaStream() { if (s) cudaStreamDestroy(s); }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
};

struct CudaEvent {
    cudaEvent_t e{};
    explicit CudaEvent(unsigned flags = cudaEventDisableTiming) {
        ck(cudaEventCreateWithFlags(&e, flags), "cudaEventCreate");
    }
    ~CudaEvent() { if (e) cudaEventDestroy(e); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
};

struct DevBuf {
    void* p = nullptr;
    explicit DevBuf(std::size_t bytes) { ck(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    template <typename T> T* as() const noexcept { return static_cast<T*>(p); }
};

struct HostMappedBuf {
    void* p = nullptr;
    explicit HostMappedBuf(std::size_t bytes) {
        ck(cudaHostAlloc(&p, bytes, cudaHostAllocMapped), "cudaHostAlloc");
    }
    ~HostMappedBuf() { if (p) cudaFreeHost(p); }
    HostMappedBuf(const HostMappedBuf&) = delete;
    HostMappedBuf& operator=(const HostMappedBuf&) = delete;
    template <typename T> T* as() const noexcept { return static_cast<T*>(p); }
    template <typename T> T* dev() const {
        void* dp = nullptr;
        ck(cudaHostGetDevicePointer(&dp, p, 0), "cudaHostGetDevicePointer");
        return static_cast<T*>(dp);
    }
};

double median_ms(std::vector<float>& samples) {
    std::sort(samples.begin(), samples.end());
    return static_cast<double>(samples[samples.size() / 2]);
}

void check_bell_exact(const poly::ExpertBell& a, const std::uint32_t seq_a[2],
                      const poly::ExpertBell& b, const std::uint32_t seq_b[2],
                      const char* ctx) {
    if (seq_a[0] != seq_b[0] || seq_a[1] != seq_b[1]) {
        std::fprintf(stderr, "%s: seq mismatch ref=(%u,%u) cand=(%u,%u)\n",
                     ctx, seq_a[0], seq_a[1], seq_b[0], seq_b[1]);
        throw std::runtime_error("bell seq mismatch");
    }
    require(a.ring == b.ring, "physical host ring mismatch");
    if (seq_a[1] == 0u) {
        require(a.ring == 0u, "unexpected host ring on an aborted or empty layer");
        return;
    }
    require(a.ring == seq_a[1], "physical and device sequence mismatch");
    if (a.layer != b.layer || a.n != b.n || a.rows != b.rows) {
        std::fprintf(stderr, "%s: bell hdr mismatch ref=(r=%u,l=%d,n=%d,rows=%d) cand=(r=%u,l=%d,n=%d,rows=%d)\n",
                     ctx, a.ring, a.layer, a.n, a.rows, b.ring, b.layer, b.n, b.rows);
        throw std::runtime_error("bell header mismatch");
    }
    for (int i = 0; i < a.n; ++i) {
        if (a.e[i] != b.e[i] || a.row[i] != b.row[i] ||
            ref::f32_to_u32(a.w[i]) != ref::f32_to_u32(b.w[i])) {
            std::fprintf(stderr, "%s: job[%d] mismatch ref=(e=%d,r=%d,w=%08x) cand=(e=%d,r=%d,w=%08x)\n",
                         ctx, i, a.e[i], a.row[i], ref::f32_to_u32(a.w[i]),
                         b.e[i], b.row[i], ref::f32_to_u32(b.w[i]));
            throw std::runtime_error("bell job mismatch");
        }
    }
}

void check_groups_exact(const poly::PolyMoeGroups& a, const poly::PolyMoeGroups& b, int count, const char* ctx) {
    if (a.n_groups != b.n_groups) {
        std::fprintf(stderr, "%s: n_groups mismatch ref=%d cand=%d\n", ctx, a.n_groups, b.n_groups);
        throw std::runtime_error("PolyMoeGroups n_groups mismatch");
    }
    for (int g = 0; g < a.n_groups; ++g) {
        if (a.grp_expert[g] != b.grp_expert[g] || a.grp_start[g] != b.grp_start[g]) {
            throw std::runtime_error(std::string(ctx) + ": PolyMoeGroups header mismatch");
        }
    }
    if (a.grp_start[a.n_groups] != b.grp_start[b.n_groups]) {
        throw std::runtime_error(std::string(ctx) + ": PolyMoeGroups sentinel mismatch");
    }
    for (int i = 0; i < count; ++i) {
        if (a.ent_slot[i] != b.ent_slot[i] || a.ent_tok[i] != b.ent_tok[i]) {
            throw std::runtime_error(std::string(ctx) + ": PolyMoeGroups entry mismatch");
        }
    }
}

void verify_0ulp_parity(CudaStream& st, CudaStream& side_st) {
    constexpr int kMaxR = gbb::kMaxRows;
    constexpr int kE = gbb::kExperts;
    constexpr int kU = gbb::kUsed;
    constexpr int kD = gbb::kEmbd;
    constexpr int kHc = gbb::kHc;
    constexpr int kHcDim = gbb::kHcDim;
    constexpr int kHcLr = gbb::kHcLr;
    constexpr int kDownOut = kHcLr + kHc;

    poly::wide_mmvq::warm();

    std::mt19937 rng(0x20260416u);
    std::uniform_real_distribution<float> dist(-1.25f, 1.25f);
    std::uniform_int_distribution<int> qdist(-127, 127);

    std::vector<ref::Q80Block> h_wdown(static_cast<std::size_t>(kDownOut) * (kHcDim / 32));
    for (auto& b : h_wdown) {
        b.d = ref::f32_to_f16_rne(0.015f * dist(rng));
        for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<int8_t>(qdist(rng));
    }
    std::vector<ref::Q80Block> h_wup(static_cast<std::size_t>(kHcDim) * (kHcLr / 32));
    for (auto& b : h_wup) {
        b.d = ref::f32_to_f16_rne(0.02f * dist(rng));
        for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<int8_t>(qdist(rng));
    }
    std::vector<std::uint16_t> h_wg(static_cast<std::size_t>(kE) * kD);
    std::vector<std::uint16_t> h_wsh(kD);
    for (auto& v : h_wg) v = ref::f32_to_bf16_rne(dist(rng));
    for (auto& v : h_wsh) v = ref::f32_to_bf16_rne(dist(rng));
    // Exact ties among experts 5, 37, and 199
    for (int d = 0; d < kD; ++d) {
        h_wg[37u * kD + d] = h_wg[5u * kD + d];
        h_wg[199u * kD + d] = h_wg[5u * kD + d];
    }

    const std::size_t xn_q8_bytes = static_cast<std::size_t>(kMaxR) * strata::kernels::native_q8_1_bytes(kHcDim);
    const std::size_t lo_q8_bytes = static_cast<std::size_t>(kMaxR) * strata::kernels::native_q8_1_bytes(kHcLr);
    const std::size_t xq_bytes = static_cast<std::size_t>(kMaxR) * strata::kernels::native_q8_1_bytes(kD);

    DevBuf d_wdown(h_wdown.size() * sizeof(ref::Q80Block));
    DevBuf d_wup(h_wup.size() * sizeof(ref::Q80Block));
    DevBuf d_wg(h_wg.size() * sizeof(std::uint16_t));
    DevBuf d_wsh(h_wsh.size() * sizeof(std::uint16_t));

    DevBuf d_gr_xn(static_cast<std::size_t>(kMaxR) * kHcDim * sizeof(float));
    DevBuf d_q8(xn_q8_bytes);
    DevBuf d_lo_ref(static_cast<std::size_t>(kMaxR) * kHcLr * sizeof(float));
    DevBuf d_lo_cand(static_cast<std::size_t>(kMaxR) * kHcLr * sizeof(float));
    DevBuf d_lo_q8_ref(lo_q8_bytes);
    DevBuf d_lo_q8_cand(lo_q8_bytes);
    DevBuf d_inj_ref(static_cast<std::size_t>(kMaxR) * kHc * sizeof(float));
    DevBuf d_inj_cand(static_cast<std::size_t>(kMaxR) * kHc * sizeof(float));
    DevBuf d_gr_gate_ref(static_cast<std::size_t>(kMaxR) * kHcDim * sizeof(float));
    DevBuf d_gr_gate_cand(static_cast<std::size_t>(kMaxR) * kHcDim * sizeof(float));
    DevBuf d_gr_q8_cnt(64 * sizeof(unsigned));
    DevBuf d_bridge_cnt(gbb::kCounterWords * sizeof(std::uint32_t));

    DevBuf d_xn_ref(static_cast<std::size_t>(kMaxR) * kD * sizeof(float));
    DevBuf d_xn_cand(static_cast<std::size_t>(kMaxR) * kD * sizeof(float));
    DevBuf d_xq_ref(xq_bytes);
    DevBuf d_xq_cand(xq_bytes);
    DevBuf d_rl_ref(static_cast<std::size_t>(kMaxR) * kE * sizeof(float));
    DevBuf d_rl_cand(static_cast<std::size_t>(kMaxR) * kE * sizeof(float));
    DevBuf d_sg_ref(kMaxR * sizeof(float));
    DevBuf d_sg_cand(kMaxR * sizeof(float));
    DevBuf d_ids_ref(static_cast<std::size_t>(kMaxR) * kU * sizeof(std::int32_t));
    DevBuf d_ids_cand(static_cast<std::size_t>(kMaxR) * kU * sizeof(std::int32_t));
    DevBuf d_wts_ref(static_cast<std::size_t>(kMaxR) * kU * sizeof(float));
    DevBuf d_wts_cand(static_cast<std::size_t>(kMaxR) * kU * sizeof(float));
    DevBuf d_use_ref(kE * sizeof(std::int32_t));
    DevBuf d_use_cand(kE * sizeof(std::int32_t));
    DevBuf d_slots(kE * sizeof(void*));
    DevBuf d_dummy_expert(64);
    DevBuf d_seq_ref(4 * sizeof(std::uint32_t));
    DevBuf d_seq_cand(4 * sizeof(std::uint32_t));
    DevBuf d_grp_ref(poly::kPolyMoeGroupBytes);
    DevBuf d_grp_cand(poly::kPolyMoeGroupBytes);

    HostMappedBuf h_hx_ref(static_cast<std::size_t>(kMaxR) * kD * sizeof(float));
    HostMappedBuf h_hx_cand(static_cast<std::size_t>(kMaxR) * kD * sizeof(float));
    HostMappedBuf h_bell_ref(sizeof(poly::ExpertBell));
    HostMappedBuf h_bell_cand(sizeof(poly::ExpertBell));

    ck(cudaMemcpy(d_wdown.p, h_wdown.data(), h_wdown.size() * sizeof(ref::Q80Block), cudaMemcpyHostToDevice), "h2d wdown");
    ck(cudaMemcpy(d_wup.p, h_wup.data(), h_wup.size() * sizeof(ref::Q80Block), cudaMemcpyHostToDevice), "h2d wup");
    ck(cudaMemcpy(d_wg.p, h_wg.data(), h_wg.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice), "h2d wg");
    ck(cudaMemcpy(d_wsh.p, h_wsh.data(), h_wsh.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice), "h2d wsh");
    ck(cudaMemset(d_gr_q8_cnt.p, 0, 64 * sizeof(unsigned)), "zero gr_q8_cnt");
    ck(cudaMemset(d_bridge_cnt.p, 0, gbb::kCounterWords * sizeof(std::uint32_t)), "zero bridge_cnt");

    CudaEvent ev_fork, ev_done;

    static_assert(poly::kBellJobs == gbb::kMaxBellJobs);
    enum class Regime { Mixed, AllHot, AllCold, Abort };

    for (Regime reg : {Regime::Mixed, Regime::AllHot, Regime::AllCold, Regime::Abort}) {
        std::vector<const void*> h_slots(kE, nullptr);
        for (int e = 0; e < kE; ++e) {
            bool res = false;
            if (reg == Regime::AllHot) res = true;
            else if (reg == Regime::AllCold) res = false;
            else if (reg == Regime::Mixed) res = ((e * 13 + 5) % 10 < 7);
            else res = ((e & 1) != 0);
            h_slots[static_cast<std::size_t>(e)] = res ? d_dummy_expert.p : nullptr;
        }
        ck(cudaMemcpy(d_slots.p, h_slots.data(), h_slots.size() * sizeof(void*), cudaMemcpyHostToDevice), "h2d slots");

        for (int rows = 1; rows <= kMaxR; ++rows) {
            const bool wide = rows > gbb::kShortRows;
            std::vector<float> h_gr_xn(static_cast<std::size_t>(rows) * kHcDim);
            for (auto& v : h_gr_xn) v = dist(rng);
            if (rows == 2 && reg == Regime::Mixed) {
                for (int d = 0; d < kHcDim; ++d) {
                    h_gr_xn[static_cast<std::size_t>(kHcDim + d)] = std::numeric_limits<float>::quiet_NaN();
                }
            }
            ck(cudaMemcpy(d_gr_xn.p, h_gr_xn.data(), h_gr_xn.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d gr_xn");

            ck(cudaMemset(d_use_ref.p, 0, kE * sizeof(std::int32_t)), "zero use_ref");
            ck(cudaMemset(d_use_cand.p, 0, kE * sizeof(std::int32_t)), "zero use_cand");
            ck(cudaMemset(d_grp_ref.p, 0xA5, poly::kPolyMoeGroupBytes), "poison grp_ref");
            ck(cudaMemset(d_grp_cand.p, 0x5A, poly::kPolyMoeGroupBytes), "poison grp_cand");
            std::memset(h_bell_ref.p, 0, sizeof(poly::ExpertBell));
            std::memset(h_bell_cand.p, 0, sizeof(poly::ExpertBell));
            std::memset(h_hx_ref.p, 0xCC, static_cast<std::size_t>(rows) * kD * sizeof(float));
            std::memset(h_hx_cand.p, 0x33, static_cast<std::size_t>(rows) * kD * sizeof(float));

            const std::uint32_t init_seq[4] = {(reg == Regime::AllCold) ? 0xffffffffu : 17u, 0u, 0u, 0u};
            ck(cudaMemcpy(d_seq_ref.p, init_seq, sizeof(init_seq), cudaMemcpyHostToDevice), "init seq_ref");
            ck(cudaMemcpy(d_seq_cand.p, init_seq, sizeof(init_seq), cudaMemcpyHostToDevice), "init seq_cand");
            ck(cudaStreamSynchronize(nullptr), "publish parity inputs to nonblocking streams");
            strata::kernels::native_quantize_q8_1(d_gr_xn.as<float>(), d_q8.p, kHcDim, rows, st.s);

            if (reg == Regime::Abort) {
                h_bell_ref.as<poly::ExpertBell>()->abort = 1u;
                h_bell_cand.as<poly::ExpertBell>()->abort = 1u;
            }

            // ---- Baseline path ----
            if (!wide) {
                require(poly::q4_gr_down_silu_quant(gbb::kTypeQ8_0, d_wdown.p, d_q8.p, d_gr_xn.as<float>(),
                                                    d_lo_ref.as<float>(), d_lo_q8_ref.p, d_inj_ref.as<float>(),
                                                    d_gr_q8_cnt.as<unsigned>(), kHcDim, kHcLr, kHc, true, rows, st.s),
                        "baseline q4_gr_down_silu_quant");
                require(poly::q4_gr_up_gate_mean_quant(gbb::kTypeQ8_0, d_wup.p, d_lo_q8_ref.p, d_lo_ref.as<float>(),
                                                       d_gr_xn.as<float>(), d_xn_ref.as<float>(), d_xq_ref.p,
                                                       d_gr_q8_cnt.as<unsigned>(), kD, kHc, kHcLr, rows, st.s),
                        "baseline q4_gr_up_gate_mean_quant");
            } else {
                require(poly::q4_gr_down_q8_mma(d_wdown.p, d_q8.p, d_lo_ref.as<float>(), d_lo_q8_ref.p,
                                                d_inj_ref.as<float>(), d_gr_gate_ref.as<float>(),
                                                static_cast<std::size_t>(rows) * kHcDim,
                                                kHcDim, kHcLr, kHc, true, rows, st.s),
                        "baseline q4_gr_down_q8_mma");
                require(poly::wide_mmvq::run(gbb::kTypeQ8_0, d_wup.p, d_lo_q8_ref.p, d_gr_gate_ref.as<float>(),
                                             kHcLr, kHcDim, rows, st.s, true),
                        "baseline wide_mmvq::run(Q8_0)");
                poly::q4_gr_gate_mean_quant(d_gr_xn.as<float>(), d_gr_gate_ref.as<float>(),
                                            d_xn_ref.as<float>(), d_xq_ref.p, kD, kHc, rows, st.s);
            }
            poly::gemv_pair(/*type=bf16*/ 1, d_wg.p, d_wsh.p, d_xn_ref.as<float>(), d_rl_ref.as<float>(),
                            d_sg_ref.as<float>(), kD, kE, 1, rows, st.s);
            poly::route_rows(d_rl_ref.as<float>(), kE, kU, rows, 0, 1.0f, nullptr, nullptr, true, 0.0f,
                             d_ids_ref.as<std::int32_t>(), d_wts_ref.as<float>(), st.s, 0, 0.0f, 2, false, nullptr, 0);
            poly::count_picks(d_ids_ref.as<std::int32_t>(), rows * kU, kE, d_use_ref.as<std::int32_t>(), st.s);
            poly::bell_ring(d_slots.as<const void*>(), d_ids_ref.as<std::int32_t>(), d_wts_ref.as<float>(),
                            kE, kU, kU, 11, d_xn_ref.as<float>(), h_hx_ref.dev<float>(), kD,
                            h_bell_ref.dev<poly::ExpertBell>(), d_seq_ref.as<std::uint32_t>(), st.s, rows,
                            false, nullptr);
            if (rows >= 2) {
                poly::poly_moe_group_run(d_ids_ref.as<std::int32_t>(), rows * kU, kU, d_grp_ref.p, st.s);
            }

            // ---- Candidate gr_bell_bridge path (with side_st_ fork/join for sh_gate_inp) ----
            const void* lo_xq_for_bridge = nullptr;
            if (!wide) {
                require(poly::q4_gr_down_silu_quant(gbb::kTypeQ8_0, d_wdown.p, d_q8.p, d_gr_xn.as<float>(),
                                                    d_lo_cand.as<float>(), nullptr, d_inj_cand.as<float>(),
                                                    d_gr_q8_cnt.as<unsigned>(), kHcDim, kHcLr, kHc, true, rows, st.s),
                        "cand q4_gr_down_silu_quant(no lo_xq)");
            } else {
                require(poly::q4_gr_down_q8_mma(d_wdown.p, d_q8.p, d_lo_cand.as<float>(), d_lo_q8_cand.p,
                                                d_inj_cand.as<float>(), d_gr_gate_cand.as<float>(),
                                                static_cast<std::size_t>(rows) * kHcDim,
                                                kHcDim, kHcLr, kHc, true, rows, st.s),
                        "cand q4_gr_down_q8_mma");
                lo_xq_for_bridge = d_lo_q8_cand.p;
            }
            poly::GrBellBridgeArgs bargs{};
            bargs.w_up = d_wup.p;
            bargs.lo_xq = lo_xq_for_bridge;
            bargs.lo_f32 = d_lo_cand.as<float>();
            bargs.gr_xn = d_gr_xn.as<float>();
            bargs.w_gate = d_wg.p;
            bargs.xn = d_xn_cand.as<float>();
            bargs.hx = h_hx_cand.dev<float>();
            bargs.part_buf = d_gr_gate_cand.as<float>();
            bargs.rl = d_rl_cand.as<float>();
            bargs.slots = d_slots.as<const void*>();
            bargs.ids = d_ids_cand.as<std::int32_t>();
            bargs.wts = d_wts_cand.as<float>();
            bargs.bell = h_bell_cand.dev<poly::ExpertBell>();
            bargs.seq = d_seq_cand.as<std::uint32_t>();
            bargs.uses = d_use_cand.as<std::int32_t>();
            bargs.cnt = d_bridge_cnt.as<std::uint32_t>();
            bargs.grp_out = (rows >= 2) ? d_grp_cand.as<poly::PolyMoeGroups>() : nullptr;
            bargs.layer = 11;
            bargs.rows = rows;
            bargs.trace = true;
            require(poly::gr_bell_bridge_launch(bargs, st.s), "gr_bell_bridge_launch");

            // Post-bell side_st_ fork for sh_gate_inp + deferred xq_ quant on st_
            ck(cudaEventRecord(ev_fork.e, st.s), "ev_fork rec");
            ck(cudaStreamWaitEvent(side_st.s, ev_fork.e, 0), "side wait fork");
            require(poly::gr_bell_shgate_bf16_launch(d_wsh.p, d_xn_cand.as<float>(), d_sg_cand.as<float>(),
                                                     kD, rows, true, side_st.s),
                    "gr_bell_shgate_bf16_launch");
            require(poly::gr_bell_deferred_xq_quant_launch(d_xn_cand.as<float>(), d_xq_cand.p, kD, rows, true, st.s),
                    "gr_bell_deferred_xq_quant_launch");
            ck(cudaEventRecord(ev_done.e, side_st.s), "ev_done rec");
            ck(cudaStreamWaitEvent(st.s, ev_done.e, 0), "st wait side");
            ck(cudaStreamSynchronize(st.s), "sync parity");

            // ---- Verify 0-ULP memcmp across ALL outputs ----
            const std::size_t xn_bytes = static_cast<std::size_t>(rows) * kD * sizeof(float);
            const std::size_t row_xq_bytes = static_cast<std::size_t>(rows) * strata::kernels::native_q8_1_bytes(kD);
            const std::size_t rl_bytes = static_cast<std::size_t>(rows) * kE * sizeof(float);
            const std::size_t sg_bytes = static_cast<std::size_t>(rows) * sizeof(float);
            const std::size_t id_bytes = static_cast<std::size_t>(rows) * kU * sizeof(std::int32_t);
            const std::size_t wt_bytes = static_cast<std::size_t>(rows) * kU * sizeof(float);
            const std::size_t use_bytes = static_cast<std::size_t>(kE) * sizeof(std::int32_t);

            std::vector<uint8_t> a_buf(std::max({xn_bytes, row_xq_bytes, rl_bytes, poly::kPolyMoeGroupBytes}));
            std::vector<uint8_t> b_buf(a_buf.size());

            auto cmp_dev = [&](const void* da, const void* db, std::size_t bytes, const char* name) {
                ck(cudaMemcpy(a_buf.data(), da, bytes, cudaMemcpyDeviceToHost), name);
                ck(cudaMemcpy(b_buf.data(), db, bytes, cudaMemcpyDeviceToHost), name);
                if (std::memcmp(a_buf.data(), b_buf.data(), bytes) != 0) {
                    std::fprintf(stderr, "0-ULP MISMATCH in %s (rows=%d reg=%d)\n", name, rows, int(reg));
                    throw std::runtime_error(std::string("0-ULP mismatch: ") + name);
                }
            };

            cmp_dev(d_lo_ref.p, d_lo_cand.p, rows * kHcLr * sizeof(float), "down_f32");
            cmp_dev(d_inj_ref.p, d_inj_cand.p, rows * kHc * sizeof(float), "down_inject");
            if (wide) {
                cmp_dev(d_lo_q8_ref.p, d_lo_q8_cand.p,
                        rows * strata::kernels::native_q8_1_bytes(kHcLr), "down_q8_1");
            }
            cmp_dev(d_xn_ref.p, d_xn_cand.p, xn_bytes, "xn");
            cmp_dev(d_xq_ref.p, d_xq_cand.p, row_xq_bytes, "xq_q8_1");
            cmp_dev(d_rl_ref.p, d_rl_cand.p, rl_bytes, "rl");
            cmp_dev(d_sg_ref.p, d_sg_cand.p, sg_bytes, "sg");
            cmp_dev(d_ids_ref.p, d_ids_cand.p, id_bytes, "ids");
            cmp_dev(d_wts_ref.p, d_wts_cand.p, wt_bytes, "wts");
            cmp_dev(d_use_ref.p, d_use_cand.p, use_bytes, "uses");

            std::uint32_t s0_ref[2], s0_cand[2];
            ck(cudaMemcpy(s0_ref, d_seq_ref.p, sizeof(s0_ref), cudaMemcpyDeviceToHost), "d2h seq0 ref");
            ck(cudaMemcpy(s0_cand, d_seq_cand.p, sizeof(s0_cand), cudaMemcpyDeviceToHost), "d2h seq0 cand");
            check_bell_exact(*h_bell_ref.as<poly::ExpertBell>(), s0_ref,
                             *h_bell_cand.as<poly::ExpertBell>(), s0_cand, "bell0");
            if (s0_ref[1] != 0u) {
                require(std::memcmp(h_hx_ref.p, h_hx_cand.p,
                                    static_cast<std::size_t>(rows) * kD * sizeof(float)) == 0,
                        "shared input mismatch");
            }
            if (rows >= 2) {
                poly::PolyMoeGroups ga{}, gb{};
                ck(cudaMemcpy(&ga, d_grp_ref.p, sizeof(ga), cudaMemcpyDeviceToHost), "d2h grp_ref");
                ck(cudaMemcpy(&gb, d_grp_cand.p, sizeof(gb), cudaMemcpyDeviceToHost), "d2h grp_cand");
                check_groups_exact(ga, gb, rows * kU, "PolyMoeGroups");
            }

            // Verify self-reset of all 16 arrival counter words
            std::uint32_t cnt_chk[gbb::kCounterWords] = {};
            ck(cudaMemcpy(cnt_chk, d_bridge_cnt.p, sizeof(cnt_chk), cudaMemcpyDeviceToHost), "d2h cnt");
            for (int w = 0; w < gbb::kCounterWords; ++w) {
                require(cnt_chk[w] == 0u, "arrival counter failed to self-reset to 0");
            }
        }
    }
    std::printf("[PASS] 0-ULP device parity across rows={1..16} (one bell per layer, ties, NaN, wrap, abort, side_st_ sh_gate)\n");
}

void verify_graph_live_doorbell(CudaStream& st, CudaStream& side_st, int rows) {
    constexpr int kLayers = 40;
    constexpr int kReps = 3;
    constexpr int kE = gbb::kExperts;
    constexpr int kD = gbb::kEmbd;
    constexpr int kHcDim = gbb::kHcDim;
    constexpr int kHcLr = gbb::kHcLr;
    const bool wide = rows > gbb::kShortRows;

    std::mt19937 rng(0x40701600u + static_cast<unsigned>(rows));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> qdist(-127, 127);

    std::vector<ref::Q80Block> h_wup(static_cast<std::size_t>(kHcDim) * (kHcLr / 32));
    for (auto& b : h_wup) {
        b.d = ref::f32_to_f16_rne(0.02f * dist(rng));
        for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<int8_t>(qdist(rng));
    }
    std::vector<std::uint16_t> h_wg(static_cast<std::size_t>(kE) * kD);
    std::vector<std::uint16_t> h_wsh(kD);
    for (auto& v : h_wg) v = ref::f32_to_bf16_rne(dist(rng));
    for (auto& v : h_wsh) v = ref::f32_to_bf16_rne(dist(rng));
    std::vector<float> h_lo(static_cast<std::size_t>(rows) * kHcLr);
    std::vector<float> h_gr_xn(static_cast<std::size_t>(rows) * kHcDim);
    for (auto& v : h_lo) v = dist(rng);
    for (auto& v : h_gr_xn) v = dist(rng);

    DevBuf d_wup(h_wup.size() * sizeof(ref::Q80Block));
    DevBuf d_wg(h_wg.size() * sizeof(std::uint16_t));
    DevBuf d_wsh(h_wsh.size() * sizeof(std::uint16_t));
    DevBuf d_lo(h_lo.size() * sizeof(float));
    DevBuf d_lo_q8(static_cast<std::size_t>(rows) * strata::kernels::native_q8_1_bytes(kHcLr));
    DevBuf d_gr_xn(h_gr_xn.size() * sizeof(float));
    DevBuf d_xn(static_cast<std::size_t>(rows) * kD * sizeof(float));
    DevBuf d_xq(static_cast<std::size_t>(rows) * strata::kernels::native_q8_1_bytes(kD));
    DevBuf d_part(static_cast<std::size_t>(rows) * kHcDim * sizeof(float));
    DevBuf d_rl(static_cast<std::size_t>(rows) * kE * sizeof(float));
    DevBuf d_sg(static_cast<std::size_t>(rows) * sizeof(float));
    DevBuf d_ids(static_cast<std::size_t>(rows) * gbb::kUsed * sizeof(std::int32_t));
    DevBuf d_wts(static_cast<std::size_t>(rows) * gbb::kUsed * sizeof(float));
    DevBuf d_fo(static_cast<std::size_t>(rows) * kD * sizeof(float));
    DevBuf d_slots(kE * sizeof(void*));
    DevBuf d_dummy(64);
    DevBuf d_seq(4 * sizeof(std::uint32_t));
    DevBuf d_cnt(gbb::kCounterWords * sizeof(std::uint32_t));
    DevBuf d_grp(poly::kPolyMoeGroupBytes);

    HostMappedBuf h_hx(static_cast<std::size_t>(rows) * kD * sizeof(float));
    HostMappedBuf h_hy(static_cast<std::size_t>(rows) * kD * sizeof(float));
    HostMappedBuf h_bell(sizeof(poly::ExpertBell));

    ck(cudaMemcpy(d_wup.p, h_wup.data(), h_wup.size() * sizeof(ref::Q80Block), cudaMemcpyHostToDevice), "h2d wup");
    ck(cudaMemcpy(d_wg.p, h_wg.data(), h_wg.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice), "h2d wg");
    ck(cudaMemcpy(d_wsh.p, h_wsh.data(), h_wsh.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice), "h2d wsh");
    ck(cudaMemcpy(d_lo.p, h_lo.data(), h_lo.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d lo");
    ck(cudaMemcpy(d_gr_xn.p, h_gr_xn.data(), h_gr_xn.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d gr_xn");
    ck(cudaMemset(d_seq.p, 0, 4 * sizeof(std::uint32_t)), "zero seq");
    ck(cudaMemset(d_cnt.p, 0, gbb::kCounterWords * sizeof(std::uint32_t)), "zero cnt");
    ck(cudaMemset(d_fo.p, 0, static_cast<std::size_t>(rows) * kD * sizeof(float)), "zero fo");
    std::memset(h_bell.p, 0, sizeof(poly::ExpertBell));
    std::memset(h_hy.p, 0, static_cast<std::size_t>(rows) * kD * sizeof(float));

    // All-cold slots so every layer rings bell0 deterministically
    std::vector<const void*> h_slots(kE, nullptr);
    ck(cudaMemcpy(d_slots.p, h_slots.data(), h_slots.size() * sizeof(void*), cudaMemcpyHostToDevice), "h2d slots");
    ck(cudaStreamSynchronize(nullptr), "publish graph inputs");
    strata::kernels::native_quantize_q8_1(d_lo.as<float>(), d_lo_q8.p, kHcLr, rows, st.s);
    ck(cudaStreamSynchronize(st.s), "prep sync");

    CudaEvent ev_fork, ev_done;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(st.s, cudaStreamCaptureModeRelaxed), "begin capture");
    for (int il = 0; il < kLayers; ++il) {
        poly::GrBellBridgeArgs bargs{};
        bargs.w_up = d_wup.p;
        bargs.lo_xq = wide ? d_lo_q8.p : nullptr;
        bargs.lo_f32 = d_lo.as<float>();
        bargs.gr_xn = d_gr_xn.as<float>();
        bargs.w_gate = d_wg.p;
        bargs.xn = d_xn.as<float>();
        bargs.hx = h_hx.dev<float>();
        bargs.part_buf = d_part.as<float>();
        bargs.rl = d_rl.as<float>();
        bargs.slots = d_slots.as<const void*>();
        bargs.ids = d_ids.as<std::int32_t>();
        bargs.wts = d_wts.as<float>();
        bargs.bell = h_bell.dev<poly::ExpertBell>();
        bargs.seq = d_seq.as<std::uint32_t>();
        bargs.cnt = d_cnt.as<std::uint32_t>();
        bargs.grp_out = d_grp.as<poly::PolyMoeGroups>();
        bargs.layer = il;
        bargs.rows = rows;
        bargs.trace = true;
        require(poly::gr_bell_bridge_launch(bargs, st.s), "graph bridge launch");

        ck(cudaEventRecord(ev_fork.e, st.s), "graph fork rec");
        ck(cudaStreamWaitEvent(side_st.s, ev_fork.e, 0), "graph side wait");
        require(poly::gr_bell_shgate_bf16_launch(d_wsh.p, d_xn.as<float>(), d_sg.as<float>(),
                                                 kD, rows, true, side_st.s),
                "graph side shgate");
        require(poly::gr_bell_deferred_xq_quant_launch(d_xn.as<float>(), d_xq.p, kD, rows, true, st.s),
                "graph deferred xq");
        ck(cudaEventRecord(ev_done.e, side_st.s), "graph done rec");
        ck(cudaStreamWaitEvent(st.s, ev_done.e, 0), "graph st join");

        poly::bell_add(h_bell.dev<poly::ExpertBell>(), d_seq.as<std::uint32_t>(),
                       h_hy.dev<float>(), d_fo.as<float>(), rows * kD, st.s);
    }
    ck(cudaStreamEndCapture(st.s, &graph), "end capture");
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "graph instantiate");

    std::atomic<bool> stop{false};
    std::atomic<int> rings0{0};
    std::atomic<bool> host_ok{true};
    auto* bell0 = h_bell.as<poly::ExpertBell>();
    std::thread server([&]() {
        using Clock = std::chrono::steady_clock;
        constexpr auto timeout = std::chrono::seconds(10);
        auto deadline = Clock::now() + timeout;
        unsigned polls = 0;
        std::uint32_t seen0 = 0;
        while (!stop.load(std::memory_order_acquire)) {
            const std::uint32_t r0 = bell0->ring;
            if (r0 != seen0) {
                std::atomic_thread_fence(std::memory_order_acquire);
                seen0 = r0;
                deadline = Clock::now() + timeout;
                const int exp_l = rings0.fetch_add(1, std::memory_order_relaxed) % kLayers;
                if (bell0->layer != exp_l || bell0->rows != rows || bell0->n != rows * gbb::kUsed) {
                    host_ok.store(false, std::memory_order_relaxed);
                }
                std::atomic_thread_fence(std::memory_order_release);
                bell0->ack = r0;
            } else if ((++polls & 4095u) == 0 && Clock::now() >= deadline) {
                host_ok.store(false, std::memory_order_relaxed);
                bell0->abort = 1;
                return;
            }
        }
    });

    try {
        for (int rep = 0; rep < kReps; ++rep) {
            ck(cudaGraphLaunch(exec, st.s), "graph launch");
            ck(cudaStreamSynchronize(st.s), "graph sync");
            require(host_ok.load(), "invalid host job or timed out waiting for a ring");
        }
    } catch (...) {
        stop.store(true, std::memory_order_release);
        server.join();
        bell0->abort = 1;
        (void)cudaGraphExecDestroy(exec);
        (void)cudaGraphDestroy(graph);
        throw;
    }
    stop.store(true, std::memory_order_release);
    server.join();

    ck(cudaGraphExecDestroy(exec), "destroy exec");
    ck(cudaGraphDestroy(graph), "destroy graph");

    require(host_ok.load(), "live doorbell metadata check failed");
    require(rings0.load() == kLayers * kReps, "bell0 ring count mismatch");
    std::printf("[PASS] 40-layer CUDA Graph + side_st_ DAG + 3x live doorbell replay (rows=%d, rings0=%d)\n",
                rows, rings0.load());
}

void verify_concurrent_streams() {
    CudaStream s0, s1;
    constexpr int kRows = 4;
    constexpr int kPicks = kRows * gbb::kUsed;
    constexpr int kIterations = 40;
    constexpr int kE = gbb::kExperts;
    constexpr int kD = gbb::kEmbd;
    constexpr int kHcDim = gbb::kHcDim;
    constexpr int kHcLr = gbb::kHcLr;

    DevBuf d_wup(static_cast<std::size_t>(kHcDim) * (kHcLr / 32) * sizeof(ref::Q80Block));
    DevBuf d_wg(static_cast<std::size_t>(kE) * kD * sizeof(std::uint16_t));
    DevBuf d_lo(static_cast<std::size_t>(kRows) * kHcLr * sizeof(float));
    DevBuf d_dummy(64);
    ck(cudaMemset(d_wup.p, 0, static_cast<std::size_t>(kHcDim) * (kHcLr / 32) * sizeof(ref::Q80Block)), "z");
    std::mt19937 rng(0x4070ab12u);
    std::uniform_real_distribution<float> sample(-1.0f, 1.0f);
    std::vector<std::uint16_t> wg(static_cast<std::size_t>(kE) * kD);
    for (auto& w : wg) w = ref::f32_to_bf16_rne(sample(rng));
    ck(cudaMemcpy(d_wg.p, wg.data(), wg.size() * sizeof(wg[0]), cudaMemcpyHostToDevice), "gate weights");
    ck(cudaMemset(d_lo.p, 0, static_cast<std::size_t>(kRows) * kHcLr * sizeof(float)), "z");

    struct Inst {
        DevBuf input{static_cast<std::size_t>(kRows) * kHcDim * sizeof(float)};
        DevBuf slots{kE * sizeof(void*)};
        DevBuf xn{static_cast<std::size_t>(kRows) * kD * sizeof(float)};
        DevBuf part{static_cast<std::size_t>(kRows) * kHcDim * sizeof(float)};
        DevBuf rl{static_cast<std::size_t>(kRows) * kE * sizeof(float)};
        DevBuf ids{static_cast<std::size_t>(kRows) * gbb::kUsed * sizeof(std::int32_t)};
        DevBuf wts{static_cast<std::size_t>(kRows) * gbb::kUsed * sizeof(float)};
        DevBuf seq{4 * sizeof(std::uint32_t)};
        DevBuf cnt{gbb::kCounterWords * sizeof(std::uint32_t)};
        DevBuf grp{poly::kPolyMoeGroupBytes};
        HostMappedBuf hx{static_cast<std::size_t>(kRows) * kD * sizeof(float)};
        HostMappedBuf bell{sizeof(poly::ExpertBell)};
        int layer;
        Inst(int il, void* resident, std::mt19937& gen) : layer(il) {
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<float> x(static_cast<std::size_t>(kRows) * kHcDim);
            for (auto& v : x) v = dist(gen);
            std::vector<const void*> table(kE, resident);
            ck(cudaMemcpy(input.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "stream input");
            ck(cudaMemcpy(slots.p, table.data(), table.size() * sizeof(void*), cudaMemcpyHostToDevice), "slot map");
            ck(cudaMemset(seq.p, 0, 4 * sizeof(std::uint32_t)), "seq");
            ck(cudaMemset(cnt.p, 0, gbb::kCounterWords * sizeof(std::uint32_t)), "cnt");
            std::memset(bell.p, 0, sizeof(poly::ExpertBell));
            std::memset(hx.p, 0xa5, static_cast<std::size_t>(kRows) * kD * sizeof(float));
        }
    } i0(7, d_dummy.p, rng), i1(31, nullptr, rng);
    ck(cudaStreamSynchronize(nullptr), "publish inputs to both instances");

    auto launch_one = [&](Inst& inst, cudaStream_t s) {
        poly::GrBellBridgeArgs a{};
        a.w_up = d_wup.p;
        a.lo_f32 = d_lo.as<float>();
        a.gr_xn = inst.input.as<float>();
        a.w_gate = d_wg.p;
        a.xn = inst.xn.as<float>();
        a.hx = inst.hx.dev<float>();
        a.part_buf = inst.part.as<float>();
        a.rl = inst.rl.as<float>();
        a.slots = inst.slots.as<const void*>();
        a.ids = inst.ids.as<std::int32_t>();
        a.wts = inst.wts.as<float>();
        a.bell = inst.bell.dev<poly::ExpertBell>();
        a.seq = inst.seq.as<std::uint32_t>();
        a.cnt = inst.cnt.as<std::uint32_t>();
        a.grp_out = inst.grp.as<poly::PolyMoeGroups>();
        a.layer = inst.layer;
        a.rows = kRows;
        a.trace = false;
        require(poly::gr_bell_bridge_launch(a, s), "concurrent bridge launch");
    };

    for (int iter = 0; iter < kIterations; ++iter) {
        launch_one(i0, s0.s);
        launch_one(i1, s1.s);
    }
    ck(cudaStreamSynchronize(s0.s), "sync s0");
    ck(cudaStreamSynchronize(s1.s), "sync s1");

    auto verify = [](const Inst& inst, std::uint32_t expected) {
        std::uint32_t seq[2]{};
        std::vector<float> xn(static_cast<std::size_t>(kRows) * kD);
        std::vector<std::int32_t> ids(kPicks);
        std::vector<float> weights(kPicks);
        ck(cudaMemcpy(seq, inst.seq.p, sizeof(seq), cudaMemcpyDeviceToHost), "instance sequence");
        ck(cudaMemcpy(xn.data(), inst.xn.p, xn.size() * sizeof(float), cudaMemcpyDeviceToHost), "instance output");
        ck(cudaMemcpy(ids.data(), inst.ids.p, ids.size() * sizeof(ids[0]), cudaMemcpyDeviceToHost), "instance ids");
        ck(cudaMemcpy(weights.data(), inst.wts.p, weights.size() * sizeof(float), cudaMemcpyDeviceToHost), "instance weights");
        require(std::memcmp(xn.data(), inst.hx.p, xn.size() * sizeof(float)) == 0, "cross-stream host input");
        const auto& b = *inst.bell.as<poly::ExpertBell>();
        require(seq[0] == expected && seq[1] == expected && b.ring == expected, "cross-stream bell sequence");
        require(b.n == (expected ? kPicks : 0), "cross-stream cold job count");
        if (expected) {
            require(b.layer == inst.layer && b.rows == kRows, "cross-stream cold header");
            for (int j = 0; j < kPicks; ++j) {
                require(b.row[j] == j / gbb::kUsed && b.e[j] == ids[j] &&
                        ref::f32_to_u32(b.w[j]) == ref::f32_to_u32(weights[j]), "cross-stream cold job");
            }
        }
        return ids;
    };
    const auto hot_ids = verify(i0, 0);
    const auto cold_ids = verify(i1, kIterations);
    require(hot_ids != cold_ids, "identical hot and cold routes");
    require(std::memcmp(i0.hx.p, i1.hx.p, static_cast<std::size_t>(kRows) * kD * sizeof(float)) != 0,
            "identical hot and cold host inputs");

    std::uint32_t c0[gbb::kCounterWords]{}, c1[gbb::kCounterWords]{};
    ck(cudaMemcpy(c0, i0.cnt.p, sizeof(c0), cudaMemcpyDeviceToHost), "c0");
    ck(cudaMemcpy(c1, i1.cnt.p, sizeof(c1), cudaMemcpyDeviceToHost), "c1");
    for (int w = 0; w < gbb::kCounterWords; ++w) {
        require(c0[w] == 0u && c1[w] == 0u, "concurrent counter dirty");
    }
    std::printf("[PASS] concurrent 2-stream multi-instance isolation (80 overlapped launches)\n");
}

void bench_40l_graphs(CudaStream& st, CudaStream& side_st) {
    constexpr int kLayers = 40;
    constexpr int kWarm = 5;
    constexpr int kRuns = 25;
    constexpr int kE = gbb::kExperts;
    constexpr int kU = gbb::kUsed;
    constexpr int kD = gbb::kEmbd;
    constexpr int kHc = gbb::kHc;
    constexpr int kHcDim = gbb::kHcDim;
    constexpr int kHcLr = gbb::kHcLr;
    constexpr int kDownOut = kHcLr + kHc;

    const int widths[] = {1, 4, 8, 12, 15, 16};
    poly::wide_mmvq::warm();

    // Allocate 40 distinct weight slices so L2 cache behavior mirrors a real 40-layer pass
    // (40 * (2.23 MB w_up + 1.05 MB w_gate) = ~131 MB > 32 MiB L2).
    const std::size_t wdown_layer_b = static_cast<std::size_t>(kDownOut) * (kHcDim / 32) * sizeof(ref::Q80Block);
    const std::size_t wup_layer_b = static_cast<std::size_t>(kHcDim) * (kHcLr / 32) * sizeof(ref::Q80Block);
    const std::size_t wg_layer_b = static_cast<std::size_t>(kE) * kD * sizeof(std::uint16_t);
    const std::size_t wsh_layer_b = static_cast<std::size_t>(kD) * sizeof(std::uint16_t);

    DevBuf d_wdown(kLayers * wdown_layer_b);
    DevBuf d_wup(kLayers * wup_layer_b);
    DevBuf d_wg(kLayers * wg_layer_b);
    DevBuf d_wsh(kLayers * wsh_layer_b);
    ck(cudaMemset(d_wdown.p, 0x11, kLayers * wdown_layer_b), "init bench wdown");
    ck(cudaMemset(d_wup.p, 0x11, kLayers * wup_layer_b), "init bench wup");
    ck(cudaMemset(d_wg.p, 0x3c, kLayers * wg_layer_b), "init bench wg");
    ck(cudaMemset(d_wsh.p, 0x3c, kLayers * wsh_layer_b), "init bench wsh");

    DevBuf d_gr_xn(static_cast<std::size_t>(16) * kHcDim * sizeof(float));
    DevBuf d_q8(static_cast<std::size_t>(16) * strata::kernels::native_q8_1_bytes(kHcDim));
    DevBuf d_lo(static_cast<std::size_t>(16) * kHcLr * sizeof(float));
    DevBuf d_lo_q8(static_cast<std::size_t>(16) * strata::kernels::native_q8_1_bytes(kHcLr));
    DevBuf d_inj(static_cast<std::size_t>(16) * kHc * sizeof(float));
    DevBuf d_gr_gate(static_cast<std::size_t>(16) * kHcDim * sizeof(float));
    DevBuf d_xn(static_cast<std::size_t>(16) * kD * sizeof(float));
    DevBuf d_xq(static_cast<std::size_t>(16) * strata::kernels::native_q8_1_bytes(kD));
    DevBuf d_rl(static_cast<std::size_t>(16) * kE * sizeof(float));
    DevBuf d_sg(16 * sizeof(float));
    DevBuf d_ids(static_cast<std::size_t>(16) * kU * sizeof(std::int32_t));
    DevBuf d_wts(static_cast<std::size_t>(16) * kU * sizeof(float));
    DevBuf d_use(kE * sizeof(std::int32_t));
    DevBuf d_slots(kE * sizeof(void*));
    DevBuf d_dummy(64);
    DevBuf d_seq(4 * sizeof(std::uint32_t));
    DevBuf d_gr_cnt(64 * sizeof(unsigned));
    DevBuf d_ed_cnt(ed::kDoneCounterWords * sizeof(std::uint32_t));
    DevBuf d_gbb_cnt(gbb::kCounterWords * sizeof(std::uint32_t));
    DevBuf d_grp(poly::kPolyMoeGroupBytes);
    HostMappedBuf h_hx(static_cast<std::size_t>(16) * kD * sizeof(float));
    HostMappedBuf h_bell(sizeof(poly::ExpertBell));

    ck(cudaMemset(d_gr_xn.p, 0, static_cast<std::size_t>(16) * kHcDim * sizeof(float)), "z");
    ck(cudaMemset(d_q8.p, 0, static_cast<std::size_t>(16) * strata::kernels::native_q8_1_bytes(kHcDim)), "z");
    ck(cudaMemset(d_gr_cnt.p, 0, 64 * sizeof(unsigned)), "z");
    ck(cudaMemset(d_ed_cnt.p, 0, ed::kDoneCounterWords * sizeof(std::uint32_t)), "z");
    ck(cudaMemset(d_gbb_cnt.p, 0, gbb::kCounterWords * sizeof(std::uint32_t)), "z");
    ck(cudaMemset(d_use.p, 0, kE * sizeof(std::int32_t)), "zero benchmark usage");
    ck(cudaMemset(d_seq.p, 0, 4 * sizeof(std::uint32_t)), "z");
    std::memset(h_bell.p, 0, sizeof(poly::ExpertBell));

    // Graph completion includes grouping. Host acknowledgement and merging are excluded.
    std::vector<const void*> h_slots(kE, nullptr);
    for (int e = 0; e < kE; ++e) h_slots[static_cast<std::size_t>(e)] = ((e % 10) < 7) ? d_dummy.p : nullptr;
    ck(cudaMemcpy(d_slots.p, h_slots.data(), h_slots.size() * sizeof(void*), cudaMemcpyHostToDevice), "slots");

    ck(cudaStreamSynchronize(nullptr), "publish benchmark inputs");
    CudaEvent ev_s(0), ev_e(0), ev_fork, ev_done;

    auto time_graph = [&](auto&& body) -> double {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        ck(cudaStreamBeginCapture(st.s, cudaStreamCaptureModeRelaxed), "bench cap");
        body();
        ck(cudaStreamEndCapture(st.s, &g), "bench end");
        ck(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0), "bench inst");
        for (int i = 0; i < kWarm; ++i) ck(cudaGraphLaunch(ex, st.s), "warm");
        ck(cudaStreamSynchronize(st.s), "warm sync");
        std::vector<float> ms(kRuns);
        for (int i = 0; i < kRuns; ++i) {
            ck(cudaEventRecord(ev_s.e, st.s), "t0");
            ck(cudaGraphLaunch(ex, st.s), "run");
            ck(cudaEventRecord(ev_e.e, st.s), "t1");
            ck(cudaEventSynchronize(ev_e.e), "tsync");
            ck(cudaEventElapsedTime(&ms[static_cast<std::size_t>(i)], ev_s.e, ev_e.e), "elapsed");
        }
        ck(cudaGraphExecDestroy(ex), "des ex");
        ck(cudaGraphDestroy(g), "des g");
        return median_ms(ms);
    };

    for (int rows : widths) {
        const bool wide = rows > gbb::kShortRows;

        const double base_ms = time_graph([&]() {
            for (int il = 0; il < kLayers; ++il) {
                const uint8_t* wd = d_wdown.as<uint8_t>() + static_cast<std::size_t>(il) * wdown_layer_b;
                const uint8_t* wu = d_wup.as<uint8_t>() + static_cast<std::size_t>(il) * wup_layer_b;
                const uint8_t* wg = d_wg.as<uint8_t>() + static_cast<std::size_t>(il) * wg_layer_b;
                const uint8_t* ws = d_wsh.as<uint8_t>() + static_cast<std::size_t>(il) * wsh_layer_b;
                if (!wide) {
                    require(poly::q4_gr_down_silu_quant(gbb::kTypeQ8_0, wd, d_q8.p, d_gr_xn.as<float>(),
                                                       d_lo.as<float>(), d_lo_q8.p, d_inj.as<float>(),
                                                       d_gr_cnt.as<unsigned>(), kHcDim, kHcLr, kHc, true, rows, st.s), "bench q4_gr_down_silu_quant");
                    require(poly::q4_gr_up_gate_mean_quant(gbb::kTypeQ8_0, wu, d_lo_q8.p, d_lo.as<float>(),
                                                          d_gr_xn.as<float>(), d_xn.as<float>(), d_xq.p,
                                                          d_gr_cnt.as<unsigned>(), kD, kHc, kHcLr, rows, st.s), "bench q4_gr_up_gate_mean_quant");
                } else {
                    require(poly::q4_gr_down_q8_mma(wd, d_q8.p, d_lo.as<float>(), d_lo_q8.p, d_inj.as<float>(),
                                                   d_gr_gate.as<float>(), static_cast<std::size_t>(rows) * kHcDim,
                                                   kHcDim, kHcLr, kHc, true, rows, st.s), "bench q4_gr_down_q8_mma");
                    require(poly::wide_mmvq::run(gbb::kTypeQ8_0, wu, d_lo_q8.p, d_gr_gate.as<float>(),
                                                kHcLr, kHcDim, rows, st.s, true), "bench wide_mmvq::run");
                    poly::q4_gr_gate_mean_quant(d_gr_xn.as<float>(), d_gr_gate.as<float>(),
                                                d_xn.as<float>(), d_xq.p, kD, kHc, rows, st.s);
                }
                poly::gemv_pair(/*type=bf16*/ 1, wg, ws, d_xn.as<float>(), d_rl.as<float>(), d_sg.as<float>(),
                                kD, kE, 1, rows, st.s);
                poly::route_rows(d_rl.as<float>(), kE, kU, rows, 0, 1.0f, nullptr, nullptr, true, 0.0f,
                                 d_ids.as<std::int32_t>(), d_wts.as<float>(), st.s, 0, 0.0f, 2, false, nullptr, 0);
                poly::count_picks(d_ids.as<std::int32_t>(), rows * kU, kE, d_use.as<std::int32_t>(), st.s);
                poly::bell_ring(d_slots.as<const void*>(), d_ids.as<std::int32_t>(), d_wts.as<float>(),
                                kE, kU, kU, il, d_xn.as<float>(), h_hx.dev<float>(), kD,
                                h_bell.dev<poly::ExpertBell>(), d_seq.as<std::uint32_t>(), st.s, rows,
                                false, nullptr);
                if (rows >= 2)
                    poly::poly_moe_group_run(d_ids.as<std::int32_t>(), rows * kU, kU, d_grp.p, st.s);
            }
        });

        double ed15a_ms = -1.0;
        if (!wide) {
            ed15a_ms = time_graph([&]() {
                for (int il = 0; il < kLayers; ++il) {
                    const uint8_t* wd = d_wdown.as<uint8_t>() + static_cast<std::size_t>(il) * wdown_layer_b;
                    const uint8_t* wu = d_wup.as<uint8_t>() + static_cast<std::size_t>(il) * wup_layer_b;
                    const uint8_t* wg = d_wg.as<uint8_t>() + static_cast<std::size_t>(il) * wg_layer_b;
                    const uint8_t* ws = d_wsh.as<uint8_t>() + static_cast<std::size_t>(il) * wsh_layer_b;
                    require(poly::q4_gr_down_silu_quant(gbb::kTypeQ8_0, wd, d_q8.p, d_gr_xn.as<float>(),
                                                       d_lo.as<float>(), d_lo_q8.p, d_inj.as<float>(),
                                                       d_gr_cnt.as<unsigned>(), kHcDim, kHcLr, kHc, true, rows, st.s), "bench q4_gr_down_silu_quant");
                    require(poly::q4_gr_up_gate_mean_quant(gbb::kTypeQ8_0, wu, d_lo_q8.p, d_lo.as<float>(),
                                                          d_gr_xn.as<float>(), d_xn.as<float>(), d_xq.p,
                                                          d_gr_cnt.as<unsigned>(), kD, kHc, kHcLr, rows, st.s), "bench q4_gr_up_gate_mean_quant");
                    poly::EarlyRouterBellArgs ea{};
                    ea.w_gate = wg;
                    ea.w_sh = ws;
                    ea.x = d_xn.as<float>();
                    ea.hx = h_hx.dev<float>();
                    ea.rl = d_rl.as<float>();
                    ea.sg = d_sg.as<float>();
                    ea.slots = d_slots.as<const void*>();
                    ea.ids = d_ids.as<std::int32_t>();
                    ea.wts = d_wts.as<float>();
                    ea.bell = h_bell.dev<poly::ExpertBell>();
                    ea.seq = d_seq.as<std::uint32_t>();
                    ea.uses = d_use.as<std::int32_t>();
                    ea.done_cnt = d_ed_cnt.as<std::uint32_t>();
                    ea.grp_out = (rows >= 2) ? d_grp.as<poly::PolyMoeGroups>() : nullptr;
                    ea.layer = il;
                    ea.rows = rows;
                    ea.copy_ctas = (rows <= 1) ? 1 : (rows <= 3 ? 2 : 4);
                    ea.trace = false;
                    require(poly::early_router_bell_launch(ea, st.s), "bench early_router_bell_launch");
                }
            });
        }

        const double bridge_kernel_ms = time_graph([&]() {
            for (int il = 0; il < kLayers; ++il) {
                const uint8_t* wd = d_wdown.as<uint8_t>() + static_cast<std::size_t>(il) * wdown_layer_b;
                const uint8_t* wu = d_wup.as<uint8_t>() + static_cast<std::size_t>(il) * wup_layer_b;
                const uint8_t* wg = d_wg.as<uint8_t>() + static_cast<std::size_t>(il) * wg_layer_b;
                if (!wide) {
                    require(poly::q4_gr_down_silu_quant(gbb::kTypeQ8_0, wd, d_q8.p, d_gr_xn.as<float>(),
                                                       d_lo.as<float>(), nullptr, d_inj.as<float>(),
                                                       d_gr_cnt.as<unsigned>(), kHcDim, kHcLr, kHc, true, rows, st.s), "bench q4_gr_down_silu_quant");
                } else {
                    require(poly::q4_gr_down_q8_mma(wd, d_q8.p, d_lo.as<float>(), d_lo_q8.p, d_inj.as<float>(),
                                                   d_gr_gate.as<float>(), static_cast<std::size_t>(rows) * kHcDim,
                                                   kHcDim, kHcLr, kHc, true, rows, st.s), "bench q4_gr_down_q8_mma");
                }
                poly::GrBellBridgeArgs ba{};
                ba.w_up = wu;
                ba.lo_xq = wide ? d_lo_q8.p : nullptr;
                ba.lo_f32 = d_lo.as<float>();
                ba.gr_xn = d_gr_xn.as<float>();
                ba.w_gate = wg;
                ba.xn = d_xn.as<float>();
                ba.hx = h_hx.dev<float>();
                ba.part_buf = d_gr_gate.as<float>();
                ba.rl = d_rl.as<float>();
                ba.slots = d_slots.as<const void*>();
                ba.ids = d_ids.as<std::int32_t>();
                ba.wts = d_wts.as<float>();
                ba.bell = h_bell.dev<poly::ExpertBell>();
                ba.seq = d_seq.as<std::uint32_t>();
                ba.uses = d_use.as<std::int32_t>();
                ba.cnt = d_gbb_cnt.as<std::uint32_t>();
                ba.grp_out = (rows >= 2) ? d_grp.as<poly::PolyMoeGroups>() : nullptr;
                ba.layer = il;
                ba.rows = rows;
                ba.trace = false;
                require(poly::gr_bell_bridge_launch(ba, st.s), "bench gr_bell_bridge_launch");
            }
        });

        const double bridge_plus_post_ms = time_graph([&]() {
            for (int il = 0; il < kLayers; ++il) {
                const uint8_t* wd = d_wdown.as<uint8_t>() + static_cast<std::size_t>(il) * wdown_layer_b;
                const uint8_t* wu = d_wup.as<uint8_t>() + static_cast<std::size_t>(il) * wup_layer_b;
                const uint8_t* wg = d_wg.as<uint8_t>() + static_cast<std::size_t>(il) * wg_layer_b;
                const uint8_t* ws = d_wsh.as<uint8_t>() + static_cast<std::size_t>(il) * wsh_layer_b;
                if (!wide) {
                    require(poly::q4_gr_down_silu_quant(gbb::kTypeQ8_0, wd, d_q8.p, d_gr_xn.as<float>(),
                                                       d_lo.as<float>(), nullptr, d_inj.as<float>(),
                                                       d_gr_cnt.as<unsigned>(), kHcDim, kHcLr, kHc, true, rows, st.s), "bench q4_gr_down_silu_quant");
                } else {
                    require(poly::q4_gr_down_q8_mma(wd, d_q8.p, d_lo.as<float>(), d_lo_q8.p, d_inj.as<float>(),
                                                   d_gr_gate.as<float>(), static_cast<std::size_t>(rows) * kHcDim,
                                                   kHcDim, kHcLr, kHc, true, rows, st.s), "bench q4_gr_down_q8_mma");
                }
                poly::GrBellBridgeArgs ba{};
                ba.w_up = wu;
                ba.lo_xq = wide ? d_lo_q8.p : nullptr;
                ba.lo_f32 = d_lo.as<float>();
                ba.gr_xn = d_gr_xn.as<float>();
                ba.w_gate = wg;
                ba.xn = d_xn.as<float>();
                ba.hx = h_hx.dev<float>();
                ba.part_buf = d_gr_gate.as<float>();
                ba.rl = d_rl.as<float>();
                ba.slots = d_slots.as<const void*>();
                ba.ids = d_ids.as<std::int32_t>();
                ba.wts = d_wts.as<float>();
                ba.bell = h_bell.dev<poly::ExpertBell>();
                ba.seq = d_seq.as<std::uint32_t>();
                ba.uses = d_use.as<std::int32_t>();
                ba.cnt = d_gbb_cnt.as<std::uint32_t>();
                ba.grp_out = (rows >= 2) ? d_grp.as<poly::PolyMoeGroups>() : nullptr;
                ba.layer = il;
                ba.rows = rows;
                ba.trace = false;
                require(poly::gr_bell_bridge_launch(ba, st.s), "bench gr_bell_bridge_launch");
                ck(cudaEventRecord(ev_fork.e, st.s), "fork");
                ck(cudaStreamWaitEvent(side_st.s, ev_fork.e, 0), "swait");
                require(poly::gr_bell_shgate_bf16_launch(ws, d_xn.as<float>(), d_sg.as<float>(), kD, rows, false, side_st.s), "bench gr_bell_shgate_bf16_launch");
                require(poly::gr_bell_deferred_xq_quant_launch(d_xn.as<float>(), d_xq.p, kD, rows, false, st.s), "bench gr_bell_deferred_xq_quant_launch");
                ck(cudaEventRecord(ev_done.e, side_st.s), "done");
                ck(cudaStreamWaitEvent(st.s, ev_done.e, 0), "join");
            }
        });

        if (!wide) {
            std::printf("[BENCH 40L graph rows=%2d] base=%.3f ms (%.2f us/L) | 15A-early=%.3f ms (%.2f us/L) | "
                        "bridge_kernel=%.3f ms (%.2f us/L) | bridge+post_xq_sh=%.3f ms (%.2f us/L)\n",
                        rows, base_ms, base_ms * 1000.0 / kLayers,
                        ed15a_ms, ed15a_ms * 1000.0 / kLayers,
                        bridge_kernel_ms, bridge_kernel_ms * 1000.0 / kLayers,
                        bridge_plus_post_ms, bridge_plus_post_ms * 1000.0 / kLayers);
        } else {
            std::printf("[BENCH 40L graph rows=%2d] base=%.3f ms (%.2f us/L) | 15A-early=BYPASSED | "
                        "bridge_kernel=%.3f ms (%.2f us/L) | bridge+post_xq_sh=%.3f ms (%.2f us/L)\n",
                        rows, base_ms, base_ms * 1000.0 / kLayers,
                        bridge_kernel_ms, bridge_kernel_ms * 1000.0 / kLayers,
                        bridge_plus_post_ms, bridge_plus_post_ms * 1000.0 / kLayers);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) run_bench = false;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "gr_bell_bridge_cuda_check: no CUDA device available (skip)\n");
        return 77;
    }
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("gr_bell_bridge_cuda_check: GPU=%s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (prop.major < 8) {
        std::fprintf(stderr, "gr_bell_bridge_cuda_check: requires sm_80+ (skip)\n");
        return 77;
    }

    poly::gr_bell_bridge_reset_device_counters();
    poly::GrBellBridgeDeviceCounters zero_chk{};
    require(poly::gr_bell_bridge_read_device_counters(zero_chk), "read zero counters");
    require(zero_chk.bridge_execs == 0 && zero_chk.deferred_xq_execs == 0 && zero_chk.side_shgate_execs == 0,
            "counters non-zero at startup");
    std::printf("[PASS] zero device counters after reset\n");

    CudaStream st, side_st;
    verify_0ulp_parity(st, side_st);
    verify_graph_live_doorbell(st, side_st, 8);
    verify_graph_live_doorbell(st, side_st, 15);
    verify_graph_live_doorbell(st, side_st, 16);
    verify_concurrent_streams();

    poly::GrBellBridgeDeviceCounters dev_cnt{};
    require(poly::gr_bell_bridge_read_device_counters(dev_cnt), "read counters");
    require(dev_cnt.bridge_execs > 0 && dev_cnt.short_rings > 0 && dev_cnt.wide_rings > 0 &&
            dev_cnt.empty_rings > 0 && dev_cnt.aborts > 0 && dev_cnt.groups_built > 0 &&
            dev_cnt.deferred_xq_execs > 0 && dev_cnt.side_shgate_execs > 0,
            "incomplete device counter coverage");
    std::printf("[PASS] device counters: execs=%llu short=%llu wide=%llu empty=%llu aborts=%llu "
                "groups=%llu xq=%llu side_sh=%llu\n",
                static_cast<unsigned long long>(dev_cnt.bridge_execs),
                static_cast<unsigned long long>(dev_cnt.short_rings),
                static_cast<unsigned long long>(dev_cnt.wide_rings),
                static_cast<unsigned long long>(dev_cnt.empty_rings),
                static_cast<unsigned long long>(dev_cnt.aborts),
                static_cast<unsigned long long>(dev_cnt.groups_built),
                static_cast<unsigned long long>(dev_cnt.deferred_xq_execs),
                static_cast<unsigned long long>(dev_cnt.side_shgate_execs));

    if (run_bench) bench_40l_graphs(st, side_st);
    std::printf("gr_bell_bridge_cuda_check: ALL PASS\n");
    return 0;
}
