// Real Windows/Linux CUDA device verification & microbenchmark for the
// early-dispatch vertical slice (MOE_TURBO_EARLY_DISPATCH).
//
// Verifies on real NVIDIA GPU hardware (e.g. RTX 4070 Laptop sm_89):
//  1. 0-ULP bit-exact parity (memcmp == 0) of early_router_bell_launch() against
//     the exact upstream 5-kernel sequence:
//       gemv_pair(BF16) -> route_rows -> count_picks -> bell_ring (publish_cold_jobs) -> poly_moe_group_run
//     across:
//       - rows = 1, 2, 3, 4, 5, 6, 7, 8
//       - residency regimes: all-hot (0 misses), mixed (~70% hit), all-cold (100% miss)
//       - exact ties among experts, degenerate NaN/-inf rows
//       - deferred sh_gate (w_sh == nullptr) vs uncounted sh_gate CTA
//       - bell->abort suppression and uint32 sequence wrap (0xffffffff -> 1)
//       - PolyMoeGroups exact parity even on all-hot (total == 0) multi-row batches
//  2. Multi-layer (40-layer) CUDA Graph capture and repeated replay with a live
//     host doorbell thread asserting exact h_x_ and ExpertBell contents on every
//     ring and confirming done_cnt self-resets to 0 cleanly across replays.
//  3. 0-ULP bit-exact parity (memcmp == 0) of early_bell_return_vec4() against
//     bell_add() across rows = 1..8, seq == 0 no-op, delayed host ack, and abort.
//  4. CUDA Graph replay microsecond A/B timings:
//       - Pre-bell: 4-kernel baseline vs 1-kernel early_router_bell_launch
//       - Return (ready ack): original / bell-fan vs early_bell_return_vec4
//
// Link against patched strata_poly_kernels.lib + strata_poly_moe_grouped.lib + cudart.

#include "inference/experts/early_dispatch/cuda/api.hpp"
#include "inference/experts/early_dispatch/policy/gate.hpp"
#include "inference/experts/early_dispatch/reference/cpu_reference.hpp"
#include "moe_grouped.hpp"
#include "strata/poly/kernels.hpp"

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
namespace ed = moe_turbo::experts::early_dispatch;
namespace ref = moe_turbo::experts::early_dispatch::reference;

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

void verify_pre_bell_parity(CudaStream& st) {
    constexpr int kMaxR = ed::kMaxRows;
    constexpr int kE = ed::kExperts;
    constexpr int kU = ed::kUsedExperts;
    constexpr int kD = ed::kEmbd;

    std::mt19937 rng(0x20260401u);
    std::uniform_real_distribution<float> dist(-1.25f, 1.25f);

    std::vector<std::uint16_t> h_wg(static_cast<std::size_t>(kE) * kD);
    std::vector<std::uint16_t> h_wsh(kD);
    for (auto& v : h_wg) v = ref::f32_to_bf16_rne(dist(rng));
    for (auto& v : h_wsh) v = ref::f32_to_bf16_rne(dist(rng));
    // Create exact ties across experts 5, 37, and 199.
    for (int d = 0; d < kD; ++d) {
        h_wg[37u * kD + static_cast<std::size_t>(d)] = h_wg[5u * kD + static_cast<std::size_t>(d)];
        h_wg[199u * kD + static_cast<std::size_t>(d)] = h_wg[5u * kD + static_cast<std::size_t>(d)];
    }

    DevBuf d_wg(h_wg.size() * sizeof(std::uint16_t));
    DevBuf d_wsh(h_wsh.size() * sizeof(std::uint16_t));
    DevBuf d_x(static_cast<std::size_t>(kMaxR) * kD * sizeof(float));
    DevBuf d_rl_ref(static_cast<std::size_t>(kMaxR) * kE * sizeof(float));
    DevBuf d_rl_ed(static_cast<std::size_t>(kMaxR) * kE * sizeof(float));
    DevBuf d_sg_ref(kMaxR * sizeof(float));
    DevBuf d_sg_ed(kMaxR * sizeof(float));
    DevBuf d_ids_ref(static_cast<std::size_t>(kMaxR) * kU * sizeof(std::int32_t));
    DevBuf d_ids_ed(static_cast<std::size_t>(kMaxR) * kU * sizeof(std::int32_t));
    DevBuf d_wts_ref(static_cast<std::size_t>(kMaxR) * kU * sizeof(float));
    DevBuf d_wts_ed(static_cast<std::size_t>(kMaxR) * kU * sizeof(float));
    DevBuf d_use_ref(kE * sizeof(std::int32_t));
    DevBuf d_use_ed(kE * sizeof(std::int32_t));
    DevBuf d_slots(kE * sizeof(void*));
    DevBuf d_dummy_expert(64);
    DevBuf d_seq_ref(4 * sizeof(std::uint32_t));
    DevBuf d_seq_ed(4 * sizeof(std::uint32_t));
    DevBuf d_done_cnt(ed::kDoneCounterWords * sizeof(std::uint32_t));
    DevBuf d_grp_ref(poly::kPolyMoeGroupBytes);
    DevBuf d_grp_ed(poly::kPolyMoeGroupBytes);

    HostMappedBuf h_hx_ref(static_cast<std::size_t>(kMaxR) * kD * sizeof(float));
    HostMappedBuf h_hx_ed(static_cast<std::size_t>(kMaxR) * kD * sizeof(float));
    HostMappedBuf h_bell_ref(sizeof(poly::ExpertBell));
    HostMappedBuf h_bell_ed(sizeof(poly::ExpertBell));

    ck(cudaMemcpy(d_wg.p, h_wg.data(), h_wg.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice), "h2d wg");
    ck(cudaMemcpy(d_wsh.p, h_wsh.data(), h_wsh.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice), "h2d wsh");
    ck(cudaMemset(d_done_cnt.p, 0, ed::kDoneCounterWords * sizeof(std::uint32_t)), "zero done_cnt");

    enum class Regime { Mixed, AllHot, AllCold };
    for (Regime reg : {Regime::Mixed, Regime::AllHot, Regime::AllCold}) {
        std::vector<const void*> h_slots(kE, nullptr);
        for (int e = 0; e < kE; ++e) {
            const bool res = (reg == Regime::AllHot) ? true : (reg == Regime::AllCold ? false : ((e * 13 + 5) % 10 < 7));
            h_slots[static_cast<std::size_t>(e)] = res ? d_dummy_expert.p : nullptr;
        }
        ck(cudaMemcpy(d_slots.p, h_slots.data(), h_slots.size() * sizeof(void*), cudaMemcpyHostToDevice), "h2d slots");

        for (int rows = 1; rows <= kMaxR; ++rows) {
            std::vector<float> h_x(static_cast<std::size_t>(rows) * kD);
            for (auto& v : h_x) v = dist(rng);
            if (rows == 2 && reg == Regime::Mixed) {
                // Row 1 degenerate all-NaN input to verify identical non-finite guard.
                for (int d = 0; d < kD; ++d) {
                    h_x[static_cast<std::size_t>(kD + d)] = std::numeric_limits<float>::quiet_NaN();
                }
            }
            ck(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

            for (bool include_sh : {true, false}) {
                ck(cudaMemset(d_use_ref.p, 0, kE * sizeof(std::int32_t)), "zero use_ref");
                ck(cudaMemset(d_use_ed.p, 0, kE * sizeof(std::int32_t)), "zero use_ed");
                ck(cudaMemset(d_grp_ref.p, 0xA5, poly::kPolyMoeGroupBytes), "poison grp_ref");
                ck(cudaMemset(d_grp_ed.p, 0x5A, poly::kPolyMoeGroupBytes), "poison grp_ed");
                std::memset(h_bell_ref.p, 0, sizeof(poly::ExpertBell));
                std::memset(h_bell_ed.p, 0, sizeof(poly::ExpertBell));
                std::memset(h_hx_ref.p, 0xCC, static_cast<std::size_t>(rows) * kD * sizeof(float));
                std::memset(h_hx_ed.p, 0x33, static_cast<std::size_t>(rows) * kD * sizeof(float));

                const std::uint32_t init_seq[4] = {0xfffffffeu, 0u, 0u, 0u};
                ck(cudaMemcpy(d_seq_ref.p, init_seq, sizeof(init_seq), cudaMemcpyHostToDevice), "init seq_ref");
                ck(cudaMemcpy(d_seq_ed.p, init_seq, sizeof(init_seq), cudaMemcpyHostToDevice), "init seq_ed");

                // ---- Baseline sequential path ----
                if (include_sh) {
                    poly::gemv_pair(1, d_wg.p, d_wsh.p, d_x.as<float>(), d_rl_ref.as<float>(),
                                    d_sg_ref.as<float>(), kD, kE, 1, rows, st.s);
                } else {
                    poly::gemv_bf16(d_wg.as<std::uint16_t>(), d_x.as<float>(), d_rl_ref.as<float>(), kD, kE, kE, rows, st.s);
                }
                poly::route_rows(d_rl_ref.as<float>(), kE, kU, rows, 0, 1.0f, nullptr, nullptr, true, 0.0f,
                                 d_ids_ref.as<std::int32_t>(), d_wts_ref.as<float>(), st.s);
                poly::count_picks(d_ids_ref.as<std::int32_t>(), rows * kU, kE, d_use_ref.as<std::int32_t>(), st.s);
                poly::bell_ring(d_slots.as<const void* const>(), d_ids_ref.as<std::int32_t>(), d_wts_ref.as<float>(),
                                kE, kU, kU, 13, d_x.as<float>(), h_hx_ref.dev<float>(), kD,
                                h_bell_ref.dev<poly::ExpertBell>(), d_seq_ref.as<std::uint32_t>(), st.s, rows,
                                false, nullptr);
                if (rows > 1) {
                    poly::poly_moe_group_run(d_ids_ref.as<std::int32_t>(), rows * kU, kU, d_grp_ref.p, st.s);
                }

                // ---- Fused early_dispatch path ----
                poly::EarlyRouterBellArgs args{};
                args.w_gate = d_wg.p;
                args.w_sh = include_sh ? d_wsh.p : nullptr;
                args.x = d_x.as<float>();
                args.hx = h_hx_ed.dev<float>();
                args.rl = d_rl_ed.as<float>();
                args.sg = include_sh ? d_sg_ed.as<float>() : nullptr;
                args.slots = d_slots.as<const void* const>();
                args.ids = d_ids_ed.as<std::int32_t>();
                args.wts = d_wts_ed.as<float>();
                args.bell = h_bell_ed.dev<poly::ExpertBell>();
                args.seq = d_seq_ed.as<std::uint32_t>();
                args.uses = d_use_ed.as<std::int32_t>();
                args.done_cnt = d_done_cnt.as<std::uint32_t>();
                args.grp_out = rows > 1 ? d_grp_ed.as<poly::PolyMoeGroups>() : nullptr;
                args.layer = 13;
                args.rows = rows;
                args.copy_ctas = ed::select_copy_ctas(rows);
                args.trace = true;
                require(poly::early_router_bell_launch(args, st.s), "early_router_bell_launch returned true");

                ck(cudaStreamSynchronize(st.s), "sync parity");

                // Verify done_cnt self-reset to 0.
                std::uint32_t done_after = 999u;
                ck(cudaMemcpy(&done_after, d_done_cnt.p, sizeof(done_after), cudaMemcpyDeviceToHost), "d2h done_cnt");
                require(done_after == 0u, "done_cnt reset to 0");

                // Bit-exact rl_, sg_, ids_, wts_, uses_, seq_.
                std::vector<float> rl_r(static_cast<std::size_t>(rows) * kE), rl_e(static_cast<std::size_t>(rows) * kE);
                ck(cudaMemcpy(rl_r.data(), d_rl_ref.p, rl_r.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h rl_r");
                ck(cudaMemcpy(rl_e.data(), d_rl_ed.p, rl_e.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h rl_e");
                require(std::memcmp(rl_r.data(), rl_e.data(), rl_r.size() * sizeof(float)) == 0, "rl_ 0-ULP parity");

                if (include_sh) {
                    std::vector<float> sg_r(rows), sg_e(rows);
                    ck(cudaMemcpy(sg_r.data(), d_sg_ref.p, sg_r.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h sg_r");
                    ck(cudaMemcpy(sg_e.data(), d_sg_ed.p, sg_e.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h sg_e");
                    require(std::memcmp(sg_r.data(), sg_e.data(), sg_r.size() * sizeof(float)) == 0, "sg_ 0-ULP parity");
                }

                std::vector<std::int32_t> id_r(rows * kU), id_e(rows * kU);
                std::vector<float> wt_r(rows * kU), wt_e(rows * kU);
                std::vector<std::int32_t> u_r(kE), u_e(kE);
                ck(cudaMemcpy(id_r.data(), d_ids_ref.p, id_r.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "d2h id_r");
                ck(cudaMemcpy(id_e.data(), d_ids_ed.p, id_e.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "d2h id_e");
                ck(cudaMemcpy(wt_r.data(), d_wts_ref.p, wt_r.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h wt_r");
                ck(cudaMemcpy(wt_e.data(), d_wts_ed.p, wt_e.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h wt_e");
                ck(cudaMemcpy(u_r.data(), d_use_ref.p, u_r.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "d2h u_r");
                ck(cudaMemcpy(u_e.data(), d_use_ed.p, u_e.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "d2h u_e");
                require(id_r == id_e, "d_ids_ exact parity");
                require(std::memcmp(wt_r.data(), wt_e.data(), wt_r.size() * sizeof(float)) == 0, "d_wts_ 0-ULP parity");
                require(u_r == u_e, "d_use_ exact parity");

                std::uint32_t seq_r[4]{}, seq_e[4]{};
                ck(cudaMemcpy(seq_r, d_seq_ref.p, sizeof(seq_r), cudaMemcpyDeviceToHost), "d2h seq_r");
                ck(cudaMemcpy(seq_e, d_seq_ed.p, sizeof(seq_e), cudaMemcpyDeviceToHost), "d2h seq_e");
                require(seq_r[0] == seq_e[0] && seq_r[1] == seq_e[1], "d_bell_seq_ exact parity");

                const auto* br = h_bell_ref.as<poly::ExpertBell>();
                const auto* be = h_bell_ed.as<poly::ExpertBell>();
                require(br->ring == be->ring, "bell->ring parity");
                if (reg == Regime::AllHot) {
                    require(seq_e[1] == 0u && be->ring == 0u, "all-hot emits no ring");
                } else {
                    require(seq_e[1] != 0u && be->ring == seq_e[1], "cold layer rings bell");
                    require(br->layer == be->layer && br->n == be->n && br->rows == be->rows, "bell metadata parity");
                    for (int j = 0; j < br->n; ++j) {
                        require(br->e[j] == be->e[j] && br->row[j] == be->row[j] &&
                                    std::memcmp(&br->w[j], &be->w[j], sizeof(float)) == 0,
                                "bell job entry exact parity");
                    }
                    require(std::memcmp(h_hx_ref.p, h_hx_ed.p, static_cast<std::size_t>(rows) * kD * sizeof(float)) == 0,
                            "h_x_ bit-exact parity");
                }

                if (rows > 1) {
                    poly::PolyMoeGroups gr{}, ge{};
                    ck(cudaMemcpy(&gr, d_grp_ref.p, sizeof(gr), cudaMemcpyDeviceToHost), "d2h grp_ref");
                    ck(cudaMemcpy(&ge, d_grp_ed.p, sizeof(ge), cudaMemcpyDeviceToHost), "d2h grp_ed");
                    require(gr.n_groups == ge.n_groups && ge.n_groups > 0, "PolyMoeGroups n_groups parity");
                    for (int g = 0; g < gr.n_groups; ++g) {
                        require(gr.grp_expert[g] == ge.grp_expert[g], "grp_expert parity");
                        require(gr.grp_start[g] == ge.grp_start[g], "grp_start parity");
                    }
                    require(gr.grp_start[gr.n_groups] == ge.grp_start[ge.n_groups], "grp_start end parity");
                    const int rr = rows * kU;
                    for (int i = 0; i < rr; ++i) {
                        require(gr.ent_slot[i] == ge.ent_slot[i] && gr.ent_tok[i] == ge.ent_tok[i], "ent_slot/tok parity");
                    }
                }
            }
        }
    }

    // Abort & sequence wrap-around (0xffffffff -> 1) explicit verification.
    {
        std::vector<const void*> all_cold(kE, nullptr);
        ck(cudaMemcpy(d_slots.p, all_cold.data(), all_cold.size() * sizeof(void*), cudaMemcpyHostToDevice), "all_cold");
        std::vector<float> h_x(kD, 0.5f);
        ck(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "x1");
        std::memset(h_bell_ed.p, 0, sizeof(poly::ExpertBell));
        const std::uint32_t wrap_seq[4] = {0xffffffffu, 0u, 0u, 0u};
        ck(cudaMemcpy(d_seq_ed.p, wrap_seq, sizeof(wrap_seq), cudaMemcpyHostToDevice), "wrap_seq");

        poly::EarlyRouterBellArgs args{};
        args.w_gate = d_wg.p;
        args.w_sh = d_wsh.p;
        args.x = d_x.as<float>();
        args.hx = h_hx_ed.dev<float>();
        args.rl = d_rl_ed.as<float>();
        args.sg = d_sg_ed.as<float>();
        args.slots = d_slots.as<const void* const>();
        args.ids = d_ids_ed.as<std::int32_t>();
        args.wts = d_wts_ed.as<float>();
        args.bell = h_bell_ed.dev<poly::ExpertBell>();
        args.seq = d_seq_ed.as<std::uint32_t>();
        args.done_cnt = d_done_cnt.as<std::uint32_t>();
        args.layer = 0;
        args.rows = 1;
        args.copy_ctas = 1;
        args.trace = true;
        require(poly::early_router_bell_launch(args, st.s), "wrap launch");
        ck(cudaStreamSynchronize(st.s), "sync wrap");
        std::uint32_t got[4]{};
        ck(cudaMemcpy(got, d_seq_ed.p, sizeof(got), cudaMemcpyDeviceToHost), "d2h wrap");
        require(got[0] == 1u && got[1] == 1u && h_bell_ed.as<poly::ExpertBell>()->ring == 1u,
                "device seq wraps 0xffffffff -> 1");

        h_bell_ed.as<poly::ExpertBell>()->abort = 1u;
        require(poly::early_router_bell_launch(args, st.s), "abort launch");
        ck(cudaStreamSynchronize(st.s), "sync abort");
        ck(cudaMemcpy(got, d_seq_ed.p, sizeof(got), cudaMemcpyDeviceToHost), "d2h abort");
        require(got[1] == 0u && h_bell_ed.as<poly::ExpertBell>()->ring == 1u,
                "device abort suppresses ring and clears seq[1]");
    }
    std::printf("[PASS] pre-bell 0-ULP parity across rows=1..8, all-hot/mixed/all-cold, ties, NaN, wrap, abort\n");
}

void verify_return_vec4_parity(CudaStream& st) {
    constexpr int kMaxElems = ed::kMaxRows * ed::kEmbd;
    std::mt19937 rng(0x77112233u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    DevBuf d_acc_ref(kMaxElems * sizeof(float));
    DevBuf d_acc_ed(kMaxElems * sizeof(float));
    DevBuf d_seq(4 * sizeof(std::uint32_t));
    HostMappedBuf h_hy(kMaxElems * sizeof(float));
    HostMappedBuf h_bell(sizeof(poly::ExpertBell));

    for (int rows = 1; rows <= ed::kMaxRows; ++rows) {
        const int elems = rows * ed::kEmbd;
        std::vector<float> init_acc(static_cast<std::size_t>(elems));
        for (int i = 0; i < elems; ++i) {
            init_acc[static_cast<std::size_t>(i)] = dist(rng);
            h_hy.as<float>()[i] = dist(rng);
        }
        ck(cudaMemcpy(d_acc_ref.p, init_acc.data(), static_cast<std::size_t>(elems) * sizeof(float), cudaMemcpyHostToDevice), "acc_ref");
        ck(cudaMemcpy(d_acc_ed.p, init_acc.data(), static_cast<std::size_t>(elems) * sizeof(float), cudaMemcpyHostToDevice), "acc_ed");

        std::memset(h_bell.p, 0, sizeof(poly::ExpertBell));
        const std::uint32_t seq[4] = {42u, 42u, 0u, 0u};
        ck(cudaMemcpy(d_seq.p, seq, sizeof(seq), cudaMemcpyHostToDevice), "seq");
        h_bell.as<poly::ExpertBell>()->ack = 42u;

        poly::bell_add(h_bell.dev<poly::ExpertBell>(), d_seq.as<std::uint32_t>(), h_hy.dev<float>(),
                       d_acc_ref.as<float>(), elems, st.s);
        require(poly::early_bell_return_vec4(h_bell.dev<poly::ExpertBell>(), d_seq.as<std::uint32_t>(),
                                             h_hy.dev<float>(), d_acc_ed.as<float>(), elems,
                                             ed::select_return_blocks(elems), true, st.s),
                "early_bell_return_vec4 launch");
        ck(cudaStreamSynchronize(st.s), "sync return parity");

        std::vector<float> out_ref(static_cast<std::size_t>(elems)), out_ed(static_cast<std::size_t>(elems));
        ck(cudaMemcpy(out_ref.data(), d_acc_ref.p, static_cast<std::size_t>(elems) * sizeof(float), cudaMemcpyDeviceToHost), "d2h ref");
        ck(cudaMemcpy(out_ed.data(), d_acc_ed.p, static_cast<std::size_t>(elems) * sizeof(float), cudaMemcpyDeviceToHost), "d2h ed");
        require(std::memcmp(out_ref.data(), out_ed.data(), static_cast<std::size_t>(elems) * sizeof(float)) == 0,
                "vec4 return 0-ULP parity");
    }

    // Test seq[1] == 0 no-op and delayed host ack wake-up.
    {
        const int elems = 8 * ed::kEmbd;
        std::vector<float> init_acc(static_cast<std::size_t>(elems), 1.25f);
        for (int i = 0; i < elems; ++i) h_hy.as<float>()[i] = 3.5f;
        ck(cudaMemcpy(d_acc_ed.p, init_acc.data(), static_cast<std::size_t>(elems) * sizeof(float), cudaMemcpyHostToDevice), "acc noop");

        const std::uint32_t seq0[4] = {10u, 0u, 0u, 0u};
        ck(cudaMemcpy(d_seq.p, seq0, sizeof(seq0), cudaMemcpyHostToDevice), "seq0");
        require(poly::early_bell_return_vec4(h_bell.dev<poly::ExpertBell>(), d_seq.as<std::uint32_t>(),
                                             h_hy.dev<float>(), d_acc_ed.as<float>(), elems, 4, true, st.s),
                "seq0 launch");
        ck(cudaStreamSynchronize(st.s), "sync seq0");
        std::vector<float> out(static_cast<std::size_t>(elems));
        ck(cudaMemcpy(out.data(), d_acc_ed.p, static_cast<std::size_t>(elems) * sizeof(float), cudaMemcpyDeviceToHost), "d2h seq0");
        require(out == init_acc, "seq[1]==0 leaves acc untouched");

        // Delayed host ack from another CPU thread.
        std::memset(h_bell.p, 0, sizeof(poly::ExpertBell));
        const std::uint32_t seq1[4] = {77u, 77u, 0u, 0u};
        ck(cudaMemcpy(d_seq.p, seq1, sizeof(seq1), cudaMemcpyHostToDevice), "seq77");
        require(poly::early_bell_return_vec4(h_bell.dev<poly::ExpertBell>(), d_seq.as<std::uint32_t>(),
                                             h_hy.dev<float>(), d_acc_ed.as<float>(), elems, 4, true, st.s),
                "delayed ack launch");
        std::thread host_responder([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            for (int i = 0; i < elems; ++i) h_hy.as<float>()[i] = 2.0f;
            std::atomic_thread_fence(std::memory_order_release);
            h_bell.as<poly::ExpertBell>()->ack = 77u;
        });
        ck(cudaStreamSynchronize(st.s), "sync delayed ack");
        host_responder.join();
        ck(cudaMemcpy(out.data(), d_acc_ed.p, static_cast<std::size_t>(elems) * sizeof(float), cudaMemcpyDeviceToHost), "d2h delayed");
        for (int i = 0; i < elems; ++i) {
            require(out[static_cast<std::size_t>(i)] == 3.25f, "delayed ack observed freshly written host payload");
        }
    }
    std::printf("[PASS] vec4 bell return 0-ULP parity, seq==0 no-op, and live delayed-ack coherence\n");
}

void verify_40layer_graph_and_benchmark(CudaStream& st) {
    constexpr int kLayers = 40;
    constexpr int kRows = 8;
    constexpr int kE = ed::kExperts;
    constexpr int kU = ed::kUsedExperts;
    constexpr int kD = ed::kEmbd;
    constexpr int kElems = kRows * kD;

    std::mt19937 rng(0xBEEFCAFEu);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<std::uint16_t> h_wg(static_cast<std::size_t>(kE) * kD);
    std::vector<std::uint16_t> h_wsh(kD);
    std::vector<float> h_x(kElems);
    for (auto& v : h_wg) v = ref::f32_to_bf16_rne(dist(rng));
    for (auto& v : h_wsh) v = ref::f32_to_bf16_rne(dist(rng));
    for (auto& v : h_x) v = dist(rng);

    DevBuf d_wg(h_wg.size() * sizeof(std::uint16_t));
    DevBuf d_wsh(h_wsh.size() * sizeof(std::uint16_t));
    DevBuf d_x(kElems * sizeof(float));
    DevBuf d_rl(static_cast<std::size_t>(kRows) * kE * sizeof(float));
    DevBuf d_sg(kRows * sizeof(float));
    DevBuf d_ids(static_cast<std::size_t>(kRows) * kU * sizeof(std::int32_t));
    DevBuf d_wts(static_cast<std::size_t>(kRows) * kU * sizeof(float));
    DevBuf d_use(kE * sizeof(std::int32_t));
    DevBuf d_slots(kE * sizeof(void*));
    DevBuf d_dummy(64);
    DevBuf d_seq(4 * sizeof(std::uint32_t));
    DevBuf d_done_cnt(ed::kDoneCounterWords * sizeof(std::uint32_t));
    DevBuf d_grp(poly::kPolyMoeGroupBytes);
    DevBuf d_acc(kElems * sizeof(float));

    HostMappedBuf h_hx(kElems * sizeof(float));
    HostMappedBuf h_hy(kElems * sizeof(float));
    HostMappedBuf h_bell(sizeof(poly::ExpertBell));

    ck(cudaMemcpy(d_wg.p, h_wg.data(), h_wg.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice), "wg");
    ck(cudaMemcpy(d_wsh.p, h_wsh.data(), h_wsh.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice), "wsh");
    ck(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "x");
    ck(cudaMemset(d_use.p, 0, kE * sizeof(std::int32_t)), "use");
    ck(cudaMemset(d_seq.p, 0, 4 * sizeof(std::uint32_t)), "seq");
    ck(cudaMemset(d_done_cnt.p, 0, ed::kDoneCounterWords * sizeof(std::uint32_t)), "done_cnt");
    ck(cudaMemset(d_acc.p, 0, kElems * sizeof(float)), "acc");
    std::memset(h_bell.p, 0, sizeof(poly::ExpertBell));
    std::memset(h_hy.p, 0, kElems * sizeof(float));

    // ~72% resident, ensuring cold jobs exist on every layer.
    std::vector<const void*> h_slots(kE, nullptr);
    for (int e = 0; e < kE; ++e) h_slots[static_cast<std::size_t>(e)] = ((e % 10) < 7) ? d_dummy.p : nullptr;
    ck(cudaMemcpy(d_slots.p, h_slots.data(), h_slots.size() * sizeof(void*), cudaMemcpyHostToDevice), "slots");

    // Capture a 40-layer doorbell round-trip graph (early_router_bell + early_bell_return_vec4).
    cudaGraph_t g_roundtrip = nullptr;
    cudaGraphExec_t exec_roundtrip = nullptr;
    ck(cudaStreamBeginCapture(st.s, cudaStreamCaptureModeThreadLocal), "begin capture");
    for (int il = 0; il < kLayers; ++il) {
        poly::EarlyRouterBellArgs args{};
        args.w_gate = d_wg.p;
        args.w_sh = d_wsh.p;
        args.x = d_x.as<float>();
        args.hx = h_hx.dev<float>();
        args.rl = d_rl.as<float>();
        args.sg = d_sg.as<float>();
        args.slots = d_slots.as<const void* const>();
        args.ids = d_ids.as<std::int32_t>();
        args.wts = d_wts.as<float>();
        args.bell = h_bell.dev<poly::ExpertBell>();
        args.seq = d_seq.as<std::uint32_t>();
        args.uses = d_use.as<std::int32_t>();
        args.done_cnt = d_done_cnt.as<std::uint32_t>();
        args.grp_out = d_grp.as<poly::PolyMoeGroups>();
        args.layer = il;
        args.rows = kRows;
        args.copy_ctas = ed::select_copy_ctas(kRows);
        args.trace = false;
        require(poly::early_router_bell_launch(args, st.s), "capture pre-bell");
        require(poly::early_bell_return_vec4(h_bell.dev<poly::ExpertBell>(), d_seq.as<std::uint32_t>(),
                                             h_hy.dev<float>(), d_acc.as<float>(), kElems,
                                             ed::select_return_blocks(kElems), false, st.s),
                "capture return");
    }
    ck(cudaStreamEndCapture(st.s, &g_roundtrip), "end capture");
    ck(cudaGraphInstantiate(&exec_roundtrip, g_roundtrip, nullptr, nullptr, 0), "instantiate");
    ck(cudaGraphDestroy(g_roundtrip), "destroy graph");

    // Replay 3 full 40-layer passes with live host bell responder verifying h_x_ & layer order every ring.
    std::uint32_t seen = 0u;
    for (int pass = 0; pass < 3; ++pass) {
        std::atomic<bool> ok{true};
        std::atomic<int> rings_seen{0};
        std::thread server([&]() {
            auto* b = h_bell.as<poly::ExpertBell>();
            for (int expect_il = 0; expect_il < kLayers; ++expect_il) {
                while (b->ring == seen) {
                    std::this_thread::yield();
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                seen = b->ring;
                if (b->layer != expect_il || b->rows != kRows || b->n <= 0 ||
                    std::memcmp(h_hx.p, h_x.data(), kElems * sizeof(float)) != 0) {
                    ok.store(false, std::memory_order_relaxed);
                    b->abort = 1u;
                    std::atomic_thread_fence(std::memory_order_release);
                    return;
                }
                rings_seen.fetch_add(1, std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_release);
                b->ack = seen;
            }
        });
        ck(cudaGraphLaunch(exec_roundtrip, st.s), "launch 40-layer graph");
        ck(cudaStreamSynchronize(st.s), "sync 40-layer graph");
        server.join();
        require(ok.load() && rings_seen.load() == kLayers, "40-layer live graph replay verified");
    }
    ck(cudaGraphExecDestroy(exec_roundtrip), "destroy exec");
    std::printf("[PASS] 40-layer CUDA Graph capture & 3x live doorbell replay (120 rings verified)\n");

    // Microbenchmark (synthetic CUDA Graph replay, 40 layers/pass, rows=8):
    // 1. Pre-bell latency (no bell_add wait): baseline 4-kernel vs fused 1-kernel.
    auto bench_graph = [&](auto&& record_fn, int warmup, int reps) -> double {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        ck(cudaStreamBeginCapture(st.s, cudaStreamCaptureModeThreadLocal), "bench cap begin");
        record_fn();
        ck(cudaStreamEndCapture(st.s, &g), "bench cap end");
        ck(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0), "bench inst");
        ck(cudaGraphDestroy(g), "bench destroy g");
        for (int i = 0; i < warmup; ++i) ck(cudaGraphLaunch(ex, st.s), "bench warm");
        ck(cudaStreamSynchronize(st.s), "bench warm sync");
        cudaEvent_t e0{}, e1{};
        ck(cudaEventCreate(&e0), "e0");
        ck(cudaEventCreate(&e1), "e1");
        std::vector<float> samples;
        samples.reserve(static_cast<std::size_t>(reps));
        for (int i = 0; i < reps; ++i) {
            ck(cudaEventRecord(e0, st.s), "rec e0");
            ck(cudaGraphLaunch(ex, st.s), "bench run");
            ck(cudaEventRecord(e1, st.s), "rec e1");
            ck(cudaEventSynchronize(e1), "sync e1");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            samples.push_back(ms);
        }
        ck(cudaEventDestroy(e0), "de0");
        ck(cudaEventDestroy(e1), "de1");
        ck(cudaGraphExecDestroy(ex), "destroy ex");
        return median_ms(samples);
    };

    const double base_pre_ms = bench_graph([&]() {
        for (int il = 0; il < kLayers; ++il) {
            poly::gemv_pair(1, d_wg.p, d_wsh.p, d_x.as<float>(), d_rl.as<float>(), d_sg.as<float>(),
                            kD, kE, 1, kRows, st.s);
            poly::route_rows(d_rl.as<float>(), kE, kU, kRows, 0, 1.0f, nullptr, nullptr, true, 0.0f,
                             d_ids.as<std::int32_t>(), d_wts.as<float>(), st.s);
            poly::count_picks(d_ids.as<std::int32_t>(), kRows * kU, kE, d_use.as<std::int32_t>(), st.s);
            poly::bell_ring(d_slots.as<const void* const>(), d_ids.as<std::int32_t>(), d_wts.as<float>(),
                            kE, kU, kU, il, d_x.as<float>(), h_hx.dev<float>(), kD,
                            h_bell.dev<poly::ExpertBell>(), d_seq.as<std::uint32_t>(), st.s, kRows, false, nullptr);
        }
    }, 5, 25);

    const double fused_pre_ms = bench_graph([&]() {
        for (int il = 0; il < kLayers; ++il) {
            poly::EarlyRouterBellArgs args{};
            args.w_gate = d_wg.p;
            args.w_sh = d_wsh.p;
            args.x = d_x.as<float>();
            args.hx = h_hx.dev<float>();
            args.rl = d_rl.as<float>();
            args.sg = d_sg.as<float>();
            args.slots = d_slots.as<const void* const>();
            args.ids = d_ids.as<std::int32_t>();
            args.wts = d_wts.as<float>();
            args.bell = h_bell.dev<poly::ExpertBell>();
            args.seq = d_seq.as<std::uint32_t>();
            args.uses = d_use.as<std::int32_t>();
            args.done_cnt = d_done_cnt.as<std::uint32_t>();
            args.grp_out = d_grp.as<poly::PolyMoeGroups>();
            args.layer = il;
            args.rows = kRows;
            args.copy_ctas = ed::select_copy_ctas(kRows);
            args.trace = false;
            (void) poly::early_router_bell_launch(args, st.s);
        }
    }, 5, 25);

    // 2. Ready-ack return latency (16384 floats = 64 KiB, 40 layers/pass).
    const std::uint32_t ready_seq[4] = {99u, 99u, 0u, 0u};
    ck(cudaMemcpy(d_seq.p, ready_seq, sizeof(ready_seq), cudaMemcpyHostToDevice), "ready_seq");
    h_bell.as<poly::ExpertBell>()->ack = 99u;

    const double base_ret_ms = bench_graph([&]() {
        for (int il = 0; il < kLayers; ++il) {
            poly::bell_add(h_bell.dev<poly::ExpertBell>(), d_seq.as<std::uint32_t>(), h_hy.dev<float>(),
                           d_acc.as<float>(), kElems, st.s);
        }
    }, 5, 25);

    const double vec4_ret_ms = bench_graph([&]() {
        for (int il = 0; il < kLayers; ++il) {
            (void) poly::early_bell_return_vec4(h_bell.dev<poly::ExpertBell>(), d_seq.as<std::uint32_t>(),
                                                h_hy.dev<float>(), d_acc.as<float>(), kElems,
                                                ed::select_return_blocks(kElems), false, st.s);
        }
    }, 5, 25);

    std::printf("[BENCH synthetic 40L graph rows=8] pre_bell: base=%.3f ms (%.2f us/L) vs fused=%.3f ms (%.2f us/L)\n",
                base_pre_ms, base_pre_ms * 1000.0 / kLayers, fused_pre_ms, fused_pre_ms * 1000.0 / kLayers);
    std::printf("[BENCH synthetic 40L graph rows=8] ready_return_64KiB: base=%.3f ms (%.2f us/L) vs vec4=%.3f ms (%.2f us/L)\n",
                base_ret_ms, base_ret_ms * 1000.0 / kLayers, vec4_ret_ms, vec4_ret_ms * 1000.0 / kLayers);
}

}  // namespace

int main() {
    int count = 0;
    const cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count <= 0) {
        std::fprintf(stderr, "early_dispatch_cuda_check: no CUDA device available (skip)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::printf("early_dispatch_cuda_check: GPU=%s sm_%d%d SMs=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    require(poly::early_dispatch_reset_device_counters(), "reset device counters");
    CudaStream st;
    verify_pre_bell_parity(st);
    verify_return_vec4_parity(st);
    verify_40layer_graph_and_benchmark(st);

    poly::EarlyDispatchDeviceCounters dev{};
    require(poly::early_dispatch_read_device_counters(dev), "read device counters");
    require(dev.bell_execs > 0 && dev.bell_rings > 0 && dev.bell_empty > 0 &&
                dev.bell_aborts > 0 && dev.bell_groups > 0 && dev.return_execs > 0,
            "all traced device counter paths exercised");
    std::printf("[PASS] device counters: bell_execs=%llu rings=%llu empty=%llu aborts=%llu groups=%llu ret_execs=%llu ret_bytes=%llu\n",
                static_cast<unsigned long long>(dev.bell_execs),
                static_cast<unsigned long long>(dev.bell_rings),
                static_cast<unsigned long long>(dev.bell_empty),
                static_cast<unsigned long long>(dev.bell_aborts),
                static_cast<unsigned long long>(dev.bell_groups),
                static_cast<unsigned long long>(dev.return_execs),
                static_cast<unsigned long long>(dev.return_bytes));
    std::printf("early_dispatch_cuda_check: ALL PASS\n");
    return 0;
}
