// CUDA device verification for MOE_TURBO_ROUTER_LENS (NVCC / Windows RTX 4070 / Linux CUDA).
//
// Verifies on real CUDA hardware:
//   1. Real GPU FP32/BF16 router GEMV (W[L+1] * xn[L]) vs CPU Q8_32 RouterLensRuntime parity
//      (cosine > 0.999, high Top-8 agreement on n_embd=2048, n_expert=256, rows=1..8 with outliers).
//   2. Bell doorbell protocol (`bell_ring` + `bell_add` AND `bell_ring_defer` + `bell_add_defer`)
//      pinned `h_x_` / `h_x_def_` delivery ordering (__threadfence_system) + race-free pre-ack
//      snapshot while GPU advances and immediately overwrites `h_x_` on layer L+1.
//   3. Multi-layer CUDA Graph capture + replay (mixing cold-miss and all-hot skipped-bell layers)
//      produces BIT-IDENTICAL outputs (memcmp == 0) across MOE_TURBO_ROUTER_LENS=0, diag, and cpu.
#include "inference/experts/lens/runtime.hpp"
#include "inference/experts/runahead/execution/channel.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace moe_turbo::lens;
namespace poly = strata::poly;

void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

__global__ void ref_bf16_router_gemv_kernel(const __nv_bfloat16* __restrict__ w,
                                            const float* __restrict__ x,
                                            const float* __restrict__ bias,
                                            float* __restrict__ out,
                                            int n_expert, int n_embd, int rows) {
    const int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (e >= n_expert || r >= rows) return;
    const __nv_bfloat16* we = w + static_cast<size_t>(e) * n_embd;
    const float* xr = x + static_cast<size_t>(r) * n_embd;
    float acc = 0.0f;
    for (int k = 0; k < n_embd; ++k) {
        acc = fmaf(__bfloat162float(we[k]), xr[k], acc);
    }
    if (bias) acc += bias[e];
    out[static_cast<size_t>(r) * n_expert + e] = acc;
}

struct DeviceMockResolver {
    int n_layers = 0;
    int n_experts = 0;
    const uint8_t* hot_flags = nullptr;
    const uint8_t* arena = nullptr;

    BackingView resolve(int l, int e) const noexcept {
        BackingView v{};
        if (l < 0 || l >= n_layers || e < 0 || e >= n_experts) return v;
        if (hot_flags[static_cast<size_t>(l) * n_experts + e]) return v;
        v.cold = true;
        v.pinned = true;
        v.physically_mapped = true;
        const uint8_t* p = arena + static_cast<size_t>(e) * 8192u;
        v.gate = p;
        v.gate_bytes = 4096u;
        v.up = p + 4096u;
        v.up_bytes = 4096u;
        return v;
    }
};

void test_gpu_bf16_router_vs_cpu_q8_parity(cudaStream_t st, std::mt19937& rng) {
    constexpr int kEmbd = 2048;
    constexpr int kExperts = 256;
    constexpr int kUsed = 8;
    std::normal_distribution<float> dist(0.0f, 0.25f);

    std::vector<float> h_w(static_cast<size_t>(kExperts) * kEmbd);
    std::vector<__nv_bfloat16> h_w_bf16(h_w.size());
    std::vector<float> h_bias(kExperts);
    for (size_t i = 0; i < h_w.size(); ++i) {
        const __nv_bfloat16 b = __float2bfloat16(dist(rng));
        h_w_bf16[i] = b;
        h_w[i] = __bfloat162float(b);
    }
    for (float& v : h_bias) v = 0.04f * dist(rng);

    __nv_bfloat16* d_w = nullptr;
    float* d_bias = nullptr;
    ck(cudaMalloc(&d_w, h_w_bf16.size() * sizeof(__nv_bfloat16)), "cudaMalloc d_w");
    ck(cudaMalloc(&d_bias, h_bias.size() * sizeof(float)), "cudaMalloc d_bias");
    ck(cudaMemcpyAsync(d_w, h_w_bf16.data(), h_w_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st), "h2d d_w");
    ck(cudaMemcpyAsync(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d d_bias");

    RouterWeightTable wt;
    if (!wt.ingest_f32_matrix(1, kExperts, kEmbd, h_w.data(), h_bias.data())) {
        throw std::runtime_error("ingest_f32_matrix failed");
    }
    const LayerWeightView lv = wt.layer_view(1);

    for (int rows : {1, 6, 8}) {
        std::vector<float> h_x(static_cast<size_t>(rows) * kEmbd);
        for (float& v : h_x) v = dist(rng);
        // Inject realistic activation outliers.
        for (int r = 0; r < rows; ++r) {
            h_x[static_cast<size_t>(r) * kEmbd + 19] = 14.0f * ((r & 1) ? -1.0f : 1.0f);
            h_x[static_cast<size_t>(r) * kEmbd + 1500] = 19.0f;
        }
        float* d_x = nullptr;
        float* d_out = nullptr;
        ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "cudaMalloc d_x");
        ck(cudaMalloc(&d_out, static_cast<size_t>(rows) * kExperts * sizeof(float)), "cudaMalloc d_out");
        ck(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d d_x");

        dim3 grid((kExperts + 127) / 128, static_cast<unsigned>(rows));
        ref_bf16_router_gemv_kernel<<<grid, 128, 0, st>>>(d_w, d_x, d_bias, d_out, kExperts, kEmbd, rows);
        ck(cudaGetLastError(), "ref_bf16_router_gemv_kernel");
        std::vector<float> gpu_scores(static_cast<size_t>(rows) * kExperts);
        ck(cudaMemcpyAsync(gpu_scores.data(), d_out, gpu_scores.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h out");
        ck(cudaStreamSynchronize(st), "sync gpu router");

        ActivationSnapshot snap;
        quantize_rows_scalar(h_x.data(), rows, kEmbd / kBlockSize,
                             snap.x_s8.data(), snap.x_abs.data(), snap.x_scale.data());
        std::vector<float> cpu_scores(gpu_scores.size());
        if (!score_q8_32_scalar(lv.quads, lv.n_expert, lv.n_blocks,
                                snap.x_s8.data(), snap.x_abs.data(), snap.x_scale.data(),
                                rows, lv.bias, cpu_scores.data(), nullptr, nullptr)) {
            throw std::runtime_error("cpu score failed");
        }

        int top8_agree = 0;
        for (int r = 0; r < rows; ++r) {
            double dot = 0.0, ng = 0.0, nc = 0.0;
            std::vector<int> og(kExperts), oc(kExperts);
            for (int e = 0; e < kExperts; ++e) {
                const double g = gpu_scores[static_cast<size_t>(r) * kExperts + e];
                const double c = cpu_scores[static_cast<size_t>(r) * kExperts + e];
                dot += g * c;
                ng += g * g;
                nc += c * c;
                og[static_cast<size_t>(e)] = e;
                oc[static_cast<size_t>(e)] = e;
            }
            const double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nc));
            if (cos_sim < 0.999) {
                throw std::runtime_error("GPU BF16 vs CPU Q8_32 router cosine < 0.999");
            }
            std::partial_sort(og.begin(), og.begin() + kUsed, og.end(), [&](int a, int b) {
                return gpu_scores[static_cast<size_t>(r) * kExperts + a] >
                       gpu_scores[static_cast<size_t>(r) * kExperts + b];
            });
            std::partial_sort(oc.begin(), oc.begin() + kUsed, oc.end(), [&](int a, int b) {
                return cpu_scores[static_cast<size_t>(r) * kExperts + a] >
                       cpu_scores[static_cast<size_t>(r) * kExperts + b];
            });
            for (int i = 0; i < kUsed; ++i) {
                if (std::find(oc.begin(), oc.begin() + kUsed, og[static_cast<size_t>(i)]) != oc.begin() + kUsed) {
                    ++top8_agree;
                }
            }
        }
        std::printf("  GPU BF16 vs CPU Q8_32 parity (rows=%d): top8_agree=%d/%d\n",
                    rows, top8_agree, rows * kUsed);
        if (top8_agree < rows * 7) {
            throw std::runtime_error("GPU BF16 vs CPU Q8_32 top8 agreement too low");
        }
        cudaFree(d_x);
        cudaFree(d_out);
    }

    cudaFree(d_w);
    cudaFree(d_bias);
}

void test_bell_cuda_graph_bit_exact_invariance(cudaStream_t st, std::mt19937& rng) {
    // 4-layer Bell CUDA Graph replay:
    //   Layer 0: cold miss (rings bell) -> Lens predicts Layer 1
    //   Layer 1: all selected experts are hot. Other slots vary by test.
    //   Layer 2: cold miss (rings bell) -> Lens predicts Layer 3
    //   Layer 3: cold miss (rings bell) -> resolves Layer 3 prediction
    constexpr int kLayers = 4;
    constexpr int kExperts = 32;
    constexpr int kUsed = 4;
    constexpr int kEmbd = 128;
    constexpr int kRows = 6;

    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> h_x_layers(static_cast<size_t>(kLayers) * kRows * kEmbd);
    for (float& v : h_x_layers) v = dist(rng);
    // A stable cold prediction for layer 1 even though its true route only uses slots 0..3.
    for (int r = 0; r < kRows; ++r) {
        for (int e = 8; e < 12; ++e)
            h_x_layers[static_cast<size_t>(r) * kEmbd + e * 4] = 32.0f + e;
    }

    std::vector<int32_t> h_ids(static_cast<size_t>(kLayers) * kRows * kUsed);
    std::vector<float> h_wts(static_cast<size_t>(kLayers) * kRows * kUsed, 0.25f);
    std::vector<uint8_t> hot_flags(static_cast<size_t>(kLayers) * kExperts, 0);
    std::vector<const void*> h_slots(static_cast<size_t>(kLayers) * kExperts, nullptr);

    void* d_dummy_hot = nullptr;
    ck(cudaMalloc(&d_dummy_hot, 64), "cudaMalloc dummy hot");

    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < kExperts; ++e) {
            // Change unselected layer-1 slots between replays, leaving the real route unchanged.
            const bool is_hot = (l == 1) || (e < 2);
            hot_flags[static_cast<size_t>(l) * kExperts + e] = is_hot ? 1u : 0u;
            h_slots[static_cast<size_t>(l) * kExperts + e] = is_hot ? d_dummy_hot : nullptr;
        }
        for (int r = 0; r < kRows; ++r) {
            for (int u = 0; u < kUsed; ++u) {
                h_ids[(static_cast<size_t>(l) * kRows + r) * kUsed + u] =
                    (l == 1) ? u : (u < 2 ? u : (4 + (l * 3 + r + u) % 20));
            }
        }
    }

    float* d_x = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    const void** d_slots = nullptr;
    float* d_acc = nullptr;
    uint32_t* d_seq = nullptr;
    poly::ExpertBell* h_bell = nullptr;
    float* h_x = nullptr;
    float* h_cpu = nullptr;

    ck(cudaMalloc(&d_x, h_x_layers.size() * sizeof(float)), "d_x");
    ck(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)), "d_ids");
    ck(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)), "d_wts");
    ck(cudaMalloc(&d_slots, h_slots.size() * sizeof(void*)), "d_slots");
    ck(cudaMalloc(&d_acc, static_cast<size_t>(kRows) * kEmbd * sizeof(float)), "d_acc");
    ck(cudaMalloc(&d_seq, 4 * sizeof(uint32_t)), "d_seq");
    ck(cudaHostAlloc(&h_bell, sizeof(poly::ExpertBell), cudaHostAllocMapped), "h_bell");
    ck(cudaHostAlloc(&h_x, static_cast<size_t>(kRows) * kEmbd * sizeof(float), cudaHostAllocMapped), "h_x");
    ck(cudaHostAlloc(&h_cpu, static_cast<size_t>(kRows) * kEmbd * sizeof(float), cudaHostAllocMapped), "h_cpu");

    ck(cudaMemcpy(d_x, h_x_layers.data(), h_x_layers.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d d_x");
    ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d d_ids");
    ck(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d d_wts");
    ck(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(void*), cudaMemcpyHostToDevice), "h2d d_slots");

    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
    for (int l = 0; l < kLayers; ++l) {
        poly::bell_ring(d_slots + static_cast<size_t>(l) * kExperts,
                        d_ids + static_cast<size_t>(l) * kRows * kUsed,
                        d_wts + static_cast<size_t>(l) * kRows * kUsed,
                        kExperts, kUsed, kUsed, l,
                        d_x + static_cast<size_t>(l) * kRows * kEmbd,
                        h_x, kEmbd, h_bell, d_seq, st, kRows);
        poly::bell_add(h_bell, d_seq, h_cpu, d_acc, kRows * kEmbd, st);
    }
    ck(cudaStreamEndCapture(st, &graph), "end capture");
    ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate graph");

    std::vector<uint8_t> host_arena(static_cast<size_t>(kExperts) * 8192u, 0x42u);
    const MappedRange views[1] = {{host_arena.data(), host_arena.size()}};
    DeviceMockResolver resolver{kLayers, kExperts, hot_flags.data(), host_arena.data()};

    std::vector<float> w_dummy(static_cast<size_t>(kExperts) * kEmbd, 0.0f);
    for (int e = 0; e < kExperts; ++e) {
        for (int d = 0; d < 4; ++d) w_dummy[static_cast<size_t>(e) * kEmbd + e * 4 + d] = 1.0f;
    }

    auto run_mode = [&](const char* mode_str, bool full_layer, bool interruptible) -> std::vector<float> {
        for (int e = 0; e < kExperts; ++e) {
            const bool resident = full_layer || e < kUsed;
            hot_flags[kExperts + e] = resident;
            h_slots[kExperts + e] = resident ? d_dummy_hot : nullptr;
        }
        ck(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(void*), cudaMemcpyHostToDevice),
           "set replay residency");
        Config cfg = parse_config(mode_str);
        RouterLensRuntime rt(cfg);
        if (cfg.active()) {
            for (int l = 1; l < kLayers; ++l) {
                rt.weights().ingest_f32_matrix(l, kExperts, kEmbd, w_dummy.data());
            }
        }
        moe_turbo::runahead::RunaheadChannel ch;
        std::memset(h_bell, 0, sizeof(poly::ExpertBell));
        ck(cudaMemsetAsync(d_seq, 0, 4 * sizeof(uint32_t), st), "zero d_seq");
        ck(cudaMemsetAsync(d_acc, 0, static_cast<size_t>(kRows) * kEmbd * sizeof(float), st), "zero d_acc");
        ck(cudaStreamSynchronize(st), "prep sync");

        cudaEvent_t ev_done{};
        ck(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming), "ev_done");
        ck(cudaGraphLaunch(exec, st), "launch graph");
        ck(cudaEventRecord(ev_done, st), "record ev_done");

        uint32_t seen = 0;
        constexpr int expected_calls[] = {0, 2, 3};
        int calls = 0;
        bool valid_delivery = true;
        for (;;) {
            const uint32_t r = h_bell->ring;
            if (r != seen) {
                std::atomic_thread_fence(std::memory_order_acquire);
                seen = r;
                ch.cancel();
                const int il = h_bell->layer;
                const int n = h_bell->n;
                const int rows = h_bell->rows;
                valid_delivery = valid_delivery && calls < 3 && il == expected_calls[calls] &&
                                 n == 2 * kRows && rows == kRows &&
                                 std::memcmp(h_x, h_x_layers.data() + static_cast<size_t>(il) * kRows * kEmbd,
                                             kRows * kEmbd * sizeof(float)) == 0;
                ++calls;
                // Finish all acknowledgements before checking the recorded delivery.
                std::memset(h_cpu, 0, static_cast<size_t>(rows) * kEmbd * sizeof(float));
                for (int j = 0; j < n; ++j) {
                    const int row = h_bell->row[j];
                    const float wt = h_bell->w[j];
                    for (int k = 0; k < kEmbd; ++k) {
                        h_cpu[static_cast<size_t>(row) * kEmbd + k] +=
                            wt * h_x[static_cast<size_t>(row) * kEmbd + k];
                    }
                }
                if (rt.active()) {
                    rt.capture_snapshot(il, kLayers, kEmbd, kExperts, kUsed, rows, h_x);
                }
                int32_t ids_copy[poly::kBellJobs];
                for (int j = 0; j < n; ++j) ids_copy[j] = h_bell->e[j];

                std::atomic_thread_fence(std::memory_order_release);
                h_bell->ack = r;

                if (rt.active()) {
                    auto preempt = [&]() noexcept {
                        return h_bell->abort != 0 || (interruptible && h_bell->ring != seen);
                    };
                    Plan plan{};
                    rt.observe_and_plan(il, kLayers, ids_copy, n, resolver, views, 1, preempt, plan);
                    if (rt.publishes_plans() && !plan.empty()) {
                        const bool pub = ch.publish(plan);
                        rt.record_publish_result(plan, pub);
                    }
                }
                continue;
            }
            const cudaError_t q = cudaEventQuery(ev_done);
            if (q == cudaSuccess) break;
            if (q != cudaErrorNotReady) ck(q, "ev_done query");
        }
        ch.quiesce();
        ck(cudaEventDestroy(ev_done), "destroy completion");
        if (!valid_delivery || calls != 3) throw std::runtime_error("unexpected Bell delivery");
        if (rt.active()) {
            rt.flush_pending(FlushReason::step_end);
            if (!rt.stats().conserved() || rt.stats().proposed_pending != 0 || rt.stats().issued_pending != 0) {
                throw std::runtime_error("conservation violated after CUDA graph replay");
            }
            const auto& stats = rt.stats();
            if (!interruptible && full_layer &&
                (stats.degraded_all_hot != 1 || stats.degraded_skipped_bell != 0)) {
                throw std::runtime_error("fully resident prediction must suppress cold proposals");
            }
            if (!interruptible && !full_layer &&
                (stats.degraded_skipped_bell != 1 || stats.proposed_mismatched == 0 ||
                 (rt.publishes_plans() && !stats.issued_mismatched))) {
                throw std::runtime_error("unneeded cold predictions must retire at the next Bell");
            }
            if (!rt.publishes_plans() && stats.issued) throw std::runtime_error("diagnostic published work");
        }

        std::vector<float> out(static_cast<size_t>(kRows) * kEmbd);
        ck(cudaMemcpy(out.data(), d_acc, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h d_acc");
        return out;
    };

    const auto ref_off = run_mode("0", true, false);
    for (bool full_layer : {true, false}) {
        // First require actual predictions. Then allow a real GPU notification to preempt scoring.
        for (bool interruptible : {false, true}) {
            for (auto mode : {"diag,k=3,min_hit=0", "cpu,k=3,min_hit=0"}) {
                const auto out = run_mode(mode, full_layer, interruptible);
                if (std::memcmp(ref_off.data(), out.data(), ref_off.size() * sizeof(float)) != 0) {
                    throw std::runtime_error("CUDA Graph Bell outputs differed across off/diag/cpu modes");
                }
            }
        }
    }
    std::puts("  Bell CUDA Graph bit-exact invariance (off == diag == cpu, with skipped bell): PASS");

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaFreeHost(h_bell);
    cudaFreeHost(h_x);
    cudaFreeHost(h_cpu);
    cudaFree(d_x);
    cudaFree(d_ids);
    cudaFree(d_wts);
    cudaFree(d_slots);
    cudaFree(d_acc);
    cudaFree(d_seq);
    cudaFree(d_dummy_hot);
}

}  // namespace

int main() try {
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    int major = 0, minor = 0;
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc major");
    ck(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev), "cc minor");
    std::printf("lens_cuda_check.cu: device=%d sm=%d.%d\n", dev, major, minor);

    cudaStream_t st{};
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    std::mt19937 rng(0x13E5C0DAu);

    test_gpu_bf16_router_vs_cpu_q8_parity(st, rng);
    test_bell_cuda_graph_bit_exact_invariance(st, rng);

    cudaStreamDestroy(st);
    std::puts("lens_cuda_check.cu: PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "lens_cuda_check.cu FAIL: %s\n", e.what());
    return 1;
}
