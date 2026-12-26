// Synthetic CUDA VMM and graph-lifetime test. Engine hashes and throughput are separate checks.
// Build with nvcc -std=c++17 -O2 -arch=sm_89 -I. <this file> -lcuda -o <an executable on D:>.

#include "inference/experts/residency/reclaim/runtime.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

#define CK_CUDA(call)                                                                                 \
    do {                                                                                              \
        const cudaError_t err__ = (call);                                                             \
        if (err__ != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
            return 1;                                                                                 \
        }                                                                                             \
    } while (0)

#define CK_CU(call)                                                                                   \
    do {                                                                                              \
        const CUresult r__ = (call);                                                                  \
        if (r__ != CUDA_SUCCESS) {                                                                    \
            const char* s__ = nullptr;                                                                \
            cuGetErrorString(r__, &s__);                                                              \
            std::fprintf(stderr, "CU error %s:%d: %s\n", __FILE__, __LINE__, s__ ? s__ : "unknown");  \
            return 1;                                                                                 \
        }                                                                                             \
    } while (0)

// Exercise every permanent pointer in a captured graph, including a recurrent read of score.
__global__ void decode_step_kernel(const float* __restrict__ in, float* __restrict__ score_few,
                                   uint8_t* __restrict__ xq_few, uint8_t* __restrict__ q8_few,
                                   uint64_t* __restrict__ part, float* __restrict__ out, int n_elems, int iter_seed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    const float x = in[i];
    const float w = 0.001953125f * static_cast<float>((i + iter_seed) & 63);
    const float s = fmaf(x, w, score_few[i]);
    score_few[i] = s;
    const uint8_t qx = static_cast<uint8_t>((i + iter_seed) & 0x7f);
    xq_few[i] = qx;
    q8_few[i] = static_cast<uint8_t>(qx ^ 0x55u);
    part[i] = static_cast<uint64_t>(q8_few[i]) + xq_few[i];
    out[i] = fmaf(s, 0.5f, static_cast<float>(static_cast<int>(part[i]) - 64) * 0.0009765625f);
}

struct VmmRegion {
    CUdeviceptr base = 0;
    size_t reserved = 0;
    size_t mapped = 0;
    std::vector<std::pair<CUmemGenericAllocationHandle, size_t>> pieces;
};

size_t align_up(size_t n, size_t g) { return (n + g - 1) / g * g; }

bool vmm_reserve(VmmRegion& r, size_t bytes, size_t grain) {
    r.reserved = align_up(bytes, grain);
    return cuMemAddressReserve(&r.base, r.reserved, grain, 0, 0) == CUDA_SUCCESS;
}

bool vmm_map_from_pool(VmmRegion& r, size_t want, size_t grain, int dev,
                       std::vector<CUmemGenericAllocationHandle>& pool) {
    const size_t target = align_up(want, grain);
    if (target > r.reserved || target < r.mapped || target - r.mapped > pool.size() * grain) return false;
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    while (r.mapped < target) {
        if (pool.empty()) return false;
        const CUmemGenericAllocationHandle h = pool.back();
        pool.pop_back();
        if (cuMemMap(r.base + r.mapped, grain, 0, h, 0) != CUDA_SUCCESS) {
            pool.push_back(h);
            return false;
        }
        if (cuMemSetAccess(r.base + r.mapped, grain, &access, 1) != CUDA_SUCCESS) {
            cuMemUnmap(r.base + r.mapped, grain);
            pool.push_back(h);
            return false;
        }
        r.pieces.emplace_back(h, grain);
        r.mapped += grain;
    }
    return true;
}

void vmm_unmap_to_pool(VmmRegion& r, size_t keep, std::vector<CUmemGenericAllocationHandle>& pool) {
    while (!r.pieces.empty() && r.mapped - r.pieces.back().second >= keep) {
        const auto [h, sz] = r.pieces.back();
        if (cuMemUnmap(r.base + r.mapped - sz, sz) != CUDA_SUCCESS)
            throw std::runtime_error("cuMemUnmap failed");
        r.pieces.pop_back();
        r.mapped -= sz;
        pool.push_back(h);
    }
}

void vmm_free(VmmRegion& r, std::vector<CUmemGenericAllocationHandle>& pool) {
    vmm_unmap_to_pool(r, 0, pool);
    if (r.base) {
        if (cuMemAddressFree(r.base, r.reserved) != CUDA_SUCCESS)
            throw std::runtime_error("cuMemAddressFree failed");
        r.base = 0;
        r.reserved = 0;
    }
}

}  // namespace

int main() try {
    using namespace moe_turbo::residency::reclaim;

    CK_CU(cuInit(0));
    int dev = 0;
    CK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK_CUDA(cudaGetDeviceProperties(&prop, dev));
    int vmm_ok = 0;
    CUdevice cu_dev = 0;
    CK_CU(cuDeviceGet(&cu_dev, dev));
    CK_CU(cuDeviceGetAttribute(&vmm_ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev));
    if (!vmm_ok) {
        std::fprintf(stderr, "reclaim_device_check: device %s lacks CUDA VMM; skipping\n", prop.name);
        return 77;
    }

    CUmemAllocationProp aprop{};
    aprop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    aprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    aprop.location.id = dev;
    size_t grain = 0;
    CK_CU(cuMemGetAllocationGranularity(&grain, &aprop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));

    // Fixed synthetic dimensions. These are input sizes, not measured engine allocations.
    constexpr size_t kSnapBytes = 66173960u;                       // 63.11 MiB
    constexpr size_t kScoreBatchBytes = size_t(64) << 20;          // 64.00 MiB
    constexpr size_t kScoreFewBytes = 16u * 16u * 33u * 258u * sizeof(float);  // 8.31 MiB
    constexpr size_t kXqFullBytes = 1024u * 2304u;                 // 2.25 MiB
    constexpr size_t kQ8FullBytes = 1024u * 9216u;                 // 9.00 MiB
    constexpr size_t kXqFewBytes = 31u * 2304u;                    // 0.07 MiB
    constexpr size_t kQ8FewBytes = 31u * 9216u;                    // 0.27 MiB
    constexpr size_t kDenseTcBytes = size_t(14) << 20;             // 14.00 MiB (conservative kept prompt scratch)
    constexpr size_t kQsaPartBytes = size_t(8) << 20;              // 8.00 MiB (32K context)
    constexpr size_t kQsaFewBytes = 31u * 8192u;
    constexpr size_t kStageNarrowBytes = size_t(130) << 20;        // 130.00 MiB
    constexpr size_t kStageFloorBytes = size_t(18) << 20;          // 18.00 MiB

    // Fail if the host planner and the actual device sizes diverge.
    ResidencyReclaimRuntime rt(parse_config("workspace"));
    {
        SnapElideInput si{};
        si.ro_verify_supported = true;
        si.window = 8;
        si.step_snap_slots = 0;
        si.rec_dev_floats = kSnapBytes / sizeof(float);
        si.snap_stride_floats = kSnapBytes / sizeof(float);
        rt.evaluate_snap_elide(si);

        ScoreSplitInput sc{};
        sc.vmm = true;
        sc.gpu_experts = true;
        sc.window = 8;
        sc.rows = 1024;
        sc.max_context = 32768;
        sc.n_head = 16;
        sc.n_kv = 2;
        sc.head_dim = 256;
        sc.qsa_sel_cap = 2051;
        sc.min_idx_block = 4;
        sc.max_dense_keys = 2051;
        sc.chunk = 32;
        sc.score_floats = kScoreBatchBytes / sizeof(float);
        rt.evaluate_score_split(sc);

        XqQ8SplitInput xq{};
        xq.two_scratch = true;
        xq.prompt_lends = true;
        xq.rows = 1024;
        xq.cap_rows = 1024;
        xq.n_ff_exp = 512;
        xq.card_rows = 256;
        xq.xq_row_bytes = 2304u;
        xq.q8_qmax_row_bytes = 9216u;
        xq.q8_exp_row_bytes = 576u;
        rt.evaluate_xq_q8_split(xq);

        DenseTcPromptInput dtc{};
        dtc.prompt_lends = true;
        dtc.keep_scratch = true;
        dtc.cap_rows = 1024;
        dtc.x_bf16_bytes = size_t(4) << 20;
        dtc.w_bf16_bytes = size_t(10) << 20;
        rt.evaluate_dense_tc_prompt(dtc);

        QsaSelectPromptInput qsa{};
        qsa.prompt_lends = true;
        qsa.select_v2_on = true;
        qsa.max_context = 32768;
        qsa.min_idx_block = 4;
        qsa.max_rows = 1024;
        rt.evaluate_qsa_select_prompt(qsa);

        StageZeroInput stz{};
        stz.pool_claimed = true;
        stz.stage_mapped = kStageNarrowBytes;
        stz.baseline_floor_mapped = kStageFloorBytes;
        if (!rt.evaluate_stage_zero(stz).apply) return 1;
    }
    constexpr size_t baseline = kSnapBytes + kScoreBatchBytes + kXqFullBytes + kQ8FullBytes +
                                kDenseTcBytes + kQsaPartBytes;
    constexpr size_t few = kScoreFewBytes + kXqFewBytes + kQ8FewBytes + kQsaFewBytes;
    if (rt.ledger().pre_cache_applied_bytes() != baseline - few ||
        rt.ledger().stage_floor_reclaimable_bytes != kStageFloorBytes) {
        std::fprintf(stderr, "FAIL: device fixture and planner disagree\n");
        return 1;
    }

    size_t free0 = 0, total0 = 0;
    CK_CUDA(cudaMemGetInfo(&free0, &total0));
    std::printf("reclaim_device_check: gpu=%s sm=%d.%d grain=%zu KiB free=%.1f/%.1f MiB\n",
                prop.name, prop.major, prop.minor, grain >> 10,
                static_cast<double>(free0) / 1048576.0, static_cast<double>(total0) / 1048576.0);

    // 1. Measure real permanent pre-cache allocation delta (baseline vs reclaim=workspace)
    void *b_snap = nullptr, *b_score = nullptr, *b_xq = nullptr, *b_q8 = nullptr, *b_dtc = nullptr, *b_qsa = nullptr;
    CK_CUDA(cudaMalloc(&b_snap, kSnapBytes));
    CK_CUDA(cudaMalloc(&b_score, kScoreBatchBytes));
    CK_CUDA(cudaMalloc(&b_xq, kXqFullBytes));
    CK_CUDA(cudaMalloc(&b_q8, kQ8FullBytes));
    CK_CUDA(cudaMalloc(&b_dtc, kDenseTcBytes));
    CK_CUDA(cudaMalloc(&b_qsa, kQsaPartBytes));
    CK_CUDA(cudaDeviceSynchronize());
    size_t free_base = 0;
    CK_CUDA(cudaMemGetInfo(&free_base, &total0));
    CK_CUDA(cudaFree(b_snap));
    CK_CUDA(cudaFree(b_score));
    CK_CUDA(cudaFree(b_xq));
    CK_CUDA(cudaFree(b_q8));
    CK_CUDA(cudaFree(b_dtc));
    CK_CUDA(cudaFree(b_qsa));

    void *r_score_few = nullptr, *r_xq_few = nullptr, *r_q8_few = nullptr, *r_part = nullptr;
    CK_CUDA(cudaMalloc(&r_part, kQsaFewBytes));
    CK_CUDA(cudaMalloc(&r_score_few, kScoreFewBytes));
    CK_CUDA(cudaMalloc(&r_xq_few, kXqFewBytes));
    CK_CUDA(cudaMalloc(&r_q8_few, kQ8FewBytes));
    CK_CUDA(cudaDeviceSynchronize());
    size_t free_reclaim = 0;
    CK_CUDA(cudaMemGetInfo(&free_reclaim, &total0));

    const size_t pre_cache_gain_bytes = (free_reclaim > free_base) ? (free_reclaim - free_base) : 0u;
    const size_t stage_zero_gain_bytes = align_up(kStageFloorBytes, grain);
    const size_t total_workspace_gain_bytes = pre_cache_gain_bytes + stage_zero_gain_bytes;
    std::printf("reclaim_device_check: measured_free_base=%.1f MiB measured_free_reclaim=%.1f MiB "
                "pre_cache_gain=%.2f MiB stage_zero_gain=%.2f MiB total_workspace_gain=%.2f MiB\n",
                static_cast<double>(free_base) / 1048576.0,
                static_cast<double>(free_reclaim) / 1048576.0,
                static_cast<double>(pre_cache_gain_bytes) / 1048576.0,
                static_cast<double>(stage_zero_gain_bytes) / 1048576.0,
                static_cast<double>(total_workspace_gain_bytes) / 1048576.0);
    if (total_workspace_gain_bytes < (size_t(128) << 20)) {
        std::fprintf(stderr, "FAIL: total_workspace_gain %.2f MiB < 128 MiB target!\n",
                     static_cast<double>(total_workspace_gain_bytes) / 1048576.0);
        return 1;
    }

    // 2. Real VMM pool + CUDA Graph capture/replay persistence + 0-ULP A/B verification
    // A bounded 384 MiB pool supplies the prompt, stage, snapshot and simulated arena.
    const size_t pool_pages = (size_t(384) << 20) / grain;
    std::vector<CUmemGenericAllocationHandle> vpool;
    vpool.reserve(pool_pages);
    for (size_t i = 0; i < pool_pages; ++i) {
        CUmemGenericAllocationHandle h = 0;
        CK_CU(cuMemCreate(&h, grain, &aprop, 0));
        vpool.push_back(h);
    }

    VmmRegion arena{}, prompt_map{}, stage_map{}, snapshot{};
    const size_t prompt_need = align_up(kScoreBatchBytes + kXqFullBytes + kQ8FullBytes + kDenseTcBytes + kQsaPartBytes, grain);
    if (!vmm_reserve(arena, size_t(384) << 20, grain) ||
        !vmm_reserve(prompt_map, prompt_need, grain) ||
        !vmm_reserve(snapshot, kSnapBytes, grain) ||
        !vmm_reserve(stage_map, kStageNarrowBytes, grain)) {
        std::fprintf(stderr, "FAIL: cuMemAddressReserve failed\n");
        return 1;
    }

    // Map stage_map_ (130 MiB) and remaining pool into arena_
    if (!vmm_map_from_pool(stage_map, kStageNarrowBytes, grain, dev, vpool)) return 1;
    const size_t init_arena_pages = vpool.size();
    if (!vmm_map_from_pool(arena, init_arena_pages * grain, grain, dev, vpool)) return 1;

    constexpr int kElems = 16384;
    static_assert(kElems * sizeof(uint64_t) <= kQsaFewBytes);
    static_assert(kElems <= kXqFewBytes && kElems <= kQ8FewBytes);
    uint64_t* d_part_base = nullptr;
    CK_CUDA(cudaMalloc(&d_part_base, kQsaFewBytes));
    float *d_in = nullptr, *d_out_base = nullptr, *d_out_reclaim = nullptr;
    float* d_score_base = nullptr;
    uint8_t *d_xq_base = nullptr, *d_q8_base = nullptr;
    CK_CUDA(cudaMalloc(&d_in, kElems * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_out_base, kElems * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_out_reclaim, kElems * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_score_base, kScoreFewBytes));
    CK_CUDA(cudaMalloc(&d_xq_base, kXqFewBytes));
    CK_CUDA(cudaMalloc(&d_q8_base, kQ8FewBytes));

    std::vector<float> h_in(kElems);
    for (int i = 0; i < kElems; ++i) h_in[i] = std::sin(static_cast<float>(i) * 0.013f);
    CK_CUDA(cudaMemcpy(d_in, h_in.data(), kElems * sizeof(float), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemset(d_score_base, 0, kElems * sizeof(float)));
    CK_CUDA(cudaMemset(r_score_few, 0, kElems * sizeof(float)));
    CK_CUDA(cudaDeviceSynchronize());

    cudaStream_t st = nullptr;
    CK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    // Capture baseline and reclaimed Decode CUDA graphs
    cudaGraph_t g_base = nullptr, g_reclaim = nullptr;
    cudaGraphExec_t ge_base = nullptr, ge_reclaim = nullptr;
    const unsigned blocks = (kElems + 255) / 256;

    CK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    decode_step_kernel<<<blocks, 256, 0, st>>>(d_in, d_score_base, d_xq_base, d_q8_base, d_part_base, d_out_base, kElems, 7);
    CK_CUDA(cudaStreamEndCapture(st, &g_base));
    CK_CUDA(cudaGraphInstantiateWithFlags(&ge_base, g_base, 0));

    CK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    decode_step_kernel<<<blocks, 256, 0, st>>>(d_in, static_cast<float*>(r_score_few),
                                               static_cast<uint8_t*>(r_xq_few), static_cast<uint8_t*>(r_q8_few),
                                               static_cast<uint64_t*>(r_part), d_out_reclaim, kElems, 7);
    CK_CUDA(cudaStreamEndCapture(st, &g_reclaim));
    CK_CUDA(cudaGraphInstantiateWithFlags(&ge_reclaim, g_reclaim, 0));

    // Keep both graphs alive across repeated map, unmap, lazy snapshot and replay cycles.
    constexpr int kWarmup = 4;
    constexpr int kIters = 16;
    double base_us = 0.0, reclaim_us = 0.0;
    size_t max_arena_baseline_floor = 0, max_arena_zero_floor = 0;

    std::vector<float> h_base(kElems), h_reclaim(kElems);
    bool exact_bytes = true;
    for (int it = -kWarmup; it < kIters; ++it) {
        // Prefill phase: shrink arena, map prompt_map_ & restore stage_map_, run prefill kernel
        const size_t stage_need = align_up(kStageNarrowBytes, grain);
        const size_t need_for_prefill = prompt_need + stage_need - stage_map.mapped;
        if (vpool.size() * grain < need_for_prefill) {
            const size_t cut = need_for_prefill - vpool.size() * grain;
            vmm_unmap_to_pool(arena, arena.mapped > cut ? arena.mapped - cut : 0, vpool);
        }
        if (!vmm_map_from_pool(prompt_map, prompt_need, grain, dev, vpool)) return 1;
        if (!vmm_map_from_pool(stage_map, kStageNarrowBytes, grain, dev, vpool)) return 1;

        CK_CUDA(cudaMemsetAsync(reinterpret_cast<void*>(prompt_map.base), 0x5a, prompt_need, st));
        CK_CUDA(cudaMemsetAsync(reinterpret_cast<void*>(stage_map.base), 0xa5, stage_need, st));
        CK_CUDA(cudaStreamSynchronize(st));

        // end_read(): unmap prompt_map_ to 0; compare baseline 18 MiB stage floor vs zero-floor stage lend
        vmm_unmap_to_pool(prompt_map, 0, vpool);
        vmm_unmap_to_pool(stage_map, kStageFloorBytes, vpool);
        const size_t arena_with_floor = arena.mapped + vpool.size() * grain;
        if (arena_with_floor > max_arena_baseline_floor) max_arena_baseline_floor = arena_with_floor;

        vmm_unmap_to_pool(stage_map, 0, vpool);
        if (!vmm_map_from_pool(arena, arena.mapped + vpool.size() * grain, grain, dev, vpool)) return 1;
        if (arena.mapped > max_arena_zero_floor) max_arena_zero_floor = arena.mapped;

        // The fully occupied arena forces the actual snapshot policy to borrow pages.
        const bool ok = materialize_snapshot(snapshot.reserved, true, true,
            [&] { return vpool.size() * grain; },
            [&](size_t bytes) { vmm_unmap_to_pool(arena, arena.mapped - bytes, vpool); },
            [&] {
                return vmm_map_from_pool(snapshot, kSnapBytes, grain, dev, vpool) ? snapshot.mapped : size_t(0);
            },
            [&] { vmm_unmap_to_pool(snapshot, 0, vpool); });
        if (!ok) return 1;
        CK_CUDA(cudaMemcpyAsync(reinterpret_cast<void*>(snapshot.base), r_score_few,
                                kElems * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CK_CUDA(cudaMemsetAsync(r_score_few, 0, kElems * sizeof(float), st));
        CK_CUDA(cudaMemcpyAsync(r_score_few, reinterpret_cast<void*>(snapshot.base),
                                kElems * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CK_CUDA(cudaStreamSynchronize(st));
        vmm_unmap_to_pool(snapshot, 0, vpool);
        if (!vmm_map_from_pool(arena, pool_pages * grain, grain, dev, vpool)) return 1;
        if (!vpool.empty() || prompt_map.mapped || stage_map.mapped || snapshot.mapped) return 1;

        // Interleaved timed replay of the SAME captured Decode graphs (no re-capture!)
        auto time_graph = [&](cudaGraphExec_t ge, double& out_us) -> bool {
            const auto t0 = std::chrono::steady_clock::now();
            if (cudaGraphLaunch(ge, st) != cudaSuccess) return false;
            if (cudaStreamSynchronize(st) != cudaSuccess) return false;
            const auto t1 = std::chrono::steady_clock::now();
            out_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            return true;
        };

        double tb = 0.0, tr = 0.0;
        if ((it & 1) == 0) {
            if (!time_graph(ge_base, tb) || !time_graph(ge_reclaim, tr)) return 1;
            if (it >= 0) { base_us += tb; reclaim_us += tr; }
        } else {
            if (!time_graph(ge_reclaim, tr) || !time_graph(ge_base, tb)) return 1;
            if (it >= 0) { base_us += tb; reclaim_us += tr; }
        }
        CK_CUDA(cudaMemcpy(h_base.data(), d_out_base, kElems * sizeof(float), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(h_reclaim.data(), d_out_reclaim, kElems * sizeof(float), cudaMemcpyDeviceToHost));
        exact_bytes &= std::memcmp(h_base.data(), h_reclaim.data(), kElems * sizeof(float)) == 0;
    }

    const size_t stage_zero_arena_delta =
        max_arena_zero_floor > max_arena_baseline_floor ? (max_arena_zero_floor - max_arena_baseline_floor) : 0u;

    std::printf("reclaim_device_check: parity=%s graph_base_us=%.2f graph_reclaim_us=%.2f "
                "arena_stage0_delta=%.2f MiB\n",
                exact_bytes ? "EXACT_0_ULP" : "MISMATCH",
                base_us / static_cast<double>(kIters),
                reclaim_us / static_cast<double>(kIters),
                static_cast<double>(stage_zero_arena_delta) / 1048576.0);

    // Cleanup
    CK_CUDA(cudaGraphExecDestroy(ge_base));
    CK_CUDA(cudaGraphExecDestroy(ge_reclaim));
    CK_CUDA(cudaGraphDestroy(g_base));
    CK_CUDA(cudaGraphDestroy(g_reclaim));
    CK_CUDA(cudaStreamDestroy(st));
    CK_CUDA(cudaFree(d_in));
    CK_CUDA(cudaFree(d_out_base));
    CK_CUDA(cudaFree(d_out_reclaim));
    CK_CUDA(cudaFree(d_score_base));
    CK_CUDA(cudaFree(d_xq_base));
    CK_CUDA(cudaFree(d_q8_base));
    CK_CUDA(cudaFree(r_score_few));
    CK_CUDA(cudaFree(r_xq_few));
    CK_CUDA(cudaFree(r_q8_few));
    CK_CUDA(cudaFree(r_part));
    CK_CUDA(cudaFree(d_part_base));
    vmm_free(snapshot, vpool);
    vmm_free(arena, vpool);
    vmm_free(prompt_map, vpool);
    vmm_free(stage_map, vpool);
    if (vpool.size() != pool_pages) return 1;
    for (CUmemGenericAllocationHandle h : vpool) CK_CU(cuMemRelease(h));

    if (!exact_bytes || stage_zero_arena_delta != stage_zero_gain_bytes) {
        std::fprintf(stderr, "reclaim_device_check: FAILED\n");
        return 1;
    }
    std::printf("reclaim_device_check: PASS\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "reclaim_device_check: %s\n", e.what());
    return 1;
}
