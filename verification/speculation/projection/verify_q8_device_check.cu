// Windows CUDA / sm_89 device A/B check for the opt-in speculative-verification
// Q8 projection prefetch candidate (MOE_TURBO_VERIFY_Q8=1).
//
// Verifies:
//  1. verify_q8_bell_add() waits on a mapped ExpertBell ack exactly like
//     bell_add() and produces byte-identical acc += hy output while idle warps
//     prefetch Q8_0-plane attention weights into L2.
//  2. Prefetching attention weights does not alter prefill_q8::mmvq_multi
//     output bytes (poisoned margins included).
//  3. Cold-L2 replay timing at production Qwen4-35B-A3B attention projection
//     shapes for rows 1,2,3,4,5,6,7,8,15: baseline vs after prefetch.
//
// Usage: verify_q8_device_check [--require-speedup] [--reps N]
//   --require-speedup  fail unless the aggregate prefetched projection median
//                      is below the aggregate cold baseline median.
//
// Link with the patched engine libs (see README.md).

#include "../../../inference/speculation/projection/verify_q8_api.hpp"
#include "../../../inference/speculation/projection/verify_q8_policy.hpp"
#include "prefill_q8_gemm.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace vq = moe_turbo::speculation::projection;
namespace q8 = strata::poly::prefill_q8;

namespace {

constexpr int kRows[] = {1, 2, 3, 4, 5, 6, 7, 8, 15};
constexpr int kMaxCols = 16;
constexpr int kMargin = 32;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__global__ void touch_l2_kernel(uint8_t* p, std::size_t bytes) {
    const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < bytes; i += stride) {
        p[i] = static_cast<uint8_t>(p[i] + 1u);
    }
}

struct Shape {
    const char* name;
    int k;
    std::vector<int> rows;
};

struct CaseData {
    Shape shape;
    uint8_t* weights = nullptr;
    std::size_t weights_bytes = 0;
    std::vector<std::uintptr_t> offsets;
    uint8_t* xq = nullptr;
    std::size_t xq_bytes = 0;
    float* out = nullptr;
    std::size_t out_capacity = 0;
    vq::PrefetchDesc desc;
};

struct Stream {
    cudaStream_t s{};
    Stream() { ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream"); }
    ~Stream() { cudaStreamDestroy(s); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

void fill_q8_planes(std::vector<uint8_t>& bytes, const CaseData& c, std::mt19937& rng) {
    std::size_t off = 0;
    for (int n_out : c.shape.rows) {
        const std::size_t codes = static_cast<std::size_t>(n_out) * static_cast<std::size_t>(c.shape.k);
        const std::size_t total =
            codes + static_cast<std::size_t>(n_out) * (static_cast<std::size_t>(c.shape.k) / 32u) * 2u;
        for (std::size_t i = 0; i < codes; ++i) bytes[off + i] = static_cast<uint8_t>(rng());
        for (std::size_t i = codes; i < total; i += 2) {
            const uint16_t sc = static_cast<uint16_t>(0x1800u + (rng() % 6144u));
            std::memcpy(bytes.data() + off + i, &sc, sizeof(sc));
        }
        off += total;
    }
}

void make_xq_q8_1(std::vector<uint8_t>& bytes, int k, std::mt19937& rng) {
    const std::size_t nb = static_cast<std::size_t>(k) / 32u;
    const std::size_t stride = nb * 36u;
    bytes.assign(stride * static_cast<std::size_t>(kMaxCols), 0u);
    for (std::size_t r = 0; r < static_cast<std::size_t>(kMaxCols); ++r) {
        for (std::size_t b = 0; b < nb; ++b) {
            uint8_t* block = bytes.data() + r * stride + b * 36u;
            const uint16_t d = static_cast<uint16_t>(0x1800u + (rng() % 6144u));
            std::memcpy(block, &d, sizeof(d));
            const uint16_t s = 0u;
            std::memcpy(block + 2, &s, sizeof(s));
            for (int i = 0; i < 32; ++i) block[4 + i] = static_cast<uint8_t>(rng());
        }
    }
}

void build_case(CaseData& c, std::mt19937& rng, Stream& stream) {
    std::size_t total = 0;
    c.offsets.clear();
    for (int n_out : c.shape.rows) {
        c.offsets.push_back(total);
        total += q8::q8_planes_bytes(n_out, c.shape.k);
    }
    c.weights_bytes = total;
    ck(cudaMalloc(reinterpret_cast<void**>(&c.weights), total), "weights alloc");
    std::vector<uint8_t> host(total);
    fill_q8_planes(host, c, rng);
    ck(cudaMemcpyAsync(c.weights, host.data(), total, cudaMemcpyHostToDevice, stream.s), "weights upload");
    ck(cudaStreamSynchronize(stream.s), "weights sync");

    std::vector<uint8_t> xhost;
    make_xq_q8_1(xhost, c.shape.k, rng);
    c.xq_bytes = xhost.size();
    ck(cudaMalloc(reinterpret_cast<void**>(&c.xq), c.xq_bytes), "xq alloc");
    ck(cudaMemcpyAsync(c.xq, xhost.data(), xhost.size(), cudaMemcpyHostToDevice, stream.s), "xq upload");
    ck(cudaStreamSynchronize(stream.s), "xq sync");

    std::size_t out_elems = 2u * static_cast<std::size_t>(kMargin);
    for (int n_out : c.shape.rows) out_elems += static_cast<std::size_t>(n_out) * kMaxCols;
    c.out_capacity = out_elems;
    ck(cudaMalloc(reinterpret_cast<void**>(&c.out), c.out_capacity * sizeof(float)), "out alloc");
    ck(cudaMemsetAsync(c.out, 0x5a, c.out_capacity * sizeof(float), stream.s), "out poison");
    ck(cudaStreamSynchronize(stream.s), "out sync");

    vq::MatrixMeta mats[8]{};
    for (std::size_t i = 0; i < c.shape.rows.size(); ++i) {
        mats[i] = {c.weights + c.offsets[i], vq::kQ8PlanesType, c.shape.k, c.shape.rows[i]};
    }
    const vq::Bypass why = vq::build_prefetch_desc(mats, static_cast<int>(c.shape.rows.size()), 8,
                                                   vq::budget_bytes(), vq::Site::Attn, c.desc);
    if (why != vq::Bypass::None) {
        throw std::runtime_error(std::string("builder failed for ") + c.shape.name + ": " +
                                 vq::bypass_name(why));
    }
}

void launch_mmvq(CaseData& c, int ncols, Stream& stream) {
    q8::DecodeMat dm[q8::kMaxDecodeMats]{};
    std::size_t yoff = kMargin;
    for (std::size_t i = 0; i < c.shape.rows.size(); ++i) {
        dm[i].planes = c.weights + c.offsets[i];
        dm[i].y = c.out + yoff;
        dm[i].n_out = c.shape.rows[i];
        dm[i].scale = 1.0f;
        yoff += static_cast<std::size_t>(c.shape.rows[i]) * kMaxCols;
    }
    q8::mmvq_multi(dm, static_cast<int>(c.shape.rows.size()), c.xq, c.shape.k, ncols, stream.s);
}

void flush_l2(uint8_t* flush_buf, std::size_t flush_bytes, Stream& stream) {
    touch_l2_kernel<<<1024, 256, 0, stream.s>>>(flush_buf, flush_bytes);
    ck(cudaGetLastError(), "flush launch");
    ck(cudaStreamSynchronize(stream.s), "flush sync");
}

double time_cold_mmvq(CaseData& c, int ncols, uint8_t* flush_buf, std::size_t flush_bytes, Stream& stream,
                      int reps, bool prefetch) {
    std::vector<float> times;
    times.reserve(static_cast<std::size_t>(reps));
    cudaEvent_t a{}, b{};
    ck(cudaEventCreate(&a), "event create");
    ck(cudaEventCreate(&b), "event create");
    for (int r = 0; r < reps; ++r) {
        flush_l2(flush_buf, flush_bytes, stream);
        if (prefetch) {
            if (!strata::poly::verify_q8_prefetch_only(c.desc, stream.s))
                throw std::runtime_error("prefetch-only launch failed");
            ck(cudaStreamSynchronize(stream.s), "prefetch sync");
        }
        ck(cudaEventRecord(a, stream.s), "event record");
        launch_mmvq(c, ncols, stream);
        ck(cudaEventRecord(b, stream.s), "event record");
        ck(cudaEventSynchronize(b), "event sync");
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
        times.push_back(ms * 1000.0);
    }
    ck(cudaEventDestroy(a), "event destroy");
    ck(cudaEventDestroy(b), "event destroy");
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void check_bell_add(CaseData& c, Stream& stream, int blocks, int kElems, unsigned spacing) {
    vq::reset_telemetry();

    strata::poly::ExpertBell* bell = nullptr;
    ck(cudaHostAlloc(reinterpret_cast<void**>(&bell), sizeof(strata::poly::ExpertBell), cudaHostAllocMapped),
       "bell host alloc");
    std::memset(bell, 0, sizeof(*bell));

    uint32_t* seq = nullptr;
    ck(cudaMalloc(reinterpret_cast<void**>(&seq), 2 * sizeof(uint32_t)), "seq alloc");
    const uint32_t seq_host[2] = {1u, 1u};
    ck(cudaMemcpyAsync(seq, seq_host, sizeof(seq_host), cudaMemcpyHostToDevice, stream.s), "seq upload");

    std::vector<float> hy_host(kElems), acc_host(kElems);
    std::mt19937 rng(99123u);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (int i = 0; i < kElems; ++i) hy_host[i] = dist(rng);
    float* hy = nullptr;
    float* acc = nullptr;
    ck(cudaMalloc(reinterpret_cast<void**>(&hy), kElems * sizeof(float)), "hy alloc");
    ck(cudaMalloc(reinterpret_cast<void**>(&acc), kElems * sizeof(float)), "acc alloc");
    ck(cudaMemcpyAsync(hy, hy_host.data(), kElems * sizeof(float), cudaMemcpyHostToDevice, stream.s), "hy upload");
    ck(cudaMemsetAsync(acc, 0, kElems * sizeof(float), stream.s), "acc zero");
    ck(cudaStreamSynchronize(stream.s), "bell setup sync");

    std::atomic<bool> launched{false};
    std::thread ack_thread([&]() {
        while (!launched.load(std::memory_order_acquire)) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::microseconds(500));
        std::atomic_thread_fence(std::memory_order_release);
        bell->ack = 1u;
    });
    launched.store(true, std::memory_order_release);
    bool ok = false;
    try {
        ok = strata::poly::verify_q8_bell_add(bell, seq, hy, acc, kElems, c.desc, stream.s, blocks, spacing);
    } catch (...) {
        ack_thread.join();
        throw;
    }
    ack_thread.join();
    if (!ok) throw std::runtime_error("verify_q8_bell_add returned false");
    ck(cudaStreamSynchronize(stream.s), "bell verify sync");
    ck(cudaMemcpy(acc_host.data(), acc, kElems * sizeof(float), cudaMemcpyDeviceToHost), "acc read");
    for (int i = 0; i < kElems; ++i) {
        const float expected = hy_host[i];
        if (std::memcmp(&acc_host[i], &expected, sizeof(float)) != 0) {
            throw std::runtime_error("verify_q8_bell_add output mismatch");
        }
    }

    ck(cudaMemsetAsync(seq, 0, 2 * sizeof(uint32_t), stream.s), "inactive sequence");
    if (!strata::poly::verify_q8_bell_add(bell, seq, hy, acc, kElems, c.desc, stream.s, blocks, spacing))
        throw std::runtime_error("inactive sequence launch rejected");
    ck(cudaStreamSynchronize(stream.s), "inactive sequence sync");
    ck(cudaMemcpy(acc_host.data(), acc, kElems * sizeof(float), cudaMemcpyDeviceToHost), "inactive result");
    if (std::memcmp(acc_host.data(), hy_host.data(), kElems * sizeof(float)) != 0)
        throw std::runtime_error("inactive sequence changed the accumulator");
    if (strata::poly::verify_q8_bell_add(bell, seq, hy, acc, kElems, c.desc, stream.s, 3))
        throw std::runtime_error("invalid grid accepted");
    if (strata::poly::verify_q8_bell_add(bell, seq, hy, acc, kElems, c.desc, stream.s, blocks, 63))
        throw std::runtime_error("invalid spacing accepted");
    vq::note_hit(c.desc);
    char report[768];
    vq::render_report(report, sizeof(report), 1, c.desc.total_bytes, true);
    if (std::strstr(report, "scheduled=1") == nullptr || std::strstr(report, "device_ok=1") == nullptr)
        throw std::runtime_error("report format mismatch");

    cudaFree(hy);
    cudaFree(acc);
    cudaFree(seq);
    cudaFreeHost(bell);
    vq::reset_telemetry();
}

}  // namespace

int main(int argc, char** argv) try {
    bool require_speedup = false;
    int reps = 8;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--require-speedup") {
            require_speedup = true;
        } else if (arg == "--reps" && i + 1 < argc) {
            reps = std::max(1, std::atoi(argv[++i]));
        } else {
            std::fprintf(stderr, "usage: %s [--require-speedup] [--reps N]\n", argv[0]);
            return 2;
        }
    }

    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    int major = 0, minor = 0;
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc major");
    ck(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev), "cc minor");
    if (major < 8) {
        std::fprintf(stderr, "verify_q8_device_check: requires sm80+, got sm%d%d\n", major, minor);
        return 77;
    }
    std::printf("verify_q8_device_check: device=%d sm=%d%d reps=%d\n", dev, major, minor, reps);

    const std::size_t flush_bytes = 128u << 20;
    Stream stream;
    uint8_t* flush_buf = nullptr;
    ck(cudaMalloc(reinterpret_cast<void**>(&flush_buf), flush_bytes), "flush alloc");
    ck(cudaMemset(flush_buf, 0, flush_bytes), "flush init");

    std::mt19937 rng(20261226u);
    const std::vector<Shape> shapes = {
        {"gdn_attn", 2048, {12288, 64}},
        {"qsa_attn", 2048, {8192, 512, 512, 512, 128}},
        {"attn_wo", 4096, {2048}},
        {"sh_down", 512, {2048}},
    };
    std::vector<CaseData> cases(shapes.size());
    for (std::size_t i = 0; i < shapes.size(); ++i) {
        cases[i].shape = shapes[i];
        build_case(cases[i], rng, stream);
        std::printf("shape %-9s k=%4d matrices=%zu bytes=%zu slices=%u\n", cases[i].shape.name,
                    cases[i].shape.k, cases[i].shape.rows.size(),
                    static_cast<std::size_t>(cases[i].desc.total_bytes), cases[i].desc.n_slices);
    }

    q8::warm_mmvq();
    for (const int blocks : {1, 2, 4, 8, 16})
        for (const int elements : {31, 2048, 4099, 8 * 2048, 15 * 2048})
            for (const unsigned spacing : {32u, 64u, 128u})
                check_bell_add(cases[0], stream, blocks, elements, spacing);
    std::printf("verify_q8_device_check: 75 delayed-ack and inactive-sequence pairs passed\n");

    double sum_base = 0.0;
    double sum_pref = 0.0;
    for (CaseData& c : cases) {
        for (int ncols : kRows) {
            ck(cudaMemsetAsync(c.out, 0x5a, c.out_capacity * sizeof(float), stream.s), "poison base");
            launch_mmvq(c, ncols, stream);
            ck(cudaStreamSynchronize(stream.s), "base sync");
            std::vector<float> base_out(c.out_capacity);
            ck(cudaMemcpy(base_out.data(), c.out, c.out_capacity * sizeof(float), cudaMemcpyDeviceToHost),
               "base read");

            flush_l2(flush_buf, flush_bytes, stream);
            if (!strata::poly::verify_q8_prefetch_only(c.desc, stream.s))
                throw std::runtime_error("prefetch-only launch failed");
            ck(cudaStreamSynchronize(stream.s), "prefetch parity sync");
            ck(cudaMemsetAsync(c.out, 0x5a, c.out_capacity * sizeof(float), stream.s), "poison pref");
            launch_mmvq(c, ncols, stream);
            ck(cudaStreamSynchronize(stream.s), "pref sync");
            std::vector<float> pref_out(c.out_capacity);
            ck(cudaMemcpy(pref_out.data(), c.out, c.out_capacity * sizeof(float), cudaMemcpyDeviceToHost),
               "pref read");
            if (std::memcmp(base_out.data(), pref_out.data(), base_out.size() * sizeof(float)) != 0)
                throw std::runtime_error("prefetch changed mmvq output bytes");

            const double base_us = time_cold_mmvq(c, ncols, flush_buf, flush_bytes, stream, reps, false);
            const double pref_us = time_cold_mmvq(c, ncols, flush_buf, flush_bytes, stream, reps, true);
            sum_base += base_us;
            sum_pref += pref_us;
            const double gbs = static_cast<double>(c.desc.total_bytes) / (base_us * 1e-6) / 1e9;
            std::printf("proj %-9s rows=%2d cold_us=%8.2f prefetched_us=%8.2f base_prefetch_gbs=%6.1f\n",
                        c.shape.name, ncols, base_us, pref_us, gbs);
        }
    }
    const double gain = sum_base > 0.0 ? 100.0 * (sum_base - sum_pref) / sum_base : 0.0;
    std::printf("verify_q8_device_check: aggregate cold_us=%.2f prefetched_us=%.2f gain=%.2f%%\n",
                sum_base, sum_pref, gain);
    if (require_speedup && !(sum_pref < sum_base)) {
        std::fprintf(stderr, "verify_q8_device_check: --require-speedup failed\n");
        return 1;
    }
    std::printf("verify_q8_device_check: PASS\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "verify_q8_device_check: FAIL: %s\n", e.what());
    return 1;
}
