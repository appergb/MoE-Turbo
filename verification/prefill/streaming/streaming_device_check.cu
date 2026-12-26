// Windows CUDA 12.8 / sm_89 device A/B numerical correctness & post-warmup
// interleaved cost benchmark for opt-in Prefill Hybrid Ring Streaming
// (MOE_TURBO_PREFILL_STREAMING, default OFF).
//
// Self-contained: links only against cudart and includes the pure C++17 slice
// inference/prefill/streaming/runtime.hpp + verification/prefill/gdn_timing.hpp.
//
// Verifies on real CUDA streams (st_, up_), real CUDA events
// (ev_agg_ring_ready_, ev_agg_ring_free_, ev_stage_, ev_free_), real pinned
// bulk_pin_ slabs (~20% of cold experts), real pageable RAM unpinned experts
// (~80% of cold experts), real pinned double bounce buffers h_stage_[0/1], and
// real 3-slot device ring stage_:
//   1. Exact 0-ULP bit-for-bit FP32 device output parity (memcmp == 0) between
//      synchronous RingStagePipe baseline and async HybridRingStreamer across:
//        - pure pinned, mixed pinned+unpinned, and pure unpinned chunks
//        - multi-layer cross_layer=1 and cross_layer=0 modes
//        - wddm_kick=1 and wddm_kick=0 modes
//        - overflow reset (has_overflow=true) and non-MoE drain transitions
//        - GPU verification of kTail zero guard after every staged chunk
//   2. Post-warmup interleaved wall-clock cost A/B (moe_turbo::checks::gdn_pair)
//      at Qwen4-35B-A3B UD-Q4_K_XL exact expert stride (gu_step=1,507,328,
//      d_bytes=753,664, ~2.26 MiB/expert, 20% bulk_pin_ + 80% unpinned bounce,
//      192 MiB 3-slot device ring), reporting control vs candidate median ms,
//      speedup, and full telemetry breakdown.
//
// Usage:
//   streaming_device_check [--layers N] [--experts N] [--pin-pct P]
//                          [--stage-mib M] [--bounce-mib B] [--reps R]
//                          [--require-speedup]

#include "../../../inference/prefill/streaming/runtime.hpp"
#include "../gdn_timing.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strm = moe_turbo::prefill::streaming;

namespace {

inline constexpr std::size_t kTailBytes = 256u;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

void fail(const std::string& msg) { throw std::runtime_error(msg); }

std::size_t pad256(std::size_t n) noexcept { return (n + 255u) & ~std::size_t(255u); }

// Minimal reusable thread pool mirroring Engine::stagers_ (4..8 host copy workers).
class MiniPool {
public:
    explicit MiniPool(int n_threads) : n_threads_(n_threads > 0 ? n_threads : 1) {
        threads_.reserve(static_cast<std::size_t>(n_threads_));
        for (int t = 0; t < n_threads_; ++t) {
            threads_.emplace_back([this]() { worker(); });
        }
    }

    ~MiniPool() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& th : threads_) {
            if (th.joinable()) th.join();
        }
    }

    MiniPool(const MiniPool&) = delete;
    MiniPool& operator=(const MiniPool&) = delete;

    void run(int count, const std::function<void(int)>& fn) {
        if (count <= 0) return;
        if (n_threads_ <= 1 || count == 1) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            total_ = count;
            next_.store(0, std::memory_order_relaxed);
            done_ = 0;
            ++epoch_;
        }
        cv_work_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return done_ == n_threads_; });
        fn_ = nullptr;
    }

private:
    void worker() noexcept {
        std::uint64_t seen = 0;
        for (;;) {
            const std::function<void(int)>* fn = nullptr;
            int total = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || epoch_ != seen; });
                if (stop_) return;
                seen = epoch_;
                fn = fn_;
                total = total_;
            }
            for (;;) {
                const int i = next_.fetch_add(1, std::memory_order_relaxed);
                if (i >= total) break;
                (*fn)(i);
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (++done_ == n_threads_) cv_done_.notify_one();
            }
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    const std::function<void(int)>* fn_ = nullptr;
    int total_ = 0;
    std::atomic<int> next_{0};
    int done_ = 0;
    std::uint64_t epoch_ = 0;
    bool stop_ = false;
};

// Deterministic FP32 chunk reduction kernel on st_: reads staged GU and Down bytes
// from stage_ + slot_offset in exact chunk order, verifies kTail zeroes on device,
// and accumulates deterministic FMA sums into d_acc[0..n_acc-1].
__global__ void chunk_verify_reduce_kernel(const std::uint8_t* __restrict__ sb, std::size_t down_at, int cnt,
                                           std::size_t gu_step, std::size_t gu2, std::size_t d_bytes,
                                           float* __restrict__ d_acc, int n_acc, int compute_iters,
                                           int* __restrict__ d_tail_bad) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);

    // Verify kTail zero guard on device
    const std::uint8_t* tail = sb + down_at + static_cast<std::size_t>(cnt) * d_bytes;
    for (int b = tid; b < static_cast<int>(kTailBytes); b += stride) {
        if (tail[b] != 0u) {
            atomicAdd(d_tail_bad, 1);
        }
    }

    const int gu_u32 = static_cast<int>(gu2 / 4u);
    const int d_u32 = static_cast<int>(d_bytes / 4u);

    for (int out_i = tid; out_i < n_acc; out_i += stride) {
        float acc = d_acc[out_i];
        for (int j = 0; j < cnt; ++j) {
            const std::uint32_t* gu_p =
                reinterpret_cast<const std::uint32_t*>(sb + static_cast<std::size_t>(j) * gu_step);
            const std::uint32_t* dn_p =
                reinterpret_cast<const std::uint32_t*>(sb + down_at + static_cast<std::size_t>(j) * d_bytes);
            const int g_idx = (out_i * 7 + j * 13) % gu_u32;
            const int d_idx = (out_i * 11 + j * 5) % d_u32;
            const float gv = static_cast<float>(gu_p[g_idx] & 0xffffu) * 1.0e-5f;
            const float dv = static_cast<float>(dn_p[d_idx] & 0xffffu) * 1.0e-5f;
            acc = __fmaf_rn(gv, dv, acc);
        }
        // Calibrated register-only FMA work modeling MMQ + SwiGLU compute latency
        // without changing the exact reduced value when compute_iters == 0, and
        // deterministic bit-identical across control & candidate for any compute_iters.
        float dummy = acc;
        for (int it = 0; it < compute_iters; ++it) {
            dummy = __fmaf_rn(dummy, 0.999999f, 1.0e-6f);
        }
        if (compute_iters > 0) {
            acc = __fadd_rn(acc, __fmaf_rn(dummy, 1.0e-7f, 0.0f));
        }
        d_acc[out_i] = acc;
    }
}

// Simulates Phase A GPU compute (GDN / Attention + router + shared expert) on st_.
__global__ void phase_a_compute_kernel(float* __restrict__ d_scratch, int n_elems, int iters) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = tid; i < n_elems; i += stride) {
        float v = d_scratch[i];
        for (int k = 0; k < iters; ++k) {
            v = __fmaf_rn(v, 0.99999f, 1.0e-5f);
        }
        d_scratch[i] = v;
    }
}

struct DeviceBenchFixture {
    int device_id = 0;
    int k_slots = 3;
    int n_layers = 4;
    int n_experts = 128;
    int n_pinned_per_layer = 26;
    std::size_t gu_bytes = 0;
    std::size_t u_bytes = 0;
    std::size_t gu2 = 0;
    std::size_t gu_step = 0;
    std::size_t d_bytes = 0;
    std::size_t stage_bytes = 0;
    std::size_t slot_stride = 0;
    std::size_t chunk_bytes = 0;
    int n_acc = 4096;

    cudaStream_t st = nullptr;
    cudaStream_t up = nullptr;
    cudaEvent_t ev_ready[strm::kRingSlotsMax] = {};
    cudaEvent_t ev_free[strm::kRingSlotsMax] = {};
    cudaEvent_t ev_stage[2] = {};
    cudaEvent_t ev_stage_free = nullptr;

    std::uint8_t* d_stage = nullptr;
    float* d_acc_ctrl = nullptr;
    float* d_acc_cand = nullptr;
    float* d_phase_a = nullptr;
    int* d_tail_bad = nullptr;
    std::uint8_t* h_stage[2] = {};
    int stage_turn = 0;

    // 2 weight banks cycled by (il % 2) keep RAM footprint bounded even at full Qwen4 sizes.
    static constexpr int kBanks = 2;
    std::vector<std::uint8_t> bank_gate[kBanks];
    std::vector<std::uint8_t> bank_up[kBanks];
    std::vector<std::uint8_t> bank_down[kBanks];
    std::uint8_t* pin_gu_slab[kBanks] = {};
    std::uint8_t* pin_d_slab[kBanks] = {};
    std::vector<const std::uint8_t*> pin_gu_ptrs[kBanks];
    std::vector<const std::uint8_t*> pin_d_ptrs[kBanks];

    MiniPool stagers;

    DeviceBenchFixture(int layers, int experts, int pin_pct, std::size_t gu_b, std::size_t u_b, std::size_t d_b,
                       std::size_t stage_b, std::size_t bounce_b, int stager_threads)
        : n_layers(layers),
          n_experts(experts),
          gu_bytes(gu_b),
          u_bytes(u_b),
          gu2(gu_b + u_b),
          gu_step(pad256(gu_b + u_b)),
          d_bytes(d_b),
          stage_bytes(stage_b),
          slot_stride(strm::compute_slot_stride(stage_b, k_slots)),
          chunk_bytes(bounce_b),
          stagers(stager_threads) {
        n_pinned_per_layer = (n_experts * pin_pct) / 100;
        if (n_pinned_per_layer > n_experts) n_pinned_per_layer = n_experts;
        if (n_pinned_per_layer < 0) n_pinned_per_layer = 0;

        ck(cudaGetDevice(&device_id), "cudaGetDevice");
        ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "create st");
        ck(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "create up");
        for (int s = 0; s < strm::kRingSlotsMax; ++s) {
            ck(cudaEventCreateWithFlags(&ev_ready[s], cudaEventDisableTiming), "ev_ready");
            ck(cudaEventCreateWithFlags(&ev_free[s], cudaEventDisableTiming), "ev_free");
        }
        for (int b = 0; b < 2; ++b) {
            ck(cudaEventCreateWithFlags(&ev_stage[b], cudaEventDisableTiming), "ev_stage");
            ck(cudaMallocHost(reinterpret_cast<void**>(&h_stage[b]), chunk_bytes), "h_stage");
            std::memset(h_stage[b], 0, chunk_bytes);
        }
        ck(cudaEventCreateWithFlags(&ev_stage_free, cudaEventDisableTiming), "ev_stage_free");

        ck(cudaMalloc(reinterpret_cast<void**>(&d_stage), stage_bytes), "d_stage");
        ck(cudaMalloc(reinterpret_cast<void**>(&d_acc_ctrl), static_cast<std::size_t>(n_acc) * sizeof(float)),
           "d_acc_ctrl");
        ck(cudaMalloc(reinterpret_cast<void**>(&d_acc_cand), static_cast<std::size_t>(n_acc) * sizeof(float)),
           "d_acc_cand");
        ck(cudaMalloc(reinterpret_cast<void**>(&d_phase_a), 65536u * sizeof(float)), "d_phase_a");
        ck(cudaMemset(d_phase_a, 0, 65536u * sizeof(float)), "zero d_phase_a");
        ck(cudaMalloc(reinterpret_cast<void**>(&d_tail_bad), sizeof(int)), "d_tail_bad");

        // Initialize host pageable weights and pinned bulk_pin_ mirror slabs
        for (int b = 0; b < kBanks; ++b) {
            bank_gate[b].resize(static_cast<std::size_t>(n_experts) * gu_bytes);
            bank_up[b].resize(static_cast<std::size_t>(n_experts) * u_bytes);
            bank_down[b].resize(static_cast<std::size_t>(n_experts) * d_bytes);
            pin_gu_ptrs[b].assign(static_cast<std::size_t>(n_experts), nullptr);
            pin_d_ptrs[b].assign(static_cast<std::size_t>(n_experts), nullptr);

            if (n_pinned_per_layer > 0) {
                ck(cudaMallocHost(reinterpret_cast<void**>(&pin_gu_slab[b]),
                                  static_cast<std::size_t>(n_pinned_per_layer) * gu_step),
                   "pin_gu_slab");
                ck(cudaMallocHost(reinterpret_cast<void**>(&pin_d_slab[b]),
                                  static_cast<std::size_t>(n_pinned_per_layer) * d_bytes),
                   "pin_d_slab");
            }

            // Fill deterministic non-trivial patterns quickly across experts using stagers pool
            stagers.run(n_experts, [&](int e) {
                const std::uint32_t seed = static_cast<std::uint32_t>(b * 997 + e * 31 + 17);
                auto fill_u32 = [](std::uint8_t* dst, std::size_t bytes, std::uint32_t s) {
                    std::uint32_t* p = reinterpret_cast<std::uint32_t*>(dst);
                    const std::size_t n4 = bytes / 4u;
                    for (std::size_t i = 0; i < n4; ++i) {
                        s = s * 1664525u + 1013904223u;
                        p[i] = s;
                    }
                };
                std::uint8_t* gp = bank_gate[b].data() + static_cast<std::size_t>(e) * gu_bytes;
                std::uint8_t* up_p = bank_up[b].data() + static_cast<std::size_t>(e) * u_bytes;
                std::uint8_t* dp = bank_down[b].data() + static_cast<std::size_t>(e) * d_bytes;
                fill_u32(gp, gu_bytes, seed ^ 0x11111111u);
                fill_u32(up_p, u_bytes, seed ^ 0x22222222u);
                fill_u32(dp, d_bytes, seed ^ 0x33333333u);

                if (e < n_pinned_per_layer) {
                    std::uint8_t* pgu = pin_gu_slab[b] + static_cast<std::size_t>(e) * gu_step;
                    std::uint8_t* pd = pin_d_slab[b] + static_cast<std::size_t>(e) * d_bytes;
                    std::memcpy(pgu, gp, gu_bytes);
                    std::memcpy(pgu + gu_bytes, up_p, u_bytes);
                    if (gu_step > gu2) std::memset(pgu + gu2, 0, gu_step - gu2);
                    std::memcpy(pd, dp, d_bytes);
                    pin_gu_ptrs[b][static_cast<std::size_t>(e)] = pgu;
                    pin_d_ptrs[b][static_cast<std::size_t>(e)] = pd;
                }
            });
        }
    }

    ~DeviceBenchFixture() noexcept {
        if (st) (void) cudaStreamSynchronize(st);
        if (up) (void) cudaStreamSynchronize(up);
        for (int b = 0; b < kBanks; ++b) {
            if (pin_gu_slab[b]) (void) cudaFreeHost(pin_gu_slab[b]);
            if (pin_d_slab[b]) (void) cudaFreeHost(pin_d_slab[b]);
        }
        for (int b = 0; b < 2; ++b) {
            if (h_stage[b]) (void) cudaFreeHost(h_stage[b]);
            if (ev_stage[b]) (void) cudaEventDestroy(ev_stage[b]);
        }
        for (int s = 0; s < strm::kRingSlotsMax; ++s) {
            if (ev_ready[s]) (void) cudaEventDestroy(ev_ready[s]);
            if (ev_free[s]) (void) cudaEventDestroy(ev_free[s]);
        }
        if (ev_stage_free) (void) cudaEventDestroy(ev_stage_free);
        if (d_stage) (void) cudaFree(d_stage);
        if (d_acc_ctrl) (void) cudaFree(d_acc_ctrl);
        if (d_acc_cand) (void) cudaFree(d_acc_cand);
        if (d_phase_a) (void) cudaFree(d_phase_a);
        if (d_tail_bad) (void) cudaFree(d_tail_bad);
        if (st) (void) cudaStreamDestroy(st);
        if (up) (void) cudaStreamDestroy(up);
    }

    DeviceBenchFixture(const DeviceBenchFixture&) = delete;
    DeviceBenchFixture& operator=(const DeviceBenchFixture&) = delete;

    // Shared hybrid transfer kernel used by BOTH control (synchronous on main thread)
    // and candidate (asynchronous on HybridRingStreamer worker thread).
    strm::ChunkTransferMetrics upload_chunk(const strm::StreamJob& job, bool wddm_kick,
                                            std::vector<strm::PinnedDmaRun>& gu_runs,
                                            std::vector<strm::PinnedDmaRun>& d_runs, std::vector<int>& rest_idx,
                                            std::vector<strm::BounceRun>& bounce_runs) {
        using Clock = std::chrono::steady_clock;
        auto ms_since = [](Clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        };

        strm::ChunkTransferMetrics m{};
        const int bank = job.layer_idx % kBanks;
        const int cnt = static_cast<int>(job.experts.size());
        const std::int32_t* experts = job.experts.data();
        const std::size_t down_at = pad256(static_cast<std::size_t>(cnt) * gu_step);
        std::uint8_t* const sb = d_stage + job.slot_offset;

        const std::uint8_t* const* gu_ptrs = n_pinned_per_layer > 0 ? pin_gu_ptrs[bank].data() : nullptr;
        const std::uint8_t* const* d_ptrs = n_pinned_per_layer > 0 ? pin_d_ptrs[bank].data() : nullptr;
        strm::partition_hybrid_chunk(experts, cnt, gu_step, d_bytes, gu_ptrs, d_ptrs, n_experts, gu_runs, d_runs,
                                     rest_idx);

        bool waited_slot = false;
        auto ensure_slot_wait = [&]() {
            if (waited_slot) return;
            waited_slot = true;
            if (job.wait_slot_free) {
                ck(cudaStreamWaitEvent(up, ev_free[job.slot], 0), "wait ev_free[slot]");
            } else if (job.wait_ev_free) {
                ck(cudaStreamWaitEvent(up, ev_stage_free, 0), "wait ev_stage_free");
            }
        };

        if (!gu_runs.empty()) {
            const Clock::time_point ts0 = Clock::now();
            ensure_slot_wait();
            for (const auto& r : gu_runs) {
                const std::size_t bytes = static_cast<std::size_t>(r.count) * gu_step;
                ck(cudaMemcpyAsync(sb + static_cast<std::size_t>(r.j0) * gu_step, r.src, bytes,
                                   cudaMemcpyHostToDevice, up),
                   "pin gu h2d");
                m.pinned_htod_bytes += static_cast<std::int64_t>(bytes);
                ++m.pinned_htod_count;
                m.pinned_experts += r.count;
            }
            for (const auto& r : d_runs) {
                const std::size_t bytes = static_cast<std::size_t>(r.count) * d_bytes;
                ck(cudaMemcpyAsync(sb + down_at + static_cast<std::size_t>(r.j0) * d_bytes, r.src, bytes,
                                   cudaMemcpyHostToDevice, up),
                   "pin dn h2d");
                m.pinned_htod_bytes += static_cast<std::int64_t>(bytes);
                ++m.pinned_htod_count;
            }
            m.worker_submit_ms += ms_since(ts0);
        }

        if (!rest_idx.empty()) {
            const std::size_t per_planar = strm::bounce_planar_chunk_cap(chunk_bytes, gu_step, d_bytes);
            if (per_planar == 0) fail("bounce buffer smaller than one expert");
            const std::size_t gu_pad = gu_step - gu2;
            for (std::size_t i0 = 0; i0 < rest_idx.size(); i0 += per_planar) {
                const std::size_t c =
                    (rest_idx.size() - i0 < per_planar) ? (rest_idx.size() - i0) : per_planar;
                strm::coalesce_bounce_runs(rest_idx.data() + i0, c, bounce_runs);
                stage_turn ^= 1;
                std::uint8_t* const h = h_stage[stage_turn];
                const cudaEvent_t left = ev_stage[stage_turn];

                const Clock::time_point tw = Clock::now();
                ck(cudaEventSynchronize(left), "ev_stage sync");
                m.worker_stage_wait_ms += ms_since(tw);

                const Clock::time_point tc = Clock::now();
                stagers.run(static_cast<int>(3u * c), [&](int i) {
                    const std::size_t ui = static_cast<std::size_t>(i) / 3u;
                    const std::size_t ex = static_cast<std::size_t>(experts[rest_idx[i0 + ui]]);
                    if (i % 3 == 0) {
                        std::memcpy(h + ui * gu_step, bank_gate[bank].data() + ex * gu_bytes, gu_bytes);
                    } else if (i % 3 == 1) {
                        std::uint8_t* dst = h + ui * gu_step;
                        std::memcpy(dst + gu_bytes, bank_up[bank].data() + ex * u_bytes, u_bytes);
                        if (gu_pad > 0) std::memset(dst + gu2, 0, gu_pad);
                    } else {
                        std::memcpy(h + c * gu_step + ui * d_bytes, bank_down[bank].data() + ex * d_bytes, d_bytes);
                    }
                });
                m.worker_host_copy_ms += ms_since(tc);

                const Clock::time_point ts1 = Clock::now();
                ensure_slot_wait();
                for (const auto& r : bounce_runs) {
                    const std::size_t gb = strm::bounce_gu_run_bytes(r.count, gu_step, gu2);
                    const std::size_t db = r.count * d_bytes;
                    ck(cudaMemcpyAsync(sb + static_cast<std::size_t>(r.j0) * gu_step, h + r.k0 * gu_step, gb,
                                       cudaMemcpyHostToDevice, up),
                       "bounce gu h2d");
                    ck(cudaMemcpyAsync(sb + down_at + static_cast<std::size_t>(r.j0) * d_bytes,
                                       h + c * gu_step + r.k0 * d_bytes, db, cudaMemcpyHostToDevice, up),
                       "bounce dn h2d");
                    m.bounce_htod_bytes += static_cast<std::int64_t>(gb + db);
                    m.bounce_htod_count += 2;
                }
                ck(cudaEventRecord(left, up), "ev_stage rec");
                m.worker_submit_ms += ms_since(ts1);
                m.bounce_experts += static_cast<std::int64_t>(c);
                ++m.bounce_subchunks;
            }
        }

        const Clock::time_point ts2 = Clock::now();
        ensure_slot_wait();
        ck(cudaMemsetAsync(sb + down_at + static_cast<std::size_t>(cnt) * d_bytes, 0, kTailBytes, up),
           "tail zero");
        ck(cudaEventRecord(ev_ready[job.slot], up), "ev_ready rec");
        if (wddm_kick) {
            const cudaError_t q = cudaEventQuery(ev_ready[job.slot]);
            if (q != cudaSuccess && q != cudaErrorNotReady) ck(q, "ready kick");
            ++m.wddm_kicks;
        }
        m.worker_submit_ms += ms_since(ts2);
        return m;
    }

    void launch_phase_a(int phase_a_iters) {
        if (phase_a_iters <= 0) return;
        phase_a_compute_kernel<<<128, 256, 0, st>>>(d_phase_a, 65536, phase_a_iters);
        ck(cudaGetLastError(), "phase_a_compute_kernel");
    }

    void launch_chunk_compute(int slot, int cnt, float* d_acc, int compute_iters) {
        const std::size_t down_at = pad256(static_cast<std::size_t>(cnt) * gu_step);
        const std::uint8_t* sb = d_stage + static_cast<std::size_t>(slot) * slot_stride;
        chunk_verify_reduce_kernel<<<32, 256, 0, st>>>(sb, down_at, cnt, gu_step, gu2, d_bytes, d_acc, n_acc,
                                                       compute_iters, d_tail_bad);
        ck(cudaGetLastError(), "chunk_verify_reduce_kernel");
    }

    // Simulates main-thread CPU routing / CSR metadata construction (~0.25 ms/chunk when enabled).
    static void simulate_main_thread_csr_work(int csr_spins) {
        if (csr_spins <= 0) return;
        volatile std::uint64_t acc = 1469598103934665603ULL;
        for (int i = 0; i < csr_spins; ++i) {
            acc = (acc ^ static_cast<std::uint64_t>(i)) * 1099511628211ULL;
        }
        (void) acc;
    }

    // Control: exact synchronous RingStagePipe loop on the main CPU thread.
    struct RunStats {
        double wall_ms = 0.0;
        double ctrl_stage_wait_ms = 0.0;
        double ctrl_host_copy_ms = 0.0;
        strm::TelemetrySnapshot cand_snap{};
        std::int64_t total_htod_bytes = 0;
    };

    RunStats run_control_sync_ring(const std::vector<std::vector<std::int32_t>>& aheads, float* d_acc,
                                   int phase_a_iters, int compute_iters, int csr_spins, int overflow_layer,
                                   int non_moe_layer) {
        ck(cudaMemset(d_acc, 0, static_cast<std::size_t>(n_acc) * sizeof(float)), "zero acc ctrl");
        ck(cudaMemset(d_tail_bad, 0, sizeof(int)), "zero tail_bad");
        ck(cudaStreamSynchronize(st), "pre sync st");
        ck(cudaStreamSynchronize(up), "pre sync up");

        const int per_slot = strm::compute_per_slot(slot_stride, gu_step, d_bytes, kTailBytes);
        if (per_slot < 1) fail("per_slot < 1");

        std::vector<strm::PinnedDmaRun> gu_runs, d_runs;
        std::vector<int> rest_idx;
        std::vector<strm::BounceRun> bounce_runs;

        int next_slot = 0;
        int in_flight = 0;
        bool slot_used[strm::kRingSlotsMax] = {};
        bool slot_busy[strm::kRingSlotsMax] = {};
        bool need_ev_free_on_fresh = false;
        std::vector<std::vector<strm::ChunkSlice>> layer_chunks(static_cast<std::size_t>(n_layers));
        std::vector<int> layer_enqueued(static_cast<std::size_t>(n_layers), 0);
        std::vector<std::vector<strm::SlotChunk>> queued(static_cast<std::size_t>(n_layers));
        std::vector<std::uint8_t> planned(static_cast<std::size_t>(n_layers), 0u);

        RunStats rs{};
        const auto t0 = std::chrono::steady_clock::now();

        auto ensure_planned = [&](int il) {
            if (il < 0 || il >= n_layers || il == non_moe_layer || planned[static_cast<std::size_t>(il)]) return;
            planned[static_cast<std::size_t>(il)] = 1u;
            layer_chunks[static_cast<std::size_t>(il)] =
                strm::plan_balanced_ring_chunks(static_cast<int>(aheads[static_cast<std::size_t>(il)].size()), per_slot);
        };
        auto can_enqueue = [&]() { return in_flight < k_slots && !slot_busy[next_slot % k_slots]; };
        auto enqueue_next = [&](int target_il) -> bool {
            if (target_il < 0 || target_il >= n_layers || target_il == non_moe_layer || !can_enqueue()) return false;
            ensure_planned(target_il);
            const auto& ch = layer_chunks[static_cast<std::size_t>(target_il)];
            const int ci = layer_enqueued[static_cast<std::size_t>(target_il)];
            if (ci >= static_cast<int>(ch.size())) return false;
            const int s = next_slot % k_slots;
            strm::StreamJob job{};
            job.layer_idx = target_il;
            job.chunk_idx = ci;
            job.slot = s;
            job.slot_offset = static_cast<std::size_t>(s) * slot_stride;
            job.wait_slot_free = slot_used[s];
            if (!slot_used[s] && need_ev_free_on_fresh) {
                job.wait_ev_free = true;
                need_ev_free_on_fresh = false;
            }
            const auto& ah = aheads[static_cast<std::size_t>(target_il)];
            job.experts.assign(ah.begin() + ch[static_cast<std::size_t>(ci)].offset,
                               ah.begin() + ch[static_cast<std::size_t>(ci)].offset +
                                   ch[static_cast<std::size_t>(ci)].count);
            // Stock RingStagePipe runs upload synchronously on main thread with wddm_kick=false
            const auto m = upload_chunk(job, /*wddm_kick=*/false, gu_runs, d_runs, rest_idx, bounce_runs);
            rs.ctrl_stage_wait_ms += m.worker_stage_wait_ms;
            rs.ctrl_host_copy_ms += m.worker_host_copy_ms;
            rs.total_htod_bytes += m.total_htod_bytes();
            ++next_slot;
            ++in_flight;
            slot_busy[s] = true;
            queued[static_cast<std::size_t>(target_il)].push_back(
                strm::SlotChunk{s, ch[static_cast<std::size_t>(ci)].offset, ch[static_cast<std::size_t>(ci)].count});
            ++layer_enqueued[static_cast<std::size_t>(target_il)];
            return true;
        };
        auto fill_la = [&](int cur_il, int next_il) {
            while (in_flight < k_slots && can_enqueue()) {
                if (enqueue_next(cur_il)) continue;
                if (next_il >= 0 && enqueue_next(next_il)) continue;
                break;
            }
        };
        auto reset_ring = [&]() {
            ck(cudaStreamSynchronize(up), "ctrl reset sync up");
            in_flight = 0;
            next_slot = 0;
            for (int s = 0; s < strm::kRingSlotsMax; ++s) {
                slot_used[s] = false;
                slot_busy[s] = false;
            }
            for (int il = 0; il < n_layers; ++il) {
                planned[static_cast<std::size_t>(il)] = 0u;
                layer_chunks[static_cast<std::size_t>(il)].clear();
                layer_enqueued[static_cast<std::size_t>(il)] = 0;
                queued[static_cast<std::size_t>(il)].clear();
            }
            need_ev_free_on_fresh = true;
        };

        for (int il = 0; il < n_layers; ++il) {
            if (il == non_moe_layer) {
                reset_ring();
                continue;
            }
            ensure_planned(il);
            const int nc = static_cast<int>(layer_chunks[static_cast<std::size_t>(il)].size());
            const int want_init = (nc < k_slots - 1) ? nc : (k_slots - 1);
            while (layer_enqueued[static_cast<std::size_t>(il)] < want_init && can_enqueue()) {
                enqueue_next(il);
            }
            launch_phase_a(phase_a_iters);
            const bool has_ovf = (il == overflow_layer);
            const int next_il = (!has_ovf && il + 1 < n_layers && il + 1 != non_moe_layer) ? (il + 1) : -1;
            fill_la(il, next_il);
            for (int ci = 0; ci < nc; ++ci) {
                while (layer_enqueued[static_cast<std::size_t>(il)] <= ci) enqueue_next(il);
                fill_la(il, next_il);
                const strm::SlotChunk cur = queued[static_cast<std::size_t>(il)][static_cast<std::size_t>(ci)];
                ck(cudaStreamWaitEvent(st, ev_ready[cur.slot], 0), "ctrl wait ready");
                simulate_main_thread_csr_work(csr_spins);
                launch_chunk_compute(cur.slot, cur.count, d_acc, compute_iters);
                ck(cudaEventRecord(ev_free[cur.slot], st), "ctrl rec free");
                slot_busy[cur.slot] = false;
                slot_used[cur.slot] = true;
                --in_flight;
                fill_la(il, next_il);
            }
            if (has_ovf) reset_ring();
            ck(cudaEventRecord(ev_stage_free, st), "ctrl rec ev_stage_free");
        }
        ck(cudaStreamSynchronize(st), "ctrl end st");
        ck(cudaStreamSynchronize(up), "ctrl end up");
        rs.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        int tail_bad = 0;
        ck(cudaMemcpy(&tail_bad, d_tail_bad, sizeof(int), cudaMemcpyDeviceToHost), "read tail_bad");
        if (tail_bad != 0) fail("control saw non-zero kTail guard bytes on device");
        return rs;
    }

    // Candidate: real HybridRingStreamer with dedicated async worker thread.
    RunStats run_candidate_streaming(const std::vector<std::vector<std::int32_t>>& aheads, float* d_acc,
                                     int phase_a_iters, int compute_iters, int csr_spins, int overflow_layer,
                                     int non_moe_layer, bool cross_layer, bool wddm_kick) {
        ck(cudaMemset(d_acc, 0, static_cast<std::size_t>(n_acc) * sizeof(float)), "zero acc cand");
        ck(cudaMemset(d_tail_bad, 0, sizeof(int)), "zero tail_bad");
        ck(cudaStreamSynchronize(st), "pre sync st");
        ck(cudaStreamSynchronize(up), "pre sync up");

        const int per_slot = strm::compute_per_slot(slot_stride, gu_step, d_bytes, kTailBytes);
        if (per_slot < 1) fail("per_slot < 1");

        struct CudaBackend final : strm::IHybridTransferBackend {
            DeviceBenchFixture& f;
            bool kick = true;
            std::atomic<bool> any_up{false};
            std::vector<strm::PinnedDmaRun> gu_runs;
            std::vector<strm::PinnedDmaRun> d_runs;
            std::vector<int> rest_idx;
            std::vector<strm::BounceRun> bounce_runs;
            CudaBackend(DeviceBenchFixture& fx, bool wk) noexcept : f(fx), kick(wk) {}
            void on_worker_start() override { ck(cudaSetDevice(f.device_id), "worker cudaSetDevice"); }
            strm::ChunkTransferMetrics execute_hybrid_transfer(const strm::StreamJob& job) override {
                any_up.store(true, std::memory_order_release);
                return f.upload_chunk(job, kick, gu_runs, d_runs, rest_idx, bounce_runs);
            }
            bool on_consumer_kick_free(int slot) override {
                if (!kick) return false;
                const cudaError_t q = cudaEventQuery(f.ev_free[slot]);
                if (q != cudaSuccess && q != cudaErrorNotReady) ck(q, "free kick");
                return true;
            }
            void sync_upload_stream() override {
                if (any_up.exchange(false, std::memory_order_acq_rel)) {
                    ck(cudaStreamSynchronize(f.up), "cand sync up");
                }
            }
        } backend{*this, wddm_kick};

        strm::StreamingTelemetryTracker telemetry;
        telemetry.record_window_start();
        auto planner = [&](int il) -> strm::LayerPlanView {
            strm::LayerPlanView v{};
            if (il < 0 || il >= n_layers || il == non_moe_layer) return v;
            v.experts = aheads[static_cast<std::size_t>(il)].data();
            v.count = static_cast<int>(aheads[static_cast<std::size_t>(il)].size());
            v.per_slot = per_slot;
            v.eligible = true;
            return v;
        };

        RunStats rs{};
        const auto t0 = std::chrono::steady_clock::now();
        {
            strm::HybridRingStreamer streamer(backend, telemetry, k_slots, slot_stride, n_layers, cross_layer,
                                              wddm_kick);
            strm::HybridRingStreamer::WindowScope scope(&streamer);
            for (int il = 0; il < n_layers; ++il) {
                if (il == non_moe_layer) {
                    streamer.drain_for_non_ring();
                    continue;
                }
                const int nc = streamer.prepare_layer(il, planner);
                launch_phase_a(phase_a_iters);
                const bool has_ovf = (il == overflow_layer);
                const int next_il = (il + 1 < n_layers && il + 1 != non_moe_layer) ? (il + 1) : -1;
                streamer.before_cached(il, next_il, has_ovf, planner);
                for (int ci = 0; ci < nc; ++ci) {
                    const strm::SlotChunk cur = streamer.acquire_chunk(il, ci, next_il, has_ovf, planner);
                    ck(cudaStreamWaitEvent(st, ev_ready[cur.slot], 0), "cand wait ready");
                    simulate_main_thread_csr_work(csr_spins);
                    launch_chunk_compute(cur.slot, cur.count, d_acc, compute_iters);
                    ck(cudaEventRecord(ev_free[cur.slot], st), "cand rec free");
                    streamer.release_chunk(il, cur.slot, next_il, has_ovf, planner);
                }
                if (has_ovf) streamer.reset_for_overflow();
                ck(cudaEventRecord(ev_stage_free, st), "cand rec ev_stage_free");
                streamer.finish_layer(il);
            }
            scope.finish();
            const auto dm = streamer.drain_metrics();
            rs.total_htod_bytes = dm.transfer.total_htod_bytes();
        }
        ck(cudaStreamSynchronize(st), "cand end st");
        rs.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        rs.cand_snap = telemetry.snapshot();

        int tail_bad = 0;
        ck(cudaMemcpy(&tail_bad, d_tail_bad, sizeof(int), cudaMemcpyDeviceToHost), "read tail_bad");
        if (tail_bad != 0) fail("candidate saw non-zero kTail guard bytes on device");
        return rs;
    }

    void assert_device_outputs_bit_exact(const char* label) {
        std::vector<std::uint8_t> ha(static_cast<std::size_t>(n_acc) * sizeof(float));
        std::vector<std::uint8_t> hb(static_cast<std::size_t>(n_acc) * sizeof(float));
        ck(cudaMemcpy(ha.data(), d_acc_ctrl, ha.size(), cudaMemcpyDeviceToHost), "d2h ctrl");
        ck(cudaMemcpy(hb.data(), d_acc_cand, hb.size(), cudaMemcpyDeviceToHost), "d2h cand");
        if (std::memcmp(ha.data(), hb.data(), ha.size()) != 0) {
            std::size_t at = 0;
            while (at < ha.size() && ha[at] == hb[at]) ++at;
            char msg[256];
            std::snprintf(msg, sizeof(msg), "%s: 0-ULP mismatch at byte %zu (ctrl=0x%02x cand=0x%02x)", label, at,
                          static_cast<unsigned>(ha[at]), static_cast<unsigned>(hb[at]));
            fail(msg);
        }
    }
};

std::vector<std::vector<std::int32_t>> make_aheads(int n_layers, int n_experts, int non_moe_layer) {
    std::vector<std::vector<std::int32_t>> out(static_cast<std::size_t>(n_layers));
    for (int il = 0; il < n_layers; ++il) {
        if (il == non_moe_layer) continue;
        // Pinned experts [0..n_pinned) come first, unpinned [n_pinned..n_experts) follow (exact plan_ahead order)
        out[static_cast<std::size_t>(il)].reserve(static_cast<std::size_t>(n_experts));
        for (int e = 0; e < n_experts; ++e) out[static_cast<std::size_t>(il)].push_back(e);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    int n_layers = 6;
    int n_experts = 240;
    int pin_pct = 20;
    int stage_mib = 192;
    int bounce_mib = 32;
    int reps = 6;
    int stager_threads = 8;
    bool require_speedup = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
            n_layers = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--experts") == 0 && i + 1 < argc) {
            n_experts = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--pin-pct") == 0 && i + 1 < argc) {
            pin_pct = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--stage-mib") == 0 && i + 1 < argc) {
            stage_mib = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--bounce-mib") == 0 && i + 1 < argc) {
            bounce_mib = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--stagers") == 0 && i + 1 < argc) {
            stager_threads = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--require-speedup") == 0) {
            require_speedup = true;
        }
    }

    try {
        // 1. Exact 0-ULP correctness suite (moderate sizes covering pure-pinned, mixed, pure-bounce,
        //    0% pin, 100% pin, overflow reset, non-MoE drain, cross_layer 0/1, wddm_kick 0/1).
        for (int test_pin_pct : {0, 20, 100}) {
            DeviceBenchFixture corr(/*layers=*/6, /*experts=*/96, test_pin_pct,
                                    /*gu_b=*/65536u, /*u_b=*/65536u, /*d_b=*/65536u,
                                    /*stage_b=*/12ull << 20, /*bounce_b=*/2ull << 20, /*stagers=*/4);
            const auto aheads = make_aheads(6, 96, /*non_moe_layer=*/4);
            const auto ctrl =
                corr.run_control_sync_ring(aheads, corr.d_acc_ctrl, /*phase_a=*/64, /*compute=*/32, /*csr=*/0,
                                           /*overflow_layer=*/2, /*non_moe_layer=*/4);
            for (bool xl : {true, false}) {
                for (bool wk : {true, false}) {
                    const auto cand = corr.run_candidate_streaming(
                        aheads, corr.d_acc_cand, /*phase_a=*/64, /*compute=*/32, /*csr=*/0,
                        /*overflow_layer=*/2, /*non_moe_layer=*/4, xl, wk);
                    char label[128];
                    std::snprintf(label, sizeof(label), "pin=%d%% xlayer=%d kick=%d", test_pin_pct,
                                  static_cast<int>(xl), static_cast<int>(wk));
                    corr.assert_device_outputs_bit_exact(label);
                    if (ctrl.total_htod_bytes != cand.total_htod_bytes) {
                        fail(std::string(label) + ": H2D byte count mismatch");
                    }
                }
            }
            std::printf("[PASS] 0-ULP device parity (pin=%d%%, overflow+drain, xlayer/kick matrix)\n", test_pin_pct);
        }

        // 2. Qwen4-35B-A3B UD-Q4_K_XL exact expert stride interleaved cost benchmark:
        //    gu_bytes=753,664, u_bytes=753,664 -> gu_step=1,507,328, d_bytes=753,664 (~2.26 MiB/expert)
        DeviceBenchFixture bench(n_layers, n_experts, pin_pct, /*gu_b=*/753664u, /*u_b=*/753664u, /*d_b=*/753664u,
                                 static_cast<std::size_t>(stage_mib) << 20,
                                 static_cast<std::size_t>(bounce_mib) << 20, stager_threads);
        const auto aheads = make_aheads(n_layers, n_experts, /*non_moe_layer=*/-1);

        // Verify 0-ULP parity at full Qwen4 dimensions too before timing
        const auto full_ctrl = bench.run_control_sync_ring(aheads, bench.d_acc_ctrl, /*phase_a=*/600,
                                                           /*compute=*/400, /*csr=*/80000, -1, -1);
        const auto full_cand = bench.run_candidate_streaming(aheads, bench.d_acc_cand, /*phase_a=*/600,
                                                             /*compute=*/400, /*csr=*/80000, -1, -1, true, true);
        bench.assert_device_outputs_bit_exact("qwen4-full-scale");
        if (full_ctrl.total_htod_bytes != full_cand.total_htod_bytes) {
            fail("qwen4-full-scale H2D byte count mismatch");
        }
        char trace_buf[512];
        strm::StreamingTelemetryTracker::format_summary(full_cand.cand_snap, trace_buf, sizeof(trace_buf));
        std::printf("[PASS] 0-ULP Qwen4-scale parity (%d layers x %d cold experts, %d%% pinned, %d MiB ring)\n",
                    n_layers, n_experts, pin_pct, stage_mib);
        std::printf("  control single-run: wall=%.2f ms, main_stage_wait=%.2f ms, main_host_copy=%.2f ms\n",
                    full_ctrl.wall_ms, full_ctrl.ctrl_stage_wait_ms, full_ctrl.ctrl_host_copy_ms);
        std::printf("  candidate trace: %s\n", trace_buf);

        struct Mode {
            const char* name;
            bool xl;
            bool wk;
        };
        const Mode modes[] = {
            {"streaming(xl=1,kick=1)", true, true},
            {"streaming(xl=0,kick=1)", false, true},
            {"streaming(xl=1,kick=0)", true, false},
        };
        double best_speedup = 0.0;
        for (const Mode& mode : modes) {
            const auto pair = moe_turbo::checks::gdn_pair(
                [&](bool cand) -> double {
                    if (!cand) {
                        return bench.run_control_sync_ring(aheads, bench.d_acc_ctrl, 600, 400, 80000, -1, -1).wall_ms;
                    }
                    return bench
                        .run_candidate_streaming(aheads, bench.d_acc_cand, 600, 400, 80000, -1, -1, mode.xl, mode.wk)
                        .wall_ms;
                },
                reps);
            const double speedup = pair[1] > 0.0 ? (pair[0] / pair[1]) : 0.0;
            if (speedup > best_speedup) best_speedup = speedup;
            std::printf("[BENCH] %-24s control=%.2f ms  candidate=%.2f ms  speedup=%.3fx  delta=%+.2f ms\n",
                        mode.name, pair[0], pair[1], speedup, pair[0] - pair[1]);
        }

        if (require_speedup && best_speedup <= 1.02) {
            fail("streaming_device_check: --require-speedup failed (best_speedup <= 1.02x)");
        }
        std::printf("[PASS] streaming_device_check complete\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[FAIL] streaming_device_check: %s\n", ex.what());
        return 1;
    }
}
