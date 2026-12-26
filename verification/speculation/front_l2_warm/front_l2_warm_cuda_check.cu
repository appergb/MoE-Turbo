// Compare against the native merge, with delayed acknowledgements, aborts,
// independent streams and CUDA Graph replay. --no-bench skips the timing run.

#include "inference/speculation/front_l2_warm/cuda/api.hpp"
#include "inference/speculation/front_l2_warm/policy/planner.hpp"
#include "inference/speculation/front_l2_warm/reference/cpu_reference.hpp"
#include "inference/speculation/projection/verify_q8_api.hpp"
#include "inference/speculation/projection/verify_q8_policy.hpp"
#include "prefill_q8_gemm.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fl2 = moe_turbo::speculation::front_l2_warm;
namespace vq = moe_turbo::speculation::projection;
namespace ref = moe_turbo::speculation::front_l2_warm::reference;
namespace poly = strata::poly;
namespace q8 = strata::poly::prefill_q8;

namespace {

using SteadyClock = std::chrono::steady_clock;

constexpr auto kPerRingTimeout = std::chrono::milliseconds(5000);
constexpr int kOutMarginFloats = 32;

void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error (") + what + "): " + cudaGetErrorString(err));
    }
}

void ck_launch(const char* what) {
    ck(cudaGetLastError(), what);
}

void ck_query_flush(cudaStream_t st, const char* what) {
    const cudaError_t err = cudaStreamQuery(st);
    if (err != cudaSuccess && err != cudaErrorNotReady) {
        ck(err, what);
    }
}

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("CHECK FAILED: " + msg);
}

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("CHECK FAILED: ") + msg);
}

std::string read_env_copy(const char* name) {
#if defined(_WIN32)
    char* raw = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&raw, &len, name) != 0 || raw == nullptr) return {};
    std::string out(raw);
    std::free(raw);
    return out;
#else
    const char* raw = std::getenv(name);
    return raw != nullptr ? std::string(raw) : std::string{};
#endif
}

inline std::uint32_t host_load_volatile(const volatile std::uint32_t* p) noexcept {
    return *p;
}

inline void host_store_volatile(volatile std::uint32_t* p, std::uint32_t v) noexcept {
    *p = v;
}

inline void host_signal_abort(poly::ExpertBell* bell) noexcept {
    if (bell == nullptr) return;
    std::atomic_thread_fence(std::memory_order_release);
    host_store_volatile(&bell->abort, 1u);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

inline std::uint32_t next_ring_seq(std::uint32_t prev) noexcept {
    const std::uint32_t next = prev + 1u;
    return next == 0u ? 1u : next;
}

inline bool counters_equal(const fl2::DeviceCounters& a, const fl2::DeviceCounters& b) noexcept {
    return a.execs == b.execs && a.dual_execs == b.dual_execs && a.empty_skips == b.empty_skips &&
           a.aborts == b.aborts && a.early_exits == b.early_exits && a.warmed_bytes == b.warmed_bytes &&
           a.merged_bytes == b.merged_bytes;
}

// ---------------------------------------------------------------------------
// RAII CUDA resource handles (exception-safe, zero leaks)
// ---------------------------------------------------------------------------

struct CudaStream {
    cudaStream_t s = nullptr;
    CudaStream() { ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreateWithFlags"); }
    ~CudaStream() {
        if (s != nullptr) (void) cudaStreamDestroy(s);
    }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
};

struct CudaEvent {
    cudaEvent_t e = nullptr;
    explicit CudaEvent(unsigned flags = cudaEventDefault) {
        ck(cudaEventCreateWithFlags(&e, flags), "cudaEventCreateWithFlags");
    }
    ~CudaEvent() {
        if (e != nullptr) (void) cudaEventDestroy(e);
    }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
};

struct CudaGraphHandle {
    cudaGraph_t g = nullptr;
    CudaGraphHandle() = default;
    ~CudaGraphHandle() {
        if (g != nullptr) (void) cudaGraphDestroy(g);
    }
    CudaGraphHandle(const CudaGraphHandle&) = delete;
    CudaGraphHandle& operator=(const CudaGraphHandle&) = delete;
};

struct CudaGraphExecHandle {
    cudaGraphExec_t ex = nullptr;
    CudaGraphExecHandle() = default;
    ~CudaGraphExecHandle() {
        if (ex != nullptr) (void) cudaGraphExecDestroy(ex);
    }
    CudaGraphExecHandle(const CudaGraphExecHandle&) = delete;
    CudaGraphExecHandle& operator=(const CudaGraphExecHandle&) = delete;
};

struct DevBuf {
    void* p = nullptr;
    std::size_t bytes = 0;
    explicit DevBuf(std::size_t n_bytes) : bytes(n_bytes) {
        ck(cudaMalloc(&p, n_bytes), "cudaMalloc");
    }
    ~DevBuf() {
        if (p != nullptr) (void) cudaFree(p);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    template <typename T>
    T* as() const noexcept {
        return static_cast<T*>(p);
    }
};

struct HostMappedBuf {
    void* p = nullptr;
    void* dp = nullptr;
    std::size_t bytes = 0;
    explicit HostMappedBuf(std::size_t n_bytes) : bytes(n_bytes) {
        ck(cudaHostAlloc(&p, n_bytes, cudaHostAllocMapped), "cudaHostAlloc");
        const cudaError_t err = cudaHostGetDevicePointer(&dp, p, 0);
        if (err != cudaSuccess) {
            (void) cudaFreeHost(p);
            p = nullptr;
            ck(err, "cudaHostGetDevicePointer");
        }
    }
    ~HostMappedBuf() {
        if (p != nullptr) (void) cudaFreeHost(p);
    }
    HostMappedBuf(const HostMappedBuf&) = delete;
    HostMappedBuf& operator=(const HostMappedBuf&) = delete;
    template <typename T>
    T* as() const noexcept {
        return static_cast<T*>(p);
    }
    template <typename T>
    T* dev() const noexcept {
        return static_cast<T*>(dp);
    }
};

// Ensures that if an exception unwinds while a doorbell kernel may be active on
// `stream`, bell->abort is set and the stream is drained BEFORE any outer
// HostMappedBuf / DevBuf destructors run.
struct StreamAbortGuard {
    cudaStream_t stream = nullptr;
    poly::ExpertBell* bell = nullptr;
    bool armed = true;

    StreamAbortGuard(cudaStream_t st, poly::ExpertBell* b) noexcept : stream(st), bell(b) {}
    void disarm() noexcept { armed = false; }
    ~StreamAbortGuard() {
        if (!armed) return;
        host_signal_abort(bell);
        if (stream != nullptr) {
            (void) cudaStreamSynchronize(stream);
            (void) cudaGetLastError();
        }
    }
    StreamAbortGuard(const StreamAbortGuard&) = delete;
    StreamAbortGuard& operator=(const StreamAbortGuard&) = delete;
};

// Exception-safe, timeout-bounded RAII host doorbell responder.
// Stays alive until stop_and_join() (or destructor) so unexpected extra rings
// are caught and aborted rather than hanging the GPU. On any timeout, sequence
// mismatch, callback exception, or destructor unwind, publishes bell->abort = 1
// and joins cleanly without std::terminate().
class ScopedBellResponder {
  public:
    using RingHandler = std::function<void(std::uint32_t ring, int ring_idx, bool& send_abort,
                                           const std::atomic<bool>& stop_flag)>;

    ScopedBellResponder(poly::ExpertBell* bell_host, std::uint32_t initial_seen, int expected_rings,
                        bool check_monotonic, std::chrono::milliseconds timeout, RingHandler handler)
        : bell_(bell_host),
          initial_seen_(initial_seen),
          expected_rings_(expected_rings),
          check_monotonic_(check_monotonic),
          timeout_(timeout),
          handler_(std::move(handler)) {
        require(bell_ != nullptr, "ScopedBellResponder: null bell");
        require(expected_rings_ >= 0, "ScopedBellResponder: negative expected_rings");
        std::atomic_thread_fence(std::memory_order_seq_cst);
        thread_ = std::thread([this]() { run(); });
    }

    ~ScopedBellResponder() {
        if (thread_.joinable()) {
            stop_.store(true, std::memory_order_release);
            host_signal_abort(bell_);
            thread_.join();
        }
    }

    ScopedBellResponder(const ScopedBellResponder&) = delete;
    ScopedBellResponder& operator=(const ScopedBellResponder&) = delete;

    void stop_and_join() {
        stop_.store(true, std::memory_order_release);
        if (thread_.joinable()) thread_.join();
    }

    void abort_and_join() noexcept {
        stop_.store(true, std::memory_order_release);
        host_signal_abort(bell_);
        if (thread_.joinable()) thread_.join();
    }

    int answered() const noexcept { return answered_.load(std::memory_order_acquire); }
    std::uint32_t last_seen() const noexcept { return last_seen_.load(std::memory_order_acquire); }
    bool timed_out() const noexcept { return timed_out_.load(std::memory_order_acquire); }
    bool failed() const noexcept { return failed_.load(std::memory_order_acquire); }

    std::string error_message() const {
        std::lock_guard<std::mutex> lock(err_mu_);
        return err_msg_;
    }

    void verify_ok(const char* context) const {
        if (timed_out() || failed() || answered() != expected_rings_) {
            throw std::runtime_error(std::string(context) + ": responder failure (answered=" +
                                     std::to_string(answered()) + "/" + std::to_string(expected_rings_) +
                                     ", timed_out=" + (timed_out() ? "1" : "0") +
                                     ", last_seen=" + std::to_string(last_seen()) +
                                     ", detail=" + error_message() + ")");
        }
    }

  private:
    void record_failure(bool is_timeout, const std::string& msg) noexcept {
        if (is_timeout) timed_out_.store(true, std::memory_order_release);
        failed_.store(true, std::memory_order_release);
        try {
            std::lock_guard<std::mutex> lock(err_mu_);
            if (err_msg_.empty()) err_msg_ = msg;
        } catch (...) {
        }
        host_signal_abort(bell_);
    }

    void run() noexcept {
        try {
            std::uint32_t seen = initial_seen_;
            last_seen_.store(seen, std::memory_order_release);
            auto deadline = SteadyClock::now() + timeout_;
            unsigned spins = 0u;

            while (!stop_.load(std::memory_order_acquire)) {
                const std::uint32_t r = host_load_volatile(&bell_->ring);
                if (r != seen) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    const int idx = answered_.load(std::memory_order_relaxed);
                    if (idx >= expected_rings_) {
                        record_failure(false, "unexpected extra ring=" + std::to_string(r) +
                                                  " after expected=" + std::to_string(expected_rings_));
                        return;
                    }
                    if (check_monotonic_) {
                        const std::uint32_t want = next_ring_seq(seen);
                        if (r != want) {
                            record_failure(false, "non-monotonic ring=" + std::to_string(r) +
                                                      " expected=" + std::to_string(want));
                            return;
                        }
                    }
                    seen = r;
                    last_seen_.store(seen, std::memory_order_release);
                    deadline = SteadyClock::now() + timeout_;

                    bool send_abort = false;
                    if (handler_) {
                        handler_(r, idx, send_abort, stop_);
                    }
                    if (stop_.load(std::memory_order_acquire)) {
                        host_signal_abort(bell_);
                        return;
                    }
                    if (send_abort) {
                        host_signal_abort(bell_);
                    } else {
                        std::atomic_thread_fence(std::memory_order_release);
                        host_store_volatile(&bell_->ack, r);
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                    }
                    answered_.fetch_add(1, std::memory_order_release);
                    spins = 0u;
                    continue;
                }

                ++spins;
                if ((spins & 1023u) == 0u) {
                    if (SteadyClock::now() >= deadline) {
                        record_failure(true, "watchdog timeout after " +
                                                 std::to_string(timeout_.count()) + " ms waiting at seen=" +
                                                 std::to_string(seen) + " answered=" +
                                                 std::to_string(answered_.load(std::memory_order_relaxed)) +
                                                 "/" + std::to_string(expected_rings_));
                        return;
                    }
                    std::this_thread::yield();
                }
            }
        } catch (const std::exception& e) {
            record_failure(false, std::string("responder exception: ") + e.what());
        } catch (...) {
            record_failure(false, "responder unknown exception");
        }
    }

    poly::ExpertBell* bell_ = nullptr;
    std::uint32_t initial_seen_ = 0u;
    int expected_rings_ = 0;
    bool check_monotonic_ = true;
    std::chrono::milliseconds timeout_{kPerRingTimeout};
    RingHandler handler_;
    std::atomic<bool> stop_{false};
    std::atomic<int> answered_{0};
    std::atomic<std::uint32_t> last_seen_{0u};
    std::atomic<bool> timed_out_{false};
    std::atomic<bool> failed_{false};
    mutable std::mutex err_mu_;
    std::string err_msg_;
    std::thread thread_;
};

// ---------------------------------------------------------------------------
// Test helper CUDA kernels
// ---------------------------------------------------------------------------

__global__ void l2_thrash_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, std::size_t n4) {
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = tid; i < n4; i += stride) {
        const uint4 v = src[i];
        dst[i] = make_uint4(v.x ^ 1u, v.y ^ 2u, v.z ^ 3u, v.w ^ 4u);
    }
}

// Mirrors production bell_ring_kernel sequence publication in engine/src/poly/kernels.cu.
__global__ void ring_publish_next_kernel(poly::ExpertBell* bell, std::uint32_t* seq) {
    if (threadIdx.x == 0u) {
        __threadfence_system();
        std::uint32_t s = ++seq[0];
        if (s == 0u) s = ++seq[0];
        bell->ring = s;
        __threadfence_system();
        seq[1] = s;
    }
}

__global__ void clear_seq_test_kernel(std::uint32_t* seq) {
    if (threadIdx.x == 0u) {
        seq[1] = 0u;
    }
}

void instantiate_graph(cudaGraphExec_t* exec, cudaGraph_t graph) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    ck(cudaGraphInstantiate(exec, graph, 0), "cudaGraphInstantiate");
#else
    ck(cudaGraphInstantiate(exec, graph, nullptr, nullptr, 0), "cudaGraphInstantiate");
#endif
}

// ---------------------------------------------------------------------------
// Realistic Q8_planes & Q8_1 fixture generators (matches verify_q8_device_check)
// ---------------------------------------------------------------------------

void fill_q8_planes_host(std::vector<std::uint8_t>& bytes, int n_in, int n_out, std::mt19937& rng) {
    const std::size_t codes = static_cast<std::size_t>(n_out) * static_cast<std::size_t>(n_in);
    const std::size_t scales =
        static_cast<std::size_t>(n_out) * (static_cast<std::size_t>(n_in) / 32u) * 2u;
    bytes.resize(codes + scales);
    for (std::size_t i = 0; i < codes; ++i) {
        bytes[i] = static_cast<std::uint8_t>(rng() & 0xFFu);
    }
    for (std::size_t i = 0; i < scales; i += 2u) {
        const std::uint16_t sc = static_cast<std::uint16_t>(0x1800u + (rng() % 6144u));
        std::memcpy(bytes.data() + codes + i, &sc, sizeof(sc));
    }
}

void fill_xq_q8_1_host(std::vector<std::uint8_t>& bytes, int n_in, int ncols, std::mt19937& rng) {
    const std::size_t nb = static_cast<std::size_t>(n_in) / 32u;
    const std::size_t stride = nb * 36u;
    bytes.assign(stride * static_cast<std::size_t>(ncols), 0u);
    for (int c = 0; c < ncols; ++c) {
        for (std::size_t b = 0; b < nb; ++b) {
            std::uint8_t* blk = bytes.data() + static_cast<std::size_t>(c) * stride + b * 36u;
            const std::uint16_t d = static_cast<std::uint16_t>(0x1800u + (rng() % 6144u));
            const std::uint16_t s = 0u;
            std::memcpy(blk + 0, &d, sizeof(d));
            std::memcpy(blk + 2, &s, sizeof(s));
            for (int i = 0; i < 32; ++i) {
                blk[4 + i] = static_cast<std::uint8_t>(rng() & 0xFFu);
            }
        }
    }
}

void check_bit_equal_vec(const std::vector<float>& a, const std::vector<float>& b, const char* label) {
    require(a.size() == b.size(), std::string(label) + ": vector size mismatch");
    int first_diff = -1;
    if (!ref::exact_bit_equal(a.data(), b.data(), static_cast<int>(a.size()), &first_diff)) {
        const std::size_t idx = static_cast<std::size_t>(first_diff);
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s: 0-ULP mismatch at idx=%d ref=0x%08x cand=0x%08x",
                      label, first_diff, ref::float_bits(a[idx]), ref::float_bits(b[idx]));
        throw std::runtime_error(buf);
    }
}

// ---------------------------------------------------------------------------
// Test 1: Invalid-argument rejection & zero side-effects
// ---------------------------------------------------------------------------

void test_invalid_argument_rejection() {
    CudaStream st;
    HostMappedBuf h_bell(sizeof(poly::ExpertBell));
    HostMappedBuf h_hy(256u * sizeof(float));
    DevBuf d_acc(256u * sizeof(float));
    DevBuf d_seq(4u * sizeof(std::uint32_t));
    DevBuf d_dev(fl2::kDeviceStateWords * sizeof(std::uint32_t));
    DevBuf d_weight(4u * 1024u * 1024u);

    std::memset(h_bell.p, 0, sizeof(poly::ExpertBell));
    std::memset(h_hy.p, 0x3F, h_hy.bytes);
    ck(cudaMemsetAsync(d_acc.p, 0x5A, d_acc.bytes, st.s), "init invalid acc");
    ck(cudaMemsetAsync(d_seq.p, 0, d_seq.bytes, st.s), "init invalid seq");
    ck(cudaMemsetAsync(d_dev.p, 0, d_dev.bytes, st.s), "init invalid dev");
    ck(cudaMemsetAsync(d_weight.p, 0x22, d_weight.bytes, st.s), "init invalid w");
    ck(cudaStreamSynchronize(st.s), "sync invalid setup");

    std::vector<std::uint8_t> acc_before(d_acc.bytes);
    ck(cudaMemcpyAsync(acc_before.data(), d_acc.p, d_acc.bytes, cudaMemcpyDeviceToHost, st.s), "snap acc");
    ck(cudaStreamSynchronize(st.s), "sync snap acc");

    fl2::Config cfg{};
    cfg.mode = fl2::WarmMode::Sector32;
    cfg.budget_mib = 4;
    const fl2::MatrixSpec ms{d_weight.p, fl2::kTypeQ8_0, 2048, 1024};
    fl2::PlanInputs pin{};
    pin.site = fl2::TargetSite::NextLayerFront;
    pin.rows = 8;
    pin.primary_mats = &ms;
    pin.n_primary = 1;
    fl2::WarmPlan valid_plan{};
    require(fl2::build_warm_plan(cfg, pin, valid_plan) == fl2::BypassReason::None && valid_plan.valid(),
            "build valid plan for invalid-arg checks");

    fl2::WarmPlan empty_plan{};
    fl2::WarmPlan off_plan = valid_plan;
    off_plan.mode = static_cast<std::uint8_t>(fl2::WarmMode::Off);

    require(poly::front_l2_warm_reset_counters(), "reset counters before invalid-arg checks");

    auto* bell_d = h_bell.dev<poly::ExpertBell>();
    auto* seq_d = d_seq.as<std::uint32_t>();
    auto* hy_d = h_hy.dev<float>();
    auto* acc_d = d_acc.as<float>();
    auto* dev_d = d_dev.as<std::uint32_t>();

    require(!poly::front_l2_warm_bell_add(nullptr, seq_d, hy_d, acc_d, 256, valid_plan, dev_d, 0, 16, true, st.s),
            "reject null bell");
    require(!poly::front_l2_warm_bell_add(bell_d, nullptr, hy_d, acc_d, 256, valid_plan, dev_d, 0, 16, true, st.s),
            "reject null seq");
    require(!poly::front_l2_warm_bell_add(bell_d, seq_d, nullptr, acc_d, 256, valid_plan, dev_d, 0, 16, true, st.s),
            "reject null hy");
    require(!poly::front_l2_warm_bell_add(bell_d, seq_d, hy_d, nullptr, 256, valid_plan, dev_d, 0, 16, true, st.s),
            "reject null acc");
    require(!poly::front_l2_warm_bell_add(bell_d, seq_d, hy_d, acc_d, 0, valid_plan, dev_d, 0, 16, true, st.s),
            "reject elements==0");
    require(!poly::front_l2_warm_bell_add(bell_d, seq_d, hy_d, acc_d, -8, valid_plan, dev_d, 0, 16, true, st.s),
            "reject elements<0");
    require(!poly::front_l2_warm_bell_add(bell_d, seq_d, hy_d, acc_d, 256, empty_plan, dev_d, 0, 16, true, st.s),
            "reject empty plan");
    require(!poly::front_l2_warm_bell_add(bell_d, seq_d, hy_d, acc_d, 256, off_plan, dev_d, 0, 16, true, st.s),
            "reject WarmMode::Off plan");
    require(!poly::front_l2_warm_bell_add(bell_d, seq_d, hy_d, acc_d, 256, valid_plan, nullptr, 0, 16, true, st.s),
            "reject null dev_state");
    require(!poly::front_l2_warm_bell_add(bell_d, seq_d, hy_d, acc_d, 256, valid_plan, dev_d, -1, 16, true, st.s),
            "reject bell_slot==-1");
    require(!poly::front_l2_warm_bell_add(bell_d, seq_d, hy_d, acc_d, 256, valid_plan, dev_d, 2, 16, true, st.s),
            "reject bell_slot==2");
    require(!poly::front_l2_warm_bell_add(bell_d, seq_d, hy_d, acc_d, 256, valid_plan, dev_d, 0, 0, true, st.s),
            "reject blocks==0");
    require(!poly::front_l2_warm_bell_add(bell_d, seq_d, hy_d, acc_d, 256, valid_plan, dev_d, 0, 3, true, st.s),
            "reject blocks==3");
    require(!poly::front_l2_warm_bell_add(bell_d, seq_d, hy_d, acc_d, 256, valid_plan, dev_d, 0, 64, true, st.s),
            "reject blocks==64");

    ck_launch("post invalid-arg rejection");
    ck(cudaStreamSynchronize(st.s), "sync post invalid-arg");

    std::vector<std::uint8_t> acc_after(d_acc.bytes);
    ck(cudaMemcpyAsync(acc_after.data(), d_acc.p, d_acc.bytes, cudaMemcpyDeviceToHost, st.s), "read acc after");
    ck(cudaStreamSynchronize(st.s), "sync acc after");
    require(acc_before == acc_after, "invalid-arg rejection must not modify acc");

    fl2::DeviceCounters dc{};
    require(poly::front_l2_warm_read_counters(dc), "read counters after invalid-arg");
    require(counters_equal(dc, fl2::DeviceCounters{}), "invalid-arg rejection must not touch DeviceCounters");

    std::printf("[PASS] Test 1: invalid-argument rejection (14 cases, zero side effects)\n");
}

// ---------------------------------------------------------------------------
// Test 2: 0-ULP parity matrix (all 6 modes x 6 grids x 8 lengths x align x wrap)
//         + exact DeviceCounters accounting + trace=false invariance
// ---------------------------------------------------------------------------

void test_0ulp_parity_and_counters() {
    CudaStream st;
    HostMappedBuf h_bell(sizeof(poly::ExpertBell));
    constexpr int kMaxN = 16384 + 16;
    HostMappedBuf h_hy(static_cast<std::size_t>(kMaxN) * sizeof(float));

    DevBuf d_acc_ref(static_cast<std::size_t>(kMaxN) * sizeof(float));
    DevBuf d_acc_cand(static_cast<std::size_t>(kMaxN) * sizeof(float));
    DevBuf d_seq(4u * sizeof(std::uint32_t));
    DevBuf d_dev_state(fl2::kDeviceStateWords * sizeof(std::uint32_t));
    DevBuf d_weight(4u * 1024u * 1024u);

    std::memset(h_bell.p, 0, sizeof(poly::ExpertBell));
    ck(cudaMemsetAsync(d_dev_state.p, 0, d_dev_state.bytes, st.s), "zero dev_state");
    ck(cudaMemsetAsync(d_weight.p, 0x5A, d_weight.bytes, st.s), "init weight");
    ck(cudaStreamSynchronize(st.s), "sync parity init");

    std::vector<float> h_init(kMaxN);
    auto* hy_host = h_hy.as<float>();
    for (int i = 0; i < kMaxN; ++i) {
        h_init[static_cast<std::size_t>(i)] = static_cast<float>((i % 31) - 15) * 0.125f + 1e-5f;
        hy_host[i] = static_cast<float>((i % 19) - 9) * 0.0625f;
    }
    h_init[0] = -0.0f;
    hy_host[0] = -0.0f;
    h_init[1] = (std::numeric_limits<float>::denorm_min)();
    hy_host[1] = (std::numeric_limits<float>::denorm_min)();
    h_init[2] = (std::numeric_limits<float>::infinity)();
    hy_host[2] = 1.0f;
    h_init[3] = (std::numeric_limits<float>::quiet_NaN)();
    hy_host[3] = 2.0f;
    h_init[4] = -(std::numeric_limits<float>::infinity)();
    hy_host[4] = -1.0f;
    std::atomic_thread_fence(std::memory_order_seq_cst);

    const fl2::WarmMode modes[] = {
        fl2::WarmMode::Sector32,
        fl2::WarmMode::Sector32QkvOnly,
        fl2::WarmMode::Bind128,
        fl2::WarmMode::Bind256,
        fl2::WarmMode::Full16,
        fl2::WarmMode::Prefetch,
    };
    const int grids[] = {4, 8, 12, 16, 24, 32};
    const int lengths[] = {1, 3, 4, 7, 15, 2048, 8192, 16384};
    const std::uint32_t seqs[] = {0u, 1u, 0xFFFFFFFEu, 0xFFFFFFFFu, 1u};

    std::vector<float> h_ref(kMaxN);
    std::vector<float> h_cand(kMaxN);

    require(poly::front_l2_warm_reset_counters(), "reset counters before parity matrix");
    std::uint64_t exp_execs = 0ull;
    std::uint64_t exp_dual = 0ull;
    std::uint64_t exp_empty = 0ull;
    std::uint64_t exp_merged_bytes = 0ull;

    auto* bell_host = h_bell.as<poly::ExpertBell>();
    auto* bell_dev = h_bell.dev<poly::ExpertBell>();
    auto* hy_dev = h_hy.dev<float>();
    auto* seq_dev = d_seq.as<std::uint32_t>();
    auto* dev_state_d = d_dev_state.as<std::uint32_t>();

    auto run_pair = [&](const fl2::WarmPlan& plan, int g, int n, int hy_off, int acc_off,
                        std::uint32_t s, int bell_slot, bool trace, bool reset_dev) {
        const std::uint32_t seq_words[4] = {s, s, 0u, 0u};
        if (reset_dev) {
            ck(cudaMemsetAsync(dev_state_d, 0, d_dev_state.bytes, st.s), "reset dev_state");
        }
        ck(cudaMemcpyAsync(seq_dev, seq_words, sizeof(seq_words), cudaMemcpyHostToDevice, st.s), "seq h2d");
        ck(cudaMemcpyAsync(d_acc_ref.as<float>() + acc_off, h_init.data(),
                           static_cast<std::size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, st.s),
           "ref h2d");
        ck(cudaMemcpyAsync(d_acc_cand.as<float>() + acc_off, h_init.data(),
                           static_cast<std::size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, st.s),
           "cand h2d");
        ck(cudaStreamSynchronize(st.s), "pre-launch parity sync");

        host_store_volatile(&bell_host->ring, s);
        host_store_volatile(&bell_host->ack, s);
        host_store_volatile(&bell_host->abort, 0u);
        std::atomic_thread_fence(std::memory_order_seq_cst);

        poly::bell_add(bell_dev, seq_dev, hy_dev + hy_off, d_acc_ref.as<float>() + acc_off, n, st.s);
        ck_launch("bell_add ref");
        const bool launched = poly::front_l2_warm_bell_add(
            bell_dev, seq_dev, hy_dev + hy_off, d_acc_cand.as<float>() + acc_off, n, plan, dev_state_d,
            bell_slot, g, trace, st.s);
        require(launched, "front_l2_warm_bell_add returned false in parity matrix");
        ck_launch("front_l2_warm_bell_add parity");

        ck(cudaMemcpyAsync(h_ref.data(), d_acc_ref.as<float>() + acc_off,
                           static_cast<std::size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost, st.s),
           "ref d2h");
        ck(cudaMemcpyAsync(h_cand.data(), d_acc_cand.as<float>() + acc_off,
                           static_cast<std::size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost, st.s),
           "cand d2h");
        ck(cudaStreamSynchronize(st.s), "sync parity result");

        int first_diff = -1;
        if (!ref::exact_bit_equal(h_ref.data(), h_cand.data(), n, &first_diff)) {
            char msg[256];
            const std::size_t idx = static_cast<std::size_t>(first_diff);
            std::snprintf(msg, sizeof(msg),
                          "0-ULP mismatch mode=%s grid=%d n=%d hy_off=%d acc_off=%d seq=%u slot=%d "
                          "idx=%d ref=0x%08x cand=0x%08x",
                          fl2::mode_name(static_cast<fl2::WarmMode>(plan.mode)), g, n, hy_off, acc_off,
                          s, bell_slot, first_diff, ref::float_bits(h_ref[idx]), ref::float_bits(h_cand[idx]));
            throw std::runtime_error(msg);
        }
        if (s == 0u) {
            if (!ref::exact_bit_equal(h_init.data(), h_cand.data(), n, &first_diff)) {
                throw std::runtime_error("seq==0 modified acc buffer");
            }
        }
        if (trace) {
            if (s == 0u) {
                ++exp_empty;
            } else {
                ++exp_execs;
                if (bell_slot != 0) ++exp_dual;
                exp_merged_bytes += static_cast<std::uint64_t>(n) * sizeof(float);
            }
        }
    };

    for (fl2::WarmMode m : modes) {
        fl2::Config cfg{};
        cfg.mode = m;
        cfg.budget_mib = 4;
        const fl2::MatrixSpec ms{d_weight.p, fl2::kTypeQ8_0, 2048, 1024};
        fl2::PlanInputs pin{};
        pin.site = fl2::TargetSite::NextLayerFront;
        pin.rows = 8;
        pin.primary_mats = &ms;
        pin.n_primary = 1;
        fl2::WarmPlan plan{};
        require(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::None && plan.valid(),
                std::string("build_warm_plan failed for mode=") + fl2::mode_name(m));

        for (int g : grids) {
            const int slot = (g & 8) ? 1 : 0;
            for (int n : lengths) {
                for (int off : {0, 1}) {
                    for (std::size_t si = 0; si < sizeof(seqs) / sizeof(seqs[0]); ++si) {
                        // Do NOT reset dev_state across 0xFFFFFFFE -> 0xFFFFFFFF -> 1 wraparound.
                        const bool reset_dev = (si <= 1u);
                        run_pair(plan, g, n, off, off, seqs[si], slot, /*trace=*/true, reset_dev);
                    }
                }
            }
            // Mixed alignment combinations: (hy aligned, acc unaligned) and (hy unaligned, acc aligned).
            run_pair(plan, g, 2048, 0, 1, 77u, slot, /*trace=*/true, /*reset_dev=*/true);
            run_pair(plan, g, 2048, 1, 0, 78u, slot, /*trace=*/true, /*reset_dev=*/false);
            run_pair(plan, g, 7, 0, 1, 79u, slot, /*trace=*/true, /*reset_dev=*/false);
            run_pair(plan, g, 7, 1, 0, 80u, slot, /*trace=*/true, /*reset_dev=*/false);
        }
    }

    fl2::DeviceCounters dc{};
    require(poly::front_l2_warm_read_counters(dc), "read counters after parity matrix");
    if (dc.execs != exp_execs || dc.dual_execs != exp_dual || dc.empty_skips != exp_empty ||
        dc.aborts != 0ull || dc.merged_bytes != exp_merged_bytes) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "parity counter mismatch: execs=%llu/%llu dual=%llu/%llu empty=%llu/%llu "
                      "aborts=%llu/0 merged=%llu/%llu",
                      static_cast<unsigned long long>(dc.execs), static_cast<unsigned long long>(exp_execs),
                      static_cast<unsigned long long>(dc.dual_execs), static_cast<unsigned long long>(exp_dual),
                      static_cast<unsigned long long>(dc.empty_skips), static_cast<unsigned long long>(exp_empty),
                      static_cast<unsigned long long>(dc.aborts),
                      static_cast<unsigned long long>(dc.merged_bytes),
                      static_cast<unsigned long long>(exp_merged_bytes));
        throw std::runtime_error(msg);
    }

    // Verify trace=false leaves DeviceCounters strictly unchanged across all 6 modes.
    for (fl2::WarmMode m : modes) {
        fl2::Config cfg{};
        cfg.mode = m;
        cfg.budget_mib = 4;
        const fl2::MatrixSpec ms{d_weight.p, fl2::kTypeQ8_0, 2048, 1024};
        fl2::PlanInputs pin{fl2::TargetSite::NextLayerFront, 8, nullptr, 0, &ms, 1, nullptr, 0};
        fl2::WarmPlan plan{};
        require(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::None && plan.valid(),
                "plan build for trace=false check");
        run_pair(plan, 16, 2048, 0, 0, 501u, 0, /*trace=*/false, /*reset_dev=*/true);
        run_pair(plan, 16, 2048, 0, 0, 0u, 1, /*trace=*/false, /*reset_dev=*/false);
    }
    fl2::DeviceCounters dc_after{};
    require(poly::front_l2_warm_read_counters(dc_after), "read counters after trace=false check");
    require(counters_equal(dc, dc_after), "trace=false modified DeviceCounters");

    std::printf("[PASS] Test 2: 0-ULP parity matrix (6 modes x 6 grids x 8 lengths x align x wrap, "
                "execs=%llu empty=%llu dual=%llu, trace=false invariant)\n",
                static_cast<unsigned long long>(dc.execs),
                static_cast<unsigned long long>(dc.empty_skips),
                static_cast<unsigned long long>(dc.dual_execs));
}

// ---------------------------------------------------------------------------
// Test 3: Live delayed-ack binding warm (all 6 modes x both bell slots) +
//         pre-set & live delayed abort unblock verification
// ---------------------------------------------------------------------------

void test_live_delayed_ack_and_abort() {
    CudaStream st;
    constexpr int kElems = 8 * 2048;
    constexpr std::size_t kWeightBytes = 28u * 1024u * 1024u;

    HostMappedBuf h_bell(sizeof(poly::ExpertBell));
    HostMappedBuf h_hy(static_cast<std::size_t>(kElems) * sizeof(float));
    DevBuf d_acc(static_cast<std::size_t>(kElems) * sizeof(float));
    DevBuf d_seq(4u * sizeof(std::uint32_t));
    DevBuf d_dev_state(fl2::kDeviceStateWords * sizeof(std::uint32_t));
    DevBuf d_weight(kWeightBytes);

    std::vector<float> h_init(kElems);
    for (int i = 0; i < kElems; ++i) {
        h_init[static_cast<std::size_t>(i)] = static_cast<float>((i % 29) - 14) * 0.1f + 0.015625f;
    }
    h_init[0] = -0.0f;
    h_init[1] = (std::numeric_limits<float>::denorm_min)();
    h_init[2] = (std::numeric_limits<float>::infinity)();
    h_init[3] = -(std::numeric_limits<float>::infinity)();

    std::memset(h_bell.p, 0, sizeof(poly::ExpertBell));
    std::memset(h_hy.p, 0, h_hy.bytes);
    ck(cudaMemsetAsync(d_seq.p, 0, d_seq.bytes, st.s), "zero delayed seq");
    ck(cudaMemsetAsync(d_dev_state.p, 0, d_dev_state.bytes, st.s), "zero delayed dev");
    ck(cudaMemsetAsync(d_weight.p, 0x5A, d_weight.bytes, st.s), "init delayed weight");
    ck(cudaStreamSynchronize(st.s), "sync delayed setup");

    auto* bell_host = h_bell.as<poly::ExpertBell>();
    auto* bell_dev = h_bell.dev<poly::ExpertBell>();
    auto* hy_host = h_hy.as<float>();
    auto* hy_dev = h_hy.dev<float>();
    auto* seq_dev = d_seq.as<std::uint32_t>();
    auto* dev_d = d_dev_state.as<std::uint32_t>();

    const fl2::WarmMode modes[] = {
        fl2::WarmMode::Sector32,
        fl2::WarmMode::Sector32QkvOnly,
        fl2::WarmMode::Bind128,
        fl2::WarmMode::Bind256,
        fl2::WarmMode::Full16,
        fl2::WarmMode::Prefetch,
    };

    require(poly::front_l2_warm_reset_counters(), "reset counters before delayed-ack test");
    std::uint32_t expected_seen = 0u;
    std::uint64_t exp_execs = 0ull;
    std::uint64_t exp_dual = 0ull;
    std::uint64_t exp_merged = 0ull;
    std::vector<float> h_out(kElems);
    std::vector<float> h_expected(kElems);

    for (fl2::WarmMode m : modes) {
        fl2::Config cfg{};
        cfg.mode = m;
        cfg.budget_mib = 28;
        const fl2::MatrixSpec ms{d_weight.p, fl2::kTypeQ8Planes, 2048, 12288};
        fl2::PlanInputs pin{fl2::TargetSite::NextLayerFront, 8, nullptr, 0, &ms, 1, nullptr, 0};
        fl2::WarmPlan plan{};
        require(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::None && plan.valid(),
                "build plan for delayed-ack test");

        for (int slot : {0, 1}) {
            ck(cudaMemcpyAsync(d_acc.p, h_init.data(), d_acc.bytes, cudaMemcpyHostToDevice, st.s),
               "upload delayed acc");
            ck(cudaStreamSynchronize(st.s), "sync delayed acc");

            const std::uint32_t prev_ring = host_load_volatile(&bell_host->ring);
            require(prev_ring == expected_seen, "unexpected initial ring in delayed-ack test");
            host_store_volatile(&bell_host->abort, 0u);
            std::atomic_thread_fence(std::memory_order_seq_cst);

            const float fill_val = static_cast<float>(exp_execs + 1ull) * 0.125f + 0.0078125f;
            {
                StreamAbortGuard guard(st.s, bell_host);
                ScopedBellResponder resp(
                    bell_host, prev_ring, /*expected_rings=*/1, /*check_monotonic=*/true, kPerRingTimeout,
                    [&](std::uint32_t, int, bool& send_abort, const std::atomic<bool>& stop_flag) {
                        send_abort = false;
                        const auto t0 = SteadyClock::now();
                        for (int i = 0; i < kElems; ++i) hy_host[i] = fill_val;
                        hy_host[0] = -0.0f;
                        hy_host[1] = (std::numeric_limits<float>::denorm_min)();
                        hy_host[2] = 1.0f;
                        hy_host[3] = -1.0f;
                        while (!stop_flag.load(std::memory_order_acquire) &&
                               std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - t0)
                                       .count() < 150) {
                            std::this_thread::yield();
                        }
                    });

                ring_publish_next_kernel<<<1, 32, 0, st.s>>>(bell_dev, seq_dev);
                ck_launch("delayed ring_publish");
                const bool ok = poly::front_l2_warm_bell_add(
                    bell_dev, seq_dev, hy_dev, d_acc.as<float>(), kElems, plan, dev_d, slot, 16, true, st.s);
                require(ok, "front_l2_warm_bell_add returned false in delayed-ack test");
                ck_launch("delayed front_l2_warm_bell_add");
                ck_query_flush(st.s, "delayed WDDM flush");
                ck(cudaStreamSynchronize(st.s), "sync delayed ack");
                resp.stop_and_join();
                guard.disarm();
                resp.verify_ok("delayed-ack");
                expected_seen = resp.last_seen();
            }

            ck(cudaMemcpyAsync(h_out.data(), d_acc.p, d_acc.bytes, cudaMemcpyDeviceToHost, st.s),
               "read delayed acc");
            ck(cudaStreamSynchronize(st.s), "sync delayed d2h");

            h_expected = h_init;
            std::vector<float> hy_ref(kElems, fill_val);
            hy_ref[0] = -0.0f;
            hy_ref[1] = (std::numeric_limits<float>::denorm_min)();
            hy_ref[2] = 1.0f;
            hy_ref[3] = -1.0f;
            ref::bell_add_scalar_ref(expected_seen, hy_ref.data(), h_expected.data(), kElems);
            check_bit_equal_vec(h_expected, h_out, "delayed-ack 0-ULP");

            ++exp_execs;
            if (slot != 0) ++exp_dual;
            exp_merged += static_cast<std::uint64_t>(kElems) * sizeof(float);
        }
    }

    fl2::DeviceCounters dc{};
    require(poly::front_l2_warm_read_counters(dc), "read counters after delayed-ack");
    require(dc.execs == exp_execs && dc.dual_execs == exp_dual && dc.aborts == 0ull &&
                dc.merged_bytes == exp_merged && dc.warmed_bytes > 0ull,
            "delayed-ack counter verification failed");

    // Pre-set abort AND live delayed abort tests (must unblock all 16 CTAs without hang).
    fl2::Config abort_cfg{};
    abort_cfg.mode = fl2::WarmMode::Sector32;
    abort_cfg.budget_mib = 28;
    const fl2::MatrixSpec abort_ms{d_weight.p, fl2::kTypeQ8Planes, 2048, 12288};
    fl2::PlanInputs abort_pin{fl2::TargetSite::NextLayerFront, 8, nullptr, 0, &abort_ms, 1, nullptr, 0};
    fl2::WarmPlan abort_plan{};
    require(fl2::build_warm_plan(abort_cfg, abort_pin, abort_plan) == fl2::BypassReason::None &&
                abort_plan.valid(),
            "build plan for abort test");

    // 3a. Pre-set bell->abort = 1 before launch (compare 0-ULP against baseline bell_add too).
    {
        DevBuf d_acc_ref(static_cast<std::size_t>(kElems) * sizeof(float));
        const std::uint32_t preset_s = next_ring_seq(expected_seen);
        const std::uint32_t seq_words[4] = {preset_s, preset_s, 0u, 0u};
        ck(cudaMemcpyAsync(seq_dev, seq_words, sizeof(seq_words), cudaMemcpyHostToDevice, st.s), "abort seq");
        ck(cudaMemcpyAsync(d_acc.p, h_init.data(), d_acc.bytes, cudaMemcpyHostToDevice, st.s), "abort acc");
        ck(cudaMemcpyAsync(d_acc_ref.p, h_init.data(), d_acc_ref.bytes, cudaMemcpyHostToDevice, st.s),
           "abort acc ref");
        ck(cudaStreamSynchronize(st.s), "sync pre-set abort setup");

        host_store_volatile(&bell_host->ring, preset_s);
        host_store_volatile(&bell_host->ack, 0u);
        host_store_volatile(&bell_host->abort, 1u);
        std::atomic_thread_fence(std::memory_order_seq_cst);

        poly::bell_add(bell_dev, seq_dev, hy_dev, d_acc_ref.as<float>(), kElems, st.s);
        ck_launch("pre-set abort bell_add ref");
        const bool ok = poly::front_l2_warm_bell_add(
            bell_dev, seq_dev, hy_dev, d_acc.as<float>(), kElems, abort_plan, dev_d, 0, 16, true, st.s);
        require(ok, "pre-set abort launch returned false");
        ck_launch("pre-set abort launch");
        ck(cudaStreamSynchronize(st.s), "sync pre-set abort");

        std::vector<float> ref_abort(kElems);
        ck(cudaMemcpyAsync(ref_abort.data(), d_acc_ref.p, d_acc_ref.bytes, cudaMemcpyDeviceToHost, st.s),
           "d2h abort ref");
        ck(cudaMemcpyAsync(h_out.data(), d_acc.p, d_acc.bytes, cudaMemcpyDeviceToHost, st.s),
           "d2h abort cand");
        ck(cudaStreamSynchronize(st.s), "sync abort d2h");
        check_bit_equal_vec(ref_abort, h_out, "pre-set abort 0-ULP");
        expected_seen = preset_s;
    }

    // 3b. Live delayed abort (kernel starts spinning across 16 CTAs, responder sets abort=1 after 120 us).
    {
        host_store_volatile(&bell_host->abort, 0u);
        std::atomic_thread_fence(std::memory_order_seq_cst);

        std::uint32_t aborted_ring = 0u;
        {
            StreamAbortGuard guard(st.s, bell_host);
            ScopedBellResponder resp(
                bell_host, expected_seen, /*expected_rings=*/1, /*check_monotonic=*/true, kPerRingTimeout,
                [&](std::uint32_t, int, bool& send_abort, const std::atomic<bool>& stop_flag) {
                    const auto t0 = SteadyClock::now();
                    while (!stop_flag.load(std::memory_order_acquire) &&
                           std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - t0)
                                   .count() < 120) {
                        std::this_thread::yield();
                    }
                    send_abort = true;
                });

            ring_publish_next_kernel<<<1, 32, 0, st.s>>>(bell_dev, seq_dev);
            ck_launch("live-abort ring_publish");
            const bool ok = poly::front_l2_warm_bell_add(
                bell_dev, seq_dev, hy_dev, d_acc.as<float>(), kElems, abort_plan, dev_d, 0, 16, true, st.s);
            require(ok, "live-abort launch returned false");
            ck_launch("live-abort front_l2_warm_bell_add");
            ck_query_flush(st.s, "live-abort WDDM flush");
            ck(cudaStreamSynchronize(st.s), "sync live-abort");
            resp.stop_and_join();
            guard.disarm();
            resp.verify_ok("live-abort");
            aborted_ring = resp.last_seen();
        }
        require(host_load_volatile(&bell_host->abort) == 1u, "live-abort did not observe bell->abort==1");
        require(host_load_volatile(&bell_host->ack) != aborted_ring,
                "live-abort must unblock via abort, not ack");
    }

    fl2::DeviceCounters dc_abort{};
    require(poly::front_l2_warm_read_counters(dc_abort), "read counters after abort tests");
    require(dc_abort.execs == exp_execs + 2ull && dc_abort.aborts == 2ull,
            "abort counters did not increment by exactly 2");

    std::printf("[PASS] Test 3: live delayed-ack (6 modes x 2 slots, warmed_bytes=%llu) + "
                "pre-set & live delayed abort unblock (aborts=%llu)\n",
                static_cast<unsigned long long>(dc_abort.warmed_bytes),
                static_cast<unsigned long long>(dc_abort.aborts));
}

// ---------------------------------------------------------------------------
// Test 4: 40-layer monotonic CUDA Graph (3x replay, 117 rings + 3 empty) +
//         concurrent 2-stream multi-instance isolation
// ---------------------------------------------------------------------------

void test_40layer_graph_and_multi_stream() {
    CudaStream st0;
    CudaStream st1;

    constexpr int kElems = 8 * 2048;
    constexpr int kLayers = 40;
    constexpr int kEmptyLayer = 19;
    constexpr int kReplays = 3;
    constexpr int kSt1RingsPerReplay = 4;
    constexpr std::size_t kWBytes = 28u * 1024u * 1024u;

    HostMappedBuf bell0(sizeof(poly::ExpertBell));
    HostMappedBuf bell1(sizeof(poly::ExpertBell));
    HostMappedBuf hy0(static_cast<std::size_t>(kElems) * sizeof(float));
    HostMappedBuf hy1(static_cast<std::size_t>(kElems) * sizeof(float));

    DevBuf acc0(static_cast<std::size_t>(kElems) * sizeof(float));
    DevBuf acc1(static_cast<std::size_t>(kElems) * sizeof(float));
    DevBuf seq0(4u * sizeof(std::uint32_t));
    DevBuf seq1(4u * sizeof(std::uint32_t));
    DevBuf dev0(fl2::kDeviceStateWords * sizeof(std::uint32_t));
    DevBuf dev1(fl2::kDeviceStateWords * sizeof(std::uint32_t));
    DevBuf d_w(kWBytes);

    std::memset(bell0.p, 0, sizeof(poly::ExpertBell));
    std::memset(bell1.p, 0, sizeof(poly::ExpertBell));
    std::memset(hy0.p, 0, hy0.bytes);
    std::memset(hy1.p, 0, hy1.bytes);

    // Explicitly initialize and synchronize ALL shared and per-stream buffers BEFORE capture/launch.
    ck(cudaMemsetAsync(d_w.p, 0x3C, d_w.bytes, st0.s), "init d_w");
    ck(cudaMemsetAsync(seq0.p, 0, seq0.bytes, st0.s), "zero seq0");
    ck(cudaMemsetAsync(dev0.p, 0, dev0.bytes, st0.s), "zero dev0");
    ck(cudaMemsetAsync(acc0.p, 0, acc0.bytes, st0.s), "zero acc0");
    ck(cudaMemsetAsync(seq1.p, 0, seq1.bytes, st1.s), "zero seq1");
    ck(cudaMemsetAsync(dev1.p, 0, dev1.bytes, st1.s), "zero dev1");
    ck(cudaMemsetAsync(acc1.p, 0, acc1.bytes, st1.s), "zero acc1");
    ck(cudaStreamSynchronize(st0.s), "pre-capture sync st0");
    ck(cudaStreamSynchronize(st1.s), "pre-capture sync st1");

    fl2::Config cfg{};
    cfg.mode = fl2::WarmMode::Sector32;
    cfg.budget_mib = 28;
    const fl2::MatrixSpec ms{d_w.p, fl2::kTypeQ8Planes, 2048, 12288};
    fl2::PlanInputs pin{fl2::TargetSite::NextLayerFront, 8, nullptr, 0, &ms, 1, nullptr, 0};
    fl2::WarmPlan plan{};
    require(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::None && plan.valid(),
            "build plan for 40L graph test");

    // Capture a 40-layer monotonic-sequence CUDA Graph on st0 (with 1 empty seq==0 layer).
    CudaGraphHandle graph;
    CudaGraphExecHandle exec;
    ck(cudaStreamBeginCapture(st0.s, cudaStreamCaptureModeThreadLocal), "begin capture");
    try {
        for (int il = 0; il < kLayers; ++il) {
            if (il == kEmptyLayer) {
                clear_seq_test_kernel<<<1, 32, 0, st0.s>>>(seq0.as<std::uint32_t>());
                ck_launch("capture clear_seq");
            } else {
                ring_publish_next_kernel<<<1, 32, 0, st0.s>>>(bell0.dev<poly::ExpertBell>(),
                                                              seq0.as<std::uint32_t>());
                ck_launch("capture ring_publish_next");
            }
            const bool ok = poly::front_l2_warm_bell_add(
                bell0.dev<poly::ExpertBell>(), seq0.as<std::uint32_t>(), hy0.dev<float>(),
                acc0.as<float>(), kElems, plan, dev0.as<std::uint32_t>(), 0, 16, true, st0.s);
            require(ok, "capture front_l2_warm_bell_add returned false");
            ck_launch("capture front_l2_warm_bell_add");
        }
    } catch (...) {
        cudaGraph_t discarded = nullptr;
        (void) cudaStreamEndCapture(st0.s, &discarded);
        if (discarded != nullptr) (void) cudaGraphDestroy(discarded);
        throw;
    }
    ck(cudaStreamEndCapture(st0.s, &graph.g), "end capture");
    instantiate_graph(&exec.ex, graph.g);

    require(poly::front_l2_warm_reset_counters(), "reset counters before 40L graph test");

    auto* bell0_h = bell0.as<poly::ExpertBell>();
    auto* bell1_h = bell1.as<poly::ExpertBell>();
    auto* hy0_h = hy0.as<float>();
    auto* hy1_h = hy1.as<float>();

    std::uint32_t seen0 = 0u;
    std::uint32_t seen1 = 0u;
    std::vector<float> out0(kElems);
    std::vector<float> out1(kElems);

    for (int rep = 0; rep < kReplays; ++rep) {
        ck(cudaMemsetAsync(acc0.p, 0, acc0.bytes, st0.s), "zero acc0 rep");
        ck(cudaMemsetAsync(acc1.p, 0, acc1.bytes, st1.s), "zero acc1 rep");
        ck(cudaStreamSynchronize(st0.s), "sync st0 pre-rep");
        ck(cudaStreamSynchronize(st1.s), "sync st1 pre-rep");

        require(host_load_volatile(&bell0_h->ring) == seen0, "bell0 stale ring before replay");
        require(host_load_volatile(&bell1_h->ring) == seen1, "bell1 stale ring before replay");
        host_store_volatile(&bell0_h->abort, 0u);
        host_store_volatile(&bell1_h->abort, 0u);
        std::atomic_thread_fence(std::memory_order_seq_cst);

        std::vector<float> vals0;
        std::vector<float> vals1;
        vals0.reserve(kLayers - 1);
        vals1.reserve(kSt1RingsPerReplay);

        {
            StreamAbortGuard guard0(st0.s, bell0_h);
            StreamAbortGuard guard1(st1.s, bell1_h);

            ScopedBellResponder resp0(
                bell0_h, seen0, kLayers - 1, /*check_monotonic=*/true, kPerRingTimeout,
                [&](std::uint32_t r, int, bool& send_abort, const std::atomic<bool>& stop_flag) {
                    send_abort = false;
                    const float val = static_cast<float>(r) * 0.1f + 0.03125f;
                    vals0.push_back(val);
                    const auto t0 = SteadyClock::now();
                    for (int i = 0; i < kElems; ++i) hy0_h[i] = val;
                    while (!stop_flag.load(std::memory_order_acquire) &&
                           std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - t0)
                                   .count() < 60) {
                        std::this_thread::yield();
                    }
                });

            ScopedBellResponder resp1(
                bell1_h, seen1, kSt1RingsPerReplay, /*check_monotonic=*/true, kPerRingTimeout,
                [&](std::uint32_t r, int, bool& send_abort, const std::atomic<bool>& stop_flag) {
                    send_abort = false;
                    const float val = static_cast<float>(r) * 0.15f + 0.0625f;
                    vals1.push_back(val);
                    const auto t0 = SteadyClock::now();
                    for (int i = 0; i < kElems; ++i) hy1_h[i] = val;
                    while (!stop_flag.load(std::memory_order_acquire) &&
                           std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - t0)
                                   .count() < 40) {
                        std::this_thread::yield();
                    }
                });

            ck(cudaGraphLaunch(exec.ex, st0.s), "launch 40L graph");
            ck_query_flush(st0.s, "flush st0 graph");

            for (int k = 0; k < kSt1RingsPerReplay; ++k) {
                ring_publish_next_kernel<<<1, 32, 0, st1.s>>>(bell1.dev<poly::ExpertBell>(),
                                                              seq1.as<std::uint32_t>());
                ck_launch("st1 ring_publish_next");
                const bool ok = poly::front_l2_warm_bell_add(
                    bell1.dev<poly::ExpertBell>(), seq1.as<std::uint32_t>(), hy1.dev<float>(),
                    acc1.as<float>(), kElems, plan, dev1.as<std::uint32_t>(), 1, 8, true, st1.s);
                require(ok, "st1 front_l2_warm_bell_add returned false");
                ck_launch("st1 front_l2_warm_bell_add");
            }
            ck_query_flush(st1.s, "flush st1 concurrent");

            ck(cudaStreamSynchronize(st0.s), "sync st0 rep");
            ck(cudaStreamSynchronize(st1.s), "sync st1 rep");

            resp0.stop_and_join();
            resp1.stop_and_join();
            guard1.disarm();
            guard0.disarm();

            resp0.verify_ok("40L-graph st0");
            resp1.verify_ok("concurrent st1");
            seen0 = resp0.last_seen();
            seen1 = resp1.last_seen();
        }

        ck(cudaMemcpyAsync(out0.data(), acc0.p, acc0.bytes, cudaMemcpyDeviceToHost, st0.s), "d2h out0");
        ck(cudaMemcpyAsync(out1.data(), acc1.p, acc1.bytes, cudaMemcpyDeviceToHost, st1.s), "d2h out1");
        ck(cudaStreamSynchronize(st0.s), "sync d2h out0");
        ck(cudaStreamSynchronize(st1.s), "sync d2h out1");

        float expected0 = 0.0f;
        for (float v : vals0) expected0 = expected0 + v;
        float expected1 = 0.0f;
        for (float v : vals1) expected1 = expected1 + v;

        const std::vector<float> exp_vec0(kElems, expected0);
        const std::vector<float> exp_vec1(kElems, expected1);
        check_bit_equal_vec(exp_vec0, out0, "40L graph st0 merge");
        check_bit_equal_vec(exp_vec1, out1, "concurrent st1 merge");
    }

    fl2::DeviceCounters dc{};
    require(poly::front_l2_warm_read_counters(dc), "read counters after 40L graph");
    const std::uint64_t expected_execs =
        static_cast<std::uint64_t>(kReplays) * static_cast<std::uint64_t>((kLayers - 1) + kSt1RingsPerReplay);
    const std::uint64_t expected_dual =
        static_cast<std::uint64_t>(kReplays) * static_cast<std::uint64_t>(kSt1RingsPerReplay);
    const std::uint64_t expected_empty = static_cast<std::uint64_t>(kReplays);
    const std::uint64_t expected_merged = expected_execs * static_cast<std::uint64_t>(kElems) * sizeof(float);

    if (dc.execs != expected_execs || dc.dual_execs != expected_dual || dc.empty_skips != expected_empty ||
        dc.aborts != 0ull || dc.warmed_bytes == 0ull || dc.merged_bytes != expected_merged) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "40L graph counters mismatch: execs=%llu/%llu dual=%llu/%llu empty=%llu/%llu "
                      "aborts=%llu/0 warmed=%llu merged=%llu/%llu",
                      static_cast<unsigned long long>(dc.execs),
                      static_cast<unsigned long long>(expected_execs),
                      static_cast<unsigned long long>(dc.dual_execs),
                      static_cast<unsigned long long>(expected_dual),
                      static_cast<unsigned long long>(dc.empty_skips),
                      static_cast<unsigned long long>(expected_empty),
                      static_cast<unsigned long long>(dc.aborts),
                      static_cast<unsigned long long>(dc.warmed_bytes),
                      static_cast<unsigned long long>(dc.merged_bytes),
                      static_cast<unsigned long long>(expected_merged));
        throw std::runtime_error(msg);
    }

    std::printf("[PASS] Test 4: 40-layer monotonic CUDA Graph (3x replay, 117 rings + 3 empty) & "
                "2-stream isolation (warmed_bytes=%llu, early_exits=%llu)\n",
                static_cast<unsigned long long>(dc.warmed_bytes),
                static_cast<unsigned long long>(dc.early_exits));
}

// ---------------------------------------------------------------------------
// Test 5: Isolated RTX 4070 L2 Warmth Microbenchmark with strict output parity
// ---------------------------------------------------------------------------

void run_l2_warm_microbench() {
    std::printf("\n=== Test 5: Isolated RTX 4070 L2 Warmth Microbenchmark "
                "(GDN wqkv_gate 26.74MB + beta_alpha 0.14MB) ===\n");
    const std::string q8p_env = read_env_copy("MOE_TURBO_Q8_PROJECTION");
    std::printf("Consumer kernel: prefill_q8::mmvq_multi (MOE_TURBO_Q8_PROJECTION=%s)\n",
                q8p_env == "1" ? "1 (q8p_multi_tc_reg)" : "0 (q8p_multi_tc default)");

    CudaStream st;
    CudaEvent ev0(cudaEventDefault);
    CudaEvent ev1(cudaEventDefault);

    constexpr int kNIn = 2048;
    constexpr int kNOut0 = 12288;
    constexpr int kNOut1 = 64;
    constexpr int kCols = 8;
    constexpr int kBellElems = kCols * 2048;
    constexpr std::size_t kThrashBytes = 64u * 1024u * 1024u;

    const std::size_t w0_bytes = q8::q8_planes_bytes(kNOut0, kNIn);
    const std::size_t w1_bytes = q8::q8_planes_bytes(kNOut1, kNIn);
    const std::size_t y0_elems =
        static_cast<std::size_t>(kCols) * static_cast<std::size_t>(kNOut0) +
        2u * static_cast<std::size_t>(kOutMarginFloats);
    const std::size_t y1_elems =
        static_cast<std::size_t>(kCols) * static_cast<std::size_t>(kNOut1) +
        2u * static_cast<std::size_t>(kOutMarginFloats);

    std::mt19937 rng(0x20261226u);
    std::vector<std::uint8_t> h_w0;
    std::vector<std::uint8_t> h_w1;
    std::vector<std::uint8_t> h_xq;
    fill_q8_planes_host(h_w0, kNIn, kNOut0, rng);
    fill_q8_planes_host(h_w1, kNIn, kNOut1, rng);
    fill_xq_q8_1_host(h_xq, kNIn, kCols, rng);
    require(h_w0.size() == w0_bytes && h_w1.size() == w1_bytes, "q8_planes host byte size mismatch");

    std::vector<float> h_acc_init(kBellElems);
    for (int i = 0; i < kBellElems; ++i) {
        h_acc_init[static_cast<std::size_t>(i)] = static_cast<float>((i % 23) - 11) * 0.125f;
    }

    DevBuf d_w0(w0_bytes);
    DevBuf d_w1(w1_bytes);
    DevBuf d_xq(h_xq.size());
    DevBuf d_y0(y0_elems * sizeof(float));
    DevBuf d_y1(y1_elems * sizeof(float));
    DevBuf d_acc(static_cast<std::size_t>(kBellElems) * sizeof(float));
    DevBuf d_t0(kThrashBytes);
    DevBuf d_t1(kThrashBytes);
    DevBuf d_seq(4u * sizeof(std::uint32_t));
    DevBuf d_dev(fl2::kDeviceStateWords * sizeof(std::uint32_t));
    HostMappedBuf h_bell(sizeof(poly::ExpertBell));
    HostMappedBuf h_hy(static_cast<std::size_t>(kBellElems) * sizeof(float));

    std::memset(h_bell.p, 0, sizeof(poly::ExpertBell));
    std::memset(h_hy.p, 0, h_hy.bytes);

    // Explicit non-blocking stream initialization + full synchronization before warmup/benchmark.
    ck(cudaMemcpyAsync(d_w0.p, h_w0.data(), w0_bytes, cudaMemcpyHostToDevice, st.s), "upload w0");
    ck(cudaMemcpyAsync(d_w1.p, h_w1.data(), w1_bytes, cudaMemcpyHostToDevice, st.s), "upload w1");
    ck(cudaMemcpyAsync(d_xq.p, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice, st.s), "upload xq");
    ck(cudaMemsetAsync(d_y0.p, 0x5A, d_y0.bytes, st.s), "poison y0");
    ck(cudaMemsetAsync(d_y1.p, 0x5A, d_y1.bytes, st.s), "poison y1");
    ck(cudaMemcpyAsync(d_acc.p, h_acc_init.data(), d_acc.bytes, cudaMemcpyHostToDevice, st.s), "init acc");
    ck(cudaMemsetAsync(d_t0.p, 0x22, kThrashBytes, st.s), "init t0");
    ck(cudaMemsetAsync(d_t1.p, 0x00, kThrashBytes, st.s), "init t1");
    ck(cudaMemsetAsync(d_seq.p, 0, d_seq.bytes, st.s), "zero seq");
    ck(cudaMemsetAsync(d_dev.p, 0, d_dev.bytes, st.s), "zero dev");
    ck(cudaStreamSynchronize(st.s), "sync bench init");

    const q8::DecodeMat dm[2] = {
        {d_w0.p, d_y0.as<float>() + kOutMarginFloats, kNOut0, 1.0f},
        {d_w1.p, d_y1.as<float>() + kOutMarginFloats, kNOut1, 1.0f},
    };
    const fl2::MatrixSpec fl2_mats[2] = {
        {d_w0.p, fl2::kTypeQ8Planes, kNIn, kNOut0},
        {d_w1.p, fl2::kTypeQ8Planes, kNIn, kNOut1},
    };
    const vq::MatrixMeta vq_mats[2] = {
        {d_w0.p, vq::kQ8PlanesType, kNIn, kNOut0},
        {d_w1.p, vq::kQ8PlanesType, kNIn, kNOut1},
    };
    vq::PrefetchDesc vq_desc{};
    require(vq::build_prefetch_desc(vq_mats, 2, kCols, 24 * 1024 * 1024, vq::Site::Attn, vq_desc) ==
                    vq::Bypass::None &&
                vq_desc.valid(),
            "build verify_q8 PrefetchDesc for bench");

    // Pre-warm mmvq_multi and capture authoritative reference y0/y1 (with poisoned guard margins).
    q8::warm_mmvq();
    q8::mmvq_multi(dm, 2, d_xq.p, kNIn, kCols, st.s);
    ck_launch("mmvq_multi warmup");
    ck(cudaStreamSynchronize(st.s), "warmup sync");

    std::vector<float> ref_y0(y0_elems);
    std::vector<float> ref_y1(y1_elems);
    ck(cudaMemcpyAsync(ref_y0.data(), d_y0.p, d_y0.bytes, cudaMemcpyDeviceToHost, st.s), "ref y0 d2h");
    ck(cudaMemcpyAsync(ref_y1.data(), d_y1.p, d_y1.bytes, cudaMemcpyDeviceToHost, st.s), "ref y1 d2h");
    ck(cudaStreamSynchronize(st.s), "sync ref y");

    struct BenchCase {
        const char* label;
        int kind;  // 0 = cold baseline, 1 = verify_q8 grid=8, 2 = front_l2_warm
        fl2::WarmMode mode;
        int grid;
        int budget_mib;
    };
    const BenchCase cases[] = {
        {"cold_baseline (no warm)", 0, fl2::WarmMode::Off, 1, 0},
        {"verify_q8 prefetch g=8 24M", 1, fl2::WarmMode::Off, 8, 24},
        {"front_l2 prefetch g=16 28M", 2, fl2::WarmMode::Prefetch, 16, 28},
        {"front_l2 sector32 g=16 28M", 2, fl2::WarmMode::Sector32QkvOnly, 16, 28},
        {"front_l2 sector32 g=24 28M", 2, fl2::WarmMode::Sector32QkvOnly, 24, 28},
        {"front_l2 sector32 g=32 28M", 2, fl2::WarmMode::Sector32QkvOnly, 32, 28},
        {"front_l2 bind128  g=16 28M", 2, fl2::WarmMode::Bind128, 16, 28},
        {"front_l2 bind256  g=16 28M", 2, fl2::WarmMode::Bind256, 16, 28},
        {"front_l2 full16   g=16 28M", 2, fl2::WarmMode::Full16, 16, 28},
    };

    auto* bell_host = h_bell.as<poly::ExpertBell>();
    auto* bell_dev = h_bell.dev<poly::ExpertBell>();
    auto* hy_host = h_hy.as<float>();
    auto* hy_dev = h_hy.dev<float>();
    auto* seq_dev = d_seq.as<std::uint32_t>();
    auto* dev_d = d_dev.as<std::uint32_t>();

    std::uint32_t seen_ring = 0u;
    std::vector<float> got_y0(y0_elems);
    std::vector<float> got_y1(y1_elems);
    std::vector<float> got_acc(kBellElems);
    std::vector<float> exp_acc(kBellElems);

    for (int wait_us : {80, 150, 220}) {
        std::printf("\n--- Simulated CPU bell wait = %d us (cols = %d, 15 trials, median QKV kernel us) ---\n",
                    wait_us, kCols);
        double cold_med = 0.0;

        for (const BenchCase& bc : cases) {
            fl2::WarmPlan plan{};
            if (bc.kind == 2) {
                fl2::Config cfg{};
                cfg.mode = bc.mode;
                cfg.budget_mib = bc.budget_mib;
                fl2::PlanInputs pin{fl2::TargetSite::NextLayerFront, kCols, nullptr, 0, fl2_mats, 2, nullptr, 0};
                require(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::None && plan.valid(),
                        std::string("build_warm_plan failed for bench case ") + bc.label);
            }

            constexpr int kTrials = 15;
            std::vector<double> samples;
            samples.reserve(kTrials);
            const float case_hy_fill = static_cast<float>((seen_ring & 15u) + 1u) * 0.0625f;
            const std::vector<float> case_hy_ref(kBellElems, case_hy_fill);
            exp_acc = h_acc_init;

            for (int tr = 0; tr < kTrials; ++tr) {
                const bool is_first = (tr == 0);
                const bool is_last = (tr == kTrials - 1);
                const bool verify_y = is_first || is_last;

                // 1. Flush 32 MiB L2 and reset per-trial output buffers on `st`, then sync BEFORE responder starts.
                l2_thrash_kernel<<<256, 256, 0, st.s>>>(d_t0.as<const uint4>(), d_t1.as<uint4>(),
                                                        kThrashBytes / sizeof(uint4));
                ck_launch("l2_thrash_kernel");
                if (verify_y) {
                    ck(cudaMemsetAsync(d_y0.p, 0x5A, d_y0.bytes, st.s), "poison y0 trial");
                    ck(cudaMemsetAsync(d_y1.p, 0x5A, d_y1.bytes, st.s), "poison y1 trial");
                }
                if (is_first) {
                    ck(cudaMemcpyAsync(d_acc.p, h_acc_init.data(), d_acc.bytes, cudaMemcpyHostToDevice, st.s),
                       "reset acc trial");
                }
                ck(cudaStreamSynchronize(st.s), "trial pre-sync");

                require(host_load_volatile(&bell_host->ring) == seen_ring,
                        "bench bell stale ring before trial");
                host_store_volatile(&bell_host->abort, 0u);
                std::atomic_thread_fence(std::memory_order_seq_cst);

                {
                    StreamAbortGuard guard(st.s, bell_host);
                    ScopedBellResponder resp(
                        bell_host, seen_ring, /*expected_rings=*/1, /*check_monotonic=*/true, kPerRingTimeout,
                        [&](std::uint32_t, int, bool& send_abort, const std::atomic<bool>& stop_flag) {
                            send_abort = false;
                            const auto t0 = SteadyClock::now();
                            if (is_first) {
                                for (int i = 0; i < kBellElems; ++i) hy_host[i] = case_hy_fill;
                            }
                            while (!stop_flag.load(std::memory_order_acquire) &&
                                   std::chrono::duration_cast<std::chrono::microseconds>(
                                       SteadyClock::now() - t0)
                                           .count() < wait_us) {
                            }
                        });

                    // 2. Ring doorbell + wait/warm kernel (all bool returns actively checked!).
                    ring_publish_next_kernel<<<1, 32, 0, st.s>>>(bell_dev, seq_dev);
                    ck_launch("bench ring_publish_next");

                    if (bc.kind == 0) {
                        poly::bell_add(bell_dev, seq_dev, hy_dev, d_acc.as<float>(), kBellElems, st.s);
                        ck_launch("bench bell_add");
                    } else if (bc.kind == 1) {
                        const bool ok = poly::verify_q8_bell_add(bell_dev, seq_dev, hy_dev, d_acc.as<float>(),
                                                                 kBellElems, vq_desc, st.s, bc.grid, 128u);
                        require(ok, "bench verify_q8_bell_add returned false");
                        ck_launch("bench verify_q8_bell_add");
                    } else {
                        const bool ok = poly::front_l2_warm_bell_add(
                            bell_dev, seq_dev, hy_dev, d_acc.as<float>(), kBellElems, plan, dev_d, 0,
                            bc.grid, /*trace=*/false, st.s);
                        require(ok, std::string("bench front_l2_warm_bell_add returned false for ") + bc.label);
                        ck_launch("bench front_l2_warm_bell_add");
                    }

                    // 3. Time the immediately following real QKV projection.
                    ck(cudaEventRecord(ev0.e, st.s), "ev0");
                    q8::mmvq_multi(dm, 2, d_xq.p, kNIn, kCols, st.s);
                    ck_launch("bench mmvq_multi");
                    ck(cudaEventRecord(ev1.e, st.s), "ev1");
                    ck_query_flush(st.s, "bench WDDM flush");
                    ck(cudaStreamSynchronize(st.s), "trial sync");

                    resp.stop_and_join();
                    guard.disarm();
                    resp.verify_ok(bc.label);
                    seen_ring = resp.last_seen();
                }

                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, ev0.e, ev1.e), "cudaEventElapsedTime");
                require(ms > 0.0f, std::string("non-positive elapsed time for ") + bc.label);
                samples.push_back(static_cast<double>(ms) * 1000.0);

                // Track exact sequential FP32 bell_add accumulation across all 15 trials.
                ref::bell_add_scalar_ref(seen_ring, case_hy_ref.data(), exp_acc.data(), kBellElems);

                // Verify 0-ULP bit-exactness of BOTH projection outputs (with margins) and cumulative acc!
                if (verify_y) {
                    ck(cudaMemcpyAsync(got_y0.data(), d_y0.p, d_y0.bytes, cudaMemcpyDeviceToHost, st.s), "d2h y0");
                    ck(cudaMemcpyAsync(got_y1.data(), d_y1.p, d_y1.bytes, cudaMemcpyDeviceToHost, st.s), "d2h y1");
                    ck(cudaMemcpyAsync(got_acc.data(), d_acc.p, d_acc.bytes, cudaMemcpyDeviceToHost, st.s),
                       "d2h acc");
                    ck(cudaStreamSynchronize(st.s), "sync bench parity d2h");

                    check_bit_equal_vec(ref_y0, got_y0, bc.label);
                    check_bit_equal_vec(ref_y1, got_y1, bc.label);
                    check_bit_equal_vec(exp_acc, got_acc, bc.label);
                }
            }

            std::sort(samples.begin(), samples.end());
            const double med = samples[samples.size() / 2];
            if (bc.kind == 0) cold_med = med;
            const double eff_gb_s = (static_cast<double>(w0_bytes + w1_bytes) / 1e9) / (med / 1e6);
            const double ratio = (cold_med > 0.0 && med > 0.0) ? (cold_med / med) : 0.0;
            std::printf("  %-28s | median=%7.2f us | eff_BW=%6.1f GB/s | delta_vs_cold=%+7.2f us (%5.2fx) [0-ULP OK]\n",
                        bc.label, med, eff_gb_s, med - cold_med, ratio);
        }
    }
}

}  // namespace

int main(int argc, char** argv) try {
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) {
            run_bench = false;
        } else {
            std::fprintf(stderr, "usage: %s [--no-bench]\n", argv[0]);
            return 2;
        }
    }

    int dev_count = 0;
    const cudaError_t cnt_err = cudaGetDeviceCount(&dev_count);
    if (cnt_err != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "front_l2_warm_cuda_check: no CUDA device available (skip)\n");
        return 77;
    }

    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    if (prop.major < 8) {
        std::fprintf(stderr, "front_l2_warm_cuda_check: requires sm_80+, got sm_%d%d (skip)\n",
                     prop.major, prop.minor);
        return 77;
    }
    std::printf("front_l2_warm_cuda_check: GPU=%s sm_%d%d SMs=%d L2=%.1f MiB\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    // Test 0: Counter reset & zero verification prior to all tests.
    require(poly::front_l2_warm_reset_counters(), "Test 0: front_l2_warm_reset_counters");
    fl2::DeviceCounters init_dc{};
    require(poly::front_l2_warm_read_counters(init_dc), "Test 0: front_l2_warm_read_counters");
    require(counters_equal(init_dc, fl2::DeviceCounters{}), "Test 0: counters non-zero after reset");
    std::printf("[PASS] Test 0: device capability & counter reset check\n");

    test_invalid_argument_rejection();
    test_0ulp_parity_and_counters();
    test_live_delayed_ack_and_abort();
    test_40layer_graph_and_multi_stream();
    fl2::DeviceCounters bench_dc_before{};
    require(poly::front_l2_warm_read_counters(bench_dc_before), "read counters before bench");
    if (run_bench) {
        run_l2_warm_microbench();
        fl2::DeviceCounters bench_dc_after{};
        require(poly::front_l2_warm_read_counters(bench_dc_after), "read counters after bench");
        require(counters_equal(bench_dc_before, bench_dc_after),
                "trace=false microbenchmark modified DeviceCounters");
        std::printf("[PASS] Test 5: L2 microbenchmark 0-ULP parity & trace=false counter invariance\n");
    }

    std::printf("\n[PASS] front_l2_warm_cuda_check complete (ALL CHECKS PASSED)\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "\n[FAIL] front_l2_warm_cuda_check: %s\n", e.what());
    return 1;
} catch (...) {
    std::fprintf(stderr, "\n[FAIL] front_l2_warm_cuda_check: unknown exception\n");
    return 1;
}
