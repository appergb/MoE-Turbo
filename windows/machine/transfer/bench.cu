// Compact CUDA 12.8 Runtime transfer calibration microbenchmark for Windows MSVC.
// Measures PCIe pinned H2D, CPU pageable H2D (end-to-end), VRAM D2D (with L2
// cache bypass verification), and conditional mapped host memory UVA reads at
// both 2 MiB chunk latency and sustained payload sizes. Verifies transferred
// byte correctness and emits machine-readable versioned JSON on stdout.

#include "core.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace moe_turbo::transfer;

constexpr int kExitOk = 0;
constexpr int kExitRuntimeError = 1;
constexpr int kExitUsageError = 2;
constexpr int kExitCudaUnavailable = 3;

constexpr unsigned int kBlockThreads = 256u;

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Config {
    int device = 0;
    int warmup = 3;
    int samples = 20;
    std::uint64_t chunk_mib = 2;
    std::uint64_t h2d_mib = 32;
    std::uint64_t vram_budget_mib = 0;  // 0 = low-footprint auto
    std::uint64_t pinned_budget_mib = 32;
    bool skip_uva = false;
};

void print_usage() {
    std::fprintf(stderr,
                 "usage: machine_transfer [options]\n"
                 "  --device N             CUDA device index (default 0)\n"
                 "  --warmup N             warmup iterations per path (1..32, default 3)\n"
                 "  --samples N            measured iterations per path (3..200, default 20)\n"
                 "  --chunk-mib N          latency chunk size in MiB (1..16, default 2)\n"
                 "  --h2d-mib N            sustained H2D/UVA size in MiB (2..128, default 32)\n"
                 "  --vram-budget-mib N    explicit VRAM cap in MiB (0=auto, or 8..1024)\n"
                 "  --pinned-budget-mib N  pinned/mapped host RAM cap in MiB (4..128, default 32)\n"
                 "  --skip-uva             skip mapped host UVA read benchmark\n"
                 "  --help                 show this message\n");
}

std::uint64_t parse_u64(const std::string& text, const char* option) {
    if (text.empty() || text[0] == '-') {
        throw UsageError(std::string(option) + ": expected non-negative integer");
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text.c_str(), &end, 10);
    if (errno != 0 || end == text.c_str() || *end != '\0') {
        throw UsageError(std::string(option) + ": invalid integer '" + text + "'");
    }
    return static_cast<std::uint64_t>(value);
}

void parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) throw UsageError(arg + " requires a value");
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage();
            std::exit(kExitOk);
        } else if (arg == "--device") {
            cfg.device = static_cast<int>(parse_u64(next_val(), "--device"));
        } else if (arg == "--warmup") {
            cfg.warmup = static_cast<int>(parse_u64(next_val(), "--warmup"));
        } else if (arg == "--samples") {
            cfg.samples = static_cast<int>(parse_u64(next_val(), "--samples"));
        } else if (arg == "--chunk-mib") {
            cfg.chunk_mib = parse_u64(next_val(), "--chunk-mib");
        } else if (arg == "--h2d-mib") {
            cfg.h2d_mib = parse_u64(next_val(), "--h2d-mib");
        } else if (arg == "--vram-budget-mib") {
            cfg.vram_budget_mib = parse_u64(next_val(), "--vram-budget-mib");
        } else if (arg == "--pinned-budget-mib") {
            cfg.pinned_budget_mib = parse_u64(next_val(), "--pinned-budget-mib");
        } else if (arg == "--skip-uva") {
            cfg.skip_uva = true;
        } else {
            throw UsageError("unknown option '" + arg + "'");
        }
    }
    if (cfg.warmup < 1 || cfg.warmup > 32) {
        throw UsageError("--warmup must be in 1..32");
    }
    if (cfg.samples < 3 || cfg.samples > 200) {
        throw UsageError("--samples must be in 3..200");
    }
    if (cfg.chunk_mib < 1 || cfg.chunk_mib > 16) {
        throw UsageError("--chunk-mib must be in 1..16");
    }
    if (cfg.h2d_mib < cfg.chunk_mib || cfg.h2d_mib > 128) {
        throw UsageError("--h2d-mib must be in chunk-mib..128");
    }
    if (cfg.vram_budget_mib != 0 && (cfg.vram_budget_mib < 8 || cfg.vram_budget_mib > 1024)) {
        throw UsageError("--vram-budget-mib must be 0 (auto) or in 8..1024");
    }
    if (cfg.pinned_budget_mib < 4 || cfg.pinned_budget_mib > 128) {
        throw UsageError("--pinned-budget-mib must be in 4..128");
    }
}

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double elapsed_us(Clock::time_point t0, Clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

void cuda_check(cudaError_t err, const char* context) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(context) + ": " + cudaGetErrorName(err) + " (" +
                                 cudaGetErrorString(err) + ")");
    }
}

struct BudgetTracker {
    std::uint64_t vram_budget = 0;
    std::uint64_t pinned_budget = 0;
    std::uint64_t pageable_budget = 0;

    std::uint64_t current_vram = 0;
    std::uint64_t peak_vram = 0;
    std::uint64_t current_pinned = 0;
    std::uint64_t peak_pinned = 0;
    std::uint64_t current_pageable = 0;
    std::uint64_t peak_pageable = 0;

    void reserve_vram(std::uint64_t bytes) {
        if (bytes > vram_budget || current_vram > vram_budget - bytes) {
            throw std::runtime_error("VRAM allocation exceeds configured low budget");
        }
        current_vram += bytes;
        if (current_vram > peak_vram) peak_vram = current_vram;
    }
    void release_vram(std::uint64_t bytes) noexcept {
        current_vram = current_vram >= bytes ? current_vram - bytes : 0;
    }

    void reserve_pinned(std::uint64_t bytes) {
        if (bytes > pinned_budget || current_pinned > pinned_budget - bytes) {
            throw std::runtime_error("Pinned host allocation exceeds configured low budget");
        }
        current_pinned += bytes;
        if (current_pinned > peak_pinned) peak_pinned = current_pinned;
    }
    void release_pinned(std::uint64_t bytes) noexcept {
        current_pinned = current_pinned >= bytes ? current_pinned - bytes : 0;
    }

    void reserve_pageable(std::uint64_t bytes) {
        if (bytes > pageable_budget || current_pageable > pageable_budget - bytes) {
            throw std::runtime_error("Pageable host allocation exceeds configured budget");
        }
        current_pageable += bytes;
        if (current_pageable > peak_pageable) peak_pageable = current_pageable;
    }
    void release_pageable(std::uint64_t bytes) noexcept {
        current_pageable = current_pageable >= bytes ? current_pageable - bytes : 0;
    }
};

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(BudgetTracker& tracker, std::uint64_t bytes)
        : tracker_(&tracker), bytes_(bytes) {
        if (bytes_ == 0) return;
        tracker_->reserve_vram(bytes_);
        const cudaError_t err = cudaMalloc(&ptr_, static_cast<std::size_t>(bytes_));
        if (err != cudaSuccess) {
            tracker_->release_vram(bytes_);
            ptr_ = nullptr;
            bytes_ = 0;
            cuda_check(err, "cudaMalloc");
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { reset(); }

    void reset() noexcept {
        if (ptr_) {
            (void)cudaFree(ptr_);
            ptr_ = nullptr;
        }
        if (tracker_ && bytes_ > 0) {
            tracker_->release_vram(bytes_);
        }
        bytes_ = 0;
    }

    void* get() const noexcept { return ptr_; }
    std::uint8_t* bytes_ptr() const noexcept { return static_cast<std::uint8_t*>(ptr_); }
    std::uint64_t size() const noexcept { return bytes_; }

private:
    BudgetTracker* tracker_ = nullptr;
    void* ptr_ = nullptr;
    std::uint64_t bytes_ = 0;
};

class PinnedBuffer {
public:
    PinnedBuffer() = default;
    PinnedBuffer(BudgetTracker& tracker, std::uint64_t bytes, unsigned int flags)
        : tracker_(&tracker), bytes_(bytes) {
        if (bytes_ == 0) return;
        tracker_->reserve_pinned(bytes_);
        const cudaError_t err = cudaHostAlloc(&ptr_, static_cast<std::size_t>(bytes_), flags);
        if (err != cudaSuccess) {
            tracker_->release_pinned(bytes_);
            ptr_ = nullptr;
            bytes_ = 0;
            cuda_check(err, "cudaHostAlloc");
        }
    }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    ~PinnedBuffer() { reset(); }

    void reset() noexcept {
        if (ptr_) {
            (void)cudaFreeHost(ptr_);
            ptr_ = nullptr;
        }
        if (tracker_ && bytes_ > 0) {
            tracker_->release_pinned(bytes_);
        }
        bytes_ = 0;
    }

    void* get() const noexcept { return ptr_; }
    std::uint8_t* bytes_ptr() const noexcept { return static_cast<std::uint8_t*>(ptr_); }
    std::uint64_t* words_ptr() const noexcept { return static_cast<std::uint64_t*>(ptr_); }
    std::uint64_t size() const noexcept { return bytes_; }

private:
    BudgetTracker* tracker_ = nullptr;
    void* ptr_ = nullptr;
    std::uint64_t bytes_ = 0;
};

class PageableBuffer {
public:
    PageableBuffer() = default;
    PageableBuffer(BudgetTracker& tracker, std::uint64_t bytes)
        : tracker_(&tracker), bytes_(bytes) {
        if (bytes_ == 0) return;
        tracker_->reserve_pageable(bytes_);
        try {
            words_.resize(static_cast<std::size_t>(bytes_ / sizeof(std::uint64_t)));
        } catch (...) {
            tracker_->release_pageable(bytes_);
            bytes_ = 0;
            throw;
        }
    }
    PageableBuffer(const PageableBuffer&) = delete;
    PageableBuffer& operator=(const PageableBuffer&) = delete;
    ~PageableBuffer() { reset(); }

    void reset() noexcept {
        words_.clear();
        words_.shrink_to_fit();
        if (tracker_ && bytes_ > 0) {
            tracker_->release_pageable(bytes_);
        }
        bytes_ = 0;
    }

    std::uint64_t* words_ptr() noexcept { return words_.data(); }
    std::uint8_t* bytes_ptr() noexcept { return reinterpret_cast<std::uint8_t*>(words_.data()); }
    std::size_t word_count() const noexcept { return words_.size(); }
    std::uint64_t size() const noexcept { return bytes_; }

private:
    BudgetTracker* tracker_ = nullptr;
    std::vector<std::uint64_t> words_;
    std::uint64_t bytes_ = 0;
};

class CudaStream {
public:
    CudaStream() { cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags"); }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    ~CudaStream() {
        if (stream_) (void)cudaStreamDestroy(stream_);
    }
    cudaStream_t get() const noexcept { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

class CudaEvent {
public:
    CudaEvent() { cuda_check(cudaEventCreate(&event_), "cudaEventCreate"); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    ~CudaEvent() {
        if (event_) (void)cudaEventDestroy(event_);
    }
    cudaEvent_t get() const noexcept { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

__global__ void fill_pattern_kernel(std::uint64_t* dst, std::uint64_t seed,
                                    std::uint64_t n_words) {
    const std::uint64_t stride =
        static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
    for (std::uint64_t idx =
             static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
             static_cast<std::uint64_t>(threadIdx.x);
         idx < n_words; idx += stride) {
        dst[idx] = pattern_word(seed, idx);
    }
}

template <bool UseVolatileSystemRead>
__global__ void digest_u32x4_kernel(const uint4* src, std::uint64_t n_vec,
                                    std::uint64_t base_vec_idx, BufferDigest* block_partials) {
    __shared__ std::uint64_t s_sum[kBlockThreads];
    __shared__ std::uint64_t s_xsum[kBlockThreads];

    BufferDigest local;
    const std::uint64_t stride =
        static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
    for (std::uint64_t i =
             static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
             static_cast<std::uint64_t>(threadIdx.x);
         i < n_vec; i += stride) {
        const uint4 v = UseVolatileSystemRead ? __ldcv(src + i) : src[i];
        local.add_u32x4(base_vec_idx + i, v.x, v.y, v.z, v.w);
    }

    const unsigned int tid = threadIdx.x;
    s_sum[tid] = local.sum;
    s_xsum[tid] = local.xsum;
    __syncthreads();

    for (unsigned int half = kBlockThreads / 2u; half > 0u; half >>= 1u) {
        if (tid < half) {
            s_sum[tid] += s_sum[tid + half];
            s_xsum[tid] ^= s_xsum[tid + half];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        block_partials[blockIdx.x] = BufferDigest{s_sum[0], s_xsum[0]};
    }
}

unsigned int choose_grid_blocks(std::uint64_t n_vec, int sm_count) noexcept {
    const std::uint64_t needed = (n_vec + kBlockThreads - 1ull) / kBlockThreads;
    const std::uint64_t cap = static_cast<std::uint64_t>(
        std::clamp(sm_count > 0 ? sm_count * 8 : 64, 32, 512));
    return static_cast<unsigned int>((std::max)(1ull, (std::min)(needed, cap)));
}

BufferDigest reduce_partials_to_host(const DeviceBuffer& d_partials, unsigned int blocks,
                                     cudaStream_t stream) {
    std::vector<BufferDigest> host_partials(blocks);
    cuda_check(cudaMemcpyAsync(host_partials.data(), d_partials.get(),
                               blocks * sizeof(BufferDigest), cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync(partials)");
    cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(partials)");
    BufferDigest total;
    for (const auto& part : host_partials) total.combine(part);
    return total;
}

BufferDigest compute_device_digest(const void* d_src, std::uint64_t bytes,
                                   std::uint64_t base_word_idx, const DeviceBuffer& d_partials,
                                   int sm_count, cudaStream_t stream) {
    const std::uint64_t n_vec = bytes / sizeof(uint4);
    const unsigned int blocks = choose_grid_blocks(n_vec, sm_count);
    digest_u32x4_kernel<false><<<blocks, kBlockThreads, 0, stream>>>(
        static_cast<const uint4*>(d_src), n_vec, base_word_idx / 2ull,
        static_cast<BufferDigest*>(d_partials.get()));
    cuda_check(cudaGetLastError(), "digest_u32x4_kernel launch");
    return reduce_partials_to_host(d_partials, blocks, stream);
}

PathMeasurement make_skipped(const char* name, const char* family, const char* timing_source,
                             const char* cache_mode, std::uint64_t payload_bytes,
                             int bus_factor, const std::string& reason) {
    PathMeasurement m;
    m.name = name;
    m.family = family;
    m.status = "skipped";
    m.skip_reason = reason;
    m.timing_source = timing_source;
    m.cache_mode = cache_mode;
    m.payload_bytes = payload_bytes;
    m.bus_traffic_factor = bus_factor;
    m.effective_bytes = payload_bytes * static_cast<std::uint64_t>(bus_factor);
    m.working_set_bytes = 0;
    m.l2_bypass_verified = false;
    m.bytes_verified = false;
    return m;
}

void finalize_measurement(PathMeasurement& m, const std::vector<double>& cuda_us,
                          const std::vector<double>& wall_us, bool use_host_wall_primary) {
    m.cuda_event_us = summarize_latency(cuda_us);
    m.host_wall_us = summarize_latency(wall_us);
    m.latency_us = use_host_wall_primary ? m.host_wall_us : m.cuda_event_us;
    const double overhead = m.host_wall_us.p50_us - m.cuda_event_us.p50_us;
    m.host_overhead_p50_us = overhead > 0.0 ? overhead : 0.0;
    m.effective_bytes = m.payload_bytes * static_cast<std::uint64_t>(m.bus_traffic_factor);
    m.bandwidth_gb_s = bandwidth_gb_s(m.effective_bytes, m.latency_us.p50_us);
    m.bandwidth_p95_gb_s = bandwidth_gb_s(m.effective_bytes, m.latency_us.p95_us);
    m.payload_gb_s = bandwidth_gb_s(m.payload_bytes, m.latency_us.p50_us);
}

template <class Op>
void time_iterations(int count, cudaStream_t stream, cudaEvent_t ev_start, cudaEvent_t ev_stop,
                     Op&& op, std::vector<double>& cuda_us_out,
                     std::vector<double>& wall_us_out) {
    cuda_us_out.clear();
    wall_us_out.clear();
    cuda_us_out.reserve(static_cast<std::size_t>(count));
    wall_us_out.reserve(static_cast<std::size_t>(count));
    cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(pre-measure)");
    for (int i = 0; i < count; ++i) {
        const auto t0 = Clock::now();
        cuda_check(cudaEventRecord(ev_start, stream), "cudaEventRecord(start)");
        op(i);
        cuda_check(cudaEventRecord(ev_stop, stream), "cudaEventRecord(stop)");
        cuda_check(cudaEventSynchronize(ev_stop), "cudaEventSynchronize(stop)");
        const auto t1 = Clock::now();
        float ms = 0.0f;
        cuda_check(cudaEventElapsedTime(&ms, ev_start, ev_stop), "cudaEventElapsedTime");
        cuda_us_out.push_back(static_cast<double>(ms) * 1000.0);
        wall_us_out.push_back(elapsed_us(t0, t1));
    }
}

void verify_or_throw(const char* path_name, const BufferDigest& actual,
                     const BufferDigest& expected) {
    if (actual != expected) {
        throw std::runtime_error(std::string("byte verification failed on ") + path_name +
                                 ": expected=" + expected.to_hex() +
                                 " actual=" + actual.to_hex());
    }
}

int run_benchmark(const Config& cfg) {
    const auto wall_start = Clock::now();
    const auto setup_start = wall_start;

    int device_count = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&device_count);
    if (count_err == cudaErrorNoDevice || count_err == cudaErrorInsufficientDriver ||
        (count_err == cudaSuccess && device_count <= 0)) {
        std::fprintf(stderr, "machine_transfer: CUDA unavailable (%s, devices=%d)\n",
                     cudaGetErrorName(count_err), device_count);
        return kExitCudaUnavailable;
    }
    cuda_check(count_err, "cudaGetDeviceCount");

    if (cfg.device < 0 || cfg.device >= device_count) {
        throw UsageError("device index " + std::to_string(cfg.device) +
                         " out of range (found " + std::to_string(device_count) + ")");
    }

    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, cfg.device), "cudaGetDeviceProperties");
    cuda_check(cudaSetDevice(cfg.device), "cudaSetDevice");

    // Must be called before context creation for cudaHostAllocMapped / cudaHostGetDevicePointer.
    bool map_host_flag_ok = false;
    std::string map_host_flag_error;
    if (!cfg.skip_uva && prop.canMapHostMemory && prop.unifiedAddressing) {
        const cudaError_t flag_err = cudaSetDeviceFlags(cudaDeviceMapHost);
        if (flag_err == cudaSuccess) {
            map_host_flag_ok = true;
        } else if (flag_err == cudaErrorSetOnActiveProcess) {
            (void)cudaGetLastError();
            map_host_flag_ok = true;
        } else {
            (void)cudaGetLastError();
            map_host_flag_error = cudaGetErrorName(flag_err);
        }
    }

    // Initialize context cleanly and snapshot free VRAM before allocations.
    cuda_check(cudaFree(nullptr), "cudaFree(0) context init");
    std::size_t free_vram_before = 0;
    std::size_t total_vram = 0;
    cuda_check(cudaMemGetInfo(&free_vram_before, &total_vram), "cudaMemGetInfo(before)");

    int runtime_version = 0;
    int driver_version = 0;
    cuda_check(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
    cuda_check(cudaDriverGetVersion(&driver_version), "cudaDriverGetVersion");

    int mem_clock_khz = 0;
    if (cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, cfg.device) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        mem_clock_khz = 0;
    }

    char pci_bus_buf[64] = {};
    if (cudaDeviceGetPCIBusId(pci_bus_buf, static_cast<int>(sizeof(pci_bus_buf)), cfg.device) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        pci_bus_buf[0] = '\0';
    }

    CalibrationReport report;
    report.synthetic = false;
    report.device.index = cfg.device;
    report.device.name = prop.name;
    report.device.uuid =
        format_uuid(reinterpret_cast<const unsigned char*>(prop.uuid.bytes));
#if defined(_WIN32)
    report.device.driver_model = prop.tccDriver ? "tcc" : "wddm";
    if (!prop.tccDriver) {
        report.device.luid =
            format_luid(reinterpret_cast<const unsigned char*>(prop.luid));
    }
#else
    report.device.driver_model = prop.tccDriver ? "tcc" : "non_windows";
#endif
    report.device.pci_bus_id = pci_bus_buf;
    report.device.compute_capability =
        std::to_string(prop.major) + "." + std::to_string(prop.minor);
    report.device.sm_count = prop.multiProcessorCount;
    report.device.l2_cache_bytes =
        prop.l2CacheSize > 0 ? static_cast<std::uint64_t>(prop.l2CacheSize) : 0ull;
    report.device.total_vram_bytes = static_cast<std::uint64_t>(total_vram);
    report.device.free_vram_before_bytes = static_cast<std::uint64_t>(free_vram_before);
    report.device.memory_bus_width_bits = prop.memoryBusWidth;
    report.device.memory_clock_khz = mem_clock_khz;
    report.device.async_engine_count = prop.asyncEngineCount;
    report.device.integrated = prop.integrated != 0;
    report.device.can_map_host_memory = prop.canMapHostMemory != 0;
    report.device.unified_addressing = prop.unifiedAddressing != 0;
    report.device.cuda_runtime_version = runtime_version;
    report.device.cuda_driver_version = driver_version;

    BudgetRequest breq;
    breq.free_vram_bytes = report.device.free_vram_before_bytes;
    breq.total_vram_bytes = report.device.total_vram_bytes;
    breq.l2_cache_bytes = report.device.l2_cache_bytes;
    breq.requested_vram_budget_bytes = cfg.vram_budget_mib * kMiB;
    breq.requested_pinned_budget_bytes = cfg.pinned_budget_mib * kMiB;
    breq.requested_chunk_bytes = cfg.chunk_mib * kMiB;
    breq.requested_h2d_bytes = cfg.h2d_mib * kMiB;
    const BudgetPlan plan = plan_budgets(breq);

    BudgetTracker tracker;
    tracker.vram_budget = plan.vram_budget_bytes;
    tracker.pinned_budget = plan.pinned_budget_bytes;
    tracker.pageable_budget = plan.pageable_budget_bytes;

    report.sampling.warmup_iterations = cfg.warmup;
    report.sampling.measured_iterations = cfg.samples;
    report.sampling.chunk_bytes = plan.chunk_bytes;
    report.sampling.sustained_h2d_bytes = plan.sustained_h2d_bytes;
    report.sampling.vram_d2d_copy_bytes = plan.vram_d2d_copy_bytes;
    report.sampling.vram_d2d_working_set_bytes = plan.vram_d2d_working_set_bytes;
    report.sampling.vram_d2d_l2_ratio = plan.vram_d2d_l2_ratio;
    report.sampling.vram_d2d_l2_bypass_verified = plan.vram_d2d_l2_bypass_verified;

    double warmup_ms_total = 0.0;
    double measure_ms_total = 0.0;
    double verify_ms_total = 0.0;

    {
        CudaStream stream;
        CudaEvent ev_start;
        CudaEvent ev_stop;
        DeviceBuffer d_partials(tracker,
                                plan.vram_budget_bytes >= kScratchReserveBytes
                                    ? 512ull * sizeof(BufferDigest)
                                    : 0ull);
        report.overhead.setup_ms = elapsed_ms(setup_start, Clock::now());

        // ------------------------------------------------------------------
        // 1. Pinned H2D (2 MiB chunk latency + sustained bandwidth)
        // ------------------------------------------------------------------
        if (plan.sustained_h2d_bytes >= plan.chunk_bytes && d_partials.size() > 0) {
            PinnedBuffer h_pinned(tracker, plan.sustained_h2d_bytes, cudaHostAllocDefault);
            DeviceBuffer d_dst(tracker, plan.sustained_h2d_bytes);

            const std::uint64_t seed_pinned = 0x50494E4E45444832ull;
            const std::uint64_t n_slots = plan.sustained_h2d_bytes / plan.chunk_bytes;
            const std::uint64_t chunk_words = plan.chunk_bytes / sizeof(std::uint64_t);
            const std::uint64_t full_words = plan.sustained_h2d_bytes / sizeof(std::uint64_t);

            auto tv0 = Clock::now();
            const BufferDigest full_expected =
                fill_host_pattern(h_pinned.words_ptr(), seed_pinned,
                                  static_cast<std::size_t>(full_words), 0);
            const std::uint64_t touched_slots =
                (std::min)(static_cast<std::uint64_t>(cfg.samples), n_slots);
            const BufferDigest chunk_expected =
                digest_host_words(h_pinned.words_ptr(),
                                  static_cast<std::size_t>(touched_slots * chunk_words), 0);
            verify_ms_total += elapsed_ms(tv0, Clock::now());

            // 1a. pinned_h2d_2mib
            {
                auto tw0 = Clock::now();
                for (int i = 0; i < cfg.warmup; ++i) {
                    const std::uint64_t off =
                        (static_cast<std::uint64_t>(i) % n_slots) * plan.chunk_bytes;
                    cuda_check(cudaMemcpyAsync(d_dst.bytes_ptr() + off,
                                               h_pinned.bytes_ptr() + off,
                                               static_cast<std::size_t>(plan.chunk_bytes),
                                               cudaMemcpyHostToDevice, stream.get()),
                               "pinned_h2d_2mib warmup");
                }
                cuda_check(cudaStreamSynchronize(stream.get()), "pinned_h2d_2mib warmup sync");
                warmup_ms_total += elapsed_ms(tw0, Clock::now());

                // Poison destination so warmup cannot mask broken measured writes.
                cuda_check(cudaMemsetAsync(d_dst.get(), 0xA5,
                                           static_cast<std::size_t>(plan.sustained_h2d_bytes),
                                           stream.get()),
                           "pinned_h2d_2mib poison");

                std::vector<double> cuda_us;
                std::vector<double> wall_us;
                auto tm0 = Clock::now();
                time_iterations(
                    cfg.samples, stream.get(), ev_start.get(), ev_stop.get(),
                    [&](int i) {
                        const std::uint64_t off =
                            (static_cast<std::uint64_t>(i) % n_slots) * plan.chunk_bytes;
                        cuda_check(cudaMemcpyAsync(d_dst.bytes_ptr() + off,
                                                   h_pinned.bytes_ptr() + off,
                                                   static_cast<std::size_t>(plan.chunk_bytes),
                                                   cudaMemcpyHostToDevice, stream.get()),
                                   "pinned_h2d_2mib copy");
                    },
                    cuda_us, wall_us);
                measure_ms_total += elapsed_ms(tm0, Clock::now());

                auto tv1 = Clock::now();
                const BufferDigest actual =
                    compute_device_digest(d_dst.get(), touched_slots * plan.chunk_bytes, 0,
                                          d_partials, report.device.sm_count, stream.get());
                verify_or_throw("pinned_h2d_2mib", actual, chunk_expected);
                verify_ms_total += elapsed_ms(tv1, Clock::now());

                PathMeasurement m;
                m.name = "pinned_h2d_2mib";
                m.family = "pinned_h2d";
                m.status = "ok";
                m.timing_source = "cuda_event";
                m.cache_mode = "dma_pinned";
                m.payload_bytes = plan.chunk_bytes;
                m.bus_traffic_factor = 1;
                m.working_set_bytes = plan.sustained_h2d_bytes;
                m.l2_bypass_verified = true;
                m.warmup = cfg.warmup;
                m.samples = cfg.samples;
                m.bytes_verified = true;
                m.digest_hex = actual.to_hex();
                finalize_measurement(m, cuda_us, wall_us, false);
                report.paths.push_back(std::move(m));
            }

            // 1b. pinned_h2d_sustained
            {
                auto tw0 = Clock::now();
                for (int i = 0; i < cfg.warmup; ++i) {
                    cuda_check(cudaMemcpyAsync(d_dst.get(), h_pinned.get(),
                                               static_cast<std::size_t>(plan.sustained_h2d_bytes),
                                               cudaMemcpyHostToDevice, stream.get()),
                               "pinned_h2d_sustained warmup");
                }
                cuda_check(cudaStreamSynchronize(stream.get()), "pinned_h2d_sustained warmup sync");
                warmup_ms_total += elapsed_ms(tw0, Clock::now());

                cuda_check(cudaMemsetAsync(d_dst.get(), 0x5A,
                                           static_cast<std::size_t>(plan.sustained_h2d_bytes),
                                           stream.get()),
                           "pinned_h2d_sustained poison");

                std::vector<double> cuda_us;
                std::vector<double> wall_us;
                auto tm0 = Clock::now();
                time_iterations(
                    cfg.samples, stream.get(), ev_start.get(), ev_stop.get(),
                    [&](int) {
                        cuda_check(
                            cudaMemcpyAsync(d_dst.get(), h_pinned.get(),
                                            static_cast<std::size_t>(plan.sustained_h2d_bytes),
                                            cudaMemcpyHostToDevice, stream.get()),
                            "pinned_h2d_sustained copy");
                    },
                    cuda_us, wall_us);
                measure_ms_total += elapsed_ms(tm0, Clock::now());

                auto tv1 = Clock::now();
                const BufferDigest actual =
                    compute_device_digest(d_dst.get(), plan.sustained_h2d_bytes, 0, d_partials,
                                          report.device.sm_count, stream.get());
                verify_or_throw("pinned_h2d_sustained", actual, full_expected);
                verify_ms_total += elapsed_ms(tv1, Clock::now());

                PathMeasurement m;
                m.name = "pinned_h2d_sustained";
                m.family = "pinned_h2d";
                m.status = "ok";
                m.timing_source = "cuda_event";
                m.cache_mode = "dma_pinned";
                m.payload_bytes = plan.sustained_h2d_bytes;
                m.bus_traffic_factor = 1;
                m.working_set_bytes = plan.sustained_h2d_bytes;
                m.l2_bypass_verified = true;
                m.warmup = cfg.warmup;
                m.samples = cfg.samples;
                m.bytes_verified = true;
                m.digest_hex = actual.to_hex();
                finalize_measurement(m, cuda_us, wall_us, false);
                report.paths.push_back(std::move(m));
            }
            // h_pinned and d_dst released here before next path allocates!
        } else {
            report.paths.push_back(make_skipped("pinned_h2d_2mib", "pinned_h2d", "cuda_event",
                                                "dma_pinned", plan.chunk_bytes, 1,
                                                "insufficient_vram_or_pinned_budget"));
            report.paths.push_back(make_skipped("pinned_h2d_sustained", "pinned_h2d", "cuda_event",
                                                "dma_pinned", plan.sustained_h2d_bytes, 1,
                                                "insufficient_vram_or_pinned_budget"));
        }

        // ------------------------------------------------------------------
        // 2. CPU Pageable H2D end-to-end (2 MiB + sustained)
        // ------------------------------------------------------------------
        if (plan.sustained_h2d_bytes >= plan.chunk_bytes && d_partials.size() > 0) {
            PageableBuffer h_pageable(tracker, plan.sustained_h2d_bytes);
            DeviceBuffer d_dst(tracker, plan.sustained_h2d_bytes);

            const std::uint64_t seed_pageable = 0x5041474541424C45ull;
            const std::uint64_t n_slots = plan.sustained_h2d_bytes / plan.chunk_bytes;
            const std::uint64_t chunk_words = plan.chunk_bytes / sizeof(std::uint64_t);
            const std::uint64_t touched_slots =
                (std::min)(static_cast<std::uint64_t>(cfg.samples), n_slots);

            auto tv0 = Clock::now();
            const BufferDigest full_expected = fill_host_pattern(
                h_pageable.words_ptr(), seed_pageable, h_pageable.word_count(), 0);
            const BufferDigest chunk_expected = digest_host_words(
                h_pageable.words_ptr(), static_cast<std::size_t>(touched_slots * chunk_words), 0);
            verify_ms_total += elapsed_ms(tv0, Clock::now());

            // 2a. pageable_h2d_2mib
            {
                auto tw0 = Clock::now();
                for (int i = 0; i < cfg.warmup; ++i) {
                    const std::uint64_t off =
                        (static_cast<std::uint64_t>(i) % n_slots) * plan.chunk_bytes;
                    cuda_check(cudaMemcpyAsync(d_dst.bytes_ptr() + off,
                                               h_pageable.bytes_ptr() + off,
                                               static_cast<std::size_t>(plan.chunk_bytes),
                                               cudaMemcpyHostToDevice, stream.get()),
                               "pageable_h2d_2mib warmup");
                }
                cuda_check(cudaStreamSynchronize(stream.get()), "pageable_h2d_2mib warmup sync");
                warmup_ms_total += elapsed_ms(tw0, Clock::now());

                cuda_check(cudaMemsetAsync(d_dst.get(), 0x3C,
                                           static_cast<std::size_t>(plan.sustained_h2d_bytes),
                                           stream.get()),
                           "pageable_h2d_2mib poison");

                std::vector<double> cuda_us;
                std::vector<double> wall_us;
                auto tm0 = Clock::now();
                time_iterations(
                    cfg.samples, stream.get(), ev_start.get(), ev_stop.get(),
                    [&](int i) {
                        const std::uint64_t off =
                            (static_cast<std::uint64_t>(i) % n_slots) * plan.chunk_bytes;
                        cuda_check(cudaMemcpyAsync(d_dst.bytes_ptr() + off,
                                                   h_pageable.bytes_ptr() + off,
                                                   static_cast<std::size_t>(plan.chunk_bytes),
                                                   cudaMemcpyHostToDevice, stream.get()),
                                   "pageable_h2d_2mib copy");
                    },
                    cuda_us, wall_us);
                measure_ms_total += elapsed_ms(tm0, Clock::now());

                auto tv1 = Clock::now();
                const BufferDigest actual =
                    compute_device_digest(d_dst.get(), touched_slots * plan.chunk_bytes, 0,
                                          d_partials, report.device.sm_count, stream.get());
                verify_or_throw("pageable_h2d_2mib", actual, chunk_expected);
                verify_ms_total += elapsed_ms(tv1, Clock::now());

                PathMeasurement m;
                m.name = "pageable_h2d_2mib";
                m.family = "pageable_h2d";
                m.status = "ok";
                m.timing_source = "host_wall_e2e";
                m.cache_mode = "host_staged_pageable";
                m.payload_bytes = plan.chunk_bytes;
                m.bus_traffic_factor = 1;
                m.working_set_bytes = plan.sustained_h2d_bytes;
                m.l2_bypass_verified = true;
                m.warmup = cfg.warmup;
                m.samples = cfg.samples;
                m.bytes_verified = true;
                m.digest_hex = actual.to_hex();
                finalize_measurement(m, cuda_us, wall_us, true);
                report.paths.push_back(std::move(m));
            }

            // 2b. pageable_h2d_sustained
            {
                auto tw0 = Clock::now();
                for (int i = 0; i < cfg.warmup; ++i) {
                    cuda_check(cudaMemcpyAsync(d_dst.get(), h_pageable.bytes_ptr(),
                                               static_cast<std::size_t>(plan.sustained_h2d_bytes),
                                               cudaMemcpyHostToDevice, stream.get()),
                               "pageable_h2d_sustained warmup");
                }
                cuda_check(cudaStreamSynchronize(stream.get()),
                           "pageable_h2d_sustained warmup sync");
                warmup_ms_total += elapsed_ms(tw0, Clock::now());

                cuda_check(cudaMemsetAsync(d_dst.get(), 0xC3,
                                           static_cast<std::size_t>(plan.sustained_h2d_bytes),
                                           stream.get()),
                           "pageable_h2d_sustained poison");

                std::vector<double> cuda_us;
                std::vector<double> wall_us;
                auto tm0 = Clock::now();
                time_iterations(
                    cfg.samples, stream.get(), ev_start.get(), ev_stop.get(),
                    [&](int) {
                        cuda_check(
                            cudaMemcpyAsync(d_dst.get(), h_pageable.bytes_ptr(),
                                            static_cast<std::size_t>(plan.sustained_h2d_bytes),
                                            cudaMemcpyHostToDevice, stream.get()),
                            "pageable_h2d_sustained copy");
                    },
                    cuda_us, wall_us);
                measure_ms_total += elapsed_ms(tm0, Clock::now());

                auto tv1 = Clock::now();
                const BufferDigest actual =
                    compute_device_digest(d_dst.get(), plan.sustained_h2d_bytes, 0, d_partials,
                                          report.device.sm_count, stream.get());
                verify_or_throw("pageable_h2d_sustained", actual, full_expected);
                verify_ms_total += elapsed_ms(tv1, Clock::now());

                PathMeasurement m;
                m.name = "pageable_h2d_sustained";
                m.family = "pageable_h2d";
                m.status = "ok";
                m.timing_source = "host_wall_e2e";
                m.cache_mode = "host_staged_pageable";
                m.payload_bytes = plan.sustained_h2d_bytes;
                m.bus_traffic_factor = 1;
                m.working_set_bytes = plan.sustained_h2d_bytes;
                m.l2_bypass_verified = true;
                m.warmup = cfg.warmup;
                m.samples = cfg.samples;
                m.bytes_verified = true;
                m.digest_hex = actual.to_hex();
                finalize_measurement(m, cuda_us, wall_us, true);
                report.paths.push_back(std::move(m));
            }
            // h_pageable and d_dst released here.
        } else {
            report.paths.push_back(make_skipped("pageable_h2d_2mib", "pageable_h2d",
                                                "host_wall_e2e", "host_staged_pageable",
                                                plan.chunk_bytes, 1, "insufficient_vram_budget"));
            report.paths.push_back(make_skipped("pageable_h2d_sustained", "pageable_h2d",
                                                "host_wall_e2e", "host_staged_pageable",
                                                plan.sustained_h2d_bytes, 1,
                                                "insufficient_vram_budget"));
        }

        // ------------------------------------------------------------------
        // 3. VRAM D2D (L2-bypass verified physical bandwidth + rotating 2 MiB)
        // ------------------------------------------------------------------
        if (plan.vram_d2d_copy_bytes >= plan.chunk_bytes && d_partials.size() > 0) {
            DeviceBuffer d_src(tracker, plan.vram_d2d_copy_bytes);
            DeviceBuffer d_dst(tracker, plan.vram_d2d_copy_bytes);

            const std::uint64_t seed_d2d = 0x5652414D44324431ull;
            const std::uint64_t d2d_words = plan.vram_d2d_copy_bytes / sizeof(std::uint64_t);
            const std::uint64_t n_slots = plan.vram_d2d_copy_bytes / plan.chunk_bytes;
            const std::uint64_t chunk_words = plan.chunk_bytes / sizeof(std::uint64_t);
            const std::uint64_t touched_slots =
                (std::min)(static_cast<std::uint64_t>(cfg.samples), n_slots);

            auto tv0 = Clock::now();
            const unsigned int fill_blocks =
                choose_grid_blocks(plan.vram_d2d_copy_bytes / sizeof(uint4), report.device.sm_count);
            fill_pattern_kernel<<<fill_blocks, kBlockThreads, 0, stream.get()>>>(
                static_cast<std::uint64_t*>(d_src.get()), seed_d2d, d2d_words);
            cuda_check(cudaGetLastError(), "fill_pattern_kernel launch");
            // Independently compute expected digests on CPU while GPU fills d_src.
            const BufferDigest full_expected =
                expected_pattern_digest(seed_d2d, static_cast<std::size_t>(d2d_words), 0);
            const BufferDigest chunk_expected = expected_pattern_digest(
                seed_d2d, static_cast<std::size_t>(touched_slots * chunk_words), 0);
            cuda_check(cudaStreamSynchronize(stream.get()), "fill_pattern_kernel sync");
            verify_ms_total += elapsed_ms(tv0, Clock::now());

            const char* d2d_status =
                plan.vram_d2d_l2_bypass_verified ? "ok" : "degraded_l2_resident";
            const char* d2d_reason =
                plan.vram_d2d_l2_bypass_verified ? "" : "working_set_below_4x_l2";
            const char* d2d_cache_mode =
                plan.vram_d2d_l2_bypass_verified ? "d2d_ring_l2_bypass" : "d2d_l2_unverified";

            // 3a. vram_d2d_sustained (run first so full ring streams through L2)
            {
                auto tw0 = Clock::now();
                for (int i = 0; i < cfg.warmup; ++i) {
                    cuda_check(cudaMemcpyAsync(d_dst.get(), d_src.get(),
                                               static_cast<std::size_t>(plan.vram_d2d_copy_bytes),
                                               cudaMemcpyDeviceToDevice, stream.get()),
                               "vram_d2d_sustained warmup");
                }
                cuda_check(cudaStreamSynchronize(stream.get()), "vram_d2d_sustained warmup sync");
                warmup_ms_total += elapsed_ms(tw0, Clock::now());

                cuda_check(cudaMemsetAsync(d_dst.get(), 0x69,
                                           static_cast<std::size_t>(plan.vram_d2d_copy_bytes),
                                           stream.get()),
                           "vram_d2d_sustained poison");

                std::vector<double> cuda_us;
                std::vector<double> wall_us;
                auto tm0 = Clock::now();
                time_iterations(
                    cfg.samples, stream.get(), ev_start.get(), ev_stop.get(),
                    [&](int) {
                        cuda_check(
                            cudaMemcpyAsync(d_dst.get(), d_src.get(),
                                            static_cast<std::size_t>(plan.vram_d2d_copy_bytes),
                                            cudaMemcpyDeviceToDevice, stream.get()),
                            "vram_d2d_sustained copy");
                    },
                    cuda_us, wall_us);
                measure_ms_total += elapsed_ms(tm0, Clock::now());

                auto tv1 = Clock::now();
                const BufferDigest actual =
                    compute_device_digest(d_dst.get(), plan.vram_d2d_copy_bytes, 0, d_partials,
                                          report.device.sm_count, stream.get());
                verify_or_throw("vram_d2d_sustained", actual, full_expected);
                verify_ms_total += elapsed_ms(tv1, Clock::now());

                PathMeasurement m;
                m.name = "vram_d2d_sustained";
                m.family = "vram_d2d";
                m.status = d2d_status;
                m.skip_reason = d2d_reason;
                m.timing_source = "cuda_event";
                m.cache_mode = d2d_cache_mode;
                m.payload_bytes = plan.vram_d2d_copy_bytes;
                m.bus_traffic_factor = 2;
                m.working_set_bytes = plan.vram_d2d_working_set_bytes;
                m.l2_bypass_verified = plan.vram_d2d_l2_bypass_verified;
                m.warmup = cfg.warmup;
                m.samples = cfg.samples;
                m.bytes_verified = true;
                m.digest_hex = actual.to_hex();
                finalize_measurement(m, cuda_us, wall_us, false);
                report.paths.push_back(std::move(m));
            }

            // 3b. vram_d2d_2mib (rotating disjoint 2 MiB slots across the >=4x L2 ring)
            {
                auto tw0 = Clock::now();
                for (int i = 0; i < cfg.warmup; ++i) {
                    const std::uint64_t slot =
                        (n_slots - 1ull - (static_cast<std::uint64_t>(i) % n_slots));
                    const std::uint64_t off = slot * plan.chunk_bytes;
                    cuda_check(cudaMemcpyAsync(d_dst.bytes_ptr() + off, d_src.bytes_ptr() + off,
                                               static_cast<std::size_t>(plan.chunk_bytes),
                                               cudaMemcpyDeviceToDevice, stream.get()),
                               "vram_d2d_2mib warmup");
                }
                cuda_check(cudaStreamSynchronize(stream.get()), "vram_d2d_2mib warmup sync");
                warmup_ms_total += elapsed_ms(tw0, Clock::now());

                // Full-buffer poison both invalidates warmup and sweeps L2 before slot 0 starts.
                cuda_check(cudaMemsetAsync(d_dst.get(), 0x96,
                                           static_cast<std::size_t>(plan.vram_d2d_copy_bytes),
                                           stream.get()),
                           "vram_d2d_2mib poison");

                std::vector<double> cuda_us;
                std::vector<double> wall_us;
                auto tm0 = Clock::now();
                time_iterations(
                    cfg.samples, stream.get(), ev_start.get(), ev_stop.get(),
                    [&](int i) {
                        const std::uint64_t off =
                            (static_cast<std::uint64_t>(i) % n_slots) * plan.chunk_bytes;
                        cuda_check(cudaMemcpyAsync(d_dst.bytes_ptr() + off,
                                                   d_src.bytes_ptr() + off,
                                                   static_cast<std::size_t>(plan.chunk_bytes),
                                                   cudaMemcpyDeviceToDevice, stream.get()),
                                   "vram_d2d_2mib copy");
                    },
                    cuda_us, wall_us);
                measure_ms_total += elapsed_ms(tm0, Clock::now());

                auto tv1 = Clock::now();
                const BufferDigest actual =
                    compute_device_digest(d_dst.get(), touched_slots * plan.chunk_bytes, 0,
                                          d_partials, report.device.sm_count, stream.get());
                verify_or_throw("vram_d2d_2mib", actual, chunk_expected);
                verify_ms_total += elapsed_ms(tv1, Clock::now());

                PathMeasurement m;
                m.name = "vram_d2d_2mib";
                m.family = "vram_d2d";
                m.status = d2d_status;
                m.skip_reason = d2d_reason;
                m.timing_source = "cuda_event";
                m.cache_mode = d2d_cache_mode;
                m.payload_bytes = plan.chunk_bytes;
                m.bus_traffic_factor = 2;
                m.working_set_bytes = plan.vram_d2d_working_set_bytes;
                m.l2_bypass_verified = plan.vram_d2d_l2_bypass_verified;
                m.warmup = cfg.warmup;
                m.samples = cfg.samples;
                m.bytes_verified = true;
                m.digest_hex = actual.to_hex();
                finalize_measurement(m, cuda_us, wall_us, false);
                report.paths.push_back(std::move(m));
            }
            // d_src and d_dst released here.
        } else {
            report.paths.push_back(make_skipped("vram_d2d_sustained", "vram_d2d", "cuda_event",
                                                "d2d_l2_unverified", plan.vram_d2d_copy_bytes, 2,
                                                "insufficient_vram_budget"));
            report.paths.push_back(make_skipped("vram_d2d_2mib", "vram_d2d", "cuda_event",
                                                "d2d_l2_unverified", plan.chunk_bytes, 2,
                                                "insufficient_vram_budget"));
        }

        // ------------------------------------------------------------------
        // 4. Conditional Mapped Host Memory UVA Read (__ldcv system bypass)
        // ------------------------------------------------------------------
        std::string uva_skip_reason;
        if (cfg.skip_uva) {
            uva_skip_reason = "skipped_by_flag";
        } else if (!prop.canMapHostMemory) {
            uva_skip_reason = "device_cannot_map_host_memory";
        } else if (!prop.unifiedAddressing) {
            uva_skip_reason = "device_no_unified_addressing";
        } else if (!map_host_flag_ok) {
            uva_skip_reason = "cudaSetDeviceFlags_failed:" + map_host_flag_error;
        } else if (plan.uva_bytes < plan.chunk_bytes || d_partials.size() == 0) {
            uva_skip_reason = "insufficient_pinned_or_vram_budget";
        }

        if (uva_skip_reason.empty()) {
            void* h_raw = nullptr;
            void* d_mapped = nullptr;
            tracker.reserve_pinned(plan.uva_bytes);
            const cudaError_t alloc_err = cudaHostAlloc(
                &h_raw, static_cast<std::size_t>(plan.uva_bytes), cudaHostAllocMapped);
            if (alloc_err != cudaSuccess) {
                tracker.release_pinned(plan.uva_bytes);
                (void)cudaGetLastError();
                uva_skip_reason = std::string("cudaHostAllocMapped_failed:") +
                                  cudaGetErrorName(alloc_err);
            } else {
                // Guard manual allocation with RAII immediately.
                struct MappedGuard {
                    BudgetTracker* tr = nullptr;
                    void* ptr = nullptr;
                    std::uint64_t sz = 0;
                    ~MappedGuard() {
                        if (ptr) (void)cudaFreeHost(ptr);
                        if (tr && sz > 0) tr->release_pinned(sz);
                    }
                } mapped_guard{&tracker, h_raw, plan.uva_bytes};

                const cudaError_t ptr_err = cudaHostGetDevicePointer(&d_mapped, h_raw, 0);
                if (ptr_err != cudaSuccess || !d_mapped) {
                    (void)cudaGetLastError();
                    uva_skip_reason = std::string("cudaHostGetDevicePointer_failed:") +
                                      cudaGetErrorName(ptr_err);
                } else {
                    const std::uint64_t seed_uva = 0x5556414D41505044ull;
                    const std::uint64_t n_slots = plan.uva_bytes / plan.chunk_bytes;
                    const std::uint64_t chunk_words = plan.chunk_bytes / sizeof(std::uint64_t);
                    const std::uint64_t chunk_vecs = plan.chunk_bytes / sizeof(uint4);
                    const std::uint64_t full_words = plan.uva_bytes / sizeof(std::uint64_t);
                    const std::uint64_t full_vecs = plan.uva_bytes / sizeof(uint4);

                    auto tv0 = Clock::now();
                    auto* h_words = static_cast<std::uint64_t*>(h_raw);
                    const BufferDigest full_expected = fill_host_pattern(
                        h_words, seed_uva, static_cast<std::size_t>(full_words), 0);
                    std::vector<BufferDigest> slot_expected(static_cast<std::size_t>(n_slots));
                    for (std::uint64_t s = 0; s < n_slots; ++s) {
                        slot_expected[static_cast<std::size_t>(s)] = digest_host_words(
                            h_words + s * chunk_words, static_cast<std::size_t>(chunk_words),
                            s * chunk_words);
                    }
                    verify_ms_total += elapsed_ms(tv0, Clock::now());

                    const auto* d_vecs = static_cast<const uint4*>(d_mapped);
                    auto* d_part_ptr = static_cast<BufferDigest*>(d_partials.get());

                    // 4a. mapped_uva_read_2mib
                    {
                        const unsigned int blocks =
                            choose_grid_blocks(chunk_vecs, report.device.sm_count);
                        auto tw0 = Clock::now();
                        for (int i = 0; i < cfg.warmup; ++i) {
                            const std::uint64_t slot = static_cast<std::uint64_t>(i) % n_slots;
                            const std::uint64_t vec_off = slot * chunk_vecs;
                            digest_u32x4_kernel<true><<<blocks, kBlockThreads, 0, stream.get()>>>(
                                d_vecs + vec_off, chunk_vecs, vec_off, d_part_ptr);
                            cuda_check(cudaGetLastError(), "mapped_uva_read_2mib warmup launch");
                        }
                        cuda_check(cudaStreamSynchronize(stream.get()),
                                   "mapped_uva_read_2mib warmup sync");
                        warmup_ms_total += elapsed_ms(tw0, Clock::now());

                        std::vector<double> cuda_us;
                        std::vector<double> wall_us;
                        cuda_us.reserve(static_cast<std::size_t>(cfg.samples));
                        wall_us.reserve(static_cast<std::size_t>(cfg.samples));
                        BufferDigest last_digest;

                        for (int i = 0; i < cfg.samples; ++i) {
                            const std::uint64_t slot = static_cast<std::uint64_t>(i) % n_slots;
                            const std::uint64_t vec_off = slot * chunk_vecs;
                            const auto tm0 = Clock::now();
                            cuda_check(cudaEventRecord(ev_start.get(), stream.get()),
                                       "uva_2mib start");
                            digest_u32x4_kernel<true><<<blocks, kBlockThreads, 0, stream.get()>>>(
                                d_vecs + vec_off, chunk_vecs, vec_off, d_part_ptr);
                            cuda_check(cudaGetLastError(), "mapped_uva_read_2mib launch");
                            cuda_check(cudaEventRecord(ev_stop.get(), stream.get()),
                                       "uva_2mib stop");
                            cuda_check(cudaEventSynchronize(ev_stop.get()), "uva_2mib sync");
                            const auto tm1 = Clock::now();
                            float ms = 0.0f;
                            cuda_check(cudaEventElapsedTime(&ms, ev_start.get(), ev_stop.get()),
                                       "uva_2mib elapsed");
                            cuda_us.push_back(static_cast<double>(ms) * 1000.0);
                            wall_us.push_back(elapsed_us(tm0, tm1));
                            measure_ms_total += elapsed_ms(tm0, tm1);

                            const auto tv1 = Clock::now();
                            last_digest =
                                reduce_partials_to_host(d_partials, blocks, stream.get());
                            verify_or_throw("mapped_uva_read_2mib", last_digest,
                                            slot_expected[static_cast<std::size_t>(slot)]);
                            verify_ms_total += elapsed_ms(tv1, Clock::now());
                        }

                        PathMeasurement m;
                        m.name = "mapped_uva_read_2mib";
                        m.family = "mapped_uva_read";
                        m.status = "ok";
                        m.timing_source = "cuda_event";
                        m.cache_mode = "ld_cv_system_bypass";
                        m.payload_bytes = plan.chunk_bytes;
                        m.bus_traffic_factor = 1;
                        m.working_set_bytes = plan.uva_bytes;
                        m.l2_bypass_verified = true;
                        m.warmup = cfg.warmup;
                        m.samples = cfg.samples;
                        m.bytes_verified = true;
                        m.digest_hex = last_digest.to_hex();
                        finalize_measurement(m, cuda_us, wall_us, false);
                        report.paths.push_back(std::move(m));
                    }

                    // 4b. mapped_uva_read_sustained
                    {
                        const unsigned int blocks =
                            choose_grid_blocks(full_vecs, report.device.sm_count);
                        auto tw0 = Clock::now();
                        for (int i = 0; i < cfg.warmup; ++i) {
                            digest_u32x4_kernel<true><<<blocks, kBlockThreads, 0, stream.get()>>>(
                                d_vecs, full_vecs, 0, d_part_ptr);
                            cuda_check(cudaGetLastError(),
                                       "mapped_uva_read_sustained warmup launch");
                        }
                        cuda_check(cudaStreamSynchronize(stream.get()),
                                   "mapped_uva_read_sustained warmup sync");
                        warmup_ms_total += elapsed_ms(tw0, Clock::now());

                        std::vector<double> cuda_us;
                        std::vector<double> wall_us;
                        cuda_us.reserve(static_cast<std::size_t>(cfg.samples));
                        wall_us.reserve(static_cast<std::size_t>(cfg.samples));
                        BufferDigest last_digest;

                        for (int i = 0; i < cfg.samples; ++i) {
                            const auto tm0 = Clock::now();
                            cuda_check(cudaEventRecord(ev_start.get(), stream.get()),
                                       "uva_sustained start");
                            digest_u32x4_kernel<true><<<blocks, kBlockThreads, 0, stream.get()>>>(
                                d_vecs, full_vecs, 0, d_part_ptr);
                            cuda_check(cudaGetLastError(), "mapped_uva_read_sustained launch");
                            cuda_check(cudaEventRecord(ev_stop.get(), stream.get()),
                                       "uva_sustained stop");
                            cuda_check(cudaEventSynchronize(ev_stop.get()), "uva_sustained sync");
                            const auto tm1 = Clock::now();
                            float ms = 0.0f;
                            cuda_check(cudaEventElapsedTime(&ms, ev_start.get(), ev_stop.get()),
                                       "uva_sustained elapsed");
                            cuda_us.push_back(static_cast<double>(ms) * 1000.0);
                            wall_us.push_back(elapsed_us(tm0, tm1));
                            measure_ms_total += elapsed_ms(tm0, tm1);

                            const auto tv1 = Clock::now();
                            last_digest =
                                reduce_partials_to_host(d_partials, blocks, stream.get());
                            verify_or_throw("mapped_uva_read_sustained", last_digest,
                                            full_expected);
                            verify_ms_total += elapsed_ms(tv1, Clock::now());
                        }

                        PathMeasurement m;
                        m.name = "mapped_uva_read_sustained";
                        m.family = "mapped_uva_read";
                        m.status = "ok";
                        m.timing_source = "cuda_event";
                        m.cache_mode = "ld_cv_system_bypass";
                        m.payload_bytes = plan.uva_bytes;
                        m.bus_traffic_factor = 1;
                        m.working_set_bytes = plan.uva_bytes;
                        m.l2_bypass_verified = true;
                        m.warmup = cfg.warmup;
                        m.samples = cfg.samples;
                        m.bytes_verified = true;
                        m.digest_hex = last_digest.to_hex();
                        finalize_measurement(m, cuda_us, wall_us, false);
                        report.paths.push_back(std::move(m));
                    }
                }
            }
        }

        if (!uva_skip_reason.empty()) {
            report.paths.push_back(make_skipped("mapped_uva_read_2mib", "mapped_uva_read",
                                                "cuda_event", "ld_cv_system_bypass",
                                                plan.chunk_bytes, 1, uva_skip_reason));
            report.paths.push_back(make_skipped("mapped_uva_read_sustained", "mapped_uva_read",
                                                "cuda_event", "ld_cv_system_bypass",
                                                plan.uva_bytes, 1, uva_skip_reason));
        }
    }  // stream, events, and d_partials all destroyed before teardown snapshot!

    const auto teardown_start = Clock::now();
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize(teardown)");
    std::size_t free_vram_after = 0;
    std::size_t total_vram_after = 0;
    cuda_check(cudaMemGetInfo(&free_vram_after, &total_vram_after), "cudaMemGetInfo(after)");
    const auto wall_end = Clock::now();

    report.device.free_vram_after_bytes = static_cast<std::uint64_t>(free_vram_after);

    report.budget.vram_budget_bytes = tracker.vram_budget;
    report.budget.pinned_budget_bytes = tracker.pinned_budget;
    report.budget.pageable_budget_bytes = tracker.pageable_budget;
    report.budget.peak_vram_allocated_bytes = tracker.peak_vram;
    report.budget.peak_pinned_allocated_bytes = tracker.peak_pinned;
    report.budget.peak_pageable_allocated_bytes = tracker.peak_pageable;
    report.budget.vram_reserve_headroom_bytes = plan.vram_reserve_headroom_bytes;
    report.budget.vram_released = (tracker.current_vram == 0);
    report.budget.pinned_released = (tracker.current_pinned == 0);

    report.overhead.warmup_ms = warmup_ms_total;
    report.overhead.measure_ms = measure_ms_total;
    report.overhead.verify_ms = verify_ms_total;
    report.overhead.teardown_ms = elapsed_ms(teardown_start, wall_end);
    report.overhead.total_wall_ms = elapsed_ms(wall_start, wall_end);

    bool any_executed = false;
    bool all_ok = true;
    for (const auto& p : report.paths) {
        if (p.status != "skipped") {
            any_executed = true;
            if (!p.bytes_verified) all_ok = false;
        }
    }
    report.all_verified = any_executed && all_ok;

    const std::string json = serialize_report_json(report);
    std::fwrite(json.data(), 1, json.size(), stdout);
    std::fflush(stdout);
    return report.all_verified ? kExitOk : kExitRuntimeError;
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg;
    try {
        parse_args(argc, argv, cfg);
    } catch (const UsageError& e) {
        std::fprintf(stderr, "machine_transfer: %s\n", e.what());
        print_usage();
        return kExitUsageError;
    }
    try {
        return run_benchmark(cfg);
    } catch (const UsageError& e) {
        std::fprintf(stderr, "machine_transfer: %s\n", e.what());
        return kExitUsageError;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "machine_transfer failed: %s\n", e.what());
        return kExitRuntimeError;
    }
}
