// Included inside strata::poly after the original bell_add_kernel.
namespace {

struct ReturnCounters {
    unsigned long long calls, payload, wait_ns, merge_ns, longest_ns;
};

// Instrumented path only. No reads of the timer or atomics in either candidate.
__device__ ReturnCounters return_counts[17];

__device__ __forceinline__ unsigned long long bell_timestamp() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__global__ void timed_bell_return(const ExpertBell* bell, const uint32_t* sequence,
                                  const volatile float* result, float* acc, int n) {
    const uint32_t expected = sequence[1];
    if (!expected) return;
    unsigned long long start = 0, acquired = 0;
    if (threadIdx.x == 0) {
        start = bell_timestamp();
        bell_wait(bell, expected);
        acquired = bell_timestamp();
    }
    __syncthreads();
    __threadfence_system();
    for (int i = threadIdx.x; i < n; i += blockDim.x) acc[i] += result[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        const auto finish = bell_timestamp();
        const int rows = n > 0 && n % 2048 == 0 && n / 2048 <= 16 ? n / 2048 : 0;
        auto& sample = return_counts[rows];
        atomicAdd(&sample.calls, 1ull);
        atomicAdd(&sample.payload, static_cast<unsigned long long>(n) * sizeof(float));
        atomicAdd(&sample.wait_ns, acquired - start);
        atomicAdd(&sample.merge_ns, finish - acquired);
        atomicMax(&sample.longest_ns, finish - start);
    }
}

__global__ void await_cpu_experts(const ExpertBell* bell, const uint32_t* sequence) {
    const uint32_t expected = sequence[1];
    if (threadIdx.x == 0 && expected) {
        bell_wait(bell, expected);
        __threadfence_system();
    }
}

template<bool Wait>
__global__ void merge_cpu_experts(const ExpertBell* bell, const uint32_t* sequence,
                                   const volatile float* result, float* __restrict__ acc, int n) {
    const uint32_t expected = sequence[1];
    if (!expected) return;
    if constexpr (Wait) {
        if (threadIdx.x == 0) bell_wait(bell, expected);
        __syncthreads();
    }
    __threadfence_system();
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        acc[i] += result[i];
    }
}

}  // namespace

void launch_bell_return(moe_turbo::dispatch::ReturnPath path, const ExpertBell* bell,
                        const uint32_t* sequence, const float* result, float* acc, int n, void* stream) {
    using moe_turbo::dispatch::ReturnPath;
    const int blocks = n >= 8192 ? 4 : n >= 4096 ? 2 : 1;
    const auto s = cs(stream);
    if (path == ReturnPath::profile) {
        timed_bell_return<<<1, 512, 0, s>>>(bell, sequence, result, acc, n);
    } else if (path == ReturnPath::fan && blocks > 1) {
        merge_cpu_experts<true><<<blocks, 512, 0, s>>>(bell, sequence, result, acc, n);
    } else if (path == ReturnPath::staged && blocks > 1) {
        // The dependency is a stream edge. No CTA waits for another CTA to be scheduled.
        await_cpu_experts<<<1, 32, 0, s>>>(bell, sequence);
        merge_cpu_experts<false><<<blocks, 512, 0, s>>>(bell, sequence, result, acc, n);
    } else {
        bell_add_kernel<<<1, 512, 0, s>>>(bell, sequence, result, acc, n);
    }
}

void report_bell_return() noexcept {
    if (moe_turbo::dispatch::return_path() != moe_turbo::dispatch::ReturnPath::profile) return;
    ReturnCounters data[17]{};
    if (cudaMemcpyFromSymbol(data, return_counts, sizeof(data)) != cudaSuccess) {
        std::fprintf(stderr, "moe-turbo: bell_return counters unavailable\n");
        return;
    }
    for (int rows = 0; rows <= 16; ++rows) {
        const auto& r = data[rows];
        if (r.calls) {
            std::fprintf(stderr, "moe-turbo: bell_return rows=%d calls=%llu bytes=%llu "
                         "wait_ns=%llu merge_ns=%llu longest_ns=%llu\n",
                         rows, r.calls, r.payload, r.wait_ns, r.merge_ns, r.longest_ns);
        }
    }
}
