// Built only for the standalone Windows GPU profiler. Production has no CUPTI dependency.
#define NOMINMAX
#include "timing.hpp"
#include <cupti.h>
#include <cuda_runtime_api.h>

#include <atomic>
#include <cstdio>
#include <malloc.h>
#include <mutex>
#include <stdexcept>

namespace moe_turbo::gpu {
namespace {
struct State {
    std::mutex mutex;
    Ledger ledger;
    std::atomic<Tick> start{0};
    std::atomic<Tick> stop{0};
    std::atomic<bool> error{false};
    unsigned prefill_requests = 0;
    unsigned decode_requests = 0;
};

// The driver can return buffers during teardown, after application destructors.
State& state() {
    static State* const permanent = new State;
    return *permanent;
}

void ensure(CUptiResult code) {
    if (code == CUPTI_SUCCESS) return;
    const char* msg = nullptr;
    cuptiGetResultString(code, &msg);
    throw std::runtime_error(std::string("CUPTI: ") + (msg ? msg : std::to_string(int(code))));
}

void CUPTIAPI allocate(uint8_t** data, size_t* size, size_t* limit) noexcept {
    constexpr size_t bytes = 8 * 1024 * 1024;
    *data = static_cast<uint8_t*>(_aligned_malloc(bytes, 64));
    *size = *data ? bytes : 0;
    *limit = 0;
    if (!*data) state().error = true;
}

void CUPTIAPI consume(CUcontext ctx, uint32_t stream, uint8_t* data, size_t, size_t used) noexcept {
    State& s = state();
    try {
        std::lock_guard<std::mutex> lock(s.mutex);
        const Tick first = s.start.load(), stop = s.stop.load();
        size_t lost = 0;
        if (cuptiActivityGetNumDroppedRecords(ctx, stream, &lost) != CUPTI_SUCCESS) s.error = true;
        if (first) s.ledger.dropped += lost;
        if (first && used) {
            CUpti_Activity* record = nullptr;
            for (;;) {
                const auto r = cuptiActivityGetNextRecord(data, used, &record);
                if (r == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
                if (r != CUPTI_SUCCESS) {
                    s.error = true;
                    break;
                }
                if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
                const auto* k = reinterpret_cast<const CUpti_ActivityKernel9*>(record);
                if (!k->start || !k->end) {
                    ++s.ledger.missing;
                    continue;
                }
                if (k->start < first || (stop && k->end > stop)) continue;
                s.ledger.note(k->name, k->start, k->end, k->graphNodeId != 0);
            }
        }
    } catch (...) {
        s.error = true;
    }
    _aligned_free(data);
}
}  // namespace

void initialize() {
    (void)state();
    ensure(cuptiActivityRegisterCallbacks(allocate, consume));
    ensure(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
}

void begin_phase() {
    auto& s = state();
    s.start = 0;
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("CUDA profiling fence failed");
    ensure(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
    std::lock_guard<std::mutex> lock(s.mutex);
    s.ledger = Ledger{};
    s.ledger.intervals.reserve(1u << 18);
    s.stop = 0;
    Tick start = 0;
    ensure(cuptiGetTimestamp(&start));
    s.start = start;
}

void finish_phase(int tokens, bool prefill) {
    auto& s = state();
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("CUDA profiling fence failed");
    Tick end = 0;
    ensure(cuptiGetTimestamp(&end));
    s.stop = end;
    ensure(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
    Ledger rows;
    Tick start = 0;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        start = s.start.exchange(0);
        rows = std::move(s.ledger);
    }
    if (!start || end <= start) throw std::runtime_error("Bad CUPTI capture range");
    const auto busy = rows.busy();
    const bool incomplete = s.error || rows.dropped || rows.missing || rows.intervals.empty();
    const char* tag = prefill ? "MTPP" : "MTGPU";
    const unsigned request = prefill ? ++s.prefill_requests : ++s.decode_requests;
    std::fprintf(stderr, "%s\t%s\t%u\t%d\t%llu\t%llu\t%zu\t%llu\t%llu\t%d\n",
                 tag, prefill ? "prefill" : "decode", request, tokens, end - start, busy, rows.intervals.size(),
                 rows.dropped, rows.missing, int(incomplete));
    for (const auto& [name, times] : rows.kernels) {
        std::fprintf(stderr, "%s\tkernel\t%u\t%llu\t%llu\t%llu\t%llu\t%s\n",
                     tag, request, times.calls, times.sum, times.longest, times.graph_calls, name.c_str());
    }
    std::fflush(stderr);
}
}  // namespace moe_turbo::gpu
