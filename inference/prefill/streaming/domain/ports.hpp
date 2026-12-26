#pragma once

// Clean Architecture ports (Dependency Inversion boundaries) for the
// inference/prefill/streaming vertical slice.
//
// Concrete engine/CUDA adapters implement IHybridTransferBackend; domain logic
// and the async pipeline depend exclusively on these abstractions.

#include "types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace moe_turbo::prefill::streaming {

class IStreamingEligibilityGate {
public:
    virtual ~IStreamingEligibilityGate() = default;

    virtual StageCapResult resolve_stage_cap(const Config& cfg, const StageCapRequest& req) const noexcept = 0;
    virtual EligibilityDecision evaluate_window(const Config& cfg, const WindowEligibilityRequest& req) const noexcept = 0;
    virtual EligibilityDecision evaluate_layer(const Config& cfg, const LayerEligibilityRequest& req) const noexcept = 0;
};

class IHybridChunkPlanner {
public:
    virtual ~IHybridChunkPlanner() = default;

    virtual std::vector<ChunkSlice> plan_chunks(int n_ahead, int per_slot) const = 0;

    virtual void partition_hybrid_chunk(const std::int32_t* experts, int count, std::size_t gu_step,
                                        std::size_t d_bytes, const std::uint8_t* const* gu_ptrs,
                                        const std::uint8_t* const* d_ptrs, int n_expert,
                                        std::vector<PinnedDmaRun>& gu_runs_out,
                                        std::vector<PinnedDmaRun>& d_runs_out,
                                        std::vector<int>& rest_indices_out) const = 0;

    virtual void coalesce_bounce(const int* rest_slice, std::size_t count,
                                 std::vector<BounceRun>& runs_out) const = 0;
};

class IHybridTransferBackend {
public:
    virtual ~IHybridTransferBackend() = default;

    // Invoked once on the persistent streamer worker thread before any transfer job.
    virtual void on_worker_start() = 0;

    // Executes one hybrid (pinned DMA + planar coalesced bounce) chunk upload onto up_,
    // ending with tail zeroing, cudaEventRecord(ev_agg_ring_ready_[job.slot], up_), and
    // optional WDDM cudaEventQuery kick.
    virtual ChunkTransferMetrics execute_hybrid_transfer(const StreamJob& job) = 0;

    // Invoked on the consumer (main) thread immediately after cudaEventRecord(ev_agg_ring_free_[slot], st_).
    // Returns true if a WDDM kick was issued.
    virtual bool on_consumer_kick_free(int slot) = 0;

    // Synchronizes up_ on the consumer thread during overflow reset, non-ring drain, or shutdown
    // whenever any upload work was submitted since the last sync.
    virtual void sync_upload_stream() = 0;
};

class IStreamingTelemetry {
public:
    virtual ~IStreamingTelemetry() = default;

    virtual void record_fallback(FallbackReason reason) noexcept = 0;
    virtual void record_stage_cap_saved(std::size_t saved_bytes) noexcept = 0;
    virtual void record_window_start() noexcept = 0;
    virtual void record_layer_run() noexcept = 0;
    virtual void record_overflow_reset() noexcept = 0;
    virtual void record_non_ring_drain() noexcept = 0;
    virtual void record_chunk_enqueued(bool cross_layer_prefetched) noexcept = 0;
    virtual void record_chunk_metrics(const ChunkTransferMetrics& metrics) noexcept = 0;
    virtual void record_main_ready_wait(double wait_ms) noexcept = 0;
    virtual void record_consumer_wddm_kick() noexcept = 0;
    virtual TelemetrySnapshot snapshot() const noexcept = 0;
    virtual void reset() noexcept = 0;
};

}  // namespace moe_turbo::prefill::streaming
