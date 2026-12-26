#pragma once

// Dependency Inversion ports for Exact-Order Async Sub-Batch Ring Staging.
// All concrete adapters (CUDA stream/event transfer, env parsing, telemetry)
// plug into these interfaces from the single Composition Root (runtime.hpp).

#include "types.hpp"

#include <vector>

namespace moe_turbo::prefill::aggregate {

class IEligibilityGate {
public:
    virtual ~IEligibilityGate() = default;
    virtual StageCapResult resolve_stage_cap(const Config& cfg, const StageCapRequest& req) const noexcept = 0;
    virtual EligibilityDecision evaluate_window(const Config& cfg,
                                                const WindowEligibilityRequest& req) const noexcept = 0;
    virtual EligibilityDecision evaluate_layer(const Config& cfg,
                                               const LayerEligibilityRequest& req) const noexcept = 0;
};

class IChunkPlanner {
public:
    virtual ~IChunkPlanner() = default;
    virtual RingPlan plan(const std::vector<SubbatchSpec>& subbatches, int per_slot, int first_chunk_cap,
                          int ramp_chunks) const = 0;
};

class ITransferBackend {
public:
    virtual ~ITransferBackend() = default;

    /// Called once on the async producer thread before any transfer jobs execute (e.g. cudaSetDevice).
    virtual void on_worker_start() = 0;

    /// Runs on the async producer thread:
    /// 1. Copies job.experts[0..job.expert_count) from host/mapped RAM into bounded pinned bounce buffer(s).
    /// 2. Queues wait on slot's prior ev_agg_ring_free_ (or ev_free_) on upload stream.
    /// 3. Issues contiguous H2D copies into stage_ + job.slot_offset and zero tail memset.
    /// 4. Records ev_agg_ring_ready_[job.slot] on upload stream (plus optional WDDM event query kick).
    virtual TransferMetrics execute_transfer(const TransferJob& job) = 0;

    /// Called on the consumer (main) thread strictly AFTER execute_transfer(job) has returned.
    /// Issues GPU-side stream wait (cudaStreamWaitEvent(st_, ev_agg_ring_ready_[slot], 0)).
    virtual void on_consumer_wait_ready(int slot) = 0;

    /// Called on the consumer (main) thread after all compute kernels reading `slot` are queued on st_.
    /// Records ev_agg_ring_free_[slot] on st_ and optionally kicks WDDM via cudaEventQuery.
    /// Returns true if a WDDM kick was issued.
    virtual bool on_consumer_record_free(int slot, bool wddm_kick) = 0;
};

class ITelemetrySink {
public:
    virtual ~ITelemetrySink() = default;
    virtual void record_fallback(FallbackReason reason) noexcept = 0;
    virtual void record_stage_cap_saved(std::size_t saved_bytes) noexcept = 0;
    virtual void record_window_start() noexcept = 0;
    virtual void record_layer_plan(const RingPlan& plan) noexcept = 0;
    virtual void record_layer_skipped_empty() noexcept = 0;
    virtual void record_transfer_metrics(const TransferMetrics& metrics) noexcept = 0;
    virtual void record_consumer_enqueue_wait(double wait_ms) noexcept = 0;
    virtual void record_consumer_wddm_kick() noexcept = 0;
    virtual void record_in_flight(std::uint32_t in_flight) noexcept = 0;
    virtual TelemetrySnapshot snapshot() const noexcept = 0;
    virtual void reset() noexcept = 0;
};

}  // namespace moe_turbo::prefill::aggregate
