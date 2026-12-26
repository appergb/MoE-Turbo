#pragma once

// Single Composition Root for opt-in CUDA Exact-Order Async Sub-Batch Ring Staging
// (MOE_TURBO_AGG_ASYNC_RING=1).
//
// Wires the environment adapter, eligibility gate, exact-order chunk planner,
// telemetry tracker, and async ring scheduler behind their clean-architecture ports.

#include "adapters/env_config.hpp"
#include "domain/ports.hpp"
#include "domain/types.hpp"
#include "eligibility/gate.hpp"
#include "pipeline/async_ring_scheduler.hpp"
#include "planner/exact_chunk_planner.hpp"
#include "telemetry/tracker.hpp"

#include <cstdio>
#include <memory>
#include <vector>

namespace moe_turbo::prefill::aggregate {

class Runtime {
public:
    explicit Runtime(Config cfg) noexcept : cfg_(cfg) {
        if (cfg_.malformed) {
            telemetry_.record_fallback(FallbackReason::MalformedEnv);
        } else if (!cfg_.enabled) {
            telemetry_.record_fallback(FallbackReason::Disabled);
        }
    }

    const Config& config() const noexcept { return cfg_; }
    bool enabled() const noexcept { return cfg_.enabled && !cfg_.malformed; }
    bool trace_enabled() const noexcept { return enabled() && cfg_.trace; }

    IEligibilityGate& gate() noexcept { return gate_; }
    const IEligibilityGate& gate() const noexcept { return gate_; }
    IChunkPlanner& planner() noexcept { return planner_; }
    const IChunkPlanner& planner() const noexcept { return planner_; }
    ITelemetrySink& telemetry() noexcept { return telemetry_; }
    const ITelemetrySink& telemetry() const noexcept { return telemetry_; }

    StageCapResult resolve_stage_cap(const StageCapRequest& req) noexcept {
        const StageCapResult res = gate_.resolve_stage_cap(cfg_, req);
        if (res.applied && res.saved_bytes > 0) {
            telemetry_.record_stage_cap_saved(res.saved_bytes);
        } else if (res.reason != FallbackReason::Eligible && res.reason != FallbackReason::Disabled) {
            telemetry_.record_fallback(res.reason);
        }
        return res;
    }

    EligibilityDecision evaluate_window(const WindowEligibilityRequest& req) noexcept {
        const EligibilityDecision dec = gate_.evaluate_window(cfg_, req);
        if (dec.eligible) {
            telemetry_.record_window_start();
        } else if (dec.reason != FallbackReason::Disabled) {
            telemetry_.record_fallback(dec.reason);
        }
        return dec;
    }

    EligibilityDecision evaluate_layer(const LayerEligibilityRequest& req) noexcept {
        const EligibilityDecision dec = gate_.evaluate_layer(cfg_, req);
        if (!dec.eligible && dec.reason != FallbackReason::Disabled) {
            telemetry_.record_fallback(dec.reason);
        }
        return dec;
    }

    RingPlan plan_layer(const std::vector<SubbatchSpec>& subbatches, int per_slot) {
        const int first_cap = resolve_first_chunk_cap(cfg_, per_slot);
        RingPlan p = planner_.plan(subbatches, per_slot, first_cap, cfg_.ramp_chunks);
        if (p.chunks.empty()) {
            telemetry_.record_layer_skipped_empty();
        } else {
            telemetry_.record_layer_plan(p);
        }
        return p;
    }

    std::unique_ptr<AsyncRingScheduler> create_scheduler(ITransferBackend& backend, int ring_slots,
                                                         std::size_t slot_stride) {
        return std::make_unique<AsyncRingScheduler>(backend, telemetry_, ring_slots, slot_stride, cfg_.wddm_kick);
    }

    void maybe_emit_trace_stderr() const noexcept {
        if (!trace_enabled()) return;
        char buf[512];
        const TelemetrySnapshot s = telemetry_.snapshot();
        if (TelemetryTracker::format_summary(s, buf, sizeof(buf)) > 0) {
            std::fprintf(stderr, "%s\n", buf);
        }
    }

private:
    Config cfg_{};
    EligibilityGate gate_{};
    ExactOrderChunkPlanner planner_{};
    TelemetryTracker telemetry_{};
};

inline Runtime& process_runtime() noexcept {
    static Runtime instance(load_env_config());
    return instance;
}

inline bool async_ring_enabled() noexcept {
    return process_runtime().enabled();
}

}  // namespace moe_turbo::prefill::aggregate
