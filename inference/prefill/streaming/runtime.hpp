#pragma once

// Single Composition Root for opt-in CUDA Prefill Hybrid Ring Streaming
// (MOE_TURBO_PREFILL_STREAMING, default OFF).
//
// Wires the environment adapter, fail-closed eligibility gate, hybrid chunk/DMA
// planner, lock-free/atomic telemetry tracker, and persistent async ring streamer
// behind their domain ports. Contains zero CUDA/HIP/Windows headers.

#include "adapters/env_config.hpp"
#include "domain/ports.hpp"
#include "domain/types.hpp"
#include "eligibility/gate.hpp"
#include "pipeline/hybrid_ring_streamer.hpp"
#include "planner/hybrid_chunk_planner.hpp"
#include "telemetry/tracker.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>

namespace moe_turbo::prefill::streaming {

class Runtime {
public:
    explicit Runtime(Config cfg) noexcept : cfg_bits_(encode_config(cfg)) {
        if (cfg.malformed) {
            telemetry_.record_fallback(FallbackReason::MalformedEnv);
        }
    }

    // Lock-free hot-path read (< 1 ns, zero CRT getenv lock).
    Config config() const noexcept { return decode_config(cfg_bits_.load(std::memory_order_relaxed)); }

    bool enabled() const noexcept {
        const Config c = config();
        return c.enabled && !c.malformed;
    }

    bool trace_enabled() const noexcept {
        const Config c = config();
        return c.enabled && !c.malformed && c.trace;
    }

    // Explicit reconfiguration hooks for in-process A/B verification harnesses.
    void set_config(Config cfg) noexcept {
        cfg_bits_.store(encode_config(cfg), std::memory_order_relaxed);
        if (cfg.malformed) {
            telemetry_.record_fallback(FallbackReason::MalformedEnv);
        }
    }

    Config reload_from_env() noexcept {
        const Config cfg = load_env_config();
        set_config(cfg);
        return cfg;
    }

    IStreamingEligibilityGate& gate() noexcept { return gate_; }
    const IStreamingEligibilityGate& gate() const noexcept { return gate_; }
    IHybridChunkPlanner& planner() noexcept { return planner_; }
    const IHybridChunkPlanner& planner() const noexcept { return planner_; }
    IStreamingTelemetry& telemetry() noexcept { return telemetry_; }
    const IStreamingTelemetry& telemetry() const noexcept { return telemetry_; }

    StageCapResult resolve_stage_cap(const StageCapRequest& req) noexcept {
        const Config c = config();
        const StageCapResult res = gate_.resolve_stage_cap(c, req);
        if (res.applied && res.saved_bytes > 0) {
            telemetry_.record_stage_cap_saved(res.saved_bytes);
        } else if (res.reason != FallbackReason::Eligible && res.reason != FallbackReason::Disabled) {
            telemetry_.record_fallback(res.reason);
        }
        return res;
    }

    EligibilityDecision evaluate_window(const WindowEligibilityRequest& req) noexcept {
        const Config c = config();
        const EligibilityDecision dec = gate_.evaluate_window(c, req);
        if (dec.eligible) {
            telemetry_.record_window_start();
        } else if (dec.reason != FallbackReason::Disabled) {
            telemetry_.record_fallback(dec.reason);
        }
        return dec;
    }

    EligibilityDecision evaluate_layer(const LayerEligibilityRequest& req) noexcept {
        const Config c = config();
        const EligibilityDecision dec = gate_.evaluate_layer(c, req);
        if (!dec.eligible && dec.reason != FallbackReason::Disabled) {
            telemetry_.record_fallback(dec.reason);
        }
        return dec;
    }

    std::unique_ptr<HybridRingStreamer> create_streamer(IHybridTransferBackend& backend, int ring_slots,
                                                        std::size_t slot_stride, int n_layers) {
        const Config c = config();
        return std::make_unique<HybridRingStreamer>(backend, telemetry_, ring_slots, slot_stride, n_layers,
                                                    c.cross_layer, c.wddm_kick);
    }

    void maybe_emit_trace_stderr() const noexcept {
        if (!trace_enabled()) return;
        char buf[512];
        const TelemetrySnapshot s = telemetry_.snapshot();
        if (StreamingTelemetryTracker::format_summary(s, buf, sizeof(buf)) > 0) {
            std::fprintf(stderr, "%s\n", buf);
        }
    }

private:
    std::atomic<std::uint64_t> cfg_bits_{0u};
    StreamingEligibilityGate gate_{};
    HybridChunkPlanner planner_{};
    StreamingTelemetryTracker telemetry_{};
};

inline Runtime& process_runtime() noexcept {
    static Runtime instance(load_env_config());
    return instance;
}

inline bool streaming_enabled() noexcept {
    return process_runtime().enabled();
}

}  // namespace moe_turbo::prefill::streaming
