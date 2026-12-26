#pragma once

// Allocation-free telemetry tracker and human-readable diagnostic summary
// formatter for Exact-Order Async Sub-Batch Ring Staging.

#include "../domain/ports.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace moe_turbo::prefill::aggregate {

class TelemetryTracker final : public ITelemetrySink {
public:
    void record_fallback(FallbackReason reason) noexcept override {
        const auto idx = static_cast<std::size_t>(reason);
        if (idx < static_cast<std::size_t>(FallbackReason::Count)) {
            ++snap_.fallback_counts[idx];
        }
        snap_.last_fallback = reason;
    }

    void record_stage_cap_saved(std::size_t saved_bytes) noexcept override {
        snap_.stage_cap_saved_bytes += static_cast<std::uint64_t>(saved_bytes);
    }

    void record_window_start() noexcept override { ++snap_.windows_active; }

    void record_layer_plan(const RingPlan& plan) noexcept override {
        ++snap_.layers_pipelined;
        snap_.total_chunks += static_cast<std::uint64_t>(plan.chunks.size());
        snap_.total_subbatches += static_cast<std::uint64_t>(plan.total_subbatches);
        snap_.segmented_subbatches += static_cast<std::uint64_t>(plan.segmented_subbatches);
        snap_.heavy_dedup_saved += static_cast<std::uint64_t>(plan.heavy_dedup_saved);
        snap_.experts_staged += static_cast<std::uint64_t>(plan.total_unique_experts_staged);
    }

    void record_layer_skipped_empty() noexcept override { ++snap_.layers_skipped_empty; }

    void record_transfer_metrics(const TransferMetrics& metrics) noexcept override {
        snap_.htod_bytes += metrics.htod_bytes;
        snap_.htod_count += metrics.htod_count;
        snap_.producer_stage_wait_ms += metrics.stage_wait_ms;
        snap_.producer_host_copy_ms += metrics.host_copy_ms;
        snap_.wddm_kicks += metrics.wddm_kicks;
    }

    void record_consumer_enqueue_wait(double wait_ms) noexcept override {
        if (wait_ms > 0.0) snap_.consumer_enqueue_wait_ms += wait_ms;
    }

    void record_consumer_wddm_kick() noexcept override { ++snap_.wddm_kicks; }

    void record_in_flight(std::uint32_t in_flight) noexcept override {
        if (in_flight > snap_.max_in_flight) snap_.max_in_flight = in_flight;
    }

    TelemetrySnapshot snapshot() const noexcept override { return snap_; }

    void reset() noexcept override { snap_ = TelemetrySnapshot{}; }

    static int format_summary(const TelemetrySnapshot& s, char* buf, std::size_t cap) noexcept {
        if (!buf || cap == 0) return 0;
        const double htod_mib = static_cast<double>(s.htod_bytes) / (1024.0 * 1024.0);
        const double cap_saved_mib = static_cast<double>(s.stage_cap_saved_bytes) / (1024.0 * 1024.0);
        return std::snprintf(
            buf, cap,
            "moe-turbo: agg-async-ring: win=%llu layers=%llu empty=%llu chunks=%llu sbs=%llu seg_sbs=%llu "
            "dedup=%llu experts=%llu htod_mib=%.1f htod_ops=%lld cap_saved_mib=%.1f "
            "copy_ms=%.2f stage_wait_ms=%.2f enq_wait_ms=%.2f kicks=%llu max_q=%u last_fb=%s",
            static_cast<unsigned long long>(s.windows_active),
            static_cast<unsigned long long>(s.layers_pipelined),
            static_cast<unsigned long long>(s.layers_skipped_empty),
            static_cast<unsigned long long>(s.total_chunks),
            static_cast<unsigned long long>(s.total_subbatches),
            static_cast<unsigned long long>(s.segmented_subbatches),
            static_cast<unsigned long long>(s.heavy_dedup_saved),
            static_cast<unsigned long long>(s.experts_staged),
            htod_mib,
            static_cast<long long>(s.htod_count),
            cap_saved_mib,
            s.producer_host_copy_ms,
            s.producer_stage_wait_ms,
            s.consumer_enqueue_wait_ms,
            static_cast<unsigned long long>(s.wddm_kicks),
            static_cast<unsigned>(s.max_in_flight),
            fallback_reason_name(s.last_fallback));
    }

private:
    TelemetrySnapshot snap_{};
};

}  // namespace moe_turbo::prefill::aggregate
