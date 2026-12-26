#pragma once

// Thread-safe observability & bypass counter tracker for opt-in CUDA Prefill
// Hybrid Ring Streaming (MOE_TURBO_PREFILL_STREAMING).

#include "../domain/ports.hpp"
#include "../domain/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace moe_turbo::prefill::streaming {

class StreamingTelemetryTracker final : public IStreamingTelemetry {
public:
    void record_fallback(FallbackReason reason) noexcept override {
        const std::size_t idx = static_cast<std::size_t>(reason);
        if (idx < kFallbackReasonCount) {
            fallbacks_[idx].fetch_add(1u, std::memory_order_relaxed);
        }
    }

    void record_stage_cap_saved(std::size_t saved_bytes) noexcept override {
        stage_cap_applied_.fetch_add(1u, std::memory_order_relaxed);
        stage_cap_saved_bytes_.fetch_add(static_cast<std::uint64_t>(saved_bytes), std::memory_order_relaxed);
    }

    void record_window_start() noexcept override { windows_started_.fetch_add(1u, std::memory_order_relaxed); }

    void record_layer_run() noexcept override { layers_run_.fetch_add(1u, std::memory_order_relaxed); }

    void record_overflow_reset() noexcept override {
        layers_overflow_reset_.fetch_add(1u, std::memory_order_relaxed);
    }

    void record_non_ring_drain() noexcept override { non_ring_drains_.fetch_add(1u, std::memory_order_relaxed); }

    void record_chunk_enqueued(bool cross_layer_prefetched) noexcept override {
        chunks_enqueued_.fetch_add(1u, std::memory_order_relaxed);
        if (cross_layer_prefetched) {
            cross_layer_chunks_.fetch_add(1u, std::memory_order_relaxed);
        }
    }

    void record_chunk_metrics(const ChunkTransferMetrics& m) noexcept override {
        if (m.pinned_experts > 0 && m.bounce_experts == 0) {
            chunks_pure_pinned_.fetch_add(1u, std::memory_order_relaxed);
        } else if (m.pinned_experts > 0 && m.bounce_experts > 0) {
            chunks_mixed_.fetch_add(1u, std::memory_order_relaxed);
        } else if (m.bounce_experts > 0) {
            chunks_pure_bounce_.fetch_add(1u, std::memory_order_relaxed);
        }
        pinned_experts_.fetch_add(m.pinned_experts, std::memory_order_relaxed);
        bounce_experts_.fetch_add(m.bounce_experts, std::memory_order_relaxed);
        pinned_htod_bytes_.fetch_add(m.pinned_htod_bytes, std::memory_order_relaxed);
        pinned_htod_count_.fetch_add(m.pinned_htod_count, std::memory_order_relaxed);
        bounce_htod_bytes_.fetch_add(m.bounce_htod_bytes, std::memory_order_relaxed);
        bounce_htod_count_.fetch_add(m.bounce_htod_count, std::memory_order_relaxed);
        bounce_subchunks_.fetch_add(m.bounce_subchunks, std::memory_order_relaxed);
        worker_wddm_kicks_.fetch_add(m.wddm_kicks, std::memory_order_relaxed);

        std::lock_guard<std::mutex> lk(timing_mu_);
        worker_stage_wait_ms_ += m.worker_stage_wait_ms;
        worker_host_copy_ms_ += m.worker_host_copy_ms;
        worker_submit_ms_ += m.worker_submit_ms;
    }

    void record_main_ready_wait(double wait_ms) noexcept override {
        std::lock_guard<std::mutex> lk(timing_mu_);
        main_ready_wait_ms_ += wait_ms;
    }

    void record_consumer_wddm_kick() noexcept override {
        consumer_wddm_kicks_.fetch_add(1u, std::memory_order_relaxed);
    }

    TelemetrySnapshot snapshot() const noexcept override {
        TelemetrySnapshot s{};
        s.windows_started = windows_started_.load(std::memory_order_relaxed);
        s.layers_run = layers_run_.load(std::memory_order_relaxed);
        s.layers_overflow_reset = layers_overflow_reset_.load(std::memory_order_relaxed);
        s.non_ring_drains = non_ring_drains_.load(std::memory_order_relaxed);
        s.stage_cap_applied = stage_cap_applied_.load(std::memory_order_relaxed);
        s.stage_cap_saved_bytes = stage_cap_saved_bytes_.load(std::memory_order_relaxed);
        s.chunks_enqueued = chunks_enqueued_.load(std::memory_order_relaxed);
        s.chunks_pure_pinned = chunks_pure_pinned_.load(std::memory_order_relaxed);
        s.chunks_mixed = chunks_mixed_.load(std::memory_order_relaxed);
        s.chunks_pure_bounce = chunks_pure_bounce_.load(std::memory_order_relaxed);
        s.cross_layer_chunks = cross_layer_chunks_.load(std::memory_order_relaxed);
        s.pinned_experts = pinned_experts_.load(std::memory_order_relaxed);
        s.bounce_experts = bounce_experts_.load(std::memory_order_relaxed);
        s.pinned_htod_bytes = pinned_htod_bytes_.load(std::memory_order_relaxed);
        s.pinned_htod_count = pinned_htod_count_.load(std::memory_order_relaxed);
        s.bounce_htod_bytes = bounce_htod_bytes_.load(std::memory_order_relaxed);
        s.bounce_htod_count = bounce_htod_count_.load(std::memory_order_relaxed);
        s.bounce_subchunks = bounce_subchunks_.load(std::memory_order_relaxed);
        s.worker_wddm_kicks = worker_wddm_kicks_.load(std::memory_order_relaxed);
        s.consumer_wddm_kicks = consumer_wddm_kicks_.load(std::memory_order_relaxed);
        for (std::size_t i = 0; i < kFallbackReasonCount; ++i) {
            s.fallback_counts[i] = fallbacks_[i].load(std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lk(timing_mu_);
        s.worker_stage_wait_ms = worker_stage_wait_ms_;
        s.worker_host_copy_ms = worker_host_copy_ms_;
        s.worker_submit_ms = worker_submit_ms_;
        s.main_ready_wait_ms = main_ready_wait_ms_;
        return s;
    }

    void reset() noexcept override {
        windows_started_.store(0u, std::memory_order_relaxed);
        layers_run_.store(0u, std::memory_order_relaxed);
        layers_overflow_reset_.store(0u, std::memory_order_relaxed);
        non_ring_drains_.store(0u, std::memory_order_relaxed);
        stage_cap_applied_.store(0u, std::memory_order_relaxed);
        stage_cap_saved_bytes_.store(0u, std::memory_order_relaxed);
        chunks_enqueued_.store(0u, std::memory_order_relaxed);
        chunks_pure_pinned_.store(0u, std::memory_order_relaxed);
        chunks_mixed_.store(0u, std::memory_order_relaxed);
        chunks_pure_bounce_.store(0u, std::memory_order_relaxed);
        cross_layer_chunks_.store(0u, std::memory_order_relaxed);
        pinned_experts_.store(0, std::memory_order_relaxed);
        bounce_experts_.store(0, std::memory_order_relaxed);
        pinned_htod_bytes_.store(0, std::memory_order_relaxed);
        pinned_htod_count_.store(0, std::memory_order_relaxed);
        bounce_htod_bytes_.store(0, std::memory_order_relaxed);
        bounce_htod_count_.store(0, std::memory_order_relaxed);
        bounce_subchunks_.store(0u, std::memory_order_relaxed);
        worker_wddm_kicks_.store(0u, std::memory_order_relaxed);
        consumer_wddm_kicks_.store(0u, std::memory_order_relaxed);
        for (auto& c : fallbacks_) c.store(0u, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(timing_mu_);
        worker_stage_wait_ms_ = 0.0;
        worker_host_copy_ms_ = 0.0;
        worker_submit_ms_ = 0.0;
        main_ready_wait_ms_ = 0.0;
    }

    static int format_summary(const TelemetrySnapshot& s, char* buf, std::size_t cap) noexcept {
        if (!buf || cap == 0) return 0;
        constexpr double kMiB = 1048576.0;
        const double pin_mb = static_cast<double>(s.pinned_htod_bytes) / kMiB;
        const double bnc_mb = static_cast<double>(s.bounce_htod_bytes) / kMiB;
        const double tot_mb = pin_mb + bnc_mb;
        const double saved_mb = static_cast<double>(s.stage_cap_saved_bytes) / kMiB;
        std::uint64_t total_fb = 0;
        for (std::size_t i = 1; i < kFallbackReasonCount; ++i) total_fb += s.fallback_counts[i];
        return std::snprintf(
            buf, cap,
            "moe-turbo: prefill_streaming wins=%llu layers=%llu chunks=%llu(pin=%llu mix=%llu bnc=%llu xlayer=%llu) "
            "exp=%lld(pin=%lld bnc=%lld) htod_mb=%.1f(pin=%.1f bnc=%.1f h2d=%lld) kicks=%llu/%llu "
            "wait_ms(main=%.2f w_pin=%.2f w_copy=%.2f w_sub=%.2f) cap_saved_mb=%.1f ovf=%llu drain=%llu fb=%llu",
            static_cast<unsigned long long>(s.windows_started),
            static_cast<unsigned long long>(s.layers_run),
            static_cast<unsigned long long>(s.chunks_enqueued),
            static_cast<unsigned long long>(s.chunks_pure_pinned),
            static_cast<unsigned long long>(s.chunks_mixed),
            static_cast<unsigned long long>(s.chunks_pure_bounce),
            static_cast<unsigned long long>(s.cross_layer_chunks),
            static_cast<long long>(s.pinned_experts + s.bounce_experts),
            static_cast<long long>(s.pinned_experts),
            static_cast<long long>(s.bounce_experts),
            tot_mb, pin_mb, bnc_mb,
            static_cast<long long>(s.pinned_htod_count + s.bounce_htod_count),
            static_cast<unsigned long long>(s.worker_wddm_kicks),
            static_cast<unsigned long long>(s.consumer_wddm_kicks),
            s.main_ready_wait_ms, s.worker_stage_wait_ms, s.worker_host_copy_ms, s.worker_submit_ms,
            saved_mb,
            static_cast<unsigned long long>(s.layers_overflow_reset),
            static_cast<unsigned long long>(s.non_ring_drains),
            static_cast<unsigned long long>(total_fb));
    }

private:
    std::atomic<std::uint64_t> windows_started_{0u};
    std::atomic<std::uint64_t> layers_run_{0u};
    std::atomic<std::uint64_t> layers_overflow_reset_{0u};
    std::atomic<std::uint64_t> non_ring_drains_{0u};
    std::atomic<std::uint64_t> stage_cap_applied_{0u};
    std::atomic<std::uint64_t> stage_cap_saved_bytes_{0u};
    std::atomic<std::uint64_t> chunks_enqueued_{0u};
    std::atomic<std::uint64_t> chunks_pure_pinned_{0u};
    std::atomic<std::uint64_t> chunks_mixed_{0u};
    std::atomic<std::uint64_t> chunks_pure_bounce_{0u};
    std::atomic<std::uint64_t> cross_layer_chunks_{0u};
    std::atomic<std::int64_t> pinned_experts_{0};
    std::atomic<std::int64_t> bounce_experts_{0};
    std::atomic<std::int64_t> pinned_htod_bytes_{0};
    std::atomic<std::int64_t> pinned_htod_count_{0};
    std::atomic<std::int64_t> bounce_htod_bytes_{0};
    std::atomic<std::int64_t> bounce_htod_count_{0};
    std::atomic<std::uint64_t> bounce_subchunks_{0u};
    std::atomic<std::uint64_t> worker_wddm_kicks_{0u};
    std::atomic<std::uint64_t> consumer_wddm_kicks_{0u};
    std::atomic<std::uint64_t> fallbacks_[kFallbackReasonCount]{};

    mutable std::mutex timing_mu_;
    double worker_stage_wait_ms_ = 0.0;
    double worker_host_copy_ms_ = 0.0;
    double worker_submit_ms_ = 0.0;
    double main_ready_wait_ms_ = 0.0;
};

}  // namespace moe_turbo::prefill::streaming
