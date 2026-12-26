#pragma once

// Bounded single-producer async ring scheduler for Exact-Order Sub-Batch Staging.
//
// Synchronization invariants (deadlock-free and race-free across host threads):
//   1. Producer owns host->pinned bounce copies + upload stream (up_) + ev_agg_ring_ready_[s].
//   2. Consumer owns compute stream (st_) + ev_agg_ring_free_[s] + ring slot allocation.
//   3. Happens-before (Consumer -> Producer): Consumer records ev_agg_ring_free_[s] on st_
//      BEFORE marking slot `s` free and pushing a new job for slot `s` under mu_.
//      Producer pops the job under mu_ and queues cudaStreamWaitEvent(up_, ev_agg_ring_free_[s]).
//   4. Happens-before (Producer -> Consumer): Producer calls cudaEventRecord(ev_agg_ring_ready_[s], up_)
//      BEFORE advancing completed_job_id_ = job.job_id under mu_ and notifying cv_.
//      Consumer waits until completed_job_id_ >= job_id BEFORE calling
//      cudaStreamWaitEvent(st_, ev_agg_ring_ready_[s]).
//   5. Exception & lifetime safety: LayerScope RAII guard cancels unpopped queue items and
//      waits until !worker_busy_ BEFORE the caller's stack-local RingPlan is destroyed.

#include "../domain/ports.hpp"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace moe_turbo::prefill::aggregate {

class AsyncRingScheduler {
public:
    class LayerScope {
    public:
        explicit LayerScope(AsyncRingScheduler& sched) noexcept : sched_(sched) {}
        ~LayerScope() noexcept {
            if (!committed_) {
                sched_.cancel_and_drain_layer();
            }
        }
        void commit() noexcept { committed_ = true; }

        LayerScope(const LayerScope&) = delete;
        LayerScope& operator=(const LayerScope&) = delete;

    private:
        AsyncRingScheduler& sched_;
        bool committed_ = false;
    };

    AsyncRingScheduler(ITransferBackend& backend, ITelemetrySink& telemetry, int ring_slots,
                       std::size_t slot_stride, bool wddm_kick)
        : backend_(backend),
          telemetry_(telemetry),
          K_(ring_slots),
          slot_stride_(slot_stride),
          wddm_kick_(wddm_kick) {
        if (K_ < kMinRingSlots || K_ > kMaxRingSlots || slot_stride_ == 0) {
            throw std::invalid_argument("AsyncRingScheduler: invalid ring_slots or slot_stride");
        }
    }

    ~AsyncRingScheduler() noexcept { shutdown(); }

    AsyncRingScheduler(const AsyncRingScheduler&) = delete;
    AsyncRingScheduler& operator=(const AsyncRingScheduler&) = delete;

    int ring_slots() const noexcept { return K_; }
    std::size_t slot_stride() const noexcept { return slot_stride_; }
    int in_flight() const noexcept { return in_flight_; }

    bool can_submit() const noexcept {
        if (in_flight_ >= K_) return false;
        const int s = next_slot_ % K_;
        return !slot_busy_[s];
    }

    ScheduledChunk submit_chunk(int layer_idx, int chunk_idx, const std::int32_t* experts, int expert_count) {
        if (!experts || expert_count <= 0) {
            throw std::invalid_argument("AsyncRingScheduler::submit_chunk: empty expert list");
        }
        if (in_flight_ >= K_) {
            throw std::logic_error("AsyncRingScheduler::submit_chunk: ring full");
        }
        const int s = next_slot_ % K_;
        if (slot_busy_[s]) {
            throw std::logic_error("AsyncRingScheduler::submit_chunk: target ring slot still busy");
        }

        ensure_started();

        const bool wait_free = slot_used_[s];
        bool wait_ev_free = false;
        if (!wait_free && need_ev_free_on_fresh_) {
            wait_ev_free = true;
            need_ev_free_on_fresh_ = false;
        }

        std::uint64_t jid = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (worker_error_) {
                std::exception_ptr err = worker_error_;
                lk.unlock();
                std::rethrow_exception(err);
            }
            if (stop_) {
                throw std::logic_error("AsyncRingScheduler::submit_chunk: scheduler stopped");
            }
            jid = next_job_id_++;
            TransferJob job{};
            job.job_id = jid;
            job.layer_idx = layer_idx;
            job.chunk_idx = chunk_idx;
            job.slot = s;
            job.wait_slot_free = wait_free;
            job.wait_ev_free = wait_ev_free;
            job.experts = experts;
            job.expert_count = expert_count;
            job.slot_offset = static_cast<std::size_t>(s) * slot_stride_;
            queue_.push_back(job);
        }

        ++next_slot_;
        ++in_flight_;
        slot_busy_[s] = true;
        telemetry_.record_in_flight(static_cast<std::uint32_t>(in_flight_));
        cv_.notify_one();
        return ScheduledChunk{jid, s, chunk_idx};
    }

    void acquire_for_compute(const ScheduledChunk& sc) {
        using Clock = std::chrono::steady_clock;
        const Clock::time_point t0 = Clock::now();
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return completed_job_id_ >= sc.job_id || worker_error_ != nullptr || stop_; });
            if (worker_error_) {
                queue_.clear();
                cv_.wait(lk, [&]() { return !worker_busy_; });
                std::exception_ptr err = worker_error_;
                lk.unlock();
                std::rethrow_exception(err);
            }
            if (completed_job_id_ < sc.job_id) {
                throw std::runtime_error("AsyncRingScheduler: stopped before job completed enqueue");
            }
        }
        const double wait_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        telemetry_.record_consumer_enqueue_wait(wait_ms);
        backend_.on_consumer_wait_ready(sc.slot);
    }

    void release_after_compute(int slot) {
        if (slot < 0 || slot >= K_) {
            throw std::out_of_range("AsyncRingScheduler::release_after_compute: slot out of range");
        }
        const bool kicked = backend_.on_consumer_record_free(slot, wddm_kick_);
        if (kicked) telemetry_.record_consumer_wddm_kick();
        slot_busy_[slot] = false;
        slot_used_[slot] = true;
        if (in_flight_ > 0) --in_flight_;
    }

    TransferMetrics drain_pending_metrics() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        TransferMetrics out = pending_metrics_;
        pending_metrics_ = TransferMetrics{};
        return out;
    }

    void cancel_and_drain_layer() noexcept {
        if (started_) {
            std::unique_lock<std::mutex> lk(mu_);
            queue_.clear();
            cv_.wait(lk, [&]() { return !worker_busy_; });
        }
        in_flight_ = 0;
        for (int s = 0; s < kMaxRingSlots; ++s) {
            slot_busy_[s] = false;
        }
    }

    void reset_after_non_ring() noexcept {
        cancel_and_drain_layer();
        next_slot_ = 0;
        for (int s = 0; s < kMaxRingSlots; ++s) {
            slot_used_[s] = false;
            slot_busy_[s] = false;
        }
        need_ev_free_on_fresh_ = true;
    }

    void shutdown() noexcept {
        if (!started_) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            queue_.clear();
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        started_ = false;
        in_flight_ = 0;
        for (int s = 0; s < kMaxRingSlots; ++s) {
            slot_busy_[s] = false;
        }
    }

private:
    void ensure_started() {
        if (started_) return;
        stop_ = false;
        worker_error_ = nullptr;
        worker_ = std::thread([this]() { worker_loop(); });
        started_ = true;
    }

    void worker_loop() noexcept {
        try {
            backend_.on_worker_start();
        } catch (...) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                worker_error_ = std::current_exception();
                queue_.clear();
            }
            cv_.notify_all();
            return;
        }

        for (;;) {
            TransferJob job{};
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
                if (queue_.empty()) {
                    if (stop_) break;
                    continue;
                }
                if (worker_error_) {
                    queue_.clear();
                    break;
                }
                job = queue_.front();
                queue_.pop_front();
                worker_busy_ = true;
            }

            TransferMetrics m{};
            std::exception_ptr err = nullptr;
            try {
                m = backend_.execute_transfer(job);
            } catch (...) {
                err = std::current_exception();
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                worker_busy_ = false;
                if (err) {
                    worker_error_ = err;
                    queue_.clear();
                } else {
                    completed_job_id_ = job.job_id;
                    pending_metrics_.accumulate(m);
                }
            }
            cv_.notify_all();
            if (err) break;
        }
    }

    ITransferBackend& backend_;
    ITelemetrySink& telemetry_;
    int K_ = kDefaultRingSlots;
    std::size_t slot_stride_ = 0;
    bool wddm_kick_ = true;

    // Consumer-only state (main thread):
    int next_slot_ = 0;
    int in_flight_ = 0;
    bool slot_used_[kMaxRingSlots] = {};
    bool slot_busy_[kMaxRingSlots] = {};
    bool need_ev_free_on_fresh_ = false;
    bool started_ = false;

    // Synchronized handoff state (guarded by mu_):
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<TransferJob> queue_;
    std::uint64_t next_job_id_ = 1;
    std::uint64_t completed_job_id_ = 0;
    bool worker_busy_ = false;
    bool stop_ = false;
    std::exception_ptr worker_error_{};
    TransferMetrics pending_metrics_{};
    std::thread worker_;
};

}  // namespace moe_turbo::prefill::aggregate
