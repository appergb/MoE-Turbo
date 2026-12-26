#pragma once

// Persistent asynchronous Hybrid Ring Streamer for CUDA Window-Outer Prefill
// (MOE_TURBO_PREFILL_STREAMING, default OFF).
//
// Decouples the main compute thread (st_, Phase A, CSR building, MMQ/SwiGLU/gather)
// from host bounce staging and H2D submission (up_, h_stage_[0/1], ev_stage_[0/1],
// stagers_) while preserving 100% bit-for-bit identical L.ahead chunk boundaries and
// CudaAggRingStageHooks reduction order.

#include "../domain/ports.hpp"
#include "../domain/types.hpp"
#include "../planner/hybrid_chunk_planner.hpp"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace moe_turbo::prefill::streaming {

struct LayerPlanView {
    const std::int32_t* experts = nullptr;
    int count = 0;
    int per_slot = 0;
    bool eligible = false;
};

class HybridRingStreamer {
public:
    using PlannerFn = std::function<LayerPlanView(int)>;

    // RAII window guard ensuring deterministic worker join & stream drain on exception unwind.
    class WindowScope {
    public:
        explicit WindowScope(HybridRingStreamer* streamer) noexcept : streamer_(streamer) {}

        ~WindowScope() noexcept {
            if (streamer_ && !finished_) {
                try {
                    streamer_->shutdown(/*rethrow_error=*/false);
                } catch (...) {
                }
            }
        }

        WindowScope(const WindowScope&) = delete;
        WindowScope& operator=(const WindowScope&) = delete;

        void finish() {
            if (streamer_ && !finished_) {
                finished_ = true;
                streamer_->shutdown(/*rethrow_error=*/true);
            }
        }

        void cancel_nothrow() noexcept {
            if (streamer_ && !finished_) {
                finished_ = true;
                try {
                    streamer_->shutdown(/*rethrow_error=*/false);
                } catch (...) {
                }
            }
        }

    private:
        HybridRingStreamer* streamer_ = nullptr;
        bool finished_ = false;
    };

    HybridRingStreamer(IHybridTransferBackend& backend, IStreamingTelemetry& telemetry, int k_slots,
                       std::size_t slot_stride, int n_layers, bool cross_layer, bool wddm_kick)
        : backend_(backend),
          telemetry_(telemetry),
          k_slots_(k_slots),
          slot_stride_(slot_stride),
          n_layers_(n_layers > 0 ? n_layers : 0),
          cross_layer_(cross_layer),
          wddm_kick_(wddm_kick),
          planned_(static_cast<std::size_t>(n_layers_), 0u),
          layer_eligible_(static_cast<std::size_t>(n_layers_), 0u),
          layer_experts_(static_cast<std::size_t>(n_layers_)),
          layer_chunks_(static_cast<std::size_t>(n_layers_)),
          layer_enqueued_(static_cast<std::size_t>(n_layers_), 0),
          queued_(static_cast<std::size_t>(n_layers_)) {
        if (k_slots_ < kRingSlotsMin || k_slots_ > kRingSlotsMax) {
            throw std::invalid_argument("prefill-streaming: ring_slots out of [2, 4]");
        }
        if (slot_stride_ == 0 || n_layers_ <= 0) {
            throw std::invalid_argument("prefill-streaming: invalid slot_stride or n_layers");
        }
        worker_ = std::thread([this]() { worker_loop(); });
    }

    ~HybridRingStreamer() noexcept {
        try {
            shutdown(/*rethrow_error=*/false);
        } catch (...) {
        }
    }

    HybridRingStreamer(const HybridRingStreamer&) = delete;
    HybridRingStreamer& operator=(const HybridRingStreamer&) = delete;

    int ring_slots() const noexcept { return k_slots_; }
    std::size_t slot_stride() const noexcept { return slot_stride_; }
    int num_layers() const noexcept { return n_layers_; }

    // Non-blocking pre-Phase-A preparation for layer `il`:
    // Plans layer `il` on the main thread (if not already cross-layer planned) and enqueues
    // chunks of `il` ONLY (never `il+1`, since has_overflow is unknown until routing finishes).
    // Returns the total chunk count for layer `il`.
    int prepare_layer(int il, const PlannerFn& planner) {
        rethrow_if_worker_error();
        ensure_planned(il, planner);
        if (il < 0 || il >= n_layers_ || !layer_eligible_[static_cast<std::size_t>(il)]) {
            return 0;
        }
        telemetry_.record_layer_run();
        const int n_chunks = static_cast<int>(layer_chunks_[static_cast<std::size_t>(il)].size());
        while (layer_enqueued_[static_cast<std::size_t>(il)] < n_chunks && can_enqueue()) {
            enqueue_next_for(il, /*cross_layer_prefetched=*/false, planner);
        }
        return n_chunks;
    }

    // Invoked before cached experts run inside cuda_moe_rows_agg once has_overflow is known.
    void before_cached(int il, int next_il, bool has_overflow, const PlannerFn& planner) {
        rethrow_if_worker_error();
        const int la_il = (cross_layer_ && !has_overflow) ? next_il : -1;
        fill_lookahead(il, la_il, planner);
    }

    // Ensures chunk `ci` of layer `il` is enqueued, fills lookahead up to K in-flight, and
    // waits until the worker thread has recorded ev_agg_ring_ready_[slot] on up_.
    SlotChunk acquire_chunk(int il, int ci, int next_il, bool has_overflow, const PlannerFn& planner) {
        rethrow_if_worker_error();
        if (il < 0 || il >= n_layers_) {
            throw std::logic_error("prefill-streaming: layer index out of range in acquire_chunk");
        }
        ensure_planned(il, planner);
        while (layer_enqueued_[static_cast<std::size_t>(il)] <= ci) {
            if (!enqueue_next_for(il, /*cross_layer_prefetched=*/false, planner)) {
                throw std::logic_error("prefill-streaming: failed to enqueue requested chunk");
            }
        }
        const int la_il = (cross_layer_ && !has_overflow) ? next_il : -1;
        fill_lookahead(il, la_il, planner);

        const QueuedTicket ticket = queued_[static_cast<std::size_t>(il)][static_cast<std::size_t>(ci)];

        const auto tw0 = std::chrono::steady_clock::now();
        bool waited = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (slot_ready_gen_[ticket.slot] < ticket.gen && !worker_err_ && !stop_) {
                waited = true;
                cv_main_.wait(lk, [&]() {
                    return slot_ready_gen_[ticket.slot] >= ticket.gen || worker_err_ != nullptr || stop_;
                });
            }
            if (worker_err_) {
                std::exception_ptr err = worker_err_;
                worker_err_ = nullptr;
                lk.unlock();
                std::rethrow_exception(err);
            }
            if (slot_ready_gen_[ticket.slot] < ticket.gen) {
                lk.unlock();
                throw std::logic_error("prefill-streaming: worker stopped before slot became ready");
            }
        }
        if (waited) {
            const auto tw1 = std::chrono::steady_clock::now();
            const double wait_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
            pending_main_ready_wait_ms_ += wait_ms;
            telemetry_.record_main_ready_wait(wait_ms);
        }
        return SlotChunk{ticket.slot, ticket.offset, ticket.count};
    }

    // Invoked immediately after consumer records ev_agg_ring_free_[slot] on st_.
    void release_chunk(int il, int slot, int next_il, bool has_overflow, const PlannerFn& planner) {
        if (slot < 0 || slot >= k_slots_) {
            throw std::logic_error("prefill-streaming: invalid slot index in release_chunk");
        }
        if (wddm_kick_ && backend_.on_consumer_kick_free(slot)) {
            telemetry_.record_consumer_wddm_kick();
        }
        slot_busy_[slot] = false;
        slot_used_[slot] = true;
        if (in_flight_ > 0) --in_flight_;
        const int la_il = (cross_layer_ && !has_overflow) ? next_il : -1;
        fill_lookahead(il, la_il, planner);
    }

    void finish_layer(int il) {
        if (il >= 0 && il < n_layers_) {
            const std::size_t idx = static_cast<std::size_t>(il);
            queued_[idx].clear();
            layer_experts_[idx].clear();
            layer_chunks_[idx].clear();
        }
    }

    void reset_for_overflow() {
        drain_worker_idle(/*rethrow_error=*/true);
        if (any_up_work_) {
            backend_.sync_upload_stream();
            any_up_work_ = false;
        }
        reset_ring_state();
        telemetry_.record_overflow_reset();
    }

    void drain_for_non_ring() {
        const bool had_work = any_up_work_ || in_flight_ > 0;
        drain_worker_idle(/*rethrow_error=*/true);
        if (any_up_work_) {
            backend_.sync_upload_stream();
            any_up_work_ = false;
        }
        if (had_work) {
            reset_ring_state();
            telemetry_.record_non_ring_drain();
        }
    }

    struct DrainedMetrics {
        ChunkTransferMetrics transfer{};
        double main_ready_wait_ms = 0.0;
    };

    DrainedMetrics drain_metrics() noexcept {
        DrainedMetrics out{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            out.transfer = pending_metrics_;
            pending_metrics_ = ChunkTransferMetrics{};
        }
        out.main_ready_wait_ms = pending_main_ready_wait_ms_;
        pending_main_ready_wait_ms_ = 0.0;
        return out;
    }

    void shutdown(bool rethrow_error = true) {
        if (joined_) {
            if (rethrow_error) rethrow_if_worker_error();
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            queue_.clear();
        }
        cv_worker_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
        joined_ = true;

        std::exception_ptr sync_err;
        if (any_up_work_) {
            any_up_work_ = false;
            try {
                backend_.sync_upload_stream();
            } catch (...) {
                if (rethrow_error) sync_err = std::current_exception();
            }
        }

        std::exception_ptr worker_err;
        {
            std::lock_guard<std::mutex> lk(mu_);
            worker_err = worker_err_;
            worker_err_ = nullptr;
        }
        if (rethrow_error) {
            if (worker_err) std::rethrow_exception(worker_err);
            if (sync_err) std::rethrow_exception(sync_err);
        }
    }

private:
    struct QueuedTicket {
        int slot = 0;
        int offset = 0;
        int count = 0;
        std::uint64_t gen = 0;
    };

    void rethrow_if_worker_error() {
        std::exception_ptr err;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (worker_err_) {
                err = worker_err_;
                worker_err_ = nullptr;
            }
        }
        if (err) std::rethrow_exception(err);
    }

    void ensure_planned(int il, const PlannerFn& planner) {
        if (il < 0 || il >= n_layers_) return;
        const std::size_t idx = static_cast<std::size_t>(il);
        if (planned_[idx]) return;
        planned_[idx] = 1u;
        layer_enqueued_[idx] = 0;
        queued_[idx].clear();
        layer_experts_[idx].clear();
        layer_chunks_[idx].clear();
        layer_eligible_[idx] = 0u;
        if (!planner) return;
        const LayerPlanView view = planner(il);
        if (!view.eligible || view.per_slot <= 0) return;
        layer_eligible_[idx] = 1u;
        if (view.experts && view.count > 0) {
            layer_experts_[idx].assign(view.experts, view.experts + view.count);
            layer_chunks_[idx] = plan_balanced_ring_chunks(view.count, view.per_slot);
            queued_[idx].reserve(layer_chunks_[idx].size());
        }
    }

    bool can_enqueue() const noexcept {
        if (joined_ || in_flight_ >= k_slots_) return false;
        const int s = next_slot_ % k_slots_;
        return !slot_busy_[s];
    }

    bool enqueue_next_for(int target_il, bool cross_layer_prefetched, const PlannerFn& planner) {
        if (target_il < 0 || target_il >= n_layers_ || !can_enqueue()) return false;
        ensure_planned(target_il, planner);
        const std::size_t idx = static_cast<std::size_t>(target_il);
        if (!layer_eligible_[idx]) return false;
        const int ci = layer_enqueued_[idx];
        const auto& chunks = layer_chunks_[idx];
        if (ci >= static_cast<int>(chunks.size())) return false;

        const ChunkSlice ch = chunks[static_cast<std::size_t>(ci)];
        const int s = next_slot_ % k_slots_;
        const std::uint64_t gen = ++ticket_seq_;

        StreamJob job{};
        job.layer_idx = target_il;
        job.chunk_idx = ci;
        job.slot = s;
        job.slot_offset = static_cast<std::size_t>(s) * slot_stride_;
        job.wait_slot_free = slot_used_[s];
        if (!slot_used_[s] && need_ev_free_on_fresh_) {
            job.wait_ev_free = true;
            need_ev_free_on_fresh_ = false;
        }
        job.cross_layer_prefetched = cross_layer_prefetched;
        job.ticket_gen = gen;
        const auto& exp_src = layer_experts_[idx];
        job.experts.assign(exp_src.begin() + static_cast<std::ptrdiff_t>(ch.offset),
                           exp_src.begin() + static_cast<std::ptrdiff_t>(ch.offset + ch.count));

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (worker_err_) {
                std::exception_ptr err = worker_err_;
                worker_err_ = nullptr;
                std::rethrow_exception(err);
            }
            if (stop_) {
                throw std::logic_error("prefill-streaming: enqueue after shutdown");
            }
            queue_.push_back(std::move(job));
        }
        cv_worker_.notify_one();

        any_up_work_ = true;
        slot_busy_[s] = true;
        ++next_slot_;
        ++in_flight_;
        queued_[idx].push_back(QueuedTicket{s, ch.offset, ch.count, gen});
        ++layer_enqueued_[idx];
        telemetry_.record_chunk_enqueued(cross_layer_prefetched);
        return true;
    }

    void fill_lookahead(int cur_il, int next_il, const PlannerFn& planner) {
        while (in_flight_ < k_slots_ && can_enqueue()) {
            if (enqueue_next_for(cur_il, /*cross_layer_prefetched=*/false, planner)) continue;
            if (next_il >= 0 && next_il < n_layers_ &&
                enqueue_next_for(next_il, /*cross_layer_prefetched=*/true, planner)) {
                continue;
            }
            break;
        }
    }

    void drain_worker_idle(bool rethrow_error) {
        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_main_.wait(lk, [&]() {
                return (queue_.empty() && !worker_busy_) || worker_err_ != nullptr || stop_;
            });
            if (worker_err_) {
                err = worker_err_;
                worker_err_ = nullptr;
            }
        }
        if (rethrow_error && err) {
            std::rethrow_exception(err);
        }
    }

    void reset_ring_state() {
        in_flight_ = 0;
        next_slot_ = 0;
        for (int s = 0; s < kRingSlotsMax; ++s) {
            slot_used_[s] = false;
            slot_busy_[s] = false;
        }
        for (int il = 0; il < n_layers_; ++il) {
            const std::size_t idx = static_cast<std::size_t>(il);
            planned_[idx] = 0u;
            layer_eligible_[idx] = 0u;
            layer_experts_[idx].clear();
            layer_chunks_[idx].clear();
            layer_enqueued_[idx] = 0;
            queued_[idx].clear();
        }
        need_ev_free_on_fresh_ = true;
    }

    void worker_loop() noexcept {
        try {
            backend_.on_worker_start();
        } catch (...) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                worker_err_ = std::current_exception();
                stop_ = true;
                queue_.clear();
                worker_busy_ = false;
            }
            cv_main_.notify_all();
            return;
        }

        for (;;) {
            StreamJob job{};
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_worker_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) break;
                if (stop_) break;
                job = std::move(queue_.front());
                queue_.pop_front();
                worker_busy_ = true;
            }

            ChunkTransferMetrics m{};
            try {
                m = backend_.execute_hybrid_transfer(job);
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    worker_err_ = std::current_exception();
                    stop_ = true;
                    queue_.clear();
                    worker_busy_ = false;
                }
                cv_main_.notify_all();
                return;
            }

            telemetry_.record_chunk_metrics(m);
            {
                std::lock_guard<std::mutex> lk(mu_);
                slot_ready_gen_[job.slot] = job.ticket_gen;
                pending_metrics_.add(m);
                worker_busy_ = false;
            }
            cv_main_.notify_all();
        }
    }

    IHybridTransferBackend& backend_;
    IStreamingTelemetry& telemetry_;
    int k_slots_ = kRingSlotsDefault;
    std::size_t slot_stride_ = 0;
    int n_layers_ = 0;
    bool cross_layer_ = true;
    bool wddm_kick_ = true;

    // Consumer-thread-only scheduling state.
    int next_slot_ = 0;
    int in_flight_ = 0;
    std::uint64_t ticket_seq_ = 0;
    bool slot_used_[kRingSlotsMax] = {};
    bool slot_busy_[kRingSlotsMax] = {};
    bool need_ev_free_on_fresh_ = false;
    bool any_up_work_ = false;
    bool joined_ = false;
    double pending_main_ready_wait_ms_ = 0.0;
    std::vector<std::uint8_t> planned_;
    std::vector<std::uint8_t> layer_eligible_;
    std::vector<std::vector<std::int32_t>> layer_experts_;
    std::vector<std::vector<ChunkSlice>> layer_chunks_;
    std::vector<int> layer_enqueued_;
    std::vector<std::vector<QueuedTicket>> queued_;

    // Shared synchronization state protected by mu_.
    std::mutex mu_;
    std::condition_variable cv_worker_;
    std::condition_variable cv_main_;
    std::deque<StreamJob> queue_;
    bool worker_busy_ = false;
    bool stop_ = false;
    std::exception_ptr worker_err_;
    std::uint64_t slot_ready_gen_[kRingSlotsMax] = {};
    ChunkTransferMetrics pending_metrics_{};

    std::thread worker_;
};

}  // namespace moe_turbo::prefill::streaming
