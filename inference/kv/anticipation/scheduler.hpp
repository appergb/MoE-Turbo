#pragma once

#include "inference/kv/anticipation/coalescer.hpp"
#include "inference/kv/anticipation/config.hpp"
#include "inference/kv/anticipation/metrics.hpp"
#include "inference/kv/anticipation/ports.hpp"
#include "inference/kv/anticipation/predictor.hpp"
#include "inference/kv/anticipation/staging_pool.hpp"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace moe_turbo::kv::anticipation {

struct ExactLookahead {
    std::int32_t layer = -1;
    const std::int32_t* blocks = nullptr;
    std::size_t count = 0;
    HintSource source = HintSource::exact_substep;
};

struct GatherSummary {
    std::size_t demanded = 0;
    std::size_t reuse_hits = 0;
    std::size_t ready_hits = 0;
    std::size_t late_joins = 0;
    std::size_t on_demand = 0;
};

// Budget-constrained, demand-prioritized, cancellation-safe asynchronous KV
// anticipation and batch-read orchestrator.
//
// Core guarantees:
// 1. Default OFF (`!config.active()`): performs pure demand reads + optional reuse,
//    issuing zero speculative I/Os.
// 2. Lossless & bit-exact: never alters sparse block selection or count, never skips
//    a demanded block, scatters every verified block to its exact original index,
//    and repairs any misprediction or speculative cancellation via real demand reads.
// 3. Hot-page safe: anticipated blocks live strictly in a bounded pageable
//    AnticipationStagingPool and never enter HotProtectedReuseCache until demanded.
// 4. Observable: strictly distinguishes issued vs true ready_hit (completed BEFORE
//    demand entered) vs late_join vs wasted_evicted vs wasted_invalidated vs cancelled.
// 5. Thread-safe & lifecycle-safe: single-waiter condition-variable progress loop
//    never holds mutexes across blocking I/O; chunk version + CancelIoEx + drain
//    prevent stale data publication and buffer use-after-free.
class AnticipationScheduler {
public:
    AnticipationScheduler(const AnticipationConfig& config, BlockStoragePort& storage,
                          const ChunkStatePort& chunks, const ChecksumPort& checksum)
        : config_(config),
          storage_(storage),
          chunks_(chunks),
          checksum_(checksum),
          staging_(config.active() ? config.staging_budget_bytes : 0),
          reuse_(config.reuse_budget_bytes, chunks.block_bytes(), config.hot_probation_percent),
          predictor_(chunks.layer_count(), config) {
        config_.validate();
        const std::size_t storage_cap = storage_.max_inflight();
        effective_max_inflight_ = std::min(config_.max_inflight_io, storage_cap);
        if (effective_max_inflight_ == 0) {
            throw std::invalid_argument("kv::anticipation: storage max_inflight must be >= 1");
        }
        effective_demand_reserve_ = std::min(config_.demand_reserve_io, effective_max_inflight_);
        effective_anticipation_ceiling_ =
            config_.active() && effective_max_inflight_ > effective_demand_reserve_
                ? effective_max_inflight_ - effective_demand_reserve_
                : 0;
    }

    ~AnticipationScheduler() { close(); }

    AnticipationScheduler(const AnticipationScheduler&) = delete;
    AnticipationScheduler& operator=(const AnticipationScheduler&) = delete;

    const AnticipationConfig& config() const noexcept { return config_; }
    bool active() const noexcept { return config_.active(); }

    // Non-blocking exact pre-anticipation (e.g., QKV-overlap before wq/wk/wv/attn_store,
    // or standalone exact lookahead submission). Returns number of blocks actually submitted.
    std::size_t submit_exact(std::int32_t layer, const std::int32_t* blocks, std::size_t count,
                             HintSource source = HintSource::exact_qkv_overlap) {
        if (!config_.active() || count == 0 || !blocks || config_.max_exact_hints == 0) return 0;
        std::unique_lock<std::mutex> lock(mu_);
        if (closed_) return 0;
        poll_all_locked();
        return submit_exact_locked(layer, blocks, count, source, nullptr, 0, -1, false);
    }

    // Main real-demand gather path. Resolves every sealed block in `blocks[0..count)`
    // into `output + i * block_bytes` in the exact caller order, while overlapping
    // exact future-substep and/or inter-layer anticipation within strict budgets.
    GatherSummary gather(std::int32_t layer, const std::int32_t* blocks, std::size_t count,
                         std::uint8_t* output, ExactLookahead exact_next = {},
                         std::int32_t next_qsa_layer = -1) {
        if (count > 0 && (!blocks || !output)) {
            throw std::invalid_argument("kv::anticipation::gather: missing block list or output");
        }
        if (exact_next.count > 0 && !exact_next.blocks) {
            throw std::invalid_argument("kv::anticipation::gather: missing exact lookahead list");
        }

        const std::size_t blk_bytes = chunks_.block_bytes();
        const std::int32_t bpc = chunks_.blocks_per_chunk();
        GatherSummary summary{};

        std::unique_lock<std::mutex> lock(mu_);
        if (closed_) throw std::runtime_error("kv::anticipation::gather: scheduler is closed");

        // Reap every completion that finished BEFORE this demand call started.
        // Only ready entries with serial <= demand_entry_serial count as true ready_hit.
        poll_all_locked();
        const std::uint64_t demand_entry_serial = ready_serial_;

        const std::uint64_t batch_id = ++next_batch_id_;
        auto batch = std::make_shared<DemandBatch>();
        batch->output = output;
        active_batches_.emplace(batch_id, batch);

        struct BatchGuard {
            std::unordered_map<std::uint64_t, std::shared_ptr<DemandBatch>>& map;
            std::uint64_t id;
            ~BatchGuard() noexcept { map.erase(id); }
        } batch_guard{active_batches_, batch_id};

        std::vector<PlannedRequest> misses;
        misses.reserve(count);
        std::vector<std::int32_t> observed_cold;
        observed_cold.reserve(count);

        for (std::size_t i = 0; i < count; ++i) {
            const std::int32_t blk = blocks[i];
            if (blk < 0 || layer < 0 || layer >= chunks_.layer_count()) continue;
            const std::int32_t chunk = blk / bpc;
            if (chunk < 0 || chunk >= chunks_.chunk_count() || !chunks_.is_sealed(layer, chunk)) {
                continue;
            }
            const std::uint64_t ver = chunks_.chunk_version(layer, chunk);
            const BlockKey key{layer, blk};
            std::uint8_t* dst = output + i * blk_bytes;

            ++summary.demanded;
            observed_cold.push_back(blk);

            // 1) Check Hot-Protected Reuse Cache (zero NVMe I/O).
            const auto reused = reuse_.find(key, ver, /*touch=*/true);
            if (reused.data != nullptr) {
                try {
                    verify_or_throw_locked(key, reused.data, blk_bytes);
                } catch (...) {
                    reuse_.invalidate_chunk(layer, chunk);
                    throw;
                }
                ++metrics_.demand_blocks;
                std::memcpy(dst, reused.data, blk_bytes);
                ++metrics_.demand_reuse_hits;
                ++summary.reuse_hits;
                if (reused.kind == HotProtectedReuseCache::LookupKind::protected_hit) {
                    ++metrics_.hot_protected_hits;
                } else {
                    ++metrics_.hot_probation_hits;
                }
                if (reused.promoted) ++metrics_.hot_promotions;
                continue;
            }

            // 2) Check Anticipation Staging Pool (completed before or during poll).
            ReadyEntry ready_entry;
            if (staging_.take(key, ver, ready_entry)) {
                const std::uint8_t* src_ptr =
                    ready_entry.backing->buffer.data() + ready_entry.offset_in_buffer;
                try {
                    verify_or_throw_locked(key, src_ptr, blk_bytes);
                } catch (...) {
                    // take() has already detached this block. Retire the hint
                    // without counting it as a hit or returning a corrupt page.
                    ++metrics_.source(ready_entry.source).wasted_invalidated;
                    update_watermarks_locked();
                    throw;
                }
                ++metrics_.demand_blocks;
                std::memcpy(dst, src_ptr, blk_bytes);
                insert_into_reuse_locked(key, chunk, ver, src_ptr);

                // take() detached this entry under mu_. Only the last verified
                // consumer of a coalesced read can return its whole buffer.
                if (config_.recycle_ready && ready_entry.backing->active_refs == 0 &&
                    ready_entry.backing.use_count() == 1 &&
                    recycle_buffer_locked(std::move(ready_entry.backing->buffer))) {
                    ++metrics_.ready_recycled;
                }

                if (ready_entry.ready_serial <= demand_entry_serial) {
                    ++metrics_.demand_ready_hits;
                    ++metrics_.source(ready_entry.source).ready_hit;
                    ++summary.ready_hits;
                } else {
                    ++metrics_.demand_late_joins;
                    ++metrics_.source(ready_entry.source).late_join;
                    ++summary.late_joins;
                }
                predictor_.record_speculative_outcome(ready_entry.source, /*consumed_hit=*/true);
                update_watermarks_locked();
                continue;
            }

            // 3) Check In-Flight Anticipation (join without duplicate disk read).
            auto pit = pending_blocks_.find(key);
            if (pit != pending_blocks_.end()) {
                auto iit = inflight_.find(pit->second.io_id);
                if (iit != inflight_.end() && !iit->second.cancelled_by_caller &&
                    iit->second.extent.chunk_version == ver) {
                    ExtentMemberState& mstate = iit->second.members[pit->second.member_index];
                    if (mstate.waiters.empty() && mstate.speculative_active) {
                        // First demand joining this speculative in-flight block.
                        mstate.speculative_active = false;
                        mstate.joined_from_speculative = true;
                        --live_inflight_spec_blocks_;
                        ++metrics_.demand_late_joins;
                        ++metrics_.source(mstate.member.source).late_join;
                        ++summary.late_joins;
                        predictor_.record_speculative_outcome(mstate.member.source,
                                                              /*consumed_hit=*/true);
                    } else {
                        // Duplicate demand joining an already-demand-attached in-flight block.
                        ++metrics_.shared_demands;
                        ++metrics_.demand_on_demand;
                        ++summary.on_demand;
                    }
                    mstate.waiters.push_back({batch_id, static_cast<std::int32_t>(i)});
                    ++metrics_.demand_blocks;
                    ++batch->remaining;
                    continue;
                }
            }

            // 4) Uncovered miss: queue for coalesced demand NVMe read.
            ++summary.on_demand;
            misses.push_back(PlannedRequest{key, static_cast<std::int32_t>(i),
                                            HintSource::exact_substep, 2u});
        }

        // Feed the model's real cold selections into the per-layer predictor.
        if (config_.active() && !observed_cold.empty()) {
            predictor_.observe_real_demands(layer, observed_cold);
        }

        // If this is the final substep for `layer` in this step (`exact_next.count == 0`),
        // retire any speculative (temporal/spatial) entries pre-fetched for `layer` that
        // were already ready BEFORE this call entered and went unconsumed. This immediately
        // reclaims staging RAM for upcoming layers and gives PrecisionGate honest miss feedback.
        if (config_.active() && exact_next.count == 0) {
            staging_.invalidate_if(
                [=](const ReadyEntry& e) {
                    return e.key.layer == layer && e.ready_serial <= demand_entry_serial &&
                           (e.source == HintSource::temporal_evicted ||
                            e.source == HintSource::spatial_neighbor);
                },
                [&](HintSource src) {
                    ++metrics_.source(src).wasted_evicted;
                    predictor_.record_speculative_outcome(src, /*consumed_hit=*/false);
                });
            update_watermarks_locked();
        }

        // Submit coalesced demand extents FIRST (demand-first priority; never dropped!).
        if (!misses.empty()) {
            const std::size_t gap_limit = config_.active() ? config_.max_gap_blocks : 0;
            const bool include_gap = config_.active() && config_.cache_gap_blocks;
            const auto extents = ExtentCoalescer::plan(misses, chunks_, config_.max_coalesce_span,
                                                       gap_limit, include_gap);

            // Handle duplicate block IDs within the same demand call (if caller did not dedup):
            // ExtentCoalescer keeps the first destination; map any extra duplicate indices onto
            // the same in-flight member waiter list.
            std::unordered_map<BlockKey, std::vector<std::int32_t>, BlockKeyHash> extra_dsts;
            {
                std::unordered_map<BlockKey, std::int32_t, BlockKeyHash> first_dst;
                first_dst.reserve(misses.size());
                for (const auto& r : misses) {
                    auto [it, inserted] = first_dst.emplace(r.key, r.destination);
                    if (!inserted) {
                        extra_dsts[r.key].push_back(r.destination);
                    }
                }
            }

            for (const auto& ext : extents) {
                submit_demand_extent_locked(lock, ext, batch_id, *batch, extra_dsts);
            }
        }

        // Issue budgeted anticipation WHILE demand I/Os are still in flight (overlap!).
        if (config_.active() && !closed_) {
            const bool has_active_demand = batch->remaining > 0;
            if (exact_next.count > 0 && exact_next.blocks != nullptr &&
                config_.max_exact_hints > 0) {
                const std::size_t submitted = submit_exact_locked(
                    exact_next.layer, exact_next.blocks, exact_next.count, exact_next.source,
                    exact_next.layer == layer ? blocks : nullptr,
                    exact_next.layer == layer ? count : 0, layer, has_active_demand);
                if (has_active_demand) metrics_.overlapped_hints += submitted;
            } else if (next_qsa_layer >= 0 &&
                       (config_.temporal_interlayer || config_.spatial_radius > 0)) {
                const std::size_t submitted =
                    submit_interlayer_speculative_locked(next_qsa_layer, has_active_demand);
                if (has_active_demand) metrics_.overlapped_hints += submitted;
            }
        }

        // Critical path waits ONLY for this call's own demand blocks, never unrelated hints.
        while (batch->remaining > 0) {
            if (!wait_for_progress_locked(lock)) {
                if (batch->remaining > 0) {
                    throw std::runtime_error(
                        "kv::anticipation::gather: storage closed with unresolved demand blocks");
                }
                break;
            }
        }

        if (batch->error) std::rethrow_exception(batch->error);
        return summary;
    }

    // Invalidate a single (layer, chunk) on unseal/restore/overwrite:
    // cancels matching speculative reads, drains all matching in-flight I/Os,
    // and purges staging + reuse + predictor entries for that chunk.
    void invalidate_chunk(std::int32_t layer, std::int32_t chunk) {
        std::unique_lock<std::mutex> lock(mu_);
        poll_all_locked();

        const std::int32_t bpc = chunks_.blocks_per_chunk();
        staging_.invalidate_if(
            [=](const ReadyEntry& e) { return e.key.layer == layer && e.chunk == chunk; },
            [&](HintSource src) { ++metrics_.source(src).wasted_invalidated; });
        reuse_.invalidate_chunk(layer, chunk);
        predictor_.invalidate_chunk(layer, chunk, bpc);

        for (auto& kv : inflight_) {
            InflightIo& io = kv.second;
            if (io.extent.layer == layer && io.extent.chunk == chunk && !io.has_active_demand()) {
                io.cancelled_by_caller = true;
                (void)storage_.cancel(kv.first);
            }
        }

        while (has_inflight_matching_locked(
            [=](const InflightIo& io) {
                return io.extent.layer == layer && io.extent.chunk == chunk;
            })) {
            if (!wait_for_progress_locked(lock)) break;
        }
        update_watermarks_locked();
    }

    // Invalidate all chunks >= first_chunk (e.g., on prefix rewind/truncation).
    void invalidate_from_chunk(std::int32_t first_chunk) {
        std::unique_lock<std::mutex> lock(mu_);
        poll_all_locked();

        const std::int32_t bpc = chunks_.blocks_per_chunk();
        staging_.invalidate_if(
            [=](const ReadyEntry& e) { return e.chunk >= first_chunk; },
            [&](HintSource src) { ++metrics_.source(src).wasted_invalidated; });
        reuse_.invalidate_from_chunk(first_chunk);
        predictor_.invalidate_from_chunk(first_chunk, bpc);

        for (auto& kv : inflight_) {
            InflightIo& io = kv.second;
            if (io.extent.chunk >= first_chunk && !io.has_active_demand()) {
                io.cancelled_by_caller = true;
                (void)storage_.cancel(kv.first);
            }
        }

        while (has_inflight_matching_locked(
            [=](const InflightIo& io) { return io.extent.chunk >= first_chunk; })) {
            if (!wait_for_progress_locked(lock)) break;
        }
        update_watermarks_locked();
    }

    // Cancel all purely speculative in-flight reads (never cancels active demand reads).
    std::size_t cancel_speculative(bool drain = false) {
        std::unique_lock<std::mutex> lock(mu_);
        poll_all_locked();
        std::size_t count = 0;
        for (auto& kv : inflight_) {
            InflightIo& io = kv.second;
            if (!io.has_active_demand() && !io.cancelled_by_caller) {
                io.cancelled_by_caller = true;
                (void)storage_.cancel(kv.first);
                ++count;
            }
        }
        if (drain) {
            while (has_inflight_matching_locked(
                [](const InflightIo& io) { return io.cancelled_by_caller; })) {
                if (!wait_for_progress_locked(lock)) break;
            }
        }
        update_watermarks_locked();
        return count;
    }

    // Notify scheduler of a GPU hk_ent epoch bump so shadow VRAM resets cleanly.
    void on_vram_epoch_bump() {
        std::lock_guard<std::mutex> lock(mu_);
        predictor_.on_vram_epoch_bump();
    }

    // Drain all in-flight I/Os and clear all staging/reuse/predictor state.
    void reset() {
        std::unique_lock<std::mutex> lock(mu_);
        poll_all_locked();
        staging_.clear([&](HintSource src) { ++metrics_.source(src).wasted_invalidated; });
        reuse_.reset();
        predictor_.reset();

        for (auto& kv : inflight_) {
            if (!kv.second.has_active_demand()) {
                kv.second.cancelled_by_caller = true;
                (void)storage_.cancel(kv.first);
            }
        }
        while (!inflight_.empty()) {
            if (!wait_for_progress_locked(lock)) break;
        }
        update_watermarks_locked();
    }

    // Graceful shutdown: stops new submissions, cancels speculative reads, drains
    // every in-flight completion so no buffer is freed while OS I/O is pending.
    void close() noexcept {
        std::unique_lock<std::mutex> lock(mu_);
        if (closed_) return;
        closed_ = true;
        try {
            poll_all_locked();
            staging_.clear([&](HintSource src) { ++metrics_.source(src).wasted_invalidated; });
            reuse_.reset();
            for (auto& kv : inflight_) {
                kv.second.cancelled_by_caller = true;
                (void)storage_.cancel(kv.first);
            }
            while (!inflight_.empty()) {
                if (!wait_for_progress_locked(lock)) break;
            }
            buffer_pool_.clear();
            buffer_pool_bytes_ = 0;
            update_watermarks_locked();
        } catch (...) {
        }
        progress_cv_.notify_all();
    }

    AnticipationMetrics metrics() const {
        std::lock_guard<std::mutex> lock(mu_);
        return metrics_;
    }

    // Snapshot of live (unretired) anticipated block counts for conservation checks.
    std::pair<std::uint64_t, std::uint64_t> live_anticipated_blocks() const {
        std::lock_guard<std::mutex> lock(mu_);
        return {static_cast<std::uint64_t>(staging_.ready_block_count()),
                live_inflight_spec_blocks_};
    }

    std::size_t reuse_protected_size() const {
        std::lock_guard<std::mutex> lock(mu_);
        return reuse_.protected_size();
    }

    std::size_t reuse_probation_size() const {
        std::lock_guard<std::mutex> lock(mu_);
        return reuse_.probation_size();
    }

    bool reuse_contains(BlockKey key, std::uint64_t expected_version) const {
        std::lock_guard<std::mutex> lock(mu_);
        return reuse_.contains(key, expected_version);
    }

    std::uint32_t temporal_precision_bp() const {
        std::lock_guard<std::mutex> lock(mu_);
        return predictor_.temporal_precision_bp();
    }

    std::uint32_t spatial_precision_bp() const {
        std::lock_guard<std::mutex> lock(mu_);
        return predictor_.spatial_precision_bp();
    }

private:
    struct DemandWaiter {
        std::uint64_t batch_id = 0;
        std::int32_t destination = 0;
    };

    struct DemandBatch {
        std::uint8_t* output = nullptr;
        std::size_t remaining = 0;
        std::exception_ptr error;
    };

    struct ExtentMemberState {
        ExtentMember member;
        std::vector<DemandWaiter> waiters;
        bool speculative_active = false;
        bool joined_from_speculative = false;
    };

    struct InflightIo {
        CoalescedExtent extent;
        std::vector<ExtentMemberState> members;
        bool is_anticipation_io = false;
        std::size_t staging_reserved_bytes = 0;
        bool cancelled_by_caller = false;

        bool has_active_demand() const noexcept {
            for (const auto& m : members) {
                if (!m.waiters.empty()) return true;
            }
            return false;
        }
    };

    struct PendingRef {
        IoRequestId io_id = 0;
        std::size_t member_index = 0;
    };

    static constexpr std::size_t kMaxRecycledPoolBytes = 8u << 20;

    AlignedBuffer acquire_buffer_locked(std::size_t bytes, bool optional = false) {
        auto it = buffer_pool_.find(bytes);
        if (it != buffer_pool_.end() && !it->second.empty()) {
            AlignedBuffer buf = std::move(it->second.back());
            it->second.pop_back();
            buffer_pool_bytes_ = bytes <= buffer_pool_bytes_ ? buffer_pool_bytes_ - bytes : 0;
            if (config_.recycle_ready) ++metrics_.pool_hits;
            return buf;
        }
        if (!config_.recycle_ready) return AlignedBuffer(bytes);
        for (;;) {
            try {
                AlignedBuffer buf(bytes);
                ++metrics_.pool_allocs;
                return buf;
            } catch (const std::bad_alloc&) {
                if (!buffer_pool_bytes_) {
                    if (optional) return {};
                    throw;
                }
                // Release only idle pages of other sizes, then retry once.
                buffer_pool_.clear();
                buffer_pool_bytes_ = 0;
            }
        }
    }

    bool recycle_buffer_locked(AlignedBuffer buf) noexcept {
        if (!buf || closed_) return false;
        const std::size_t sz = buf.size();
        if (sz > kMaxRecycledPoolBytes - buffer_pool_bytes_) return false;
        try {
            buffer_pool_[sz].push_back(std::move(buf));
            buffer_pool_bytes_ += sz;
            if (config_.recycle_ready)
                metrics_.pool_peak_bytes = std::max(metrics_.pool_peak_bytes, buffer_pool_bytes_);
            return true;
        } catch (...) {
            return false;
        }
    }

    void update_watermarks_locked() noexcept {
        metrics_.staging_live_bytes = staging_.total_accounted_bytes();
        if (metrics_.staging_live_bytes > metrics_.staging_peak_bytes) {
            metrics_.staging_peak_bytes = metrics_.staging_live_bytes;
        }
        metrics_.inflight_io_live = inflight_.size();
        if (metrics_.inflight_io_live > metrics_.inflight_io_peak) {
            metrics_.inflight_io_peak = metrics_.inflight_io_live;
        }
    }

    void verify_or_throw_locked(BlockKey key, const std::uint8_t* data, std::size_t bytes) {
        ++metrics_.checksum_verifications;
        if (!checksum_.verify(key, data, bytes)) {
            ++metrics_.checksum_failures;
            throw std::runtime_error("kv::anticipation: corrupt cold KV block checksum");
        }
    }

    void insert_into_reuse_locked(BlockKey key, std::int32_t chunk, std::uint64_t ver,
                                  const std::uint8_t* data) noexcept {
        if (reuse_.insert_demanded(key, chunk, ver, data)) {
            ++metrics_.hot_protected_evictions_prevented;
        }
    }

    template <class Pred>
    bool has_inflight_matching_locked(Pred&& pred) const noexcept {
        for (const auto& kv : inflight_) {
            if (pred(kv.second)) return true;
        }
        return false;
    }

    bool poll_all_locked() {
        // While a blocking reader is outside mu_, it owns the next completion.
        // Stealing the final completion here would strand that reader in wait().
        if (waiter_active_ || inflight_.empty()) return false;
        // A completion arriving during verification of an earlier block is
        // late for the current demand, even if its bytes can already be used.
        const auto visible = storage_.ready_count();
        IoCompletion done;
        bool progressed = false;
        for (std::size_t i = 0; i < visible && !inflight_.empty() && storage_.poll(done); ++i) {
            progressed = true;
            on_completion_locked(std::move(done));
        }
        update_watermarks_locked();
        return progressed;
    }

    bool wait_for_progress_locked(std::unique_lock<std::mutex>& lock) {
        // Recheck the caller's predicate even when poll drained the entire queue.
        // No further request may be available to wake a blocking wait.
        if (poll_all_locked()) return true;
        if (inflight_.empty()) return false;
        if (waiter_active_) {
            progress_cv_.wait(lock);
            return true;
        }
        waiter_active_ = true;
        lock.unlock();
        IoCompletion done;
        bool got = false;
        std::exception_ptr wait_err;
        try {
            got = storage_.wait(done);
        } catch (...) {
            wait_err = std::current_exception();
        }
        lock.lock();
        waiter_active_ = false;
        // The lock still protects delivery. Notify even if validation below throws.
        progress_cv_.notify_all();
        if (wait_err) std::rethrow_exception(wait_err);
        if (got) {
            on_completion_locked(std::move(done));
            poll_all_locked();
        }
        return got;
    }

    void submit_demand_extent_locked(
        std::unique_lock<std::mutex>& lock, const CoalescedExtent& ext, std::uint64_t batch_id,
        DemandBatch& batch,
        const std::unordered_map<BlockKey, std::vector<std::int32_t>, BlockKeyHash>& extra_dsts) {
        for (;;) {
            while (inflight_.size() >= effective_max_inflight_) {
                if (!wait_for_progress_locked(lock)) {
                    throw std::runtime_error(
                        "kv::anticipation: storage closed while awaiting demand I/O slot");
                }
            }
            AlignedBuffer buf = acquire_buffer_locked(ext.page_bytes);
            auto sub = storage_.try_read(ext.page_offset, std::move(buf));
            if (sub) {
                InflightIo io;
                io.extent = ext;
                io.is_anticipation_io = false;
                io.staging_reserved_bytes = 0;
                io.members.reserve(ext.members.size());

                std::size_t demand_member_count = 0;
                std::size_t shared = 0;
                for (std::size_t idx = 0; idx < ext.members.size(); ++idx) {
                    const auto& m = ext.members[idx];
                    ExtentMemberState ms;
                    ms.member = m;
                    if (!m.is_gap_bridge && m.destination >= 0) {
                        ms.waiters.push_back({batch_id, m.destination});
                        ++batch.remaining;
                        ++demand_member_count;
                        auto eit = extra_dsts.find(m.key);
                        if (eit != extra_dsts.end()) {
                            shared += eit->second.size();
                            for (std::int32_t extra_d : eit->second) {
                                ms.waiters.push_back({batch_id, extra_d});
                                ++batch.remaining;
                            }
                        }
                    }
                    io.members.push_back(std::move(ms));
                }

                inflight_.emplace(sub.id, std::move(io));
                // Publish accepted I/O only. A later invalid cache entry can
                // abort a scan before any queued miss reaches storage.
                metrics_.demand_blocks += demand_member_count + shared;
                metrics_.demand_on_demand += demand_member_count + shared;
                metrics_.shared_demands += shared;
                ++metrics_.demand_io_ops;
                metrics_.demand_io_bytes += ext.page_bytes;
                metrics_.gap_bridge_io_bytes += ext.gap_bridge_bytes;
                if (demand_member_count > 1) {
                    metrics_.coalesced_blocks += (demand_member_count - 1);
                }
                update_watermarks_locked();
                return;
            }
            recycle_buffer_locked(std::move(sub.buffer));
            if (sub.status == IoStatus::busy) {
                if (!wait_for_progress_locked(lock)) {
                    throw std::runtime_error("kv::anticipation: storage busy with no completions");
                }
                continue;
            }
            throw std::runtime_error("kv::anticipation: demand read rejected (storage closed)");
        }
    }

    std::size_t submit_exact_locked(std::int32_t layer, const std::int32_t* blocks,
                                    std::size_t count, HintSource source,
                                    const std::int32_t* exclude_blocks, std::size_t exclude_count,
                                    std::int32_t /*current_layer*/, bool /*has_active_demand*/) {
        if (!config_.active() || count == 0 || !blocks || layer < 0 ||
            layer >= chunks_.layer_count()) {
            return 0;
        }
        const std::int32_t bpc = chunks_.blocks_per_chunk();
        std::unordered_set<std::int32_t> excluded;
        if (exclude_blocks && exclude_count > 0) {
            excluded.reserve(exclude_count);
            for (std::size_t i = 0; i < exclude_count; ++i) excluded.insert(exclude_blocks[i]);
        }

        std::vector<PlannedRequest> candidates;
        candidates.reserve(std::min(count, config_.max_exact_hints));
        std::unordered_set<std::int32_t> seen;
        seen.reserve(std::min(count, config_.max_exact_hints));

        for (std::size_t i = 0; i < count && candidates.size() < config_.max_exact_hints; ++i) {
            const std::int32_t blk = blocks[i];
            if (blk < 0 || !seen.insert(blk).second) continue;
            if (!excluded.empty() && excluded.count(blk)) {
                ++metrics_.source(source).suppressed_resident;
                continue;
            }
            const std::int32_t c = blk / bpc;
            if (c < 0 || c >= chunks_.chunk_count() || !chunks_.is_sealed(layer, c)) continue;
            const BlockKey key{layer, blk};
            const std::uint64_t ver = chunks_.chunk_version(layer, c);
            if (reuse_.contains(key, ver) || staging_.contains(key) || pending_blocks_.count(key)) {
                ++metrics_.source(source).suppressed_resident;
                continue;
            }
            candidates.push_back(PlannedRequest{key, -1, source, source_priority(source)});
        }

        return submit_anticipation_candidates_locked(candidates, source);
    }

    std::size_t submit_interlayer_speculative_locked(std::int32_t next_layer,
                                                     bool /*has_active_demand*/) {
        if (!config_.active() || next_layer < 0 || next_layer >= chunks_.layer_count()) return 0;
        const std::int32_t bpc = chunks_.blocks_per_chunk();

        auto skip_pred = [&](BlockKey key) -> bool {
            const std::int32_t c = key.block / bpc;
            const std::uint64_t ver = chunks_.chunk_version(key.layer, c);
            return reuse_.contains(key, ver) || staging_.contains(key) ||
                   pending_blocks_.count(key) != 0;
        };

        const auto preds = predictor_.predict_for_layer(next_layer, chunks_, skip_pred, metrics_);
        if (preds.empty()) return 0;

        std::vector<PlannedRequest> candidates;
        candidates.reserve(preds.size());
        for (const auto& p : preds) {
            candidates.push_back(
                PlannedRequest{p.key, -1, p.source, source_priority(p.source)});
        }
        return submit_anticipation_candidates_locked(candidates, HintSource::temporal_evicted);
    }

    std::size_t submit_anticipation_candidates_locked(const std::vector<PlannedRequest>& candidates,
                                                      HintSource fallback_source) {
        if (candidates.empty() || effective_anticipation_ceiling_ == 0) return 0;

        const auto extents = ExtentCoalescer::plan(candidates, chunks_, config_.max_coalesce_span,
                                                   config_.max_gap_blocks,
                                                   config_.cache_gap_blocks);
        std::size_t submitted_blocks = 0;
        unsigned retry_after = 0;

        for (const auto& ext : extents) {
            // Reuse fast completions without blocking on the speculative path.
            // An empty poll backs off for eight candidate extents.
            if (inflight_.size() >= effective_anticipation_ceiling_) {
                if (retry_after) --retry_after;
                else if (!poll_all_locked()) retry_after = 8;
            }
            // Pre-check that at least one block in this extent is still novel before issuing I/O.
            std::size_t novel_in_ext = 0;
            for (const auto& m : ext.members) {
                const std::int32_t c = m.key.block / chunks_.blocks_per_chunk();
                const std::uint64_t ver = chunks_.chunk_version(m.key.layer, c);
                if (!reuse_.contains(m.key, ver) && !staging_.contains(m.key) &&
                    pending_blocks_.count(m.key) == 0) {
                    ++novel_in_ext;
                }
            }
            if (novel_in_ext == 0) {
                for (const auto& m : ext.members) {
                    if (!m.is_gap_bridge) ++metrics_.source(m.source).suppressed_resident;
                }
                continue;
            }

            // Strictly respect demand_reserve_io: never consume reserved demand slots!
            if (inflight_.size() >= effective_anticipation_ceiling_) {
                for (const auto& m : ext.members) {
                    if (!m.is_gap_bridge) ++metrics_.source(m.source).suppressed_budget;
                }
                continue;
            }

            // Reserve staging pool bytes BEFORE issuing I/O (strict hard byte ceiling).
            auto on_evict = [&](HintSource evicted_src) {
                ++metrics_.source(evicted_src).wasted_evicted;
                predictor_.record_speculative_outcome(evicted_src, /*consumed_hit=*/false);
            };
            if (!staging_.reserve_inflight(ext.page_bytes, ext.max_priority, on_evict)) {
                for (const auto& m : ext.members) {
                    if (!m.is_gap_bridge) ++metrics_.source(m.source).suppressed_budget;
                }
                continue;
            }

            AlignedBuffer buf = acquire_buffer_locked(ext.page_bytes, /*optional=*/true);
            auto sub = buf ? storage_.try_read(ext.page_offset, std::move(buf)) : IoSubmission{};
            if (!sub) {
                staging_.release_inflight(ext.page_bytes);
                recycle_buffer_locked(std::move(sub.buffer));
                for (const auto& m : ext.members) {
                    if (!m.is_gap_bridge) ++metrics_.source(m.source).suppressed_budget;
                }
                continue;
            }

            InflightIo io;
            io.extent = ext;
            io.is_anticipation_io = true;
            io.staging_reserved_bytes = ext.page_bytes;
            io.members.reserve(ext.members.size());

            std::size_t issued_in_ext = 0;
            for (std::size_t idx = 0; idx < ext.members.size(); ++idx) {
                const auto& m = ext.members[idx];
                ExtentMemberState ms;
                ms.member = m;
                const std::int32_t c = m.key.block / chunks_.blocks_per_chunk();
                const std::uint64_t ver = chunks_.chunk_version(m.key.layer, c);
                const bool skip = reuse_.contains(m.key, ver) || staging_.contains(m.key) ||
                                  pending_blocks_.count(m.key) != 0;
                if (!skip) {
                    ms.speculative_active = true;
                    pending_blocks_.emplace(m.key, PendingRef{sub.id, idx});
                    ++live_inflight_spec_blocks_;
                    ++metrics_.source(m.source).issued;
                    ++issued_in_ext;
                }
                io.members.push_back(std::move(ms));
            }

            inflight_.emplace(sub.id, std::move(io));
            ++metrics_.anticipation_io_ops;
            metrics_.anticipation_io_bytes += ext.page_bytes;
            metrics_.gap_bridge_io_bytes += ext.gap_bridge_bytes;
            if (issued_in_ext > 1) metrics_.coalesced_blocks += (issued_in_ext - 1);
            submitted_blocks += issued_in_ext;
            update_watermarks_locked();
        }
        (void)fallback_source;
        return submitted_blocks;
    }

    void on_completion_locked(IoCompletion done) {
        auto it = inflight_.find(done.id);
        if (it == inflight_.end()) {
            recycle_buffer_locked(std::move(done.buffer));
            return;
        }
        InflightIo io = std::move(it->second);
        inflight_.erase(it);

        // Detach pending_blocks_ registrations belonging to this I/O.
        for (const auto& ms : io.members) {
            auto pit = pending_blocks_.find(ms.member.key);
            if (pit != pending_blocks_.end() && pit->second.io_id == done.id) {
                pending_blocks_.erase(pit);
            }
        }

        const bool version_valid =
            !closed_ && done.generation == storage_.generation() &&
            chunks_.is_sealed(io.extent.layer, io.extent.chunk) &&
            chunks_.chunk_version(io.extent.layer, io.extent.chunk) == io.extent.chunk_version;
        const bool io_ok = done.ok() && done.offset == io.extent.page_offset &&
                           done.bytes == io.extent.page_bytes;

        const std::size_t blk_bytes = chunks_.block_bytes();
        std::vector<std::pair<BlockKey, std::vector<DemandWaiter>>> repair_demands;

        // First resolve any real demand waiters attached to this I/O.
        for (auto& ms : io.members) {
            if (ms.waiters.empty()) continue;

            if (io_ok && version_valid) {
                const std::uint8_t* ptr = done.buffer.data() + ms.member.offset_in_buffer;
                std::exception_ptr err;
                try {
                    verify_or_throw_locked(ms.member.key, ptr, blk_bytes);
                } catch (...) {
                    err = std::current_exception();
                }
                if (!err) {
                    for (const auto& w : ms.waiters) {
                        auto bit = active_batches_.find(w.batch_id);
                        if (bit != active_batches_.end() && bit->second) {
                            std::memcpy(bit->second->output +
                                            static_cast<std::size_t>(w.destination) * blk_bytes,
                                        ptr, blk_bytes);
                            if (bit->second->remaining > 0) --bit->second->remaining;
                        }
                    }
                    insert_into_reuse_locked(ms.member.key, io.extent.chunk,
                                             io.extent.chunk_version, ptr);
                } else {
                    fail_waiters_locked(ms.waiters, err);
                }
            } else if (ms.joined_from_speculative && version_valid && !closed_ &&
                       (done.status == IoStatus::cancelled || io.cancelled_by_caller)) {
                // Speculative read was cancelled after a real demand joined it:
                // cleanly repair by re-issuing as a pure demand read (lossless!).
                // Reclassify accounting: late_join -> cancelled + on_demand.
                if (metrics_.demand_late_joins > 0) --metrics_.demand_late_joins;
                if (metrics_.source(ms.member.source).late_join > 0) {
                    --metrics_.source(ms.member.source).late_join;
                }
                ++metrics_.source(ms.member.source).cancelled;
                ++metrics_.demand_on_demand;
                repair_demands.emplace_back(ms.member.key, std::move(ms.waiters));
            } else {
                const std::exception_ptr err = std::make_exception_ptr(std::runtime_error(
                    "kv::anticipation: cold KV demand read failed or generation mismatch"));
                fail_waiters_locked(ms.waiters, err);
            }
        }

        // Next handle unconsumed speculative / opportunistic gap-bridge members.
        const bool can_stage =
            config_.active() && io_ok && version_valid && !io.cancelled_by_caller;

        if (!can_stage) {
            if (io.is_anticipation_io && io.staging_reserved_bytes > 0) {
                staging_.release_inflight(io.staging_reserved_bytes);
            }
            for (auto& ms : io.members) {
                if (ms.speculative_active) {
                    ms.speculative_active = false;
                    if (live_inflight_spec_blocks_ > 0) --live_inflight_spec_blocks_;
                    ++metrics_.source(ms.member.source).cancelled;
                    if (!io.cancelled_by_caller && !closed_) {
                        predictor_.record_speculative_outcome(ms.member.source, false);
                    }
                }
            }
            recycle_buffer_locked(std::move(done.buffer));
        } else {
            // Check if any member should enter the anticipation staging pool.
            bool any_to_stage = false;
            for (const auto& ms : io.members) {
                if (ms.speculative_active) {
                    any_to_stage = true;
                    break;
                }
                if (!io.is_anticipation_io && ms.member.is_gap_bridge &&
                    config_.cache_gap_blocks) {
                    if (!reuse_.contains(ms.member.key, io.extent.chunk_version) &&
                        !staging_.contains(ms.member.key) &&
                        !pending_blocks_.count(ms.member.key)) {
                        any_to_stage = true;
                        break;
                    }
                }
            }

            if (!any_to_stage) {
                if (io.is_anticipation_io && io.staging_reserved_bytes > 0) {
                    staging_.release_inflight(io.staging_reserved_bytes);
                }
                recycle_buffer_locked(std::move(done.buffer));
            } else {
                auto backing = std::make_shared<SharedIoBuffer>();
                backing->bytes = done.buffer.size();
                backing->buffer = std::move(done.buffer);
                backing->active_refs = 0;

                auto on_evict = [&](HintSource evicted_src) {
                    ++metrics_.source(evicted_src).wasted_evicted;
                    predictor_.record_speculative_outcome(evicted_src, /*consumed_hit=*/false);
                };

                bool buffer_charged = false;
                if (io.is_anticipation_io) {
                    staging_.promote_inflight_buffer(backing);
                    buffer_charged = true;
                } else {
                    buffer_charged = staging_.admit_unreserved_buffer(
                        backing, source_priority(HintSource::gap_bridge), on_evict);
                }

                if (!buffer_charged) {
                    // Could not admit opportunistic gap-bridge buffer within budget: drop cleanly.
                    recycle_buffer_locked(std::move(backing->buffer));
                } else {
                    const std::uint64_t serial = ++ready_serial_;
                    for (auto& ms : io.members) {
                        if (ms.speculative_active) {
                            ms.speculative_active = false;
                            if (live_inflight_spec_blocks_ > 0) --live_inflight_spec_blocks_;

                            if (reuse_.contains(ms.member.key, io.extent.chunk_version)) {
                                ++metrics_.source(ms.member.source).wasted_evicted;
                                continue;
                            }

                            ReadyEntry re;
                            re.key = ms.member.key;
                            re.chunk = io.extent.chunk;
                            re.chunk_version = io.extent.chunk_version;
                            re.backing = backing;
                            re.offset_in_buffer = ms.member.offset_in_buffer;
                            re.ready_serial = serial;
                            re.source = ms.member.source;
                            re.priority = ms.member.priority;

                            if (!staging_.insert_ready(std::move(re), on_evict)) {
                                ++metrics_.source(ms.member.source).wasted_evicted;
                                predictor_.record_speculative_outcome(ms.member.source, false);
                            }
                        } else if (!io.is_anticipation_io && ms.member.is_gap_bridge &&
                                   config_.cache_gap_blocks) {
                            if (reuse_.contains(ms.member.key, io.extent.chunk_version) ||
                                staging_.contains(ms.member.key) ||
                                pending_blocks_.count(ms.member.key)) {
                                continue;
                            }
                            ReadyEntry re;
                            re.key = ms.member.key;
                            re.chunk = io.extent.chunk;
                            re.chunk_version = io.extent.chunk_version;
                            re.backing = backing;
                            re.offset_in_buffer = ms.member.offset_in_buffer;
                            re.ready_serial = serial;
                            re.source = HintSource::gap_bridge;
                            re.priority = source_priority(HintSource::gap_bridge);

                            if (staging_.insert_ready(std::move(re), on_evict)) {
                                ++metrics_.source(HintSource::gap_bridge).issued;
                                ++metrics_.coalesced_blocks;
                            }
                        }
                    }
                    if (backing->active_refs == 0) {
                        staging_.release_unused_buffer(backing);
                        recycle_buffer_locked(std::move(backing->buffer));
                    }
                }
            }
        }

        // Re-issue any demand waiters from this cancelled extent in ONE coalesced
        // demand I/O (uses the exact I/O slot freed by this completion!).
        if (!repair_demands.empty()) {
            reissue_repaired_extent_locked(io.extent, std::move(repair_demands));
        }

        update_watermarks_locked();
    }

    void reissue_repaired_extent_locked(
        const CoalescedExtent& orig_ext,
        std::vector<std::pair<BlockKey, std::vector<DemandWaiter>>> repair_demands) {
        std::unordered_map<BlockKey, std::vector<DemandWaiter>, BlockKeyHash> waiter_map;
        waiter_map.reserve(repair_demands.size());
        std::int32_t min_blk = repair_demands.front().first.block;
        std::int32_t max_blk = min_blk;
        for (auto& kv : repair_demands) {
            min_blk = std::min(min_blk, kv.first.block);
            max_blk = std::max(max_blk, kv.first.block);
            auto& dst_vec = waiter_map[kv.first];
            dst_vec.insert(dst_vec.end(), kv.second.begin(), kv.second.end());
        }
        const std::int32_t layer = orig_ext.layer;
        const std::int32_t chunk = orig_ext.chunk;
        if (!chunks_.is_sealed(layer, chunk)) {
            const auto err = std::make_exception_ptr(std::runtime_error(
                "kv::anticipation: block unsealed during demand repair"));
            for (const auto& kv : waiter_map) fail_waiters_locked(kv.second, err);
            return;
        }
        const std::int32_t bpc = chunks_.blocks_per_chunk();
        const std::size_t blk_bytes = chunks_.block_bytes();
        const std::int32_t span = max_blk - min_blk + 1;
        const BlockLocation loc = locate_packed_blocks(
            static_cast<std::uint64_t>(min_blk % bpc),
            static_cast<std::uint64_t>(span),
            static_cast<std::uint64_t>(blk_bytes));

        CoalescedExtent ext;
        ext.layer = layer;
        ext.chunk = chunk;
        ext.first_block = min_blk;
        ext.block_count = span;
        ext.chunk_version = chunks_.chunk_version(layer, chunk);
        ext.page_offset = chunks_.chunk_offset_bytes(layer, chunk) + loc.page_offset;
        ext.page_bytes = static_cast<std::size_t>(loc.page_bytes);
        ext.has_demand = true;

        AlignedBuffer buf = acquire_buffer_locked(ext.page_bytes);
        auto sub = storage_.try_read(ext.page_offset, std::move(buf));
        if (!sub) {
            recycle_buffer_locked(std::move(sub.buffer));
            const auto err = std::make_exception_ptr(std::runtime_error(
                "kv::anticipation: failed to re-issue demand read after speculative cancel"));
            for (const auto& kv : waiter_map) fail_waiters_locked(kv.second, err);
            return;
        }

        InflightIo io;
        io.extent = ext;
        io.is_anticipation_io = false;
        std::size_t demand_members = 0;
        for (std::int32_t b = min_blk; b <= max_blk; ++b) {
            const BlockKey key{layer, b};
            auto wit = waiter_map.find(key);
            if (wit == waiter_map.end()) continue;
            ExtentMemberState ms;
            ms.member.key = key;
            ms.member.destination = wit->second.front().destination;
            ms.member.offset_in_buffer =
                static_cast<std::size_t>(loc.offset_in_page) +
                static_cast<std::size_t>(b - min_blk) * blk_bytes;
            ms.waiters = std::move(wit->second);
            io.members.push_back(std::move(ms));
            ++demand_members;
        }
        inflight_.emplace(sub.id, std::move(io));
        ++metrics_.demand_io_ops;
        metrics_.demand_io_bytes += ext.page_bytes;
        if (demand_members > 1) metrics_.coalesced_blocks += (demand_members - 1);
    }

    void fail_waiters_locked(const std::vector<DemandWaiter>& waiters,
                             std::exception_ptr err) noexcept {
        for (const auto& w : waiters) {
            auto bit = active_batches_.find(w.batch_id);
            if (bit != active_batches_.end() && bit->second) {
                if (!bit->second->error) bit->second->error = err;
                if (bit->second->remaining > 0) --bit->second->remaining;
            }
        }
    }

    AnticipationConfig config_;
    BlockStoragePort& storage_;
    const ChunkStatePort& chunks_;
    const ChecksumPort& checksum_;

    std::size_t effective_max_inflight_ = 64;
    std::size_t effective_demand_reserve_ = 16;
    std::size_t effective_anticipation_ceiling_ = 0;

    mutable std::mutex mu_;
    std::condition_variable progress_cv_;
    bool waiter_active_ = false;
    bool closed_ = false;

    AnticipationStagingPool staging_;
    HotProtectedReuseCache reuse_;
    SelectionPredictor predictor_;
    AnticipationMetrics metrics_;

    std::uint64_t ready_serial_ = 0;
    std::uint64_t next_batch_id_ = 0;
    std::uint64_t live_inflight_spec_blocks_ = 0;

    std::unordered_map<IoRequestId, InflightIo> inflight_;
    std::unordered_map<BlockKey, PendingRef, BlockKeyHash> pending_blocks_;
    std::unordered_map<std::uint64_t, std::shared_ptr<DemandBatch>> active_batches_;
    std::unordered_map<std::size_t, std::vector<AlignedBuffer>> buffer_pool_;
    std::size_t buffer_pool_bytes_ = 0;
};

}  // namespace moe_turbo::kv::anticipation
