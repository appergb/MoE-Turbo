#pragma once

#include "inference/kv/anticipation/metrics.hpp"
#include "inference/kv/anticipation/ports.hpp"
#include "inference/kv/cold/aligned_buffer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <list>
#include <memory>
#include <new>
#include <unordered_map>
#include <vector>

namespace moe_turbo::kv::anticipation {

// Shared backing buffer for one or more blocks from a single coalesced I/O.
// Byte budget tracks whole backing buffers accurately: a buffer counts against
// the budget until its last referencing staging entry is consumed or evicted.
struct SharedIoBuffer {
    AlignedBuffer buffer;
    std::size_t bytes = 0;
    std::uint32_t active_refs = 0;
};

struct ReadyEntry {
    BlockKey key;
    std::int32_t chunk = 0;
    std::uint64_t chunk_version = 0;
    std::shared_ptr<SharedIoBuffer> backing;
    std::size_t offset_in_buffer = 0;
    std::uint64_t ready_serial = 0;
    HintSource source = HintSource::exact_substep;
    std::uint8_t priority = 0;
    std::uint64_t entry_id = 0;
};

// Strictly byte-bounded, priority-tiered staging pool for anticipated cold blocks.
// Priority 2 = exact GPU selections; Priority 1 = temporal history; Priority 0 = spatial / gap.
// Lower-priority entries are ALWAYS evicted before higher-priority entries, and
// speculative entries NEVER crowd out exact entries or exceed `budget_bytes`.
class AnticipationStagingPool {
public:
    static constexpr std::size_t kPriorityLevels = 3;

    explicit AnticipationStagingPool(std::size_t budget_bytes) : budget_bytes_(budget_bytes) {}

    std::size_t budget_bytes() const noexcept { return budget_bytes_; }
    std::size_t live_ready_bytes() const noexcept { return ready_bytes_; }
    std::size_t inflight_reserved_bytes() const noexcept { return inflight_bytes_; }
    std::size_t total_accounted_bytes() const noexcept { return ready_bytes_ + inflight_bytes_; }
    std::size_t ready_block_count() const noexcept { return entries_.size(); }

    bool contains(BlockKey key) const noexcept { return entries_.find(key) != entries_.end(); }

    // Reserve bytes for an upcoming in-flight anticipation I/O of priority `prio`.
    // Evicts lower-priority (or same-priority exact) ready buffers if needed to stay
    // strictly within `budget_bytes_`. Returns false without mutating budget if it
    // cannot fit without violating budget or evicting higher-priority entries.
    template <class OnEvict>
    bool reserve_inflight(std::size_t bytes, std::uint8_t prio, OnEvict&& on_evict) {
        if (bytes == 0 || bytes > budget_bytes_) return false;
        if (total_accounted_bytes() + bytes > budget_bytes_) {
            if (!evict_to_free(total_accounted_bytes() + bytes - budget_bytes_, prio,
                               std::forward<OnEvict>(on_evict))) {
                return false;
            }
        }
        inflight_bytes_ += bytes;
        return true;
    }

    void release_inflight(std::size_t bytes) noexcept {
        inflight_bytes_ = bytes <= inflight_bytes_ ? inflight_bytes_ - bytes : 0;
    }

    // Transfer an already-reserved in-flight buffer into ready accounting (zero spike!).
    // Call once per backing buffer before calling `insert_ready(...)` for its members.
    void promote_inflight_buffer(const std::shared_ptr<SharedIoBuffer>& backing) noexcept {
        if (!backing || backing->bytes == 0) return;
        release_inflight(backing->bytes);
        ready_bytes_ += backing->bytes;
    }

    // Try to admit an unreserved opportunistic buffer (e.g., gap-bridge blocks from a
    // demand I/O). Only succeeds if budget permits (optionally evicting strictly lower
    // or equal-zero priority entries). Returns true if ready_bytes_ was charged.
    template <class OnEvict>
    bool admit_unreserved_buffer(const std::shared_ptr<SharedIoBuffer>& backing, std::uint8_t prio,
                                 OnEvict&& on_evict) {
        if (!backing || backing->bytes == 0 || backing->bytes > budget_bytes_) return false;
        if (total_accounted_bytes() + backing->bytes > budget_bytes_) {
            if (!evict_to_free(total_accounted_bytes() + backing->bytes - budget_bytes_, prio,
                               std::forward<OnEvict>(on_evict))) {
                return false;
            }
        }
        ready_bytes_ += backing->bytes;
        return true;
    }

    // Insert one ready block referencing an already-charged `SharedIoBuffer`.
    // If an entry for `key` already exists, keeps the newer/higher-priority entry and
    // notifies `on_evict(old_source)` for the replaced entry.
    template <class OnEvict>
    bool insert_ready(ReadyEntry entry, OnEvict&& on_evict) {
        if (!entry.backing || entry.priority >= kPriorityLevels) return false;
        auto existing = entries_.find(entry.key);
        if (existing != entries_.end()) {
            if (existing->second.priority > entry.priority &&
                existing->second.chunk_version == entry.chunk_version) {
                return false;
            }
            const HintSource old_src = existing->second.source;
            detach_buffer_ref(existing->second.backing);
            entries_.erase(existing);
            on_evict(old_src);
        }
        entry.entry_id = ++next_entry_id_;
        ++entry.backing->active_refs;
        const std::uint8_t prio = entry.priority;
        const BlockKey key = entry.key;
        const std::uint64_t eid = entry.entry_id;
        entries_.emplace(key, std::move(entry));
        queues_[prio].push_back({key, eid});
        return true;
    }

    // If a charged buffer ended up with 0 active refs (e.g. all members skipped),
    // release its byte accounting immediately.
    void release_unused_buffer(const std::shared_ptr<SharedIoBuffer>& backing) noexcept {
        if (backing && backing->active_refs == 0 && backing->bytes > 0) {
            ready_bytes_ = backing->bytes <= ready_bytes_ ? ready_bytes_ - backing->bytes : 0;
            backing->bytes = 0;
        }
    }

    // Consume a ready block if present and matching `expected_version`.
    // Removes it from the pool and updates backing buffer reference count/bytes.
    bool take(BlockKey key, std::uint64_t expected_version, ReadyEntry& out) {
        auto it = entries_.find(key);
        if (it == entries_.end()) return false;
        if (it->second.chunk_version != expected_version) return false;
        out = std::move(it->second);
        entries_.erase(it);
        detach_buffer_ref(out.backing);
        return true;
    }

    // Invalidate all ready entries matching predicate `pred(const ReadyEntry&)`.
    template <class Pred, class OnInvalidate>
    std::size_t invalidate_if(Pred&& pred, OnInvalidate&& on_invalidate) {
        std::size_t removed = 0;
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (pred(it->second)) {
                const HintSource src = it->second.source;
                detach_buffer_ref(it->second.backing);
                it = entries_.erase(it);
                on_invalidate(src);
                ++removed;
            } else {
                ++it;
            }
        }
        if (entries_.empty()) {
            for (auto& q : queues_) q.clear();
        }
        return removed;
    }

    template <class OnInvalidate>
    std::size_t clear(OnInvalidate&& on_invalidate) {
        return invalidate_if([](const ReadyEntry&) { return true; },
                             std::forward<OnInvalidate>(on_invalidate));
    }

private:
    struct QueueNode {
        BlockKey key;
        std::uint64_t entry_id;
    };

    void detach_buffer_ref(const std::shared_ptr<SharedIoBuffer>& backing) noexcept {
        if (!backing || backing->active_refs == 0) return;
        --backing->active_refs;
        if (backing->active_refs == 0 && backing->bytes > 0) {
            ready_bytes_ = backing->bytes <= ready_bytes_ ? ready_bytes_ - backing->bytes : 0;
            backing->bytes = 0;
        }
    }

    template <class OnEvict>
    bool evict_to_free(std::size_t need_bytes, std::uint8_t requester_prio, OnEvict&& on_evict) {
        std::size_t freed = 0;
        // Evict strictly lower priorities first, then same-priority FIFO.
        // Lower-priority requests can NEVER evict higher-priority entries (e.g.,
        // speculative hints can never evict priority-2 exact GPU selections).
        const std::uint8_t max_victim_prio = requester_prio;

        for (std::uint8_t p = 0; p <= max_victim_prio && freed < need_bytes; ++p) {
            auto& q = queues_[p];
            while (!q.empty() && freed < need_bytes) {
                const QueueNode node = q.front();
                q.pop_front();
                auto it = entries_.find(node.key);
                if (it == entries_.end() || it->second.entry_id != node.entry_id) continue;
                const std::size_t before = ready_bytes_;
                const HintSource src = it->second.source;
                detach_buffer_ref(it->second.backing);
                entries_.erase(it);
                on_evict(src);
                if (before > ready_bytes_) freed += (before - ready_bytes_);
            }
        }
        return freed >= need_bytes;
    }

    std::size_t budget_bytes_ = 0;
    std::size_t ready_bytes_ = 0;
    std::size_t inflight_bytes_ = 0;
    std::uint64_t next_entry_id_ = 0;
    std::unordered_map<BlockKey, ReadyEntry, BlockKeyHash> entries_;
    std::array<std::deque<QueueNode>, kPriorityLevels> queues_;
};

// Segmented LRU for blocks that have served a real request. First uses can
// borrow all unused protected slots. A second use promotes the block, up to
// protected_cap_. New arrivals always replace a probationary block first.
class HotProtectedReuseCache {
public:
    enum class LookupKind : std::uint8_t { miss = 0, probation_hit, protected_hit };

    struct LookupResult {
        LookupKind kind = LookupKind::miss;
        const std::uint8_t* data = nullptr;
        bool promoted = false;
    };

    HotProtectedReuseCache(std::size_t budget_bytes, std::size_t block_bytes,
                           std::uint32_t probation_percent = 20u)
        : block_bytes_(block_bytes) {
        if (budget_bytes == 0 || block_bytes == 0) return;
        const std::size_t per_slot = block_bytes + sizeof(SlotMeta);
        capacity_ = budget_bytes / per_slot;
        if (capacity_ == 0) return;
        if (capacity_ == 1 || probation_percent == 0) {
            probation_cap_ = capacity_;
            protected_cap_ = 0;
        } else {
            probation_cap_ =
                std::max<std::size_t>(1, (capacity_ * std::min<std::uint32_t>(probation_percent, 50u)) / 100u);
            protected_cap_ = capacity_ - probation_cap_;
            if (protected_cap_ == 0 && capacity_ >= 2) {
                probation_cap_ = 1;
                protected_cap_ = capacity_ - 1;
            }
        }
        storage_.resize(capacity_ * block_bytes_);
        free_slots_.reserve(capacity_);
        for (std::size_t i = capacity_; i > 0; --i) free_slots_.push_back(i - 1);
        index_.reserve(capacity_ * 2);
    }

    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t probation_capacity() const noexcept { return probation_cap_; }
    std::size_t protected_capacity() const noexcept { return protected_cap_; }
    std::size_t size() const noexcept { return index_.size(); }
    std::size_t probation_size() const noexcept { return probation_.size(); }
    std::size_t protected_size() const noexcept { return protected_.size(); }

    bool contains(BlockKey key, std::uint64_t expected_version) const noexcept {
        auto it = index_.find(key);
        return it != index_.end() && it->second.version == expected_version;
    }

    // Lookup and (when `touch` is true) promote Probation -> Protected on second hit.
    LookupResult find(BlockKey key, std::uint64_t expected_version, bool touch = true) noexcept {
        auto it = index_.find(key);
        if (it == index_.end()) return {};
        SlotMeta& meta = it->second;
        if (meta.version != expected_version) return {};

        const std::uint8_t* ptr = slot_ptr(meta.slot);
        if (!touch) {
            return {meta.in_protected ? LookupKind::protected_hit : LookupKind::probation_hit, ptr,
                    false};
        }

        if (meta.in_protected) {
            protected_.splice(protected_.begin(), protected_, meta.list_it);
            return {LookupKind::protected_hit, ptr, false};
        }

        if (protected_cap_ > 0) {
            if (protected_.size() >= protected_cap_) {
                auto& demoted = index_.find(protected_.back())->second;
                probation_.splice(probation_.begin(), protected_, demoted.list_it);
                demoted.in_protected = false;
            }
            protected_.splice(protected_.begin(), probation_, meta.list_it);
            meta.in_protected = true;
            return {LookupKind::probation_hit, ptr, true};
        }

        probation_.splice(probation_.begin(), probation_, meta.list_it);
        return {LookupKind::probation_hit, ptr, false};
    }

    // Insert a REAL demanded block into the Probation segment.
    // Returns true if a hot Protected page was shielded (eviction stayed inside Probation).
    bool insert_demanded(BlockKey key, std::int32_t chunk, std::uint64_t version,
                         const std::uint8_t* data) noexcept {
        if (capacity_ == 0 || !data) return false;
        auto existing = index_.find(key);
        if (existing != index_.end()) {
            auto& meta = existing->second;
            if (meta.in_protected && meta.version != version) {
                probation_.splice(probation_.begin(), protected_, meta.list_it);
                meta.in_protected = false;
            }
            std::memcpy(slot_ptr(meta.slot), data, block_bytes_);
            meta.chunk = chunk;
            meta.version = version;
            return false;
        }

        bool protected_shielded = false;
        if (free_slots_.empty()) {
            if (!probation_.empty()) {
                evict_key(probation_.back());
                if (!protected_.empty()) protected_shielded = true;
            } else if (!protected_.empty()) {
                evict_key(protected_.back());
            } else {
                return false;
            }
        }

        const std::size_t slot = free_slots_.back();
        // A cache insert is optional. If the metadata allocator is under
        // pressure, leave the slot free and return the verified demand bytes.
        try {
            probation_.push_front(key);
        } catch (const std::bad_alloc&) {
            return false;
        }
        try {
            index_.emplace(key, SlotMeta{slot, chunk, version, false, probation_.begin()});
        } catch (const std::bad_alloc&) {
            probation_.pop_front();
            return false;
        }
        free_slots_.pop_back();
        std::memcpy(slot_ptr(slot), data, block_bytes_);
        return protected_shielded;
    }

    void invalidate_chunk(std::int32_t layer, std::int32_t chunk) noexcept {
        for (auto it = index_.begin(); it != index_.end();) {
            if (it->first.layer == layer && it->second.chunk == chunk) {
                const auto meta = it->second;
                if (meta.in_protected) protected_.erase(meta.list_it);
                else probation_.erase(meta.list_it);
                free_slots_.push_back(meta.slot);
                it = index_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void invalidate_from_chunk(std::int32_t first_chunk) noexcept {
        for (auto it = index_.begin(); it != index_.end();) {
            if (it->second.chunk >= first_chunk) {
                const auto meta = it->second;
                if (meta.in_protected) protected_.erase(meta.list_it);
                else probation_.erase(meta.list_it);
                free_slots_.push_back(meta.slot);
                it = index_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void reset() noexcept {
        probation_.clear();
        protected_.clear();
        index_.clear();
        free_slots_.clear();
        for (std::size_t i = capacity_; i > 0; --i) free_slots_.push_back(i - 1);
    }

private:
    struct SlotMeta {
        std::size_t slot = 0;
        std::int32_t chunk = 0;
        std::uint64_t version = 0;
        bool in_protected = false;
        std::list<BlockKey>::iterator list_it;
    };

    std::uint8_t* slot_ptr(std::size_t slot) noexcept {
        return storage_.data() + slot * block_bytes_;
    }

    void evict_key(BlockKey key) noexcept {
        auto it = index_.find(key);
        if (it == index_.end()) return;
        const auto meta = it->second;
        if (meta.in_protected) protected_.erase(meta.list_it);
        else probation_.erase(meta.list_it);
        free_slots_.push_back(meta.slot);
        index_.erase(it);
    }

    std::size_t block_bytes_ = 0;
    std::size_t capacity_ = 0;
    std::size_t probation_cap_ = 0;
    std::size_t protected_cap_ = 0;
    std::vector<std::uint8_t> storage_;
    std::vector<std::size_t> free_slots_;
    std::list<BlockKey> probation_;
    std::list<BlockKey> protected_;
    std::unordered_map<BlockKey, SlotMeta, BlockKeyHash> index_;
};

}  // namespace moe_turbo::kv::anticipation
