#pragma once

#include "inference/kv/spill/archive.hpp"
#include "inference/kv/spill/dispatch.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <future>
#include <system_error>

namespace moe_turbo::kv {

struct LayerStats {
    std::uint64_t requests = 0, issued = 0, ready = 0, joined = 0, wasted = 0;
    std::uint64_t fallback = 0, peak = 0;
    std::uint64_t small_calls = 0, reused_views = 0, prefix_peak = 0, mapped_peak = 0;
};

// Bound growth slack, never a requested byte. A copied archive can have
// more sealed chunks than the local warm policy normally evicts.
constexpr std::size_t layer_capacity(std::size_t budget, std::size_t current,
                                     std::size_t need, std::size_t retained_limit) {
    const auto limit = need <= budget / 2 ? budget / 2 : budget;
    const auto target = std::min(limit, std::max(need, current + current / 2));
    return retained_limit >= need ? std::min(target, retained_limit) : target;
}

// One owner serializes all archive operations. A second buffer, when it fits,
// reads the next layer while the GPU consumes the first. No selection IDs are
// predicted here: only the target's final block numbers can address the view.
template<class Mapping>
class LayerReader {
public:
    explicit LayerReader(std::size_t budget, std::size_t retained_limit = 0)
        : budget_(budget), retained_limit_(budget ? retained_limit : 0) {}
    LayerReader(const LayerReader&) = delete;
    LayerReader& operator=(const LayerReader&) = delete;

    const LayerStats& stats() const noexcept { return stats_; }
    bool enabled() const noexcept { return budget_ != 0; }
    std::size_t budget() const noexcept { return budget_; }

    bool reuse_last() const noexcept { return retained_limit_ != 0; }

    // Only the serialized host gather may borrow these pages. A prefix read
    // or a release revokes the lease before resizing, scheduling I/O or reuse.
    template<class Fence>
    void begin_decode(const Archive* store, int batch, Fence fence) {
        invalidate();
        if (!store || !store->revision() || !capacity_ || reuse_last() || store->anticipation_active() ||
            batch <= 0 || batch >= 128) {
            decode_.revoke();
            return;
        }
        const auto width = static_cast<std::size_t>(store->layout().block_bytes);
        if (decode_.matches(store, store->revision(), width)) return;
        decode_.revoke();
        const auto start = std::chrono::steady_clock::now();
        fence();
        const auto elapsed = std::chrono::steady_clock::now() - start;
        decode_.borrow(store, store->revision(), width, pages_[0].host(), pages_[1].host(), capacity_,
                       std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count());
    }
    DecodeCache* overflow() noexcept { return decode_.active() ? &decode_ : nullptr; }
    const DecodeCache::Stats& decode_stats() const noexcept { return decode_.stats(); }

    // No I/O on this path. Only the fully verified final layer can outlive its
    // prefill substeps. The GPU still probes all selected blocks by absolute ID.
    moe::kv::StagedRows small_view(const Archive* store, int layer, int chunks, int& next) {
        if (!reuse_last()) return {};
        ++stats_.small_calls;
        if (!store || pending_.valid() || last_.layer < 0 || last_.source != store || !last_.revision ||
            last_.revision != store->revision() || chunks != last_.chunks) return {};
        if (next == last_.layer) next = -1; // no cross-layer disk hint into a mapped layer
        if (layer != last_.layer) return {};
        ++stats_.reused_views;
        stats_.prefix_peak = std::max<std::uint64_t>(stats_.prefix_peak, current_bytes_);
        const auto mapped = capacity_ * (pages_[1].host() ? 2 : 1);
        stats_.mapped_peak = std::max<std::uint64_t>(stats_.mapped_peak, mapped);
        return {pages_[active_].device(), nullptr, chunks * Archive::blocks};
    }

    // End substep reuse and join the worker. This does not overwrite a page.
    // A retained final view independently checks the archive revision.
    void invalidate() {
        current_ = -1;
        if (!pending_.valid()) return;
        ++stats_.wasted;
        predicted_ = -1;
        pending_.get();
    }

    template<class Fence>
    void release(Fence fence) {
        if (decode_.active()) decode_.revoke();
        last_ = {};
        invalidate();
        if (capacity_) fence();
        for (auto& page : pages_) page.release();
        capacity_ = 0;
        blocked_ = 0;
    }

    template<class Fence>
    moe::kv::StagedRows read(Archive& store, int layer, int next, int chunks, int rows, Fence fence) {
        if (decode_.active()) decode_.revoke();
        if (layer < 0 || chunks <= 0 || chunks > 128 || rows < 128 ||
            chunks * Archive::blocks > static_cast<std::int64_t>(rows) * 256) {
            invalidate();
            return {};
        }
        const std::size_t bytes = static_cast<std::size_t>(chunks) * store.layout().chunk_bytes;
        if (bytes > budget_ || (blocked_ && bytes >= blocked_)) {
            invalidate();
            return {};
        }
        const auto view = [&] {
            return moe::kv::StagedRows{pages_[active_].device(), nullptr, chunks * Archive::blocks};
        };
        const bool same = !reuse_last() ||
            (last_.source == &store && last_.revision && last_.revision == store.revision());
        if (same && current_ == layer && bytes == current_bytes_) return view();

        if (reuse_last()) last_ = {}; // before swapping, fencing or repinning either page
        ++stats_.requests;
        const bool hit = same && pending_.valid() && next_size_ == bytes && predicted_ == layer;
        const bool ready = hit && pending_.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
        current_ = -1;
        if (pending_.valid()) {
            predicted_ = -1;
            pending_.get();
            if (hit) {
                active_ ^= 1;
                if (ready) ++stats_.ready;
                else ++stats_.joined;
            } else {
                ++stats_.wasted;
            }
        }
        // Prevent reuse or deallocation of a buffer referenced by an earlier
        // CUDA launch, including a layer switch after a prefix rewind.
        if (capacity_) fence();
        if (capacity_ < bytes) {
            // Re-registering a mapped multi-GiB slab at every prefix extension
            // stalls the producer. Grow within the current buffer count's cap.
            auto target = layer_capacity(budget_, capacity_, bytes, retained_limit_);
            for (auto& page : pages_) page.release();
            active_ = 0;
            capacity_ = 0;
            if (!pages_[0].allocate(target)) {
                if (target == bytes || !pages_[0].allocate(bytes)) {
                    ++stats_.fallback;
                    blocked_ = bytes;
                    return {};
                }
                target = bytes;
            }
            capacity_ = target;
            if (target <= budget_ / 2) pages_[1].allocate(target);
            stats_.peak = std::max<std::uint64_t>(stats_.peak, target * (pages_[1].host() ? 2 : 1));
        }
        if (!hit) store.read_prefix(layer, chunks, pages_[active_].host(), bytes);
        current_bytes_ = bytes;
        current_ = layer;
        auto* destination = pages_[active_ ^ 1].host();
        if (destination && next >= 0 && next != layer) {
            try {
                pending_ = std::async(std::launch::async, [&store, next, chunks, destination, bytes] {
                    store.read_prefix(next, chunks, destination, bytes);
                });
                next_size_ = bytes;
                predicted_ = next;
                ++stats_.issued;
            } catch (const std::system_error&) {
                ++stats_.fallback;
            }
        }
        if (reuse_last()) {
            const int final_layer = next < 0 && !store.anticipation_active() ? layer : -1;
            last_ = {&store, store.revision(), final_layer, chunks};
        }
        return view();
    }

private:
    const std::size_t budget_;
    const std::size_t retained_limit_;
    struct {
        const Archive* source = nullptr;
        std::uint64_t revision = 0;
        int layer = -1, chunks = 0;
    } last_;
    Mapping pages_[2];
    std::size_t capacity_ = 0, current_bytes_ = 0, next_size_ = 0, blocked_ = 0;
    int active_ = 0, current_ = -1, predicted_ = -1;
    LayerStats stats_;
    DecodeCache decode_;
    // Destroyed before pages_. std::async joins the outstanding operation.
    std::future<void> pending_;
};

} // namespace moe_turbo::kv
