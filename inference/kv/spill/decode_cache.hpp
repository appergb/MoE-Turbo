#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace moe_turbo::kv {

class Archive;

// Both tags and packed rows live in the layer pages after the GPU fence.
class DecodeCache {
    static constexpr std::size_t ways = 8;
    struct Set {
        std::uint32_t key[ways]; // Flat archive block ID + 1, zero denotes an empty slot.
        std::uint32_t next;
    };
    struct Bucket {
        std::uint8_t* tags;
        std::uint8_t* rows;
    };

public:
    struct Stats {
        unsigned long long leases = 0, peak = 0, slots = 0, fence_us = 0;
        unsigned long long probes = 0, hits = 0, stores = 0, evictions = 0, suppressed = 0;
    };

    DecodeCache() = default;
    DecodeCache(const DecodeCache&) = delete;
    DecodeCache& operator=(const DecodeCache&) = delete;
    const Stats& stats() const noexcept { return stats_; }
    bool active() const noexcept { return owner_ != nullptr; }

    bool matches(const Archive* owner, std::uint64_t revision, std::size_t width) const noexcept {
        return owner && owner == owner_ && revision && revision == revision_ && width == width_;
    }

    void revoke() noexcept {
        owner_ = nullptr;
        pages_[0] = pages_[1] = nullptr;
        sets_ = 0;
    }

    void borrow(const Archive* owner, std::uint64_t revision, std::size_t width,
                std::uint8_t* first, std::uint8_t* second, std::size_t bytes,
                unsigned long long fence_us) noexcept {
        revoke();
        if (!owner || !revision || !first || (width != 8192 && width != 4352)) return;
        sets_ = bytes / (sizeof(Set) + ways * width);
        if (!sets_) return;
        width_ = width;
        pages_[0] = first;
        pages_[1] = second;
        for (auto* p : pages_) if (p) std::memset(p, 0, sets_ * sizeof(Set));
        owner_ = owner;
        revision_ = revision;
        const auto pages = second ? 2ull : 1ull;
        ++stats_.leases;
        stats_.peak = std::max(stats_.peak, pages * bytes);
        stats_.slots = std::max(stats_.slots, pages * sets_ * ways);
        stats_.fence_us += fence_us;
    }

    // Archive must verify the checksum before counting or publishing a hit.
    const std::uint8_t* find(std::size_t key, bool demand) noexcept {
        if (!active()) return nullptr;
        if (demand) ++stats_.probes;
        const auto b = bucket(key);
        Set tags;
        std::memcpy(&tags, b.tags, sizeof(tags));
        for (std::size_t i = 0; i < ways; ++i) {
            if (tags.key[i] != key + 1) continue;
            if (!demand) ++stats_.suppressed;
            return b.rows + i * width_;
        }
        return nullptr;
    }
    void verified_hit() noexcept { ++stats_.hits; }

    bool insert(std::size_t key, const std::uint8_t* src, bool replace) noexcept {
        if (!active()) return false;
        const auto b = bucket(key);
        Set tags;
        std::memcpy(&tags, b.tags, sizeof(tags));
        const auto i = tags.next % ways;
        if (tags.key[i] && !replace) return false;
        if (tags.key[i]) ++stats_.evictions;
        std::memcpy(b.rows + i * width_, src, width_);
        tags.key[i] = static_cast<std::uint32_t>(key + 1);
        tags.next = static_cast<std::uint32_t>((i + 1) % ways);
        std::memcpy(b.tags, &tags, sizeof(tags));
        ++stats_.stores;
        return true;
    }

private:
    Bucket bucket(std::size_t key) const noexcept {
        // Spread independent layers across sets. Keys are < 128*128*2048.
        const auto hash = (key * 0x9e3779b97f4a7c15ull) >> 32;
        const auto index = (hash * (pages_[1] ? 2 * sets_ : sets_)) >> 32;
        const auto local = index >= sets_ ? index - sets_ : index;
        auto* page = pages_[index >= sets_];
        return {page + local * sizeof(Set), page + sets_ * sizeof(Set) + local * ways * width_};
    }

    const Archive* owner_ = nullptr;
    std::uint64_t revision_ = 0;
    std::size_t width_ = 0, sets_ = 0;
    std::uint8_t* pages_[2]{};
    Stats stats_;
};

} // namespace moe_turbo::kv
