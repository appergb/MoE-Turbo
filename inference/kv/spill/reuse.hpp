#pragma once

#include "inference/kv/spill/decode_cache.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <cstddef>
#include <vector>

namespace moe_turbo::kv {

// A bounded, pageable second chance for immutable blocks evicted from the
// GPU between two pieces of one prefill. Every key includes its layer.
class ReuseWindow {
    static constexpr size_t ways = 4;
    struct Tag {
        uint64_t time = 0;
        size_t key = 0;
    };
    using Set = std::array<Tag, ways>;

public:
    ReuseWindow(size_t budget, size_t width)
        : width_(width), sets_(budget / (sizeof(Set) + ways * width)) {
        if (!sets_.empty()) data_.reset(new uint8_t[sets_.size() * ways * width_]);
    }

    const uint8_t* find(size_t key, bool touch = true) noexcept {
        if (!data_) return nullptr;
        auto& set = sets_[key % sets_.size()];
        for (size_t w = 0; w < ways; ++w) {
            if (set[w].time && set[w].key == key) {
                if (touch) set[w].time = ++time_;
                return row(key, w);
            }
        }
        return nullptr;
    }

    void insert(size_t key, const uint8_t* block, DecodeCache* overflow = nullptr) noexcept {
        if (!data_) {
            if (overflow) overflow->insert(key, block, true);
            return;
        }
        auto& set = sets_[key % sets_.size()];
        size_t victim = 0;
        for (size_t w = 0; w < ways; ++w) {
            if (set[w].time && set[w].key == key) {
                victim = w;
                break;
            }
            if (set[w].time < set[victim].time) victim = w;
        }
        // Admit overflow rows directly. If both sets are full, let the
        // original LRU replace a row so a hash collision cannot freeze it.
        if (overflow && set[victim].time && set[victim].key != key &&
            overflow->insert(key, block, false)) return;
        std::memcpy(row(key, victim), block, width_);
        set[victim] = {++time_, key};
    }

    void invalidate(size_t first, size_t count) noexcept {
        if (!data_) return;
        for (size_t i = 0; i < count; ++i) {
            const size_t key = first + i;
            for (auto& tag : sets_[key % sets_.size()])
                if (tag.key == key) tag.time = 0;
        }
    }

    void reset() noexcept {
        for (auto& set : sets_) set = {};
        time_ = 0;
    }

    size_t capacity() const noexcept { return sets_.size() * ways; }

private:
    uint8_t* row(size_t key, size_t way) const noexcept {
        return data_.get() + ((key % sets_.size()) * ways + way) * width_;
    }

    const size_t width_;
    std::vector<Set> sets_;
    std::unique_ptr<uint8_t[]> data_;
    uint64_t time_ = 0;
};

}  // namespace moe_turbo::kv
