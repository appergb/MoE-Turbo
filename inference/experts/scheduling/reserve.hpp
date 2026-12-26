#pragma once

#include <algorithm>
#include <atomic>

namespace moe_turbo::scheduling {

// Only admission to the last tasks changes. The submitting thread always has
// access to the complete queue, even if no fast worker thread was scheduled.
constexpr int tail_limit(int size, int reserve) noexcept {
    return size - std::min(std::max(reserve, 0), size / 4);
}

inline int claim(std::atomic<int>& next, int size, int reserve) noexcept {
    if (reserve == 0) return next.fetch_add(1, std::memory_order_relaxed);
    const int cutoff = tail_limit(size, reserve);
    auto i = next.load(std::memory_order_relaxed);
    while (i < cutoff) {
        if (next.compare_exchange_weak(i, i+1, std::memory_order_relaxed)) return i;
    }
    return size;
}

} // namespace moe_turbo::scheduling
