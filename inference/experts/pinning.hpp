#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace moe_turbo {

// Leave the staging slots in each weight layout alone. Keeping complete layers
// together lets the copy stream submit a contiguous batch with no pageable holes.
template <class Entry>
std::size_t limit_pinning(std::vector<std::vector<Entry>>& wanted,
                          const std::vector<std::size_t>& stride,
                          const std::vector<std::size_t>& spares, std::size_t cap) {
    if (wanted.size() != stride.size() || wanted.size() != spares.size()) return 0;
    for (std::size_t c = 0; c < stride.size(); ++c) {
        if (!stride[c]) continue;
        if (spares[c] > cap / stride[c]) return 0;
        cap -= spares[c] * stride[c];
    }
    std::size_t slots = 0;
    for (std::size_t c = 0; c < stride.size(); ++c) {
        if (!stride[c]) continue;
        auto& entries = wanted[c];
        const std::size_t count = std::min(entries.size(), cap / stride[c]);
        entries.resize(count);
        slots += count;
        cap -= count * stride[c];
    }
    return slots;
}
}  // namespace moe_turbo
