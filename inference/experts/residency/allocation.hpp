#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace moe_turbo::residency {

enum class Priority { per_byte, frequency, balanced, transfer };

inline Priority configured_priority() noexcept {
    static const Priority choice = [] {
        const char* value = std::getenv("MOE_TURBO_EXPERT_PLACEMENT");
        if (value && !std::strcmp(value, "frequency")) return Priority::frequency;
        if (value && !std::strcmp(value, "balanced")) return Priority::balanced;
        if (value && !std::strcmp(value, "transfer")) return Priority::transfer;
        return Priority::per_byte;
    }();
    return choice;
}

// Reorder only storage candidates. The native allocator retains ownership of
// the byte budget, alignment, slot classes, transport and allocation rollback.
template<class Candidate, class SlotBytes>
void prioritize(std::vector<Candidate>& items, int experts, Priority policy, SlotBytes slot_bytes) {
    if (items.empty() || policy == Priority::per_byte || experts <= 0) return;
    for (auto& c : items) {
        const double bytes = static_cast<double>(slot_bytes(c));
        c.value *= bytes;
        if (policy == Priority::transfer) c.value *= bytes;
    }
    if (policy != Priority::balanced) return;

    // Each layer contributes one row per available slot rank, in descending
    // usage order. During growth the existing and in-flight rows count first.
    std::sort(items.begin(), items.end(), [](const Candidate& a, const Candidate& b) {
        if (a.il != b.il) return a.il < b.il;
        return a.value != b.value ? a.value > b.value : a.e < b.e;
    });
    for (size_t first = 0, next = 0; first < items.size(); first = next) {
        while (next < items.size() && items[next].il == items[first].il) ++next;
        const double highest = items[first].value;
        const auto cold = std::min(static_cast<size_t>(experts), next - first);
        for (size_t i = first; i < next; ++i) {
            const double rank = static_cast<double>(cold) - static_cast<double>(i - first);
            const double share = highest > 0 ? items[i].value / highest : 0.0;
            items[i].value = rank + 0.5 * share;
        }
    }
}

} // namespace moe_turbo::residency
