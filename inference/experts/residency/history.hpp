#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace moe_turbo::residency {

// This is a storage ranking value only. It never feeds back into the routing
// matrix, its selected IDs, normalization, weighting or arithmetic.
struct Policy {
    int half = 0;
    int trades = 0;
    int discount = 0;
    bool trace = false;

    static Policy read() {
        auto number = [](const char* key, int max_value) {
            const char* value = std::getenv(key);
            if (!value) return 0;
            char* end = nullptr;
            const long n = std::strtol(value, &end, 10);
            return n >= 0 && n <= max_value && !*end ? static_cast<int>(n) : 0;
        };
        return {number("MOE_TURBO_HALF", 4096), number("MOE_TURBO_TRADES", 64),
                number("MOE_TURBO_DUPLICATE_DISCOUNT", 100), number("MOE_TURBO_TRACE_HOT", 1) != 0};
    }

    float credit(int occurrences) const noexcept {
        if (occurrences < 2 || !discount) return static_cast<float>(occurrences);
        return 1.f + (occurrences - 1) * (0.01f * (100 - discount));
    }
};

inline const Policy& policy() noexcept {
    static const Policy active = Policy::read();
    return active;
}

// Optional diagnostic trace. Counts reflect the model's actual choices, including
// speculative rows. No text, token IDs, router logits or weights are persisted.
template<class Layers, class Uses>
void observe(const Layers& layers, const Uses& uses, int count, int experts) {
    if (!policy().trace || count != 40 || experts != 256 || layers.size() < 40 || uses.size() < 10240)
        return;
    std::fprintf(stderr, "MTHOT");
    for (int layer = 0; layer < count; ++layer) {
        const auto& slots = layers[layer].slot;
        if (slots.size() < static_cast<size_t>(experts)) continue;
        for (int e = 0; e < experts; ++e) {
            const int idx = layer * experts + e;
            if (uses[idx] > 0)
                std::fprintf(stderr, " %d,%d,%d", idx, static_cast<int>(uses[idx]), slots[e] != nullptr);
        }
    }
    std::fputc('\n', stderr);
}
}  // namespace moe_turbo::residency
