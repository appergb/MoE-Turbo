#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace moe_turbo::speculation {

struct HistoryPolicy {
    bool strict;
    bool agreement;
    int swap_warmup;

    constexpr bool allows(int minimum, int matched) const noexcept {
        return !strict || (minimum > 0 && matched >= minimum);
    }

    // Small GPUs can use a linear extension when both proposers agree.
    // A divergent suffix must never replace any neural proposal here.
    int extend(const int32_t* neural, int drafted, const int32_t* suffix,
               int count, int matched, int minimum, int room) const noexcept {
        if (!agreement || !allows(minimum, matched) || matched < 5 || drafted < 2 ||
            drafted >= room || count <= drafted || !neural || !suffix) return drafted;
        if (!std::equal(neural, neural + drafted, suffix)) return drafted;
        return std::min({room, count, drafted + 2});
    }
};

inline const HistoryPolicy& history_policy() noexcept {
    static const HistoryPolicy value = [] {
        const auto on = [](const char* key) {
            const auto* flag = std::getenv(key);
            return flag && flag[0] == '1' && !flag[1];
        };
        const bool agreement = on("MOE_TURBO_HISTORY_AGREEMENT");
        return HistoryPolicy{agreement || on("MOE_TURBO_STRICT_LOOKUP"), agreement,
                             on("MOE_TURBO_SWAP_SAMPLES") ? 6 : 0};
    }();
    return value;
}

}  // namespace moe_turbo::speculation
