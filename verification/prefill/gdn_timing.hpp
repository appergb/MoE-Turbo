#pragma once

#include <algorithm>
#include <array>
#include <vector>

namespace moe_turbo::checks {

// Let a mobile GPU leave its idle clocks before recording either median.
// Warm-up is bounded even if event timestamps have insufficient resolution.
template <class Measure>
std::array<double, 2> gdn_pair(Measure measure, int repetitions = 16) {
    double warm_ms = 0;
    for (int i = 0; i < 512 && (i < 4 || warm_ms < 240.0); ++i) {
        warm_ms += measure(false);
        warm_ms += measure(true);
    }
    std::array<std::vector<double>, 2> samples;
    for (int i = 0; i < repetitions; ++i) {
        const bool first = (i % 2) != 0;
        samples[first].push_back(measure(first));
        samples[!first].push_back(measure(!first));
    }
    std::array<double, 2> result{};
    for (int side = 0; side < 2; ++side) {
        auto& values = samples[side];
        std::sort(values.begin(), values.end());
        result[side] = 0.5 * (values[(repetitions - 1) / 2] + values[repetitions / 2]);
    }
    return result;
}

}  // namespace moe_turbo::checks
