#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace moe_turbo::gpu {
using Tick = std::uint64_t;

struct Duration {
    Tick calls = 0;
    Tick sum = 0;
    Tick longest = 0;
    Tick graph_calls = 0;
    void note(Tick elapsed, bool graph) {
        ++calls;
        sum += elapsed;
        longest = std::max(longest, elapsed);
        graph_calls += static_cast<Tick>(graph);
    }
};

// A kernel waiting on a host doorbell occupies the GPU. It must be listed
// separately from gaps between kernels. Concurrent streams can overlap.
struct Ledger {
    std::vector<std::pair<Tick, Tick>> intervals;
    std::unordered_map<std::string, Duration> kernels;
    Tick missing = 0;
    Tick dropped = 0;

    void note(const char* name, Tick start, Tick end, bool graph) {
        if (!name || !*name || !start || end < start) {
            ++missing;
            return;
        }
        intervals.emplace_back(start, end);
        kernels[name].note(end - start, graph);
    }

    Tick busy() {
        std::sort(intervals.begin(), intervals.end());
        Tick active = 0, edge = 0;
        for (auto [start, end] : intervals) {
            if (end <= edge) continue;
            active += end - std::max(start, edge);
            edge = end;
        }
        return active;
    }
};
}  // namespace moe_turbo::gpu
