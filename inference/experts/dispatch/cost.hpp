#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>

namespace moe_turbo::dispatch {

// Host wall times overlap the GPU. Each group references one expert, even
// when several speculative rows selected that expert in the same layer.
struct HostCosts {
    using Count = std::atomic<unsigned long long>;
    Count calls{0}, routes{0}, groups{0}, weights{0};
    Count prep_ns{0}, gate_ns{0}, down_ns{0};

    static unsigned long long duration(double start_ms, double stop_ms) noexcept {
        return stop_ms > start_ms ? static_cast<unsigned long long>((stop_ms - start_ms) * 1e6 + .5) : 0;
    }

    void record(int jobs, int unique, std::uint64_t bytes_per_expert, double start,
                double prep_end, double gate_end, double finish) noexcept {
        constexpr auto order = std::memory_order_relaxed;
        calls.fetch_add(1, order);
        routes.fetch_add(jobs, order);
        groups.fetch_add(unique, order);
        weights.fetch_add(unique * bytes_per_expert, order);
        prep_ns.fetch_add(duration(start, prep_end), order);
        gate_ns.fetch_add(duration(prep_end, gate_end), order);
        down_ns.fetch_add(duration(gate_end, finish), order);
    }

    void print(int rows) const noexcept {
        if (!calls.load()) return;
        std::fprintf(stderr, "moe-turbo: bell_cpu rows=%d calls=%llu routes=%llu groups=%llu "
                     "weight_bytes=%llu prep_ns=%llu gate_ns=%llu down_ns=%llu\n", rows,
                     calls.load(), routes.load(), groups.load(), weights.load(),
                     prep_ns.load(), gate_ns.load(), down_ns.load());
    }
};

inline std::array<HostCosts, 17> host_costs{};

inline void report_cpu_costs() noexcept {
    for (int i = 1; i <= 16; ++i) host_costs[i].print(i);
}

}  // namespace moe_turbo::dispatch
