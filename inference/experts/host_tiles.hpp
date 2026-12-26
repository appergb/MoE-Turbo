#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#if defined(_MSC_VER) && defined(_M_X64)
#include <immintrin.h>
#endif

namespace moe_turbo {

inline bool stripe_prefetch() noexcept {
    static const bool on = [] {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
        const auto* s = std::getenv("MOE_TURBO_STRIPE_PREFETCH");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
        return s && s[0] == '1' && !s[1];
    }();
    return on;
}

inline void warm_lines(const uint8_t* bytes, std::size_t length, std::size_t limit = 256) noexcept {
    if (!bytes) return;
    const std::size_t end = length < limit ? length : limit;
    for (std::size_t i = 0; i < end; i += 64) {
#if defined(_MSC_VER) && defined(_M_X64)
        _mm_prefetch(reinterpret_cast<const char*>(bytes + i), _MM_HINT_T1);
#elif defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(bytes + i, 0, 2);
#endif
    }
}

// Match the future worker's row stripe, not the previous expert's stride.
// Never touch pending pool pages or a packed LUT through a raw matrix view.
template<class Job>
inline void warm_pair(const Job& job, int first, int count, std::size_t gate_row,
                      std::size_t up_row, std::size_t limit = 256) noexcept {
    if (job.tmac_gate || job.tmac_up || !job.gate || !job.up || first < 0 || count <= 0) return;
    warm_lines(job.gate + std::size_t(first) * gate_row, std::size_t(count) * gate_row, limit);
    warm_lines(job.up + std::size_t(first) * up_row, std::size_t(count) * up_row, limit);
}

// The worker pool joins before these read-only views expire. Partition the
// leading cache lines across tasks, including when a task handles a short tail.
struct ExpertLookahead {
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    std::size_t gate_bytes = 0;
    std::size_t up_bytes = 0;

    template<class Issue>
    static void stripe(const uint8_t* base, std::size_t bytes, std::size_t budget,
                       int task, int tasks, Issue issue) noexcept {
        if (!base || tasks <= 0 || task < 0 || task >= tasks) return;
        const std::size_t n = bytes < budget ? bytes : budget;
        const auto lines = n / 64 + (n % 64 != 0);
        const auto per = lines / tasks;
        const auto remainder = lines % tasks;
        const auto slot = static_cast<std::size_t>(task);
        const auto start = (per * slot + (slot < remainder ? slot : remainder)) * 64;
        if (start >= n) return;
        const auto span = (per + (slot < remainder)) * 64;
        issue(base + start, span < n - start ? span : n - start);
    }

    static void read(const uint8_t* ptr, std::size_t n) noexcept { warm_lines(ptr, n, n); }

    void next_layer(int task, int tasks) const noexcept {
        // At most 128 KiB of speculative traffic per predicted layer.
        stripe(gate, gate_bytes, 65536, task, tasks, read);
        stripe(up, up_bytes, 65536, task, tasks, read);
    }
};

} // namespace moe_turbo
