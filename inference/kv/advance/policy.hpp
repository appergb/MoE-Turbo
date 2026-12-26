#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define MOE_KV_HD __host__ __device__
#else
#define MOE_KV_HD
#endif

namespace moe::kv {

struct Ahead {
    uint64_t* stamps = nullptr;
    unsigned long long* totals = nullptr;
    int budget = 0;
    bool forecast = false;
};

MOE_KV_HD constexpr int hint_count(int budget, int cap, int rows) {
    if (budget <= 0 || cap <= 0 || rows <= 0) return 0;
    const auto blocks = ((static_cast<int64_t>(cap) + 3) / 4) * rows;
    return blocks < budget ? static_cast<int>(blocks) : budget;
}

// A flattened stride divisible by the row count would only visit row zero.
// Rotate rows independently of the rank in the model's selected QSA IDs.
MOE_KV_HD constexpr int hint_row(int job, int jobs, int rows) {
    return rows <= jobs ? job % rows : static_cast<int>(static_cast<int64_t>(job) * rows / jobs);
}

MOE_KV_HD constexpr int hint_column(int job, int jobs, int count) {
    const auto blocks = (static_cast<int64_t>(count) + 3) / 4;
    return static_cast<int>(job * blocks / jobs) * 4;
}

MOE_KV_HD constexpr bool immutable_block(int cell, long long position, long long ring_start) {
    return cell >= 0 && (static_cast<long long>(cell | 3) < position)
        && (static_cast<long long>(cell | 3) < ring_start);
}

// The current attention invocation owns every slot at clock - 1. A hint can
// never evict such a slot, even when the cache is full or the clock wraps.
MOE_KV_HD constexpr bool may_replace(uint32_t age, uint32_t clock, bool forecast) {
    return clock > 1 && (age == 0 || (age < clock && clock - age > (forecast ? 12u : 1u)));
}

MOE_KV_HD constexpr uint64_t stamp(uint32_t clock, uint32_t tag) {
    return (static_cast<uint64_t>(clock) << 32) | tag;
}

MOE_KV_HD constexpr bool consumed(uint64_t previous, uint64_t expected, uint64_t requested) {
    return previous < requested && expected == requested;
}

}  // namespace moe::kv

#undef MOE_KV_HD
