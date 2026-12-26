#pragma once

#include "domain/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace moe_turbo::real_weights {

// Platform-independent SplitMix64 generator. Avoids STL distribution divergence
// across MSVC STL, libc++, and libstdc++ so synthetic activations and weights
// are bit-identical across macOS, Linux, and Windows.
class SplitMix64 {
public:
    explicit constexpr SplitMix64(uint64_t seed) noexcept : state_(seed) {}

    constexpr uint64_t next_u64() noexcept {
        uint64_t z = (state_ += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }

    // Exact dyadic uniform in [-1.0f, 1.0f) using 24-bit significand precision.
    float next_signed_unit() noexcept {
        const uint32_t raw = static_cast<uint32_t>(next_u64() >> 40);  // 24 bits in [0, 2^24)
        const int32_t centered = static_cast<int32_t>(raw) - (1 << 23);
        return static_cast<float>(centered) * (1.0f / 8388608.0f);
    }

    // Exact dyadic uniform in [0.25f, 1.0f) for strictly positive router weights.
    float next_positive_weight() noexcept {
        const uint32_t raw = static_cast<uint32_t>(next_u64() >> 41);  // 23 bits in [0, 2^23)
        return 0.25f + 0.75f * (static_cast<float>(raw) * (1.0f / 8388608.0f));
    }

private:
    uint64_t state_ = 0;
};

// Synthesizes residual-like input activations x[rows, n_embd]:
// mostly small bell-shaped values (sum of 3 uniforms scaled to ~0.05) with sparse
// larger channels every 97 dims, matching realistic Q8_K/Q8_0 scale dynamics without
// ever depending on live prompts or STL distribution internals.
inline std::vector<float> synthesize_activations(uint64_t seed, int rows, int n_embd) {
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(n_embd);
    std::vector<float> x(total, 0.0f);
    SplitMix64 rng(seed ^ 0xA5A5A5A55A5A5A5Aull);
    for (int r = 0; r < rows; ++r) {
        float* row = x.data() + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
        for (int d = 0; d < n_embd; ++d) {
            const float tri = (rng.next_signed_unit() + rng.next_signed_unit() + rng.next_signed_unit()) * 0.05f;
            row[d] = (d % 97 == 0) ? (tri * 12.0f) : tri;
        }
    }
    return x;
}

// Synthesizes deterministic positive router weights for a manifest case's jobs.
// Normalized per row so row weights sum to (cold_count_in_row / top_k), reflecting
// partial cold-expert routing weights cleanly.
inline std::vector<float> synthesize_job_weights(uint64_t seed, int rows, int top_k,
                                                 const std::vector<ManifestJob>& jobs) {
    std::vector<float> weights(jobs.size(), 0.0f);
    std::vector<float> row_sum(static_cast<size_t>(rows), 0.0f);
    std::vector<int> row_cnt(static_cast<size_t>(rows), 0);
    for (size_t j = 0; j < jobs.size(); ++j) {
        const uint64_t key = seed ^ (static_cast<uint64_t>(jobs[j].row) * 0x9e3779b97f4a7c15ull) ^
                             (static_cast<uint64_t>(jobs[j].idx) * 0xbf58476d1ce4e5b9ull) ^
                             (static_cast<uint64_t>(j) * 0x94d049bb133111ebull);
        SplitMix64 rng(key);
        const float w = rng.next_positive_weight();
        weights[j] = w;
        row_sum[static_cast<size_t>(jobs[j].row)] += w;
        row_cnt[static_cast<size_t>(jobs[j].row)] += 1;
    }
    const float denom_k = static_cast<float>(top_k > 0 ? top_k : 8);
    for (size_t j = 0; j < jobs.size(); ++j) {
        const auto r = static_cast<size_t>(jobs[j].row);
        const float target = static_cast<float>(row_cnt[r]) / denom_k;
        weights[j] = (row_sum[r] > 0.0f) ? (weights[j] * (target / row_sum[r])) : (1.0f / denom_k);
    }
    return weights;
}

}  // namespace moe_turbo::real_weights
