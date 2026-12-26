#pragma once

#include "domain/ports.hpp"

#include <vector>

namespace moe_turbo::real_weights {

// Pure orchestration service (depends ONLY on abstract ports).
// Enforces 32 GiB working-set cap, page-warms selected unique GGUF experts,
// separates page_warmed_pool (RAM-resident, LLC-cold) vs short_cache (warm),
// checks finite/nonzero/bitwise-exact SHA-256 across all runs, and emits JSONL.
class BenchmarkService {
public:
    BenchmarkService(const IWeightStore& weights, IBenchKernel& kernel, IOutputSink& sink) noexcept
        : weights_(weights), kernel_(kernel), sink_(sink) {}

    SessionSummary run(const Manifest& manifest, const BenchConfig& config);

private:
    const IWeightStore& weights_;
    IBenchKernel& kernel_;
    IOutputSink& sink_;
};

}  // namespace moe_turbo::real_weights
