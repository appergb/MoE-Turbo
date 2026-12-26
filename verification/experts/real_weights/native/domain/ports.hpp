#pragma once

#include "domain/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace moe_turbo::real_weights {

// Port: read-only validated routed-expert weight store (e.g. multi-shard GGUF mmap).
class IWeightStore {
public:
    virtual ~IWeightStore() = default;
    virtual const ModelInfo& info() const noexcept = 0;
    virtual const LayerWeightView& layer(int layer_idx) const = 0;
};

// Port: validated manifest loader.
class IManifestSource {
public:
    virtual ~IManifestSource() = default;
    virtual Manifest load(const std::string& path, const ModelContract& expected) const = 0;
};

struct PreparedExpertJob {
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
    float weight = 0.0f;
    int row = 0;
};

struct KernelCall {
    const LayerWeightView* layer = nullptr;
    const PreparedExpertJob* jobs = nullptr;
    int n_jobs = 0;
    int rows = 0;
    int n_embd = 0;
    int n_ff = 0;
    const float* x = nullptr;
    float clamp_limit = 10.0f;
    bool warm_next = false;
    float* out = nullptr;
};

// Port: CPU cold-expert execution engine + worker pool (wraps strata::poly::cpu_experts).
class IBenchKernel {
public:
    virtual ~IBenchKernel() = default;
    virtual int threads() const noexcept = 0;
    virtual int pinned_count() const noexcept = 0;
    virtual ActiveFlags active_flags() const = 0;
    virtual bool is_wave_eligible(const LayerWeightView& layer, int rows, int unique_experts,
                                  int n_embd, int n_ff) const noexcept = 0;
    virtual void execute(const KernelCall& call) = 0;
    // Evicts shared LLC and workers' private caches across the active worker pool.
    virtual uint64_t flush_caches(uint8_t* scratch, size_t bytes, uint64_t epoch) = 0;
};

// Port: structured JSONL output sink.
class IOutputSink {
public:
    virtual ~IOutputSink() = default;
    virtual void emit_session_meta(const SessionMeta& meta) = 0;
    virtual void emit_case_result(const CaseResult& result) = 0;
    virtual void emit_session_summary(const SessionSummary& summary) = 0;
};

}  // namespace moe_turbo::real_weights
