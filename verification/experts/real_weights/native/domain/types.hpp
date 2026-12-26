#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace moe_turbo::real_weights {

// Default Qwen4-35B-A3B routed-expert contract.
struct ModelContract {
    int num_layers = 40;
    int experts_per_layer = 256;
    int n_embd = 2048;
    int n_ff = 512;
    int top_k = 8;
    // Allowed GGML quant ids for routed experts: Q4_K(12), Q5_K(13), Q6_K(14).
    std::vector<int> allowed_quant_types{12, 13, 14};

    static ModelContract qwen4_35b_a3b() { return ModelContract{}; }

    bool is_default_qwen4() const noexcept {
        return num_layers == 40 && experts_per_layer == 256 && n_embd == 2048 && n_ff == 512 &&
               top_k == 8 && allowed_quant_types.size() == 3 && allowed_quant_types[0] == 12 &&
               allowed_quant_types[1] == 13 && allowed_quant_types[2] == 14;
    }
};

struct ExpertWeights {
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
    size_t gate_bytes = 0;
    size_t up_bytes = 0;
    size_t down_bytes = 0;
};

struct LayerWeightView {
    int layer = 0;
    int gate_type = 0;
    int up_type = 0;
    int down_type = 0;
    std::string gate_type_name;
    std::string up_type_name;
    std::string down_type_name;
    bool fused_gate_up = false;

    const uint8_t* gate_base = nullptr;
    const uint8_t* up_base = nullptr;
    const uint8_t* down_base = nullptr;
    size_t gate_bytes = 0;
    size_t up_bytes = 0;
    size_t down_bytes = 0;
    size_t gate_stride = 0;
    size_t up_stride = 0;
    size_t down_stride = 0;

    size_t gate_shard = 0;
    size_t up_shard = 0;
    size_t down_shard = 0;

    size_t expert_bytes() const noexcept { return gate_bytes + up_bytes + down_bytes; }

    ExpertWeights expert(int expert_idx) const noexcept {
        ExpertWeights w{};
        const auto e = static_cast<size_t>(expert_idx);
        w.gate = gate_base + e * gate_stride;
        w.up = up_base + e * up_stride;
        w.down = down_base + e * down_stride;
        w.gate_bytes = gate_bytes;
        w.up_bytes = up_bytes;
        w.down_bytes = down_bytes;
        return w;
    }
};

struct ModelInfo {
    std::string model_basename;
    std::string architecture;
    size_t shard_count = 0;
    int num_layers = 0;
    int experts_per_layer = 0;
    int n_embd = 0;
    int n_ff = 0;
    bool contract_override = false;
};

struct ManifestExpert {
    int idx = 0;           // global index = layer * experts_per_layer + expert
    int expert = 0;        // local expert index in [0, experts_per_layer)
    int multiplicity = 0;  // total occurrences across rows in this round
};

struct ManifestJob {
    int row = 0;     // synthetic row in [0, rows)
    int idx = 0;     // global index = layer * experts_per_layer + expert
    int expert = 0;  // local expert index in [0, experts_per_layer)
};

struct ManifestCase {
    std::string case_id;
    std::string source_name;
    int round_index = 0;
    int layer = 0;
    int rows = 0;
    std::string profile;
    uint64_t activation_seed = 0;
    int unique_experts = 0;
    int total_jobs = 0;
    int max_multiplicity = 0;
    std::vector<ManifestExpert> experts;
    std::vector<ManifestJob> jobs;
};

struct Manifest {
    int schema_version = 1;
    std::string kind;
    std::string manifest_sha256;
    ModelContract contract;
    std::vector<ManifestCase> cases;
};

enum class CacheRegime {
    page_warmed_pool,
    short_cache,
};

enum class RegimeMode {
    both,
    page_warmed_pool,
    short_cache,
};

inline const char* cache_regime_name(CacheRegime r) noexcept {
    return r == CacheRegime::page_warmed_pool ? "page_warmed_pool" : "short_cache";
}

inline const char* regime_mode_name(RegimeMode m) noexcept {
    switch (m) {
        case RegimeMode::both:
            return "both";
        case RegimeMode::page_warmed_pool:
            return "page_warmed_pool";
        case RegimeMode::short_cache:
            return "short_cache";
    }
    return "both";
}

struct ActiveFlags {
    std::string isa;
    std::string arith;
    bool have_cpu_iq8 = false;
    bool have_cpu_iq8_vnni = false;
    bool cold_wave = false;
    bool cold_team = false;
    bool stripe_prefetch = false;
    int q4k_compute = 1;
    int q4k_prefetch = 2;
    bool q4k_vnni = true;
    int q4k_per = 0;
    int q4k_dper = 0;
    int q6k_compute = 1;
    int q6k_prefetch = 2;
    bool q6k_vnni = true;
    bool cpu_iq8 = true;
    std::string cpu_iq8_min_m_env;
    std::string worker_tail_env;
    std::string cpu_spin_us_env;
    std::string down_multirow_env;
    std::string force_isa_env;
};

struct BenchConfig {
    int threads = 1;
    std::string pin_workers = "none";  // "none", "auto", or CPU list like "2,4,6-15"
    bool warm_next = false;
    RegimeMode regime_mode = RegimeMode::both;
    int iters = 15;
    int warmup_iters = 3;
    size_t llc_flush_mib = 96;
    size_t max_pool_mib = 2048;
    float clamp_limit = 10.0f;
    std::vector<int> filter_rows;
    std::vector<int> filter_layers;
    std::string filter_case_prefix;
};

struct PageWarmStats {
    size_t unique_experts = 0;
    uint64_t unique_bytes = 0;
    uint64_t pages_touched = 0;
    double elapsed_ms = 0.0;
    uint64_t checksum_sink = 0;
};

struct SessionMeta {
    ModelInfo model;
    std::string manifest_sha256;
    int threads = 1;
    std::string pin_workers;
    int pinned_count = 0;
    bool warm_next = false;
    ActiveFlags flags;
    BenchConfig config;
    PageWarmStats page_warm;
    size_t selected_cases = 0;
};

struct TimingStats {
    int iters = 0;
    double min_us = 0.0;
    double median_us = 0.0;
    double mean_us = 0.0;
    double p95_us = 0.0;
    double max_us = 0.0;
};

struct CaseResult {
    std::string case_id;
    std::string source_name;
    int round_index = 0;
    std::string profile;
    int layer = 0;
    int rows = 0;
    CacheRegime regime = CacheRegime::page_warmed_pool;

    std::string gate_quant;
    std::string up_quant;
    std::string down_quant;
    int gate_quant_id = 0;
    int up_quant_id = 0;
    int down_quant_id = 0;
    bool fused_gate_up = false;

    int n_embd = 0;
    int n_ff = 0;
    int jobs = 0;
    int unique_experts = 0;
    int max_multiplicity = 0;
    double reuse_factor = 0.0;
    bool wave_eligible = false;

    uint64_t gate_bytes_per_expert = 0;
    uint64_t up_bytes_per_expert = 0;
    uint64_t down_bytes_per_expert = 0;
    uint64_t expert_bytes = 0;
    uint64_t unique_weight_bytes = 0;
    uint64_t job_weight_bytes = 0;

    TimingStats timing;
    double unique_gb_per_s = 0.0;
    double us_per_unique_expert = 0.0;
    double us_per_job = 0.0;

    std::string output_sha256;
    size_t output_bytes = 0;
    bool all_finite = false;
    bool nonzero = false;
    bool iters_bitwise_identical = false;
};

struct RegimeRowAggregate {
    CacheRegime regime = CacheRegime::page_warmed_pool;
    int rows = 0;
    size_t cases = 0;
    uint64_t total_jobs = 0;
    uint64_t total_unique_experts = 0;
    uint64_t total_unique_weight_bytes = 0;
    double sum_median_us = 0.0;
    double mean_median_us = 0.0;
    double aggregate_unique_gb_per_s = 0.0;
};

struct SessionSummary {
    size_t total_case_records = 0;
    uint64_t total_unique_weight_bytes_warmed = 0;
    bool all_outputs_bitwise_consistent = true;
    std::vector<RegimeRowAggregate> by_regime_rows;
};

}  // namespace moe_turbo::real_weights
