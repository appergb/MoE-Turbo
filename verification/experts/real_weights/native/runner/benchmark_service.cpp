#include "runner/benchmark_service.hpp"

#include "domain/sha256.hpp"
#include "domain/synth.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace moe_turbo::real_weights {
namespace {

using Clock = std::chrono::steady_clock;
constexpr size_t kPageSize = 4096u;

bool passes_filters(const ManifestCase& c, const BenchConfig& cfg) {
    if (!cfg.filter_rows.empty() &&
        std::find(cfg.filter_rows.begin(), cfg.filter_rows.end(), c.rows) == cfg.filter_rows.end()) {
        return false;
    }
    if (!cfg.filter_layers.empty() &&
        std::find(cfg.filter_layers.begin(), cfg.filter_layers.end(), c.layer) ==
            cfg.filter_layers.end()) {
        return false;
    }
    if (!cfg.filter_case_prefix.empty() &&
        c.case_id.rfind(cfg.filter_case_prefix, 0) != 0) {
        return false;
    }
    return true;
}

uint64_t touch_pages(const uint8_t* ptr, size_t bytes, uint64_t& pages_counted) noexcept {
    if (!ptr || bytes == 0) return 0u;
    volatile uint64_t sum = 0u;
    size_t off = 0u;
    for (; off < bytes; off += kPageSize) {
        sum = sum + ptr[off];
        ++pages_counted;
    }
    if (off - kPageSize < bytes - 1u) {
        sum = sum + ptr[bytes - 1u];
    }
    return sum;
}

TimingStats compute_timing_stats(std::vector<double> samples_us) {
    if (samples_us.empty()) throw std::runtime_error("Cannot compute timing stats on empty samples");
    std::sort(samples_us.begin(), samples_us.end());
    const size_t n = samples_us.size();
    TimingStats s{};
    s.iters = static_cast<int>(n);
    s.min_us = samples_us.front();
    s.max_us = samples_us.back();
    if ((n & 1u) == 1u) {
        s.median_us = samples_us[n / 2u];
    } else {
        s.median_us = 0.5 * (samples_us[n / 2u - 1u] + samples_us[n / 2u]);
    }
    const double sum = std::accumulate(samples_us.begin(), samples_us.end(), 0.0);
    s.mean_us = sum / static_cast<double>(n);
    const size_t p95_idx =
        std::min<size_t>(n - 1u, static_cast<size_t>(std::ceil(0.95 * static_cast<double>(n))) - 1u);
    s.p95_us = samples_us[p95_idx];
    return s;
}

struct PreparedCase {
    const ManifestCase* spec = nullptr;
    const LayerWeightView* layer = nullptr;
    std::vector<float> x;
    std::vector<PreparedExpertJob> jobs;
    std::vector<float> out;
    bool wave_eligible = false;
    std::string ref_sha256;
    bool ref_finite = false;
    bool ref_nonzero = false;
};

struct RunOutcome {
    double elapsed_us = 0.0;
    std::string sha256;
    bool all_finite = false;
    bool nonzero = false;
};

RunOutcome execute_and_check(IBenchKernel& kernel, PreparedCase& pc, const ModelInfo& info,
                             const BenchConfig& cfg) {
    // Sentinel fill outside timed section catches any unwritten output floats.
    std::fill(pc.out.begin(), pc.out.end(), -1337.0f);

    KernelCall call{};
    call.layer = pc.layer;
    call.jobs = pc.jobs.data();
    call.n_jobs = static_cast<int>(pc.jobs.size());
    call.rows = pc.spec->rows;
    call.n_embd = info.n_embd;
    call.n_ff = info.n_ff;
    call.x = pc.x.data();
    call.clamp_limit = cfg.clamp_limit;
    call.warm_next = cfg.warm_next;
    call.out = pc.out.data();

    const auto t0 = Clock::now();
    kernel.execute(call);
    const auto t1 = Clock::now();

    RunOutcome r{};
    r.elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    r.all_finite = true;
    r.nonzero = false;
    for (float v : pc.out) {
        if (!std::isfinite(v)) {
            r.all_finite = false;
            break;
        }
        if (v != 0.0f) r.nonzero = true;
    }
    r.sha256 = Sha256::hash_floats_le_hex(pc.out.data(), pc.out.size());
    return r;
}

void verify_or_record_reference(PreparedCase& pc, const RunOutcome& r, const char* context) {
    if (!r.all_finite) {
        throw std::runtime_error("Non-finite float output in case '" + pc.spec->case_id + "' (" +
                                 context + ")");
    }
    if (!r.nonzero) {
        throw std::runtime_error("All-zero output in case '" + pc.spec->case_id + "' (" + context +
                                 ")");
    }
    if (pc.ref_sha256.empty()) {
        pc.ref_sha256 = r.sha256;
        pc.ref_finite = r.all_finite;
        pc.ref_nonzero = r.nonzero;
    } else if (pc.ref_sha256 != r.sha256) {
        throw std::runtime_error("Bitwise non-determinism detected in case '" + pc.spec->case_id +
                                 "' (" + context + "): expected sha256=" + pc.ref_sha256 +
                                 ", got " + r.sha256);
    }
}

CaseResult build_case_result(const PreparedCase& pc, const ModelInfo& info, CacheRegime regime,
                             const TimingStats& timing) {
    CaseResult cr{};
    cr.case_id = pc.spec->case_id;
    cr.source_name = pc.spec->source_name;
    cr.round_index = pc.spec->round_index;
    cr.profile = pc.spec->profile;
    cr.layer = pc.spec->layer;
    cr.rows = pc.spec->rows;
    cr.regime = regime;

    cr.gate_quant = pc.layer->gate_type_name;
    cr.up_quant = pc.layer->up_type_name;
    cr.down_quant = pc.layer->down_type_name;
    cr.gate_quant_id = pc.layer->gate_type;
    cr.up_quant_id = pc.layer->up_type;
    cr.down_quant_id = pc.layer->down_type;
    cr.fused_gate_up = pc.layer->fused_gate_up;

    cr.n_embd = info.n_embd;
    cr.n_ff = info.n_ff;
    cr.jobs = pc.spec->total_jobs;
    cr.unique_experts = pc.spec->unique_experts;
    cr.max_multiplicity = pc.spec->max_multiplicity;
    cr.reuse_factor = pc.spec->unique_experts > 0
                          ? static_cast<double>(pc.spec->total_jobs) /
                                static_cast<double>(pc.spec->unique_experts)
                          : 0.0;
    cr.wave_eligible = pc.wave_eligible;

    cr.gate_bytes_per_expert = static_cast<uint64_t>(pc.layer->gate_bytes);
    cr.up_bytes_per_expert = static_cast<uint64_t>(pc.layer->up_bytes);
    cr.down_bytes_per_expert = static_cast<uint64_t>(pc.layer->down_bytes);
    cr.expert_bytes = static_cast<uint64_t>(pc.layer->expert_bytes());
    cr.unique_weight_bytes = cr.expert_bytes * static_cast<uint64_t>(cr.unique_experts);
    cr.job_weight_bytes = cr.expert_bytes * static_cast<uint64_t>(cr.jobs);

    cr.timing = timing;
    cr.unique_gb_per_s = timing.median_us > 0.0
                             ? static_cast<double>(cr.unique_weight_bytes) / (timing.median_us * 1e3)
                             : 0.0;
    cr.us_per_unique_expert = cr.unique_experts > 0
                                  ? timing.median_us / static_cast<double>(cr.unique_experts)
                                  : 0.0;
    cr.us_per_job = cr.jobs > 0 ? timing.median_us / static_cast<double>(cr.jobs) : 0.0;

    cr.output_sha256 = pc.ref_sha256;
    cr.output_bytes = pc.out.size() * sizeof(float);
    cr.all_finite = pc.ref_finite;
    cr.nonzero = pc.ref_nonzero;
    cr.iters_bitwise_identical = true;
    return cr;
}

}  // namespace

SessionSummary BenchmarkService::run(const Manifest& manifest, const BenchConfig& config) {
    if (config.iters < 1) throw std::runtime_error("iters must be >= 1");
    if (config.warmup_iters < 0) throw std::runtime_error("warmup_iters must be >= 0");
    if (!std::isfinite(config.clamp_limit) || config.clamp_limit <= 0.0f) {
        throw std::runtime_error("clamp_limit must be finite and positive");
    }

    const ModelInfo& info = weights_.info();
    std::vector<const ManifestCase*> selected;
    selected.reserve(manifest.cases.size());
    for (const auto& c : manifest.cases) {
        if (passes_filters(c, config)) selected.push_back(&c);
    }
    if (selected.empty()) {
        throw std::runtime_error("No manifest cases matched the requested filters");
    }

    // Deduplicate unique (layer, expert) pairs to enforce 32 GiB safety cap & page-warm once.
    std::set<std::pair<int, int>> unique_pairs;
    for (const ManifestCase* c : selected) {
        for (const auto& e : c->experts) {
            unique_pairs.emplace(c->layer, e.expert);
        }
    }

    uint64_t total_unique_bytes = 0u;
    for (const auto& [layer_idx, expert_idx] : unique_pairs) {
        const auto& lv = weights_.layer(layer_idx);
        (void)expert_idx;
        total_unique_bytes += static_cast<uint64_t>(lv.expert_bytes());
    }

    if (config.max_pool_mib > 0u) {
        const uint64_t cap_bytes = static_cast<uint64_t>(config.max_pool_mib) * 1024ull * 1024ull;
        if (total_unique_bytes > cap_bytes) {
            throw std::runtime_error(
                "Sampled GGUF expert working set (" +
                std::to_string(total_unique_bytes / (1024ull * 1024ull)) +
                " MiB across " + std::to_string(unique_pairs.size()) +
                " unique experts) exceeds --max-pool-mib=" + std::to_string(config.max_pool_mib) +
                " MiB safety cap for 32 GiB RAM; narrow layers/rounds or raise --max-pool-mib");
        }
    }

    // Phase 1: Page-warm ONLY the selected unique experts so timed loops do not hit disk/NVMe faults.
    PageWarmStats warm{};
    warm.unique_experts = unique_pairs.size();
    warm.unique_bytes = total_unique_bytes;
    const auto warm_t0 = Clock::now();
    uint64_t warm_sink = 0u;
    for (const auto& [layer_idx, expert_idx] : unique_pairs) {
        const auto ew = weights_.layer(layer_idx).expert(expert_idx);
        warm_sink += touch_pages(ew.gate, ew.gate_bytes, warm.pages_touched);
        warm_sink += touch_pages(ew.up, ew.up_bytes, warm.pages_touched);
        warm_sink += touch_pages(ew.down, ew.down_bytes, warm.pages_touched);
    }
    const auto warm_t1 = Clock::now();
    warm.elapsed_ms = std::chrono::duration<double, std::milli>(warm_t1 - warm_t0).count();
    warm.checksum_sink = warm_sink;

    // Prepare activations, deterministic router weights, and raw GGUF expert pointers per case.
    std::vector<PreparedCase> prepared;
    prepared.reserve(selected.size());
    for (const ManifestCase* c : selected) {
        PreparedCase pc{};
        pc.spec = c;
        pc.layer = &weights_.layer(c->layer);
        pc.x = synthesize_activations(c->activation_seed, c->rows, info.n_embd);
        const std::vector<float> jw =
            synthesize_job_weights(c->activation_seed, c->rows, manifest.contract.top_k, c->jobs);
        pc.jobs.reserve(c->jobs.size());
        for (size_t j = 0; j < c->jobs.size(); ++j) {
            const auto ew = pc.layer->expert(c->jobs[j].expert);
            PreparedExpertJob pj{};
            pj.gate = ew.gate;
            pj.up = ew.up;
            pj.down = ew.down;
            pj.weight = jw[j];
            pj.row = c->jobs[j].row;
            pc.jobs.push_back(pj);
        }
        pc.out.resize(static_cast<size_t>(c->rows) * static_cast<size_t>(info.n_embd), 0.0f);
        pc.wave_eligible = kernel_.is_wave_eligible(*pc.layer, c->rows, c->unique_experts,
                                                    info.n_embd, info.n_ff);
        prepared.push_back(std::move(pc));
    }

    SessionMeta meta{};
    meta.model = info;
    meta.manifest_sha256 = manifest.manifest_sha256;
    meta.threads = kernel_.threads();
    meta.pin_workers = config.pin_workers;
    meta.pinned_count = kernel_.pinned_count();
    meta.warm_next = config.warm_next;
    meta.flags = kernel_.active_flags();
    meta.config = config;
    meta.page_warm = warm;
    meta.selected_cases = prepared.size();
    sink_.emit_session_meta(meta);

    std::vector<CaseResult> all_results;
    const bool run_pool = (config.regime_mode == RegimeMode::both ||
                           config.regime_mode == RegimeMode::page_warmed_pool);
    const bool run_short =
        (config.regime_mode == RegimeMode::both || config.regime_mode == RegimeMode::short_cache);

    // Regime 1: page_warmed_pool (DRAM-resident, LLC-cold via round-robin + parallel LLC flush).
    if (run_pool) {
        std::vector<uint8_t> llc_flush_buf;
        if (config.llc_flush_mib > 0u) {
            const size_t flush_bytes = config.llc_flush_mib * 1024u * 1024u;
            llc_flush_buf.assign(flush_bytes, uint8_t{0x5Au});
        }
        uint64_t flush_epoch = 1u;
        volatile uint64_t flush_sink = 0u;

        const int warmup_rounds = std::max(1, config.warmup_iters);
        for (int w = 0; w < warmup_rounds; ++w) {
            for (auto& pc : prepared) {
                const auto r = execute_and_check(kernel_, pc, info, config);
                verify_or_record_reference(pc, r, "page_warmed_pool/warmup");
            }
        }

        std::vector<std::vector<double>> per_case_us(prepared.size());
        for (auto& vec : per_case_us) vec.reserve(static_cast<size_t>(config.iters));

        for (int it = 0; it < config.iters; ++it) {
            for (size_t ci = 0; ci < prepared.size(); ++ci) {
                if (!llc_flush_buf.empty()) {
                    flush_sink = flush_sink +
                                 kernel_.flush_caches(llc_flush_buf.data(), llc_flush_buf.size(),
                                                      flush_epoch++);
                }
                const auto r = execute_and_check(kernel_, prepared[ci], info, config);
                verify_or_record_reference(prepared[ci], r, "page_warmed_pool/timed");
                per_case_us[ci].push_back(r.elapsed_us);
            }
        }
        (void)flush_sink;

        for (size_t ci = 0; ci < prepared.size(); ++ci) {
            const auto stats = compute_timing_stats(std::move(per_case_us[ci]));
            const auto cr =
                build_case_result(prepared[ci], info, CacheRegime::page_warmed_pool, stats);
            sink_.emit_case_result(cr);
            all_results.push_back(cr);
        }
    }

    // Regime 2: short_cache (repeated back-to-back per case without LLC eviction).
    if (run_short) {
        const int warmup_rounds = std::max(1, config.warmup_iters);
        for (auto& pc : prepared) {
            for (int w = 0; w < warmup_rounds; ++w) {
                const auto r = execute_and_check(kernel_, pc, info, config);
                verify_or_record_reference(pc, r, "short_cache/warmup");
            }
            std::vector<double> samples_us;
            samples_us.reserve(static_cast<size_t>(config.iters));
            for (int it = 0; it < config.iters; ++it) {
                const auto r = execute_and_check(kernel_, pc, info, config);
                verify_or_record_reference(pc, r, "short_cache/timed");
                samples_us.push_back(r.elapsed_us);
            }
            const auto stats = compute_timing_stats(std::move(samples_us));
            const auto cr = build_case_result(pc, info, CacheRegime::short_cache, stats);
            sink_.emit_case_result(cr);
            all_results.push_back(cr);
        }
    }

    // Aggregate summary grouped by (cache_regime, rows).
    struct AggKey {
        int regime_ord;
        int rows;
        bool operator<(const AggKey& o) const noexcept {
            return regime_ord != o.regime_ord ? regime_ord < o.regime_ord : rows < o.rows;
        }
    };
    std::map<AggKey, RegimeRowAggregate> aggs;
    for (const auto& cr : all_results) {
        const AggKey key{cr.regime == CacheRegime::page_warmed_pool ? 0 : 1, cr.rows};
        auto& a = aggs[key];
        a.regime = cr.regime;
        a.rows = cr.rows;
        a.cases += 1u;
        a.total_jobs += static_cast<uint64_t>(cr.jobs);
        a.total_unique_experts += static_cast<uint64_t>(cr.unique_experts);
        a.total_unique_weight_bytes += cr.unique_weight_bytes;
        a.sum_median_us += cr.timing.median_us;
    }

    SessionSummary summary{};
    summary.total_case_records = all_results.size();
    summary.total_unique_weight_bytes_warmed = warm.unique_bytes;
    summary.all_outputs_bitwise_consistent = true;
    summary.by_regime_rows.reserve(aggs.size());
    for (auto& [_, a] : aggs) {
        a.mean_median_us = a.cases > 0u ? a.sum_median_us / static_cast<double>(a.cases) : 0.0;
        a.aggregate_unique_gb_per_s =
            a.sum_median_us > 0.0
                ? static_cast<double>(a.total_unique_weight_bytes) / (a.sum_median_us * 1e3)
                : 0.0;
        summary.by_regime_rows.push_back(a);
    }

    sink_.emit_session_summary(summary);
    return summary;
}

}  // namespace moe_turbo::real_weights
