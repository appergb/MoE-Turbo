#include "output/jsonl_sink.hpp"

#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>

namespace moe_turbo::real_weights {
namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string fmt_double(double v, int prec = 4) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    return buf;
}

const char* bstr(bool v) noexcept { return v ? "true" : "false"; }

}  // namespace

void JsonlSink::emit_session_meta(const SessionMeta& m) {
    std::ostringstream o;
    o << "{\"record\":\"session_meta\""
      << ",\"schema_version\":1"
      << ",\"is_model_tps_estimate\":false"
      << ",\"scope_disclaimer\":"
      << json_escape("Isolated CPU cold-expert real-weight microbenchmark via strata::poly::cpu_experts; NOT end-to-end model decode tok/s.")
      << ",\"model\":{"
      << "\"basename\":" << json_escape(m.model.model_basename)
      << ",\"architecture\":" << json_escape(m.model.architecture)
      << ",\"shards\":" << m.model.shard_count
      << ",\"layers\":" << m.model.num_layers
      << ",\"experts_per_layer\":" << m.model.experts_per_layer
      << ",\"n_embd\":" << m.model.n_embd
      << ",\"n_ff\":" << m.model.n_ff
      << ",\"contract_override\":" << bstr(m.model.contract_override)
      << "}"
      << ",\"manifest_sha256\":" << json_escape(m.manifest_sha256)
      << ",\"selected_cases\":" << m.selected_cases
      << ",\"runtime\":{"
      << "\"threads\":" << m.threads
      << ",\"pin_workers\":" << json_escape(m.pin_workers)
      << ",\"pinned_count\":" << m.pinned_count
      << ",\"warm_next\":" << bstr(m.warm_next)
      << ",\"isa\":" << json_escape(m.flags.isa)
      << ",\"arith\":" << json_escape(m.flags.arith)
      << ",\"have_cpu_iq8\":" << bstr(m.flags.have_cpu_iq8)
      << ",\"have_cpu_iq8_vnni\":" << bstr(m.flags.have_cpu_iq8_vnni)
      << ",\"active_flags\":{"
      << "\"cold_wave\":" << bstr(m.flags.cold_wave)
      << ",\"cold_team\":" << bstr(m.flags.cold_team)
      << ",\"stripe_prefetch\":" << bstr(m.flags.stripe_prefetch)
      << ",\"q4k_compute\":" << m.flags.q4k_compute
      << ",\"q4k_prefetch\":" << m.flags.q4k_prefetch
      << ",\"q4k_vnni\":" << bstr(m.flags.q4k_vnni)
      << ",\"q4k_per\":" << m.flags.q4k_per
      << ",\"q4k_dper\":" << m.flags.q4k_dper
      << ",\"q6k_compute\":" << m.flags.q6k_compute
      << ",\"q6k_prefetch\":" << m.flags.q6k_prefetch
      << ",\"q6k_vnni\":" << bstr(m.flags.q6k_vnni)
      << ",\"cpu_iq8\":" << bstr(m.flags.cpu_iq8)
      << ",\"cpu_iq8_min_m_env\":" << json_escape(m.flags.cpu_iq8_min_m_env)
      << ",\"worker_tail_env\":" << json_escape(m.flags.worker_tail_env)
      << ",\"cpu_spin_us_env\":" << json_escape(m.flags.cpu_spin_us_env)
      << ",\"down_multirow_env\":" << json_escape(m.flags.down_multirow_env)
      << ",\"force_isa_env\":" << json_escape(m.flags.force_isa_env)
      << "}}"
      << ",\"benchmark_config\":{"
      << "\"cache_regime_mode\":" << json_escape(regime_mode_name(m.config.regime_mode))
      << ",\"iters\":" << m.config.iters
      << ",\"warmup_iters\":" << m.config.warmup_iters
      << ",\"llc_flush_mib\":" << m.config.llc_flush_mib
      << ",\"max_pool_mib\":" << m.config.max_pool_mib
      << ",\"clamp_limit\":" << fmt_double(static_cast<double>(m.config.clamp_limit), 2)
      << "}"
      << ",\"page_warm\":{"
      << "\"unique_experts\":" << m.page_warm.unique_experts
      << ",\"unique_bytes\":" << m.page_warm.unique_bytes
      << ",\"pages_touched\":" << m.page_warm.pages_touched
      << ",\"elapsed_ms\":" << fmt_double(m.page_warm.elapsed_ms, 3)
      << "}"
      << ",\"assumptions\":["
      << json_escape("Input activations and positive router weights are deterministically synthesized via SplitMix64 from case activation_seed; live hidden states and real router weights are not present in MTHOT traces.")
      << ","
      << json_escape("MTHOT logs provide per-round per-expert occurrence counts only; per-row job assignment is a consistent duplicate-free synthetic reconstruction.")
      << ","
      << json_escape("page_warmed_pool pre-faults selected GGUF expert pages into RAM and evicts CPU caches between timed calls; short_cache repeats each case back-to-back without cache eviction.")
      << ","
      << json_escape("Measured microseconds reflect isolated CPU cold-expert execution only and are NOT end-to-end model decode tok/s.")
      << "]}\n";
    os_ << o.str();
    os_.flush();
}

void JsonlSink::emit_case_result(const CaseResult& r) {
    std::ostringstream o;
    o << "{\"record\":\"case_result\""
      << ",\"case_id\":" << json_escape(r.case_id)
      << ",\"source_name\":" << json_escape(r.source_name)
      << ",\"round_index\":" << r.round_index
      << ",\"profile\":" << json_escape(r.profile)
      << ",\"layer\":" << r.layer
      << ",\"rows\":" << r.rows
      << ",\"cache_regime\":" << json_escape(cache_regime_name(r.regime))
      << ",\"quant\":{"
      << "\"gate\":" << json_escape(r.gate_quant)
      << ",\"up\":" << json_escape(r.up_quant)
      << ",\"down\":" << json_escape(r.down_quant)
      << ",\"gate_id\":" << r.gate_quant_id
      << ",\"up_id\":" << r.up_quant_id
      << ",\"down_id\":" << r.down_quant_id
      << ",\"fused_gate_up\":" << bstr(r.fused_gate_up)
      << "}"
      << ",\"shape\":{"
      << "\"n_embd\":" << r.n_embd
      << ",\"n_ff\":" << r.n_ff
      << ",\"rows\":" << r.rows
      << "}"
      << ",\"jobs\":" << r.jobs
      << ",\"unique\":" << r.unique_experts
      << ",\"max_multiplicity\":" << r.max_multiplicity
      << ",\"reuse_factor\":" << fmt_double(r.reuse_factor, 4)
      << ",\"wave_eligible\":" << bstr(r.wave_eligible)
      << ",\"logical_bytes\":{"
      << "\"gate_per_expert\":" << r.gate_bytes_per_expert
      << ",\"up_per_expert\":" << r.up_bytes_per_expert
      << ",\"down_per_expert\":" << r.down_bytes_per_expert
      << ",\"expert_bytes\":" << r.expert_bytes
      << ",\"unique_weight_bytes\":" << r.unique_weight_bytes
      << ",\"job_weight_bytes\":" << r.job_weight_bytes
      << "}"
      << ",\"timing_us\":{"
      << "\"iters\":" << r.timing.iters
      << ",\"min_us\":" << fmt_double(r.timing.min_us, 3)
      << ",\"median_us\":" << fmt_double(r.timing.median_us, 3)
      << ",\"mean_us\":" << fmt_double(r.timing.mean_us, 3)
      << ",\"p95_us\":" << fmt_double(r.timing.p95_us, 3)
      << ",\"max_us\":" << fmt_double(r.timing.max_us, 3)
      << "}"
      << ",\"derived_metrics\":{"
      << "\"unique_gb_per_s\":" << fmt_double(r.unique_gb_per_s, 3)
      << ",\"us_per_unique_expert\":" << fmt_double(r.us_per_unique_expert, 3)
      << ",\"us_per_job\":" << fmt_double(r.us_per_job, 3)
      << ",\"is_model_tps_estimate\":false"
      << "}"
      << ",\"output_check\":{"
      << "\"sha256\":" << json_escape(r.output_sha256)
      << ",\"output_bytes\":" << r.output_bytes
      << ",\"all_finite\":" << bstr(r.all_finite)
      << ",\"nonzero\":" << bstr(r.nonzero)
      << ",\"iters_bitwise_identical\":" << bstr(r.iters_bitwise_identical)
      << "}}\n";
    os_ << o.str();
    os_.flush();
}

void JsonlSink::emit_session_summary(const SessionSummary& s) {
    std::ostringstream o;
    o << "{\"record\":\"session_summary\""
      << ",\"is_model_tps_estimate\":false"
      << ",\"total_case_records\":" << s.total_case_records
      << ",\"total_unique_weight_bytes_warmed\":" << s.total_unique_weight_bytes_warmed
      << ",\"all_outputs_bitwise_consistent\":" << bstr(s.all_outputs_bitwise_consistent)
      << ",\"by_regime_rows\":[";
    for (size_t i = 0; i < s.by_regime_rows.size(); ++i) {
        const auto& a = s.by_regime_rows[i];
        if (i > 0) o << ",";
        o << "{\"cache_regime\":" << json_escape(cache_regime_name(a.regime))
          << ",\"rows\":" << a.rows
          << ",\"cases\":" << a.cases
          << ",\"total_jobs\":" << a.total_jobs
          << ",\"total_unique_experts\":" << a.total_unique_experts
          << ",\"total_unique_weight_bytes\":" << a.total_unique_weight_bytes
          << ",\"sum_median_us\":" << fmt_double(a.sum_median_us, 3)
          << ",\"mean_median_us\":" << fmt_double(a.mean_median_us, 3)
          << ",\"aggregate_unique_gb_per_s\":" << fmt_double(a.aggregate_unique_gb_per_s, 3)
          << "}";
    }
    o << "]}\n";
    os_ << o.str();
    os_.flush();
}

}  // namespace moe_turbo::real_weights
