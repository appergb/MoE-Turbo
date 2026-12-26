#pragma once

// Single Composition Root for opt-in CUDA prefill MoE gather-add optimization
// (MOE_TURBO_PREFILL_GATHER).
//
// Wires the environment adapter, fail-closed eligibility gate, monotonic CSR
// token orderer, and lock-free telemetry tracker behind their domain ports.
// Contains zero CUDA/HIP/Windows headers so engine.cpp and offline host tests
// include it directly.

#include "adapters/env_config.hpp"
#include "domain/ports.hpp"
#include "domain/types.hpp"
#include "eligibility/gate.hpp"
#include "reorder/token_sorter.hpp"
#include "telemetry/tracker.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>

namespace moe_turbo::prefill::gather {

class Runtime {
public:
    explicit Runtime(Config cfg) noexcept : cfg_bits_(encode_config(cfg)) {
        if (cfg.malformed) {
            telemetry_.record_fallback(FallbackReason::MalformedEnv);
        }
    }

    // Lock-free hot-path read (< 1 ns, zero CRT getenv lock).
    Config config() const noexcept { return decode_config(cfg_bits_.load(std::memory_order_relaxed)); }

    bool enabled() const noexcept {
        const Config c = config();
        return c.enabled && !c.malformed;
    }

    bool sort_tok_enabled() const noexcept {
        const Config c = config();
        return c.enabled && !c.malformed && c.sort_tok;
    }

    bool trace_enabled() const noexcept {
        const Config c = config();
        return c.enabled && !c.malformed && c.trace;
    }

    // Explicit reconfiguration hooks for in-process A/B verification harnesses.
    void set_config(Config cfg) noexcept { cfg_bits_.store(encode_config(cfg), std::memory_order_relaxed); }

    Config reload_from_env() noexcept {
        const Config cfg = load_env_config();
        set_config(cfg);
        return cfg;
    }

    IGatherEligibilityGate& gate() noexcept { return gate_; }
    const IGatherEligibilityGate& gate() const noexcept { return gate_; }
    IGatherTelemetry& telemetry() noexcept { return telemetry_; }
    const IGatherTelemetry& telemetry() const noexcept { return telemetry_; }
    ICsrTokenOrderer& orderer() noexcept { return orderer_; }
    const ICsrTokenOrderer& orderer() const noexcept { return orderer_; }

    EligibilityDecision evaluate_launch(const LaunchRequest& req) noexcept {
        const Config c = config();
        const EligibilityDecision dec = gate_.evaluate(c, req);
        if (!dec.eligible) {
            telemetry_.record_fallback(dec.reason);
        }
        return dec;
    }

    void record_launch(const EligibilityDecision& dec, int n_embd, int n_tok, int n_rows) noexcept {
        telemetry_.record_launch(dec, n_embd, n_tok, n_rows);
    }

    void record_fallback(FallbackReason reason) noexcept { telemetry_.record_fallback(reason); }

    bool try_build_monotonic_csr(int win_tokens, int sub_n_tok, std::uint32_t epoch,
                                 const std::uint32_t* tok_mark, std::int32_t* tok_pos, std::int32_t* csr_tok,
                                 const std::int32_t* csr_cnt, std::int32_t* csr_cur, std::int32_t* h_tok_ids,
                                 std::int32_t* h_tok_off) noexcept {
        if (!sort_tok_enabled()) return false;
        const CsrSortResult r = orderer_.build_monotonic_offsets(
            win_tokens, sub_n_tok, epoch, tok_mark, tok_pos, csr_tok, csr_cnt, csr_cur, h_tok_ids, h_tok_off);
        if (r.applied) {
            telemetry_.record_csr_sort(r.method, sub_n_tok);
            return true;
        }
        return false;
    }

    void maybe_emit_trace_stderr() const noexcept {
        if (!trace_enabled()) return;
        char buf[512];
        const TelemetrySnapshot s = telemetry_.snapshot();
        if (GatherTelemetryTracker::format_summary(s, buf, sizeof(buf)) > 0) {
            std::fprintf(stderr, "%s\n", buf);
        }
    }

private:
    std::atomic<std::uint32_t> cfg_bits_{0u};
    GatherEligibilityGate gate_{};
    MonotonicCsrTokenOrderer orderer_{};
    GatherTelemetryTracker telemetry_{};
};

inline Runtime& process_runtime() noexcept {
    static Runtime instance(load_env_config());
    return instance;
}

}  // namespace moe_turbo::prefill::gather
