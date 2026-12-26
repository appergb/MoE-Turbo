#pragma once

// Clean-Architecture Ports (Dependency Inversion boundaries) for the opt-in
// CUDA prefill MoE gather-add vertical slice.

#include "types.hpp"

#include <cstdint>

namespace moe_turbo::prefill::gather {

class IGatherEligibilityGate {
public:
    virtual ~IGatherEligibilityGate() = default;
    virtual EligibilityDecision evaluate(const Config& cfg, const LaunchRequest& req) const noexcept = 0;
};

class IGatherTelemetry {
public:
    virtual ~IGatherTelemetry() = default;
    virtual void record_launch(const EligibilityDecision& dec, int n_embd, int n_tok, int n_rows) noexcept = 0;
    virtual void record_fallback(FallbackReason reason) noexcept = 0;
    virtual void record_csr_sort(CsrSortMethod method, int sub_n_tok) noexcept = 0;
    virtual TelemetrySnapshot snapshot() const noexcept = 0;
    virtual void reset() noexcept = 0;
};

class ICsrTokenOrderer {
public:
    virtual ~ICsrTokenOrderer() = default;

    // Populates h_tok_ids[0..sub_n_tok), h_tok_off[0..sub_n_tok], and csr_cur[0..sub_n_tok)
    // in strictly ascending token-id order while updating tok_pos[t] to each token's new
    // ascending index so the caller's Pass 2 writes identical per-token [p0, p1) (row, weight)
    // order (0-ULP bit-exact).
    //
    // Preconditions:
    //   - sub_n_tok > 0, win_tokens > 0
    //   - csr_tok[0..sub_n_tok) holds unique token IDs in [0, win_tokens)
    //   - tok_mark[t] == epoch iff t is present in csr_tok
    //   - tok_pos[t] holds t's original index old_i in [0, sub_n_tok)
    //   - csr_cnt[old_i] holds t's row count in this subbatch
    //   - csr_cur has size >= sub_n_tok (used as CPU-RAM ping-pong scratch during radix sort,
    //     then filled with prefix offsets)
    virtual CsrSortResult build_monotonic_offsets(int win_tokens, int sub_n_tok, std::uint32_t epoch,
                                                  const std::uint32_t* tok_mark, std::int32_t* tok_pos,
                                                  std::int32_t* csr_tok, const std::int32_t* csr_cnt,
                                                  std::int32_t* csr_cur, std::int32_t* h_tok_ids,
                                                  std::int32_t* h_tok_off) const noexcept = 0;
};

}  // namespace moe_turbo::prefill::gather
