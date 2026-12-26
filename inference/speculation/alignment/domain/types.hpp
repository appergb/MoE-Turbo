#pragma once

#include <array>
#include <cstdint>

namespace moe_turbo::speculation::alignment {

constexpr int kMaxTracePathLen = 8;

/// Uniformity policy for cold-CPU Q5_K (GGML type 13) single-token vs multi-token min-term rounding.
enum class CpuQ5kMode : std::uint8_t {
    Off = 0,     ///< Upstream default (m==1 scalar opt, m>=2 8-row min-lane).
    RowDot = 1,  ///< Uniform 8-row min-lane rounding across all m >= 1 (keeps AVX2/VNNI speed).
    Opt = 2,     ///< Uniform scalar opt min-term rounding across all m >= 1.
};

/// Uniformity policy for CUDA wide_mmvq fast MMA (Q4_K / Q5_K / Q6_K) across ncols = 1..8.
enum class WideMmaMode : std::uint8_t {
    Off = 0,     ///< Upstream default (native_mmvq for ncols <= 2, fast MMA for ncols >= 3).
    Native = 1,  ///< Uniform native_mmvq across ncols = 1..8.
    Mma = 2,     ///< Uniform poly_q45k/q6k_mma_fast_kernel<1> across ncols = 1..8.
};

/// Uniformity policy for CUDA Q6_K GR-up MMA dispatch across rows = 1..8.
enum class GrMmaMode : std::uint8_t {
    Off = 0,   ///< Upstream default (DP4A for rows <= 2, INT8 MMA for rows >= 3).
    Dp4a = 1,  ///< Uniform DP4A across rows = 1..8.
    Mma = 2,   ///< Uniform q4_gr_up_q6k_mma_nt_kernel<1> across rows = 1..8.
};

/// Attention Q/K/V/idx_Q prep kernel selection in Qwen4::attn().
enum class AttnPrepMode : std::uint8_t {
    Unfused = 0,      ///< head_norm_rope[_rows] + attn_store (block_sum).
    LinearFused = 1,  ///< q4_attn_prep_f16 (block_sum_256).
    TreeFused = 2,    ///< q4_attn_prep_f16_tree (block_sum_256, per-row at[2*tok] / at[2*tok+1]).
};

inline const char* cpu_q5k_mode_name(CpuQ5kMode m) noexcept {
    switch (m) {
        case CpuQ5kMode::Off: return "off";
        case CpuQ5kMode::RowDot: return "rowdot";
        case CpuQ5kMode::Opt: return "opt";
    }
    return "off";
}

inline const char* wide_mma_mode_name(WideMmaMode m) noexcept {
    switch (m) {
        case WideMmaMode::Off: return "off";
        case WideMmaMode::Native: return "native";
        case WideMmaMode::Mma: return "mma";
    }
    return "off";
}

inline const char* gr_mma_mode_name(GrMmaMode m) noexcept {
    switch (m) {
        case GrMmaMode::Off: return "off";
        case GrMmaMode::Dp4a: return "dp4a";
        case GrMmaMode::Mma: return "mma";
    }
    return "off";
}

/// Configuration parsed from MOE_TURBO_BRANCH_ALIGN.
///
/// Candidate tree_verify_-only parity fixes (`attn_prep_tree`, `qsa_uniform_committed`) default ON
/// whenever tree_verify_ executes (zero effect on linear baseline when branching is OFF) and can
/// be individually toggled off for A/B confirmation.
/// Width/co-execution alignment modes (`cpu_q5k`, `wide_mma`, `gr_mma`, `keep_budget`) and per-round
/// tracing (`trace`) default strictly OFF.
struct AlignmentConfig {
    bool attn_prep_tree = true;         ///< Use fused q4_attn_prep_f16_tree under CUDA tree_verify_.
    bool qsa_uniform_committed = true;  ///< Clamp CUDA tree_verify_ qsa_score_pool to [0, pos/idx_block).
    CpuQ5kMode cpu_q5k = CpuQ5kMode::Off;
    WideMmaMode wide_mma = WideMmaMode::Off;
    GrMmaMode gr_mma = GrMmaMode::Off;
    bool keep_budget = false;           ///< Diagnostic guard: never let probe=1 widen beyond linear_budget.
    bool trace = false;                 ///< Emit compact per-round + summary alignment diagnostics.
    std::int64_t trace_pos = -1;        ///< Focus position (>= 0 filters rounds near trace_pos).
    int trace_span = 16;                ///< Half-width around trace_pos when trace_pos >= 0.
    int trace_max = 16;                 ///< Maximum per-round trace lines emitted per request.
    bool configured = false;            ///< True when MOE_TURBO_BRANCH_ALIGN specified any non-empty option.
    bool valid = true;                  ///< False if env parse failed closed.
};

/// Kernel-level counters delta captured around a single speculative verification round.
struct KernelCounterSnapshot {
    std::uint64_t attn_prep_lin = 0;
    std::uint64_t attn_prep_tree = 0;
    std::uint64_t attn_prep_unfused = 0;
    std::uint64_t qsa_uniform_calls = 0;
    std::uint64_t cpu_q5k_m1 = 0;
    std::uint64_t cpu_q5k_multi = 0;
    std::uint64_t wide_mma_calls = 0;
    std::uint64_t wide_native_calls = 0;
    std::uint64_t gr_mma_calls = 0;
    std::uint64_t gr_dp4a_calls = 0;
};

inline KernelCounterSnapshot counter_delta(const KernelCounterSnapshot& after,
                                           const KernelCounterSnapshot& before) noexcept {
    KernelCounterSnapshot d{};
    d.attn_prep_lin = after.attn_prep_lin - before.attn_prep_lin;
    d.attn_prep_tree = after.attn_prep_tree - before.attn_prep_tree;
    d.attn_prep_unfused = after.attn_prep_unfused - before.attn_prep_unfused;
    d.qsa_uniform_calls = after.qsa_uniform_calls - before.qsa_uniform_calls;
    d.cpu_q5k_m1 = after.cpu_q5k_m1 - before.cpu_q5k_m1;
    d.cpu_q5k_multi = after.cpu_q5k_multi - before.cpu_q5k_multi;
    d.wide_mma_calls = after.wide_mma_calls - before.wide_mma_calls;
    d.wide_native_calls = after.wide_native_calls - before.wide_native_calls;
    d.gr_mma_calls = after.gr_mma_calls - before.gr_mma_calls;
    d.gr_dp4a_calls = after.gr_dp4a_calls - before.gr_dp4a_calls;
    return d;
}

/// Single verification round observation recorded for alignment diagnostics.
struct RoundTraceEntry {
    std::uint64_t round_idx = 0;
    std::int64_t pos = 0;
    int window_nodes = 0;
    int linear_budget = 0;
    bool branched = false;
    bool probe_forced = false;
    bool probe_clamped = false;
    int fork_depth = -1;
    int spine_len = 0;
    int branch_len = 0;
    int n_acc = 0;
    bool took_alt = false;
    std::array<std::int8_t, kMaxTracePathLen> cpath{};
    KernelCounterSnapshot delta{};
};

/// Request-level alignment telemetry summary.
struct AlignmentStats {
    std::uint64_t total_rounds = 0;
    std::uint64_t branched_rounds = 0;
    std::uint64_t linear_rounds = 0;
    std::uint64_t rounds_t1 = 0;
    std::uint64_t rounds_t2 = 0;
    std::uint64_t rounds_ge3 = 0;
    std::uint64_t probe_widened_rounds = 0;
    std::uint64_t probe_clamped_rounds = 0;
    std::uint64_t emitted_round_lines = 0;
    KernelCounterSnapshot totals{};
};

}  // namespace moe_turbo::speculation::alignment
