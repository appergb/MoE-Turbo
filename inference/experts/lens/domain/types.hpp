#pragma once

#include "../../runahead/domain/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace moe_turbo::lens {

constexpr int kMaxLayers = moe_turbo::runahead::kMaxLayers;      // 48
constexpr int kMaxExperts = moe_turbo::runahead::kMaxExperts;    // 256
constexpr int kMaxCandidates = moe_turbo::runahead::kMaxCandidates;  // 8
constexpr int kMaxRanked = moe_turbo::runahead::kMaxRanked;      // 16
constexpr int kBlockSize = 32;
constexpr int kQuadSize = 4;
constexpr int kMaxQuads = (kMaxExperts + kQuadSize - 1) / kQuadSize;  // 64
constexpr int kMaxEmbd = 8192;
constexpr int kMaxBlocks = kMaxEmbd / kBlockSize;                // 256
constexpr int kMaxLensRows = 8;                                  // DFlash2 1..8 rows
constexpr int kMaxTopM = 16;                                     // max per-row router top-M
constexpr int kPreemptQuadStride = 4;                            // check preemption every 16 experts

enum class Mode : uint8_t {
    off = 0,
    diag = 1,    // Score & measure route-match strictly; publish 0 prefetch plans
    cpu = 2,     // Score on CPU post-ack (AVX-VNNI/AVX2/scalar) & publish LLC runahead plans
    hybrid = 3,  // Router Lens primary + MultiRowHistory fallback when degraded
};

enum class IsaPreference : uint8_t {
    auto_detect = 0,
    vnni = 1,
    avx2 = 2,
    scalar = 3,
};

enum class FlushReason : uint8_t {
    step_end = 0,
    unwind = 1,
    reset = 2,
};

/// Finite, validated runtime configuration parsed from MOE_TURBO_ROUTER_LENS.
/// Default OFF; zero memory and zero hot-path overhead unless explicitly enabled.
struct Config {
    Mode mode = Mode::off;
    bool valid = true;
    bool trace = false;
    bool pinned_only = false;
    bool include_down = false;
    bool p_core_priority = true;
    IsaPreference isa = IsaPreference::auto_detect;
    moe_turbo::runahead::HintLevel hint = moe_turbo::runahead::HintLevel::t2;
    uint8_t max_candidates = 4;
    uint8_t top_m = 0;            // 0 = model's n_used (e.g. 8); 1..16 overrides per-row cutoff
    uint8_t min_rows = 1;         // 1..8 (clamped to actual rows at runtime)
    uint8_t max_rows = 8;         // 1..8 (larger bell batches degrade cleanly with degraded_shape)
    uint8_t max_readers = 6;
    uint16_t margin_milli = 0;    // min logit margin above Top-n_used boundary in 1e-3 units
    uint32_t layer_budget_bytes = 4u * 1024u * 1024u;
    uint32_t expert_budget_bytes = 1280u * 1024u;
    uint32_t chunk_bytes = moe_turbo::runahead::kDefaultChunkBytes;
    uint16_t breaker_window = 32;
    uint8_t breaker_min_hit_pct = 25;
    uint8_t breaker_max_bad_windows = 2;
    uint16_t breaker_cooldown_layers = 80;
    uint16_t breaker_max_cooldown_layers = 640;
    uint16_t breaker_probe_candidates = 16;

    constexpr bool active() const noexcept { return valid && mode != Mode::off; }
    constexpr bool is_diag() const noexcept { return active() && mode == Mode::diag; }
    constexpr bool publishes_plans() const noexcept {
        return active() && (mode == Mode::cpu || mode == Mode::hybrid);
    }
    constexpr bool hybrid_fallback() const noexcept { return active() && mode == Mode::hybrid; }
    constexpr float min_margin() const noexcept { return static_cast<float>(margin_milli) * 0.001f; }

    /// Build a matching runahead::Config view for reusing PlanValidator and CircuitBreaker
    /// without altering inference/experts/runahead/.
    moe_turbo::runahead::Config to_runahead_config() const noexcept {
        moe_turbo::runahead::Config rc{};
        rc.mode = publishes_plans() ? moe_turbo::runahead::Mode::next_only : moe_turbo::runahead::Mode::off;
        rc.valid = valid;
        rc.trace = trace;
        rc.pinned_only = pinned_only;
        rc.include_down = include_down;
        rc.p_core_priority = p_core_priority;
        rc.next_hint = hint;
        rc.max_candidates = max_candidates;
        rc.min_confidence = 1;
        rc.max_readers = max_readers;
        rc.layer_budget_bytes = layer_budget_bytes;
        rc.expert_budget_bytes = expert_budget_bytes;
        rc.chunk_bytes = chunk_bytes;
        rc.breaker_window = breaker_window;
        rc.breaker_min_hit_pct = breaker_min_hit_pct;
        rc.breaker_max_bad_windows = breaker_max_bad_windows;
        rc.breaker_cooldown_layers = breaker_cooldown_layers;
        rc.breaker_max_cooldown_layers = breaker_max_cooldown_layers;
        rc.breaker_probe_candidates = breaker_probe_candidates;
        return rc;
    }
};

/// Packed symmetric Q8_32 weights for 4 experts over one 32-element hidden block.
/// Values are strictly in [-127, 127] (never -128) so AVX2 _mm256_maddubs_epi16,
/// AVX-VNNI vpdpbusd, and scalar int32 dot products are bit-exact with zero saturation.
/// 32-byte aligned (160 B) so every w[lane] and scale[4] is 32-byte aligned with
/// zero cross-vector split loads and zero UBSan alignment issues.
struct alignas(32) QuadBlock {
    int8_t w[kQuadSize][kBlockSize]{};
    float scale[kQuadSize]{};
    uint32_t pad[4]{};
};
static_assert(sizeof(QuadBlock) == 160, "QuadBlock must be 32-byte aligned 160 bytes");
static_assert(alignof(QuadBlock) == 32, "QuadBlock must be 32-byte aligned");

/// Non-owning read-only view of one layer's packed router weights and optional bias.
struct LayerWeightView {
    const QuadBlock* quads = nullptr;
    const float* bias = nullptr;
    int n_expert = 0;
    int n_embd = 0;
    int n_blocks = 0;
    int n_quads = 0;

    bool valid() const noexcept {
        return quads != nullptr && n_expert > 0 && n_expert <= kMaxExperts &&
               n_embd >= kBlockSize && n_embd <= kMaxEmbd && (n_embd % kBlockSize) == 0 &&
               n_blocks == n_embd / kBlockSize &&
               n_quads == (n_expert + kQuadSize - 1) / kQuadSize;
    }
};

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif

/// Preallocated, zero-allocation Q8_32 snapshot of Bell's current-layer normalized
/// hidden state `hx` (1..8 rows), captured BEFORE releasing `h_bell_->ack` so GPU
/// layer L+1 overwriting `h_x_` can never race with post-ack Router Lens scoring.
struct alignas(32) ActivationSnapshot {
    int layer = -1;
    int n_layers = 0;
    int n_embd = 0;
    int n_blocks = 0;
    int n_expert = 0;
    int n_used = 0;
    int rows = 0;
    bool valid = false;
    bool quantized = false;
    bool shape_rejected = false;
    alignas(32) std::array<int8_t, static_cast<std::size_t>(kMaxLensRows) * kMaxEmbd> x_s8{};
    alignas(32) std::array<uint8_t, static_cast<std::size_t>(kMaxLensRows) * kMaxEmbd> x_abs{};
    alignas(32) std::array<float, static_cast<std::size_t>(kMaxLensRows) * kMaxBlocks> x_scale{};

    void clear() noexcept {
        layer = -1;
        n_layers = 0;
        n_embd = 0;
        n_blocks = 0;
        n_expert = 0;
        n_used = 0;
        rows = 0;
        valid = false;
        quantized = false;
        shape_rejected = false;
    }
};

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

/// Detailed score diagnostics for one cold candidate ranked by Router Lens.
struct CandidateDetail {
    uint16_t expert = 0;
    uint8_t row_hits = 0;
    uint8_t best_rank = 0;
    float max_margin = 0.0f;
    float prob_mass = 0.0f;
    float score = 0.0f;
};

/// Strict, conserved observability counters for Router Lens.
///
/// IMPORTANT METRIC DISTINCTION:
///   - `proposed_matched` / `proposed_mismatched` and `issued_matched` / `issued_mismatched`
///     measure **ROUTING MATCH ONLY** (whether the predicted cold expert was actually
///     dispatched to CPU on target layer L+1). They are NOT LLC hardware cache hits!
///   - `prefetch_bytes_issued` measures advisory `_mm_prefetch` instruction coverage bytes
///     issued by idle workers, NOT LLC hardware cache hits or DRAM traffic saved.
///
/// Exact conservation invariants (always true, and pending == 0 at quiescent boundaries):
///   1. proposed == proposed_matched + proposed_mismatched + proposed_pending
///   2. issued   == issued_matched   + issued_mismatched   + issued_pending
///   3. issued <= proposed, issued_matched <= proposed_matched, issued_mismatched <= proposed_mismatched
struct Stats {
    // Proposed candidates (Router Lens candidates passing rank/cold/margin gate, including diag mode).
    uint64_t proposed = 0;
    uint64_t proposed_matched = 0;      // ROUTE MATCH ONLY (not LLC hardware hit)
    uint64_t proposed_mismatched = 0;   // ROUTE MISMATCH
    uint64_t proposed_pending = 0;

    // Issued candidates (subset validated by PlanValidator & published to Workers RunaheadChannel).
    uint64_t issued = 0;
    uint64_t issued_matched = 0;        // ROUTE MATCH ONLY (not LLC hardware hit)
    uint64_t issued_mismatched = 0;     // ROUTE MISMATCH
    uint64_t issued_pending = 0;

    // Execution & advisory prefetch coverage (not LLC hardware hits).
    uint64_t layers_observed = 0;
    uint64_t layers_scored = 0;
    uint64_t plans_published = 0;
    uint64_t prefetch_bytes_issued = 0;
    uint64_t worker_preemptions = 0;
    uint64_t fallback_history = 0;      // Hybrid mode only; 0 in pure cpu/diag modes

    // Explicit degradation taxonomy (strictly separated from route match/mismatch).
    uint64_t degraded_no_weights = 0;
    uint64_t degraded_shape = 0;
    uint64_t degraded_layer_order = 0;
    uint64_t degraded_skipped_bell = 0;
    uint64_t degraded_preempted = 0;
    uint64_t degraded_all_hot = 0;
    uint64_t degraded_low_conf = 0;
    uint64_t degraded_breaker = 0;
    uint64_t degraded_validator = 0;
    uint64_t degraded_channel_busy = 0;
    uint64_t degraded_cancelled = 0;

    // Circuit breaker state (mirrored from runahead::CircuitBreaker).
    uint64_t breaker_trips = 0;
    uint64_t breaker_probes = 0;
    uint64_t breaker_recoveries = 0;
    moe_turbo::runahead::BreakerState breaker_state = moe_turbo::runahead::BreakerState::closed;

    uint64_t degraded_total() const noexcept {
        return degraded_no_weights + degraded_shape + degraded_layer_order + degraded_skipped_bell +
               degraded_preempted + degraded_all_hot + degraded_low_conf + degraded_breaker +
               degraded_validator + degraded_channel_busy + degraded_cancelled;
    }

    double proposed_route_match_rate() const noexcept {
        const uint64_t resolved = proposed_matched + proposed_mismatched;
        return resolved > 0 ? static_cast<double>(proposed_matched) / static_cast<double>(resolved) : 0.0;
    }

    double issued_route_match_rate() const noexcept {
        const uint64_t resolved = issued_matched + issued_mismatched;
        return resolved > 0 ? static_cast<double>(issued_matched) / static_cast<double>(resolved) : 0.0;
    }

    bool conserved() const noexcept {
        return proposed == proposed_matched + proposed_mismatched + proposed_pending &&
               issued == issued_matched + issued_mismatched + issued_pending &&
               issued <= proposed &&
               issued_matched <= proposed_matched &&
               issued_mismatched <= proposed_mismatched;
    }
};

}  // namespace moe_turbo::lens
