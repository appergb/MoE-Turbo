#pragma once

// Pure Decode expert residency VRAM reclaim policies.
// Zero CUDA, OS, or engine dependencies; NOMINMAX-safe (no bare std::min/std::max).

#include "../domain/types.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace moe_turbo::residency::reclaim {

namespace detail {

inline constexpr std::size_t kMaxSz = (std::numeric_limits<std::size_t>::max)();

inline constexpr std::size_t min_sz(std::size_t a, std::size_t b) noexcept { return a < b ? a : b; }
inline constexpr std::size_t max_sz(std::size_t a, std::size_t b) noexcept { return a > b ? a : b; }
inline constexpr int min_i(int a, int b) noexcept { return a < b ? a : b; }
inline constexpr int max_i(int a, int b) noexcept { return a > b ? a : b; }
inline constexpr std::int64_t min_i64(std::int64_t a, std::int64_t b) noexcept { return a < b ? a : b; }

inline constexpr bool mul_overflow(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return false;
    }
    if (a > kMaxSz / b) return true;
    out = a * b;
    return false;
}

inline constexpr bool add_overflow(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a > kMaxSz - b) return true;
    out = a + b;
    return false;
}

inline constexpr std::size_t align_up(std::size_t n, std::size_t align) noexcept {
    if (n == 0u || align <= 1u) return n;
    const std::size_t rem = n % align;
    if (rem == 0u) return n;
    const std::size_t add = align - rem;
    return (kMaxSz - n < add) ? 0u : (n + add);
}

inline constexpr std::size_t ceil_div(std::size_t a, std::size_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    return (a - 1u) / b + 1u;
}

}  // namespace detail

// Preserve the logical snapshot slot. A non-RO window can truncate to any n >= 1.
// The engine maps the complete slot before changing its window flags.
inline SnapElideDecision plan_snap_elide(const SnapElideInput& in) noexcept {
    SnapElideDecision d{};
    std::size_t bytes = 0u;
    if (in.rec_dev_floats > 0u && in.window > 1 && in.snap_stride_floats > 0u && in.snap_elem_bytes > 0u) {
        if (!detail::mul_overflow(in.snap_stride_floats, in.snap_elem_bytes, bytes)) {
            d.baseline_bytes = bytes;
        }
    }
    if (!in.feature_on) {
        d.bypass = BypassReason::FeatureDisabled;
        return d;
    }
    if (in.split) {
        d.bypass = BypassReason::UnsupportedSplit;
        return d;
    }
    if (in.batch != 0 || in.step_snap_slots != 0) {
        d.bypass = BypassReason::UnsupportedBatch;
        return d;
    }
    if (in.has_embedded_draft) {
        d.bypass = BypassReason::UnsupportedEmbeddedDraft;
        return d;
    }
    if (!in.ro_verify_supported) {
        d.bypass = BypassReason::UnsupportedRoVerify;
        return d;
    }
    if (in.window <= 1 || in.window > kRoVerifyMaxBurstRows) {
        d.bypass = BypassReason::UnsupportedWindow;
        return d;
    }
    if (in.snap_elem_bytes != sizeof(float) || in.snap_stride_floats < in.rec_dev_floats || d.baseline_bytes == 0u) {
        d.bypass = BypassReason::InsufficientSavings;
        return d;
    }
    d.eligible = true;
    d.reclaimable_bytes = d.baseline_bytes;
    d.apply = !in.audit_only;
    d.bypass = in.audit_only ? BypassReason::AuditOnly : BypassReason::None;
    return d;
}

// Keep the original attend() chunk, including the transposed weights after its scores.
// Every non-GDN layer must enter QSA above max_dense_keys. Without that bound the
// full dense workspace is required. Both FDEC and its XOR variant must still fit.
inline ScoreSplitPlan plan_score_split(const ScoreSplitInput& in) noexcept {
    ScoreSplitPlan p{};
    p.batch_floats = in.score_floats;
    p.chunk_batch = in.chunk;
    if (detail::mul_overflow(p.batch_floats, sizeof(float), p.baseline_bytes)) {
        p.bypass = BypassReason::InsufficientSavings;
        return p;
    }
    p.batch_bytes = p.baseline_bytes;
    if (!in.feature_on) p.bypass = BypassReason::FeatureDisabled;
    else if (!in.vmm) p.bypass = BypassReason::UnsupportedNoVmm;
    else if (in.split) p.bypass = BypassReason::UnsupportedSplit;
    else if (!in.gpu_experts) p.bypass = BypassReason::UnsupportedNoGpuExperts;
    else if (in.basinkv_on) p.bypass = BypassReason::UnsupportedBasinKv;
    else if (in.batch != 0) p.bypass = BypassReason::UnsupportedBatch;
    else if (in.window <= 0 || in.window >= in.stage_rows) p.bypass = BypassReason::UnsupportedWindow;
    else if (in.stage_rows != kDefaultStageRows || in.rows < in.stage_rows || in.max_context <= 0 ||
             in.n_head <= 0 || in.n_kv <= 0 || in.head_dim != 256 ||
             (in.n_head != 8LL * in.n_kv && in.n_head != 16LL * in.n_kv) ||
             in.qsa_sel_cap <= 0 || in.min_idx_block <= 0 || in.max_dense_keys <= 0 ||
             in.chunk <= 0 || in.chunk > in.rows) p.bypass = BypassReason::UnsupportedRows;
    if (p.bypass != BypassReason::None) return p;

    const auto ctx = static_cast<std::size_t>(in.max_context);
    const auto heads = static_cast<std::size_t>(in.n_head);
    const auto width = static_cast<std::size_t>(in.head_dim) + 2u;
    const auto dense_keys = detail::min_sz(ctx, static_cast<std::size_t>(in.max_dense_keys));
    const auto blocks = detail::ceil_div(ctx, static_cast<std::size_t>(in.min_idx_block));
    const auto qsa_chunks = detail::ceil_div(static_cast<std::size_t>(in.qsa_sel_cap), 64u);
    // XOR begins with at most 64 splits of at least 32 keys, including short contexts.
    const auto splits = detail::max_sz(detail::ceil_div(ctx, kFdecOptimalSplitKeys),
                                       detail::min_sz(64u, detail::ceil_div(ctx, 32u)));
    std::size_t dense = 0, qsa = 0, fdec = 0, index = 0;
    if (detail::mul_overflow(in.chunk, heads, dense) || detail::mul_overflow(dense, dense_keys, dense) ||
        detail::mul_overflow(heads, qsa_chunks, qsa) || detail::mul_overflow(qsa, 16u * width, qsa) ||
        detail::mul_overflow(splits, in.n_kv, fdec) ||
        detail::mul_overflow(fdec, kFdecRowsPerSplit * width, fdec) ||
        detail::mul_overflow(in.stage_rows - 1, blocks, index)) {
        p.bypass = BypassReason::InsufficientSavings;
        return p;
    }
    p.few_floats = detail::max_sz(detail::max_sz(qsa, index), detail::max_sz(fdec, dense));
    if (p.few_floats >= p.batch_floats ||
        p.batch_floats - p.few_floats < 4u * kMiB / sizeof(float)) {
        p.bypass = BypassReason::InsufficientSavings;
        return p;
    }
    p.few_bytes = p.few_floats * sizeof(float);
    p.eligible = true;
    p.reclaimable_bytes = p.baseline_bytes - p.few_bytes;
    p.apply = !in.audit_only;
    p.bypass = in.audit_only ? BypassReason::AuditOnly : BypassReason::None;
    return p;
}

/// 3. `xq_` + `q8_` split into fixed decode `xq_few_`/`q8_few_` + VMM-lent prompt `xq_batch_`/`q8_batch_`.
inline XqQ8SplitPlan plan_xq_q8_split(const XqQ8SplitInput& in) noexcept {
    XqQ8SplitPlan p{};
    if (in.rows <= 0 || in.stage_rows <= 1 || in.xq_row_bytes == 0u || in.q8_qmax_row_bytes == 0u ||
        (in.xq_row_bytes | in.q8_qmax_row_bytes | in.q8_exp_row_bytes) % sizeof(float) != 0u) {
        p.bypass = BypassReason::UnsupportedRows;
        return p;
    }

    const int eff_cap = (in.cap_rows > 0) ? detail::min_i(in.cap_rows, in.rows) : in.rows;
    const std::size_t n_full = static_cast<std::size_t>(in.rows);
    const std::size_t n_cap = static_cast<std::size_t>(eff_cap);
    const std::size_t n_few = static_cast<std::size_t>(in.stage_rows - 1);
    std::size_t card_q8 = 0, full_xq = 0, full_q8 = 0;
    if (in.card_rows < 0 || in.n_ff_exp < 0 ||
        (in.n_ff_exp > 0 && (in.q8_exp_row_bytes == 0u ||
         detail::mul_overflow(in.card_rows, in.q8_exp_row_bytes, card_q8))) ||
        detail::mul_overflow(n_full, in.xq_row_bytes, full_xq) ||
        detail::mul_overflow(n_full, in.q8_qmax_row_bytes, full_q8) ||
        detail::add_overflow(full_xq, detail::max_sz(full_q8, card_q8), p.baseline_bytes) ||
        n_full < n_few || eff_cap < in.stage_rows) {
        p.bypass = BypassReason::UnsupportedRows;
        return p;
    }

    p.xq_few_bytes = n_few * in.xq_row_bytes;
    p.q8_few_bytes = detail::max_sz(n_few * in.q8_qmax_row_bytes, card_q8);
    p.few_total_bytes = p.xq_few_bytes + p.q8_few_bytes;

    p.xq_batch_bytes = n_cap * in.xq_row_bytes;
    p.q8_batch_bytes = detail::max_sz(n_cap * in.q8_qmax_row_bytes, card_q8);

    if (!in.feature_on) {
        p.bypass = BypassReason::FeatureDisabled;
        return p;
    }
    if (!in.two_scratch || !in.prompt_lends) {
        p.bypass = BypassReason::UnsupportedNoVmm;
        return p;
    }
    if (in.rows < in.stage_rows) {
        p.bypass = BypassReason::UnsupportedRows;
        return p;
    }
    if (p.baseline_bytes <= p.few_total_bytes || (p.baseline_bytes - p.few_total_bytes) < kMiB) {
        p.bypass = BypassReason::InsufficientSavings;
        return p;
    }

    p.eligible = true;
    p.reclaimable_bytes = p.baseline_bytes - p.few_total_bytes;
    p.apply = !in.audit_only;
    p.bypass = in.audit_only ? BypassReason::AuditOnly : BypassReason::None;
    return p;
}

/// 4. `DenseTc` kept prompt scratch layout inside VMM-lent `prompt_map_`.
inline DenseTcPromptPlan plan_dense_tc_prompt(const DenseTcPromptInput& in) noexcept {
    DenseTcPromptPlan p{};
    p.x_bytes = in.x_bf16_bytes;
    p.w_bytes = in.w_bf16_bytes;
    p.q8_act_bytes = in.q8_act_bytes;
    p.q8_wscale_bytes = in.q8_wscale_bytes;

    std::size_t off = 0u;
    const std::size_t sizes[4] = {p.x_bytes, p.w_bytes, p.q8_act_bytes, p.q8_wscale_bytes};
    std::size_t offs[4] = {};
    for (int i = 0; i < 4; ++i) {
        offs[i] = off;
        const std::size_t aligned = detail::align_up(sizes[i], kAlign256);
        if (sizes[i] > 0u && aligned == 0u) {
            p.bypass = BypassReason::InsufficientSavings;
            return p;
        }
        if (detail::add_overflow(off, aligned, off)) {
            p.bypass = BypassReason::InsufficientSavings;
            return p;
        }
    }
    p.x_off = offs[0];
    p.w_off = offs[1];
    p.q8_act_off = offs[2];
    p.q8_wscale_off = offs[3];
    p.total_bytes = off;

    if (!in.feature_on) {
        p.bypass = BypassReason::FeatureDisabled;
        return p;
    }
    if (!in.prompt_lends) {
        p.bypass = BypassReason::UnsupportedNoVmm;
        return p;
    }
    if (!in.keep_scratch || in.cap_rows <= 0 || p.total_bytes == 0u) {
        p.bypass = BypassReason::InsufficientSavings;
        return p;
    }

    p.eligible = true;
    p.reclaimable_bytes = p.x_bytes + p.w_bytes + p.q8_act_bytes + p.q8_wscale_bytes;
    p.apply = !in.audit_only;
    p.bypass = in.audit_only ? BypassReason::AuditOnly : BypassReason::None;
    return p;
}

/// 5. `q4_qsa_select` prefill-only partition scratch (`rows > 16`) inside VMM-lent `prompt_map_`.
inline QsaSelectPromptPlan plan_qsa_select_prompt(const QsaSelectPromptInput& in) noexcept {
    QsaSelectPromptPlan p{};
    if (in.max_context <= 0 || in.min_idx_block <= 0 || in.max_rows <= 16) {
        p.bypass = BypassReason::UnsupportedRows;
        return p;
    }
    const std::size_t nv_max = static_cast<std::size_t>(in.max_context) / static_cast<std::size_t>(in.min_idx_block);
    const std::size_t parts = detail::max_sz(std::size_t(1), detail::ceil_div(nv_max, kQsaPartBlockSpan));
    p.parts = static_cast<int>(parts);
    if (parts <= 1u) {
        p.bypass = BypassReason::InsufficientSavings;
        return p;
    }
    std::size_t per_q = 0u;
    std::size_t want = 0u;
    if (detail::mul_overflow(parts, kQsaPartKMax * sizeof(std::uint64_t), per_q) ||
        detail::mul_overflow(static_cast<std::size_t>(in.max_rows), per_q, want)) {
        want = kQsaPartScratchCap;
    }
    p.scratch_bytes = detail::min_sz(want, kQsaPartScratchCap);
    // 17..31 rows already use partitioned selection while still on the few-row layout.
    if (in.max_rows < kDefaultStageRows || detail::mul_overflow(kDefaultStageRows - 1, per_q, p.few_bytes) ||
        p.few_bytes >= p.scratch_bytes) {
        p.bypass = BypassReason::InsufficientSavings;
        return p;
    }

    if (!in.feature_on) {
        p.bypass = BypassReason::FeatureDisabled;
        return p;
    }
    if (!in.select_v2_on) {
        p.bypass = BypassReason::InsufficientSavings;
        return p;
    }
    if (!in.prompt_lends) {
        p.bypass = BypassReason::UnsupportedNoVmm;
        return p;
    }

    p.eligible = true;
    p.reclaimable_bytes = p.scratch_bytes - p.few_bytes;
    p.apply = !in.audit_only;
    p.bypass = in.audit_only ? BypassReason::AuditOnly : BypassReason::None;
    return p;
}

// Called only after the backend's should_lend_stage_on_end_read() gate.
// Never manufacture a zero-floor loan on a path which could not already lend.
inline StageZeroDecision plan_stage_zero_floor(const StageZeroInput& in) noexcept {
    StageZeroDecision d{};
    if (!in.feature_on) d.bypass = BypassReason::FeatureDisabled;
    else if (!in.pool_claimed) d.bypass = BypassReason::UnsupportedNonPool;
    else if (!in.baseline_floor_mapped || in.stage_mapped <= in.baseline_floor_mapped)
        d.bypass = BypassReason::InsufficientSavings;
    if (d.bypass != BypassReason::None) return d;
    d.eligible = true;
    d.total_unmap_bytes = in.stage_mapped;
    d.incremental_reclaim_bytes = in.baseline_floor_mapped;
    d.apply = !in.audit_only;
    d.bypass = in.audit_only ? BypassReason::AuditOnly : BypassReason::None;
    return d;
}

/// 7. Optional `vpool_` already-owned KV-step slack un-stranding at `end_read()`.
///
/// Only active under `pool_on && pool_claimed` (handles already owned inside `vpool_`; external
/// WDDM/DXGI `reserve_mib` and `post_cache` are NEVER reduced) and ONLY when `kv_rows` already
/// covers `min(max_context, pos + kv_ahead)`. Retains a full `arena_piece_bytes` (64 MiB) idle
/// `vpool_` cushion for instant `ShrinkAndFree` release without touching `arena_`.
inline PoolSlackDecision plan_pool_slack(const PoolSlackInput& in) noexcept {
    PoolSlackDecision d{};
    std::size_t two_kv = 0u;
    if (detail::mul_overflow(std::size_t(2), in.kv_step_bytes, two_kv)) two_kv = detail::kMaxSz;
    d.baseline_slack_bytes = detail::max_sz(in.arena_piece_bytes, two_kv);
    d.effective_slack_bytes = d.baseline_slack_bytes;

    if (!in.feature_on) {
        d.bypass = BypassReason::FeatureDisabled;
        return d;
    }
    if (!in.pool_on || !in.pool_claimed) {
        d.bypass = BypassReason::UnsupportedNonPool;
        return d;
    }
    if (in.max_context <= 0 || in.pos < 0 || in.pos > in.max_context || in.kv_ahead < 0 ||
        in.arena_piece_bytes < kDefaultArenaPiece || in.kv_step_bytes > detail::kMaxSz / 2 ||
        d.baseline_slack_bytes <= in.arena_piece_bytes) {
        d.bypass = BypassReason::InsufficientSavings;
        return d;
    }
    const std::int64_t ahead_target =
        in.pos + detail::min_i64(in.max_context - in.pos, in.kv_ahead);
    if (in.kv_rows < ahead_target) {
        d.bypass = BypassReason::KvAheadUncovered;
        return d;
    }

    d.eligible = true;
    d.reclaimable_bytes = d.baseline_slack_bytes - in.arena_piece_bytes;
    d.apply = !in.audit_only;
    d.effective_slack_bytes = d.apply ? in.arena_piece_bytes : d.baseline_slack_bytes;
    d.bypass = in.audit_only ? BypassReason::AuditOnly : BypassReason::None;
    return d;
}

// A lazy snapshot may use only already-claimed pool pages. Make the cache cut
// before publishing the pointer, and undo a partial map on every exception.
template<class Available, class Shrink, class Map, class Rollback>
bool materialize_snapshot(std::size_t bytes, bool pool_ready, bool can_shrink,
                          Available available, Shrink shrink, Map map, Rollback rollback) {
    if (!pool_ready || bytes == 0) return false;
    const std::size_t idle = available();
    if (idle < bytes) {
        if (!can_shrink) return false;
        shrink(bytes - idle);
        if (available() < bytes) return false;
    }
    try {
        if (map() >= bytes) return true;
    } catch (...) {
        rollback();
        throw;
    }
    rollback();
    return false;
}

}  // namespace moe_turbo::residency::reclaim
