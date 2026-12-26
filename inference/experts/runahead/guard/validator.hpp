#pragma once

#include "../domain/ports.hpp"
#include "../domain/types.hpp"
#include "circuit_breaker.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace moe_turbo::runahead {

/// Strict physical-mapping validator, coalescer, and per-step deduplicator.
///
/// Guarantees:
///   1. Never schedules a hot (VRAM-resident) expert.
///   2. Never schedules a T-MAC LUT expert through raw weight views.
///   3. Never schedules unmapped/dropped/out-of-bounds spans:
///        - Pinned slabs (mirror / bulk_pin) require non-null non-overflowing spans.
///        - Mmap-backed experts require !pinned_only, physically_mapped == true,
///          AND every scheduled byte strictly inside a live MappedRange view.
///   4. Coalesces contiguous gate|up(|down) slabs to eliminate duplicate boundary lines.
///   5. Deduplicates candidates within a plan and within the same decode step epoch.
///   6. Enforces exact per-expert and per-layer byte caps with non-overlapping chunks.
class PlanValidator {
public:
    PlanValidator() noexcept { reset(); }

    void reset() noexcept {
        for (int l = 0; l < kMaxLayers; ++l) {
            last_step_[static_cast<std::size_t>(l)].fill(0);
        }
    }

    template <BackingResolver Resolver>
    void build(int target_layer, int n_layers, uint32_t step_epoch,
               const std::array<RankedCandidate, kMaxRanked>& ranked, int n_ranked,
               const Config& cfg, const BreakerBudget& budget,
               const Resolver& resolver, const MappedRange* views, std::size_t n_views,
               Stats& stats, Plan& out) noexcept {
        out.clear();
        if (!budget.allow || budget.max_candidates == 0 || budget.layer_budget_bytes < kCacheLine) return;
        if (target_layer < 0 || target_layer >= n_layers || target_layer >= kMaxLayers || n_ranked <= 0) return;

        out.target_layer = target_layer;
        out.chunk_bytes = cfg.chunk_bytes >= kCacheLine ? cfg.chunk_bytes : kDefaultChunkBytes;
        out.max_readers = cfg.max_readers;
        out.p_core_priority = cfg.p_core_priority;
        out.is_probe = budget.is_probe;
        out.hint = cfg.next_hint;

        uint32_t rem_layer = budget.layer_budget_bytes;
        uint32_t next_chunk = 0;
        const auto ul = static_cast<std::size_t>(target_layer);
        auto& layer_dedup = last_step_[ul];

        auto valid_span = [&](const uint8_t* ptr, std::size_t len, bool pinned) noexcept -> bool {
            if (!ptr || len == 0) return false;
            const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
            if (p + len < p) return false;
            if (pinned) return true;
            return span_within_mapped_ranges(ptr, len, views, n_views);
        };

        auto append_segment = [&](uint16_t expert, const uint8_t* base, uint32_t bytes) noexcept -> bool {
            if (bytes < kCacheLine || out.n_segments >= kMaxSegments) return false;
            const uint32_t chunks = (bytes + out.chunk_bytes - 1u) / out.chunk_bytes;
            if (chunks == 0 || next_chunk + chunks > 65535u) return false;
            Segment& seg = out.segments[static_cast<std::size_t>(out.n_segments++)];
            seg.base = base;
            seg.bytes = bytes;
            seg.expert = expert;
            seg.chunk_start = static_cast<uint16_t>(next_chunk);
            seg.chunk_count = static_cast<uint16_t>(chunks);
            next_chunk += chunks;
            out.total_planned_bytes += bytes;
            return true;
        };

        for (int i = 0; i < n_ranked; ++i) {
            if (out.n_candidates >= budget.max_candidates || out.n_candidates >= kMaxCandidates) break;
            if (rem_layer < kCacheLine || out.n_segments >= kMaxSegments) {
                ++stats.skipped_budget;
                break;
            }

            const uint16_t expert = ranked[static_cast<std::size_t>(i)].expert;
            if (expert >= kMaxExperts) {
                ++stats.skipped_invalid;
                continue;
            }

            // Dedup within this plan and within this step epoch.
            bool dup = (step_epoch != 0 && layer_dedup[static_cast<std::size_t>(expert)] == step_epoch);
            for (uint8_t c = 0; !dup && c < out.n_candidates; ++c) {
                if (out.candidates[static_cast<std::size_t>(c)] == static_cast<int16_t>(expert)) dup = true;
            }
            if (dup) {
                ++stats.skipped_dedup;
                continue;
            }

            const BackingView v = resolver.resolve(target_layer, static_cast<int>(expert));
            if (!v.cold) {
                ++stats.skipped_hot;
                continue;
            }
            if (v.tmac_lut || !v.physically_mapped || (cfg.pinned_only && !v.pinned)) {
                ++stats.skipped_invalid;
                continue;
            }
            if (!valid_span(v.gate, v.gate_bytes, v.pinned) || !valid_span(v.up, v.up_bytes, v.pinned)) {
                ++stats.skipped_invalid;
                continue;
            }
            const bool down_ok = cfg.include_down && valid_span(v.down, v.down_bytes, v.pinned);

            const uint32_t cand_cap = (std::min)(rem_layer, budget.expert_budget_bytes);
            if (cand_cap < kCacheLine) {
                ++stats.skipped_budget;
                break;
            }

            const uint8_t segs_before = out.n_segments;
            const uint32_t bytes_before = out.total_planned_bytes;
            const bool gu_contiguous =
                (v.up_bytes <= (std::numeric_limits<std::size_t>::max)() - v.gate_bytes) &&
                (v.up == v.gate + v.gate_bytes);
            const bool gud_contiguous =
                gu_contiguous && down_ok &&
                (v.down_bytes <= (std::numeric_limits<std::size_t>::max)() - (v.gate_bytes + v.up_bytes)) &&
                (v.down == v.up + v.up_bytes);

            if (gud_contiguous) {
                const std::size_t full = v.gate_bytes + v.up_bytes + v.down_bytes;
                const uint32_t take = static_cast<uint32_t>((std::min<std::size_t>)(full, cand_cap));
                append_segment(expert, v.gate, take);
            } else if (gu_contiguous) {
                const std::size_t gu_full = v.gate_bytes + v.up_bytes;
                const uint32_t gu_take = static_cast<uint32_t>((std::min<std::size_t>)(gu_full, cand_cap));
                if (append_segment(expert, v.gate, gu_take) && down_ok && gu_take < cand_cap) {
                    const uint32_t d_take =
                        static_cast<uint32_t>((std::min<std::size_t>)(v.down_bytes, cand_cap - gu_take));
                    if (d_take >= kCacheLine) append_segment(expert, v.down, d_take);
                }
            } else {
                // Separate gate and up spans: split budget cleanly without overlap.
                const uint32_t half = cand_cap / 2u;
                uint32_t g_take = static_cast<uint32_t>((std::min<std::size_t>)(v.gate_bytes, half));
                uint32_t u_take = static_cast<uint32_t>((std::min<std::size_t>)(v.up_bytes, cand_cap - g_take));
                if (g_take + u_take < cand_cap && g_take < v.gate_bytes) {
                    g_take = static_cast<uint32_t>((std::min<std::size_t>)(v.gate_bytes, cand_cap - u_take));
                }
                bool added_any = false;
                if (g_take >= kCacheLine) added_any |= append_segment(expert, v.gate, g_take);
                if (u_take >= kCacheLine && out.n_segments < kMaxSegments) {
                    added_any |= append_segment(expert, v.up, u_take);
                }
                const uint32_t used_now = out.total_planned_bytes - bytes_before;
                if (added_any && down_ok && used_now + kCacheLine <= cand_cap && out.n_segments < kMaxSegments) {
                    const uint32_t d_take =
                        static_cast<uint32_t>((std::min<std::size_t>)(v.down_bytes, cand_cap - used_now));
                    if (d_take >= kCacheLine) append_segment(expert, v.down, d_take);
                }
            }

            if (out.n_segments > segs_before) {
                const uint32_t consumed = out.total_planned_bytes - bytes_before;
                rem_layer = consumed <= rem_layer ? (rem_layer - consumed) : 0u;
                out.candidates[static_cast<std::size_t>(out.n_candidates++)] = static_cast<int16_t>(expert);
                layer_dedup[static_cast<std::size_t>(expert)] = step_epoch;
            }
        }

        out.total_chunks = static_cast<uint16_t>(next_chunk);
        if (out.total_chunks == 0 || out.n_candidates == 0) out.clear();
    }

private:
    std::array<std::array<uint32_t, kMaxExperts>, kMaxLayers> last_step_{};
};

}  // namespace moe_turbo::runahead
