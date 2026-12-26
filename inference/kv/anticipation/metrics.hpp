#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace moe_turbo::kv::anticipation {

enum class HintSource : std::uint8_t {
    exact_substep = 0,      // Exact future rows in current QSA score_chunk (q4_qsa_topk)
    exact_qkv_overlap = 1,  // Exact substep-0..K rows probed before wq/wk/wv/attn_store
    temporal_evicted = 2,   // Per-layer real-selection temporal recurrence (shadow-VRAM evicted)
    spatial_neighbor = 3,   // Bounded spatial neighbor around active cold clusters
    gap_bridge = 4,         // Opportunistic intermediate block from bounded-gap coalesced I/O
    count = 5,
};

inline constexpr std::size_t kHintSourceCount = static_cast<std::size_t>(HintSource::count);

inline constexpr std::uint8_t source_priority(HintSource src) noexcept {
    switch (src) {
        case HintSource::exact_substep:
        case HintSource::exact_qkv_overlap: return 2u;
        case HintSource::temporal_evicted: return 1u;
        case HintSource::spatial_neighbor:
        case HintSource::gap_bridge:
        case HintSource::count: return 0u;
    }
    return 0u;
}

inline constexpr bool is_exact_source(HintSource src) noexcept {
    return src == HintSource::exact_substep || src == HintSource::exact_qkv_overlap;
}

inline constexpr const char* to_string(HintSource src) noexcept {
    switch (src) {
        case HintSource::exact_substep: return "exact_substep";
        case HintSource::exact_qkv_overlap: return "exact_qkv_overlap";
        case HintSource::temporal_evicted: return "temporal_evicted";
        case HintSource::spatial_neighbor: return "spatial_neighbor";
        case HintSource::gap_bridge: return "gap_bridge";
        case HintSource::count: return "unknown";
    }
    return "unknown";
}

// Per-source accounting. Strictly separates issued, true on-time ready hits,
// late in-flight joins, and wasted/cancelled outcomes. NEVER counts issued as hit.
struct SourceCounters {
    std::uint64_t issued = 0;               // Blocks actually submitted or admitted
    std::uint64_t ready_hit = 0;            // Completed BEFORE demand entered, then consumed
    std::uint64_t late_join = 0;            // Joined while still in-flight on demand
    std::uint64_t wasted_evicted = 0;       // Evicted from staging pool before demand
    std::uint64_t wasted_invalidated = 0;   // Discarded on rewind/unseal/reset/close
    std::uint64_t cancelled = 0;            // Cancelled in-flight or dropped on stale version
    std::uint64_t suppressed_resident = 0;  // Skipped: warm, reuse, staging, or shadow VRAM
    std::uint64_t suppressed_budget = 0;    // Skipped: byte budget or I/O reserve reached
    std::uint64_t suppressed_gate = 0;      // Skipped: adaptive precision gate throttled

    std::uint64_t used() const noexcept { return ready_hit + late_join; }
    std::uint64_t retired() const noexcept {
        return ready_hit + late_join + wasted_evicted + wasted_invalidated + cancelled;
    }
};

struct AnticipationMetrics {
    // Demand resolution outcomes (mutually exclusive & exhaustive for sealed demands):
    //   demand_blocks == demand_reuse_hits + demand_ready_hits + demand_late_joins + demand_on_demand
    // Classified requests. Cache entries rejected before use are integrity
    // failures, never successful hits or demand I/O.
    std::uint64_t demand_blocks = 0;
    std::uint64_t demand_reuse_hits = 0;     // Served from hot-protected reuse cache
    std::uint64_t demand_ready_hits = 0;     // True on-time hit from anticipation staging
    std::uint64_t demand_late_joins = 0;     // Joined in-flight anticipation I/O
    std::uint64_t demand_on_demand = 0;      // Synchronous on-demand NVMe read required

    // Physical I/O accounting
    // Repeated output destinations share a physical read. Keep them in the
    // demand denominator without counting them as new disk blocks or predictions.
    std::uint64_t shared_demands = 0;
    std::uint64_t demand_io_ops = 0;
    std::uint64_t anticipation_io_ops = 0;
    std::uint64_t demand_io_bytes = 0;
    std::uint64_t anticipation_io_bytes = 0;
    std::uint64_t gap_bridge_io_bytes = 0;
    std::uint64_t coalesced_blocks = 0;      // Extra blocks merged beyond 1 block per I/O
    std::uint64_t overlapped_hints = 0;      // Hints submitted while demand I/O was active

    // Integrity & hot-page protection
    std::uint64_t checksum_verifications = 0;
    std::uint64_t checksum_failures = 0;
    std::uint64_t hot_protected_hits = 0;
    std::uint64_t hot_probation_hits = 0;
    std::uint64_t hot_promotions = 0;
    std::uint64_t hot_protected_evictions_prevented = 0;

    // Adaptive gate & resource watermarks
    std::uint64_t gate_throttles = 0;
    std::uint64_t gate_probes = 0;
    std::size_t staging_live_bytes = 0;
    std::size_t staging_peak_bytes = 0;
    std::size_t inflight_io_live = 0;
    std::size_t inflight_io_peak = 0;

    // Whole aligned I/O buffers, independent of cached KV block counts.
    std::uint64_t ready_recycled = 0;
    std::uint64_t pool_hits = 0;
    std::uint64_t pool_allocs = 0;
    std::size_t pool_peak_bytes = 0;

    std::array<SourceCounters, kHintSourceCount> by_source{};

    SourceCounters& source(HintSource src) noexcept {
        return by_source[static_cast<std::size_t>(src)];
    }
    const SourceCounters& source(HintSource src) const noexcept {
        return by_source[static_cast<std::size_t>(src)];
    }

    std::uint64_t total_issued() const noexcept {
        std::uint64_t s = 0;
        for (const auto& c : by_source) s += c.issued;
        return s;
    }
    std::uint64_t total_ready_hits() const noexcept {
        std::uint64_t s = 0;
        for (const auto& c : by_source) s += c.ready_hit;
        return s;
    }
    std::uint64_t total_late_joins() const noexcept {
        std::uint64_t s = 0;
        for (const auto& c : by_source) s += c.late_join;
        return s;
    }
    std::uint64_t total_used() const noexcept { return total_ready_hits() + total_late_joins(); }
    std::uint64_t total_wasted_evicted() const noexcept {
        std::uint64_t s = 0;
        for (const auto& c : by_source) s += c.wasted_evicted;
        return s;
    }
    std::uint64_t total_wasted_invalidated() const noexcept {
        std::uint64_t s = 0;
        for (const auto& c : by_source) s += c.wasted_invalidated;
        return s;
    }
    std::uint64_t total_cancelled() const noexcept {
        std::uint64_t s = 0;
        for (const auto& c : by_source) s += c.cancelled;
        return s;
    }
    std::uint64_t total_io_ops() const noexcept { return demand_io_ops + anticipation_io_ops; }
    std::uint64_t total_io_bytes() const noexcept {
        return demand_io_bytes + anticipation_io_bytes;
    }
    std::uint64_t non_reused_demand() const noexcept {
        return demand_blocks >= demand_reuse_hits ? demand_blocks - demand_reuse_hits : 0;
    }

    // True on-time coverage over ALL sealed cold demands (never counts issued as hit).
    double true_ready_coverage() const noexcept {
        return demand_blocks ? static_cast<double>(demand_ready_hits) /
                                   static_cast<double>(demand_blocks)
                             : 0.0;
    }

    // True on-time coverage over non-reused cold demands (matches traffic.py denominator).
    double non_reused_ready_coverage() const noexcept {
        const auto denom = non_reused_demand();
        return denom ? static_cast<double>(demand_ready_hits) / static_cast<double>(denom) : 0.0;
    }

    // Combined coverage including both ready hits and in-flight late joins.
    double effective_overlap_coverage() const noexcept {
        return demand_blocks ? static_cast<double>(demand_ready_hits + demand_late_joins) /
                                   static_cast<double>(demand_blocks)
                             : 0.0;
    }

    // Fraction of issued anticipated blocks that arrived READY before demand.
    double hint_ready_precision() const noexcept {
        const auto iss = total_issued();
        return iss ? static_cast<double>(total_ready_hits()) / static_cast<double>(iss) : 0.0;
    }

    // Fraction of issued anticipated blocks actually consumed (ready + late join).
    double hint_used_precision() const noexcept {
        const auto iss = total_issued();
        return iss ? static_cast<double>(total_used()) / static_cast<double>(iss) : 0.0;
    }

    // Verifies strict conservation laws (demand partition + per-source lifecycle accounting).
    bool conservation_ok(std::uint64_t live_ready_blocks,
                         std::uint64_t live_inflight_blocks) const noexcept {
        if (demand_blocks !=
            demand_reuse_hits + demand_ready_hits + demand_late_joins + demand_on_demand) {
            return false;
        }
        if (demand_ready_hits != total_ready_hits()) return false;
        if (demand_late_joins != total_late_joins()) return false;
        const std::uint64_t accounted =
            total_ready_hits() + total_late_joins() + total_wasted_evicted() +
            total_wasted_invalidated() + total_cancelled() + live_ready_blocks +
            live_inflight_blocks;
        return accounted == total_issued();
    }

    void format_stderr(std::FILE* out = stderr) const {
        if (!out) return;
        std::fprintf(
            out,
            "moe-turbo: kv_anticipate demanded=%llu reuse=%llu ready=%llu late_join=%llu "
            "on_demand=%llu issued=%llu wasted_evict=%llu wasted_inval=%llu cancelled=%llu "
            "io_ops=%llu io_bytes=%llu gap_bytes=%llu coalesced=%llu staging_peak=%zu "
            "inflight_peak=%zu hot_prot_hits=%llu hot_prot_saved=%llu gate_throttles=%llu "
            "exact_sub_ready=%llu exact_qkv_ready=%llu temporal_ready=%llu spatial_ready=%llu "
            "gap_ready=%llu shared=%llu qkv_submitted=%llu qkv_budget_skips=%llu\n",
            static_cast<unsigned long long>(demand_blocks),
            static_cast<unsigned long long>(demand_reuse_hits),
            static_cast<unsigned long long>(demand_ready_hits),
            static_cast<unsigned long long>(demand_late_joins),
            static_cast<unsigned long long>(demand_on_demand),
            static_cast<unsigned long long>(total_issued()),
            static_cast<unsigned long long>(total_wasted_evicted()),
            static_cast<unsigned long long>(total_wasted_invalidated()),
            static_cast<unsigned long long>(total_cancelled()),
            static_cast<unsigned long long>(total_io_ops()),
            static_cast<unsigned long long>(total_io_bytes()),
            static_cast<unsigned long long>(gap_bridge_io_bytes),
            static_cast<unsigned long long>(coalesced_blocks), staging_peak_bytes,
            inflight_io_peak, static_cast<unsigned long long>(hot_protected_hits),
            static_cast<unsigned long long>(hot_protected_evictions_prevented),
            static_cast<unsigned long long>(gate_throttles),
            static_cast<unsigned long long>(source(HintSource::exact_substep).ready_hit),
            static_cast<unsigned long long>(source(HintSource::exact_qkv_overlap).ready_hit),
            static_cast<unsigned long long>(source(HintSource::temporal_evicted).ready_hit),
            static_cast<unsigned long long>(source(HintSource::spatial_neighbor).ready_hit),
            static_cast<unsigned long long>(source(HintSource::gap_bridge).ready_hit),
            static_cast<unsigned long long>(shared_demands),
            static_cast<unsigned long long>(source(HintSource::exact_qkv_overlap).issued),
            static_cast<unsigned long long>(source(HintSource::exact_qkv_overlap).suppressed_budget));
        if (checksum_failures) {
            std::fprintf(out, "moe-turbo: kv_integrity failures=%llu\n",
                         static_cast<unsigned long long>(checksum_failures));
        }
        if (pool_allocs || pool_hits) {
            std::fprintf(out, "moe-turbo: kv_pages recycled=%llu hits=%llu allocs=%llu peak=%zu\n",
                         static_cast<unsigned long long>(ready_recycled),
                         static_cast<unsigned long long>(pool_hits),
                         static_cast<unsigned long long>(pool_allocs), pool_peak_bytes);
        }
    }
};

}  // namespace moe_turbo::kv::anticipation
