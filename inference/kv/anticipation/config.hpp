#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace moe_turbo::kv::anticipation {

inline constexpr std::size_t kMinStagingMib = 1;
inline constexpr std::size_t kMaxStagingMib = 512;
inline constexpr std::size_t kDefaultStagingMib = 32;
inline constexpr std::size_t kMaxInflightIo = 64;
inline constexpr std::size_t kMaxExactHints = 1024;
inline constexpr std::size_t kMaxSpeculativeHints = 256;
inline constexpr std::size_t kMaxCoalesceSpan = 32;
inline constexpr std::size_t kMaxGapBlocks = 4;
inline constexpr std::size_t kMaxSpatialRadius = 4;

// Opt-in configuration for MFlashKV-style NVMe/IOCP cold KV anticipation.
// Default state is strictly DISABLED (`enabled = false`, `staging_budget_bytes = 0`).
struct AnticipationConfig {
    // Master opt-in switch. Default OFF.
    bool enabled = false;

    // Strict hard byte ceiling for all pageable aligned buffers held by in-flight
    // and ready anticipated reads. Demand reads are never dropped by this budget.
    std::size_t staging_budget_bytes = 0;

    // Max concurrent async I/O operations allowed on the backing ColdFile.
    std::size_t max_inflight_io = kMaxInflightIo;

    // Minimum async I/O slots strictly reserved for real demand misses.
    // Anticipation never submits when live_inflight_io >= (max_inflight_io - demand_reserve_io).
    std::size_t demand_reserve_io = 16;

    // Max unique exact future-substep cold blocks extracted per GPU->host wave.
    std::size_t max_exact_hints = 256;

    // Max blocks merged into one coalesced NVMe I/O extent.
    std::size_t max_coalesce_span = 16;

    // Max unrequested intermediate blocks bridged to merge nearby reads within
    // the same sealed chunk into one I/O. 0 = strictly contiguous only.
    std::size_t max_gap_blocks = 0;

    // Whether bridged gap blocks (already transferred in the aligned buffer)
    // may be retained at lowest priority in the anticipation staging pool.
    bool cache_gap_blocks = true;

    // Enable exact intra-layer QKV-overlap anticipation (runs indexer + cold probe
    // before wq/wk/wv/attn_store so substep-0 NVMe reads overlap QKV compute).
    bool qkv_overlap = false;
    bool overlap_demand = false;
    bool recycle_ready = false;

    // Enable inter-layer per-layer temporal anticipation across the 3 GDN + MoE
    // layers between consecutive QSA layers.
    bool temporal_interlayer = false;

    // Max speculative blocks per inter-layer wave (temporal + spatial combined).
    std::size_t max_speculative_hints = 64;

    // Bounded spatial neighborhood radius around active cold clusters (0 = off).
    std::size_t spatial_radius = 0;

    // Shadow VRAM directory geometry per layer used to skip NVMe prefetches for
    // blocks predicted to still reside in GPU hk_ent. 0 disables shadow filtering.
    std::size_t vram_cache_slots = 2048;
    std::size_t vram_cache_ways = 32;

    // Feedback precision gate for speculative sources (basis points, 0..10000).
    // Measured strictly on REAL consumption (ready_hit + late_join) / retired.
    std::uint32_t min_precision_bp = 2500;
    std::uint32_t target_precision_bp = 5000;
    std::uint32_t warmup_retirements = 32;
    std::uint32_t cooldown_waves = 8;
    std::size_t probe_blocks = 8;

    // Separate hot-protected reuse cache budget (bytes) and probation share (%).
    // Anticipated blocks never enter this cache until actually demanded.
    std::size_t reuse_budget_bytes = 0;
    std::uint32_t hot_probation_percent = 20;

    static AnticipationConfig disabled() noexcept { return AnticipationConfig{}; }

    // Recommended safe opt-in baseline when enabled explicitly.
    static AnticipationConfig default_enabled(std::size_t staging_mib = kDefaultStagingMib,
                                              std::size_t reuse_mib = 48) noexcept {
        AnticipationConfig cfg;
        cfg.enabled = true;
        cfg.staging_budget_bytes =
            std::clamp(staging_mib, kMinStagingMib, kMaxStagingMib) << 20;
        cfg.max_inflight_io = 64;
        cfg.demand_reserve_io = 16;
        cfg.max_exact_hints = 256;
        cfg.max_coalesce_span = 16;
        cfg.max_gap_blocks = 1;
        cfg.cache_gap_blocks = true;
        cfg.qkv_overlap = true;
        cfg.temporal_interlayer = true;
        cfg.max_speculative_hints = 64;
        cfg.spatial_radius = 1;
        cfg.vram_cache_slots = 2048;
        cfg.vram_cache_ways = 32;
        cfg.min_precision_bp = 2500;
        cfg.target_precision_bp = 5000;
        cfg.warmup_retirements = 32;
        cfg.cooldown_waves = 8;
        cfg.probe_blocks = 8;
        cfg.reuse_budget_bytes = std::min<std::size_t>(reuse_mib, 1024) << 20;
        cfg.hot_probation_percent = 20;
        return cfg;
    }

    bool active() const noexcept { return enabled && staging_budget_bytes > 0; }

    std::size_t anticipation_io_ceiling() const noexcept {
        if (!active() || max_inflight_io <= demand_reserve_io) return 0;
        return max_inflight_io - demand_reserve_io;
    }

    void validate() const {
        if (max_inflight_io == 0 || max_inflight_io > kMaxInflightIo) {
            throw std::invalid_argument("kv::anticipation: max_inflight_io out of range [1, 64]");
        }
        if (demand_reserve_io == 0 || demand_reserve_io > max_inflight_io) {
            throw std::invalid_argument(
                "kv::anticipation: demand_reserve_io must be in [1, max_inflight_io]");
        }
        if (max_coalesce_span == 0 || max_coalesce_span > kMaxCoalesceSpan) {
            throw std::invalid_argument("kv::anticipation: max_coalesce_span out of range [1, 32]");
        }
        if (max_gap_blocks > kMaxGapBlocks) {
            throw std::invalid_argument("kv::anticipation: max_gap_blocks out of range [0, 4]");
        }
        if (max_exact_hints > kMaxExactHints) {
            throw std::invalid_argument("kv::anticipation: max_exact_hints out of range [0, 1024]");
        }
        if (max_speculative_hints > kMaxSpeculativeHints) {
            throw std::invalid_argument(
                "kv::anticipation: max_speculative_hints out of range [0, 256]");
        }
        if (spatial_radius > kMaxSpatialRadius) {
            throw std::invalid_argument("kv::anticipation: spatial_radius out of range [0, 4]");
        }
        if (vram_cache_slots > 0 &&
            (vram_cache_ways == 0 || (vram_cache_slots % vram_cache_ways) != 0)) {
            throw std::invalid_argument(
                "kv::anticipation: vram_cache_slots must be a multiple of vram_cache_ways");
        }
        if (min_precision_bp > 10000u || target_precision_bp > 10000u ||
            min_precision_bp > target_precision_bp) {
            throw std::invalid_argument(
                "kv::anticipation: precision thresholds must satisfy 0 <= min <= target <= 10000");
        }
        if (hot_probation_percent > 50u) {
            throw std::invalid_argument(
                "kv::anticipation: hot_probation_percent must be in [0, 50]");
        }
        if (enabled && staging_budget_bytes > (kMaxStagingMib << 20)) {
            throw std::invalid_argument(
                "kv::anticipation: staging_budget_bytes exceeds 512 MiB cap");
        }
    }
};

namespace detail {

inline bool parse_u64_strict(const char* raw, std::uint64_t& out) noexcept {
    if (!raw || !*raw) return false;
    std::uint64_t val = 0;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(raw); *p; ++p) {
        if (*p < '0' || *p > '9') return false;
        const std::uint64_t digit = static_cast<std::uint64_t>(*p - '0');
        if (val > (UINT64_MAX - digit) / 10u) return false;
        val = val * 10u + digit;
    }
    out = val;
    return true;
}

inline bool parse_bool_strict(const char* raw, bool& out) noexcept {
    if (!raw || !*raw) return false;
    if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0 ||
        std::strcmp(raw, "on") == 0) {
        out = true;
        return true;
    }
    if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "false") == 0 ||
        std::strcmp(raw, "off") == 0) {
        out = false;
        return true;
    }
    return false;
}

}  // namespace detail

// Parses opt-in configuration from an environment lookup function.
// Strictly returns `disabled()` unless MOE_TURBO_KV_ANTICIPATE is explicitly "1"/"true"/"on".
template <class GetEnv>
inline AnticipationConfig parse_config(GetEnv&& getenv_fn, std::size_t reuse_mib_fallback = 0,
                                       std::size_t vram_slots = 2048) {
    bool enabled = false;
    const char* master = getenv_fn("MOE_TURBO_KV_ANTICIPATE");
    if (!detail::parse_bool_strict(master, enabled) || !enabled) {
        return AnticipationConfig::disabled();
    }

    AnticipationConfig cfg =
        AnticipationConfig::default_enabled(kDefaultStagingMib, reuse_mib_fallback);
    cfg.vram_cache_slots = vram_slots;

    std::uint64_t u = 0;
    bool b = false;
    if (detail::parse_u64_strict(getenv_fn("MOE_TURBO_KV_ANTICIPATE_MIB"), u)) {
        if (u == 0) return AnticipationConfig::disabled();
        cfg.staging_budget_bytes =
            std::clamp<std::size_t>(static_cast<std::size_t>(u), kMinStagingMib, kMaxStagingMib)
            << 20;
    }
    if (detail::parse_u64_strict(getenv_fn("MOE_TURBO_KV_ANTICIPATE_EXACT"), u)) {
        cfg.max_exact_hints =
            std::min<std::size_t>(static_cast<std::size_t>(u), kMaxExactHints);
    }
    if (detail::parse_u64_strict(getenv_fn("MOE_TURBO_KV_ANTICIPATE_SPEC"), u)) {
        cfg.max_speculative_hints =
            std::min<std::size_t>(static_cast<std::size_t>(u), kMaxSpeculativeHints);
    }
    if (detail::parse_u64_strict(getenv_fn("MOE_TURBO_KV_ANTICIPATE_SPAN"), u)) {
        cfg.max_coalesce_span =
            std::clamp<std::size_t>(static_cast<std::size_t>(u), 1, kMaxCoalesceSpan);
    }
    if (detail::parse_u64_strict(getenv_fn("MOE_TURBO_KV_ANTICIPATE_GAP"), u)) {
        cfg.max_gap_blocks =
            std::min<std::size_t>(static_cast<std::size_t>(u), kMaxGapBlocks);
    }
    if (detail::parse_bool_strict(getenv_fn("MOE_TURBO_KV_ANTICIPATE_QKV"), b)) {
        cfg.qkv_overlap = b;
    }
    if (detail::parse_bool_strict(getenv_fn("MOE_TURBO_KV_ANTICIPATE_CLAIM"), b)) {
        cfg.overlap_demand = b && cfg.qkv_overlap;
    }
    if (detail::parse_bool_strict(getenv_fn("MOE_TURBO_KV_ANTICIPATE_RECYCLE"), b)) {
        cfg.recycle_ready = b;
    }
    if (detail::parse_bool_strict(getenv_fn("MOE_TURBO_KV_ANTICIPATE_TEMPORAL"), b)) {
        cfg.temporal_interlayer = b;
    }
    if (detail::parse_u64_strict(getenv_fn("MOE_TURBO_KV_ANTICIPATE_RADIUS"), u)) {
        cfg.spatial_radius =
            std::min<std::size_t>(static_cast<std::size_t>(u), kMaxSpatialRadius);
    }
    if (detail::parse_u64_strict(getenv_fn("MOE_TURBO_KV_ANTICIPATE_RESERVE_IO"), u)) {
        cfg.demand_reserve_io =
            std::clamp<std::size_t>(static_cast<std::size_t>(u), 1, cfg.max_inflight_io);
    }
    if (detail::parse_u64_strict(getenv_fn("MOE_TURBO_KV_ANTICIPATE_MIN_PREC_BP"), u)) {
        cfg.min_precision_bp =
            static_cast<std::uint32_t>(std::min<std::uint64_t>(u, cfg.target_precision_bp));
    }
    if (detail::parse_u64_strict(getenv_fn("MOE_TURBO_KV_ANTICIPATE_PROBATION_PCT"), u)) {
        cfg.hot_probation_percent =
            static_cast<std::uint32_t>(std::min<std::uint64_t>(u, 50u));
    }
    cfg.validate();
    return cfg;
}

inline AnticipationConfig parse_env_config(std::size_t reuse_mib_fallback = 0,
                                           std::size_t vram_slots = 2048) {
    return parse_config([](const char* name) { return std::getenv(name); }, reuse_mib_fallback,
                        vram_slots);
}

}  // namespace moe_turbo::kv::anticipation
