#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace moe_turbo::runahead {

constexpr int kMaxLayers = 48;
constexpr int kMaxExperts = 256;
constexpr int kMaxCandidates = 8;
constexpr int kMaxRanked = 16;
constexpr int kMaxSegments = 16;
constexpr int kRingSlots = 4;
constexpr std::size_t kCacheLine = 64;
constexpr uint32_t kDefaultChunkBytes = 4096u;
constexpr std::size_t kPreemptBurstLines = 16;

enum class Mode : uint8_t {
    off = 0,
    both = 1,
    next_only = 2,
    same_only = 3,
};

enum class HintLevel : uint8_t {
    t2 = 0,   // L3 / LLC read hint (default for cross-core idle-gap runahead)
    t1 = 1,   // L2 + L3 read hint (default for same-layer DRAM hiding)
    t0 = 2,   // L1 + L2 + L3 read hint
    nta = 3,  // Non-temporal hint
};

enum class BreakerState : uint8_t {
    closed = 0,
    open = 1,
    half_open = 2,
};

/// Immutable validated runtime configuration parsed from MOE_TURBO_COLD_RUNAHEAD.
/// Default OFF; zero behavior change unless explicitly enabled.
struct Config {
    Mode mode = Mode::off;
    bool valid = true;
    bool trace = false;
    bool pinned_only = false;
    bool include_down = false;
    bool p_core_priority = true;
    HintLevel next_hint = HintLevel::t2;
    HintLevel same_hint = HintLevel::t1;
    uint8_t max_candidates = 4;
    uint8_t min_confidence = 2;
    uint8_t max_readers = 6;
    uint32_t layer_budget_bytes = 4u * 1024u * 1024u;
    uint32_t expert_budget_bytes = 1280u * 1024u;
    uint32_t chunk_bytes = kDefaultChunkBytes;
    uint32_t same_gu_budget_bytes = 8192u;
    uint32_t same_down_wave_bytes = 131072u;
    uint32_t same_down_next_bytes = 8192u;
    uint16_t breaker_window = 32;
    uint8_t breaker_min_hit_pct = 25;
    uint8_t breaker_max_bad_windows = 2;
    uint16_t breaker_cooldown_layers = 80;
    uint16_t breaker_max_cooldown_layers = 640;
    uint16_t breaker_probe_candidates = 16;

    constexpr bool active() const noexcept { return valid && mode != Mode::off; }
    constexpr bool next_enabled() const noexcept {
        return active() && (mode == Mode::both || mode == Mode::next_only);
    }
    constexpr bool same_enabled() const noexcept {
        return active() && (mode == Mode::both || mode == Mode::same_only);
    }
};

/// A physically mapped, live virtual address span owned by the host engine.
struct MappedRange {
    const uint8_t* base = nullptr;
    std::size_t bytes = 0;
};

/// Overflow-safe check that [ptr, ptr + len) lies completely inside at least one live MappedRange.
inline bool span_within_mapped_ranges(const uint8_t* ptr, std::size_t len,
                                      const MappedRange* ranges, std::size_t n_ranges) noexcept {
    if (!ptr || len == 0 || !ranges || n_ranges == 0) return false;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    if (p + len < p) return false;
    for (std::size_t i = 0; i < n_ranges; ++i) {
        const MappedRange& r = ranges[i];
        if (!r.base || r.bytes == 0) continue;
        const uintptr_t b = reinterpret_cast<uintptr_t>(r.base);
        if (b + r.bytes < b) continue;
        if (p >= b && (p - b) <= r.bytes && len <= r.bytes - (p - b)) return true;
    }
    return false;
}

/// Read-only snapshot of an expert's host backing for validation.
/// The runahead slice never mutates residency, routing, or weight storage.
struct BackingView {
    bool cold = false;               // True iff expert is NOT resident in VRAM (L.slot[e] == nullptr)
    bool physically_mapped = false;  // True iff host RAM/mapped pages are genuinely mapped and not dropped
    bool pinned = false;             // True iff backed by pinned mirror or bulk_pin slab
    bool tmac_lut = false;           // True iff T-MAC repacked LUT handles this expert instead of raw matrices
    const uint8_t* gate = nullptr;
    std::size_t gate_bytes = 0;
    const uint8_t* up = nullptr;
    std::size_t up_bytes = 0;
    const uint8_t* down = nullptr;
    std::size_t down_bytes = 0;
};

struct RankedCandidate {
    uint16_t expert = 0;
    uint16_t score = 0;
    uint8_t confidence = 0;
};

/// One validated, non-overlapping contiguous host byte range inside a runahead plan.
struct Segment {
    const uint8_t* base = nullptr;
    uint32_t bytes = 0;
    uint16_t expert = 0;
    uint16_t chunk_start = 0;
    uint16_t chunk_count = 0;
};

/// Fixed-size allocation-free plan published to idle workers after a doorbell ack.
struct Plan {
    int32_t target_layer = -1;
    uint32_t chunk_bytes = kDefaultChunkBytes;
    uint32_t total_planned_bytes = 0;
    uint16_t total_chunks = 0;
    uint8_t n_candidates = 0;
    uint8_t n_segments = 0;
    uint8_t max_readers = 6;
    bool p_core_priority = true;
    bool is_probe = false;
    HintLevel hint = HintLevel::t2;
    std::array<int16_t, kMaxCandidates> candidates{};
    std::array<Segment, kMaxSegments> segments{};

    void clear() noexcept {
        target_layer = -1;
        chunk_bytes = kDefaultChunkBytes;
        total_planned_bytes = 0;
        total_chunks = 0;
        n_candidates = 0;
        n_segments = 0;
        is_probe = false;
    }

    bool empty() const noexcept { return total_chunks == 0 || n_segments == 0; }
};

/// Exact, conserved observability counters for next-layer and same-layer runahead.
/// Conservation law at quiescent boundaries (pending == 0): issued == hit + waste.
struct Stats {
    uint64_t issued = 0;
    uint64_t hit = 0;
    uint64_t waste = 0;
    uint64_t pending = 0;
    uint64_t read_bytes = 0;
    uint64_t next_read_bytes = 0;
    uint64_t same_read_bytes = 0;
    uint64_t plans_published = 0;
    uint64_t plans_skipped_breaker = 0;
    uint64_t plans_skipped_busy = 0;
    uint64_t skipped_invalid = 0;
    uint64_t skipped_hot = 0;
    uint64_t skipped_dedup = 0;
    uint64_t skipped_budget = 0;
    uint64_t preemptions = 0;
    uint64_t breaker_trips = 0;
    uint64_t breaker_probes = 0;
    uint64_t breaker_recoveries = 0;
    uint64_t same_layer_hints = 0;
    BreakerState breaker_state = BreakerState::closed;

    double hit_rate() const noexcept {
        const uint64_t resolved = hit + waste;
        return resolved > 0 ? static_cast<double>(hit) / static_cast<double>(resolved) : 0.0;
    }
    double waste_rate() const noexcept {
        const uint64_t resolved = hit + waste;
        return resolved > 0 ? static_cast<double>(waste) / static_cast<double>(resolved) : 0.0;
    }
};

}  // namespace moe_turbo::runahead
