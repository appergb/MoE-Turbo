#pragma once

// Pure domain types and layout constants for the active_rows vertical slice.
// Zero environment reads, zero CUDA headers, C++17 and C++20 compatible.

#include <cstddef>
#include <cstdint>

namespace moe_turbo::experts::compute::active_rows {

// ---- Supported format IDs (matching GGML / Strata quant type IDs) ----
inline constexpr int kTypeQ4K = 12;
inline constexpr int kTypeQ5K = 13;
inline constexpr int kTypeQ6K = 14;

// ---- Kernel & launch geometry constants ----
inline constexpr int kThreadsPerBlock = 256;
inline constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;
inline constexpr int kGuTileRows = 32;      // 32 gate + 32 up rows per GU tile (1 Q8_1 block)
inline constexpr int kDownTileRows = 64;    // 64 output rows per DOWN tile
inline constexpr int kMaxGuChunk = 8;       // max tokens processed per GU chunk in shared res[8][64]
inline constexpr int kMinArchMajor = 8;     // SM80+ (Ampere / Ada / Blackwell)
inline constexpr int kMinBlockPairK = 512;  // 2 super-blocks of 256
inline constexpr int kMaxDim = 4096;
inline constexpr int kSingleStepDim = 512;  // Qwen4 n_ff_exp == 512 single-step fast path

// Maximum routed slots (n_tok * n_used) compacted into ActiveRowsPlan.
// Covers DFlash2 rows=1..8 (rr <= 64) and wide decode up to rows=16 (rr <= 128).
inline constexpr int kMaxActiveSlots = 128;
inline constexpr int kPlanThreads = 128;

// Default persistent grid occupancy multipliers (CTAs per SM).
inline constexpr int kDefaultCtasPerSm = 4;
inline constexpr int kWideCtasPerSm = 6;
inline constexpr int kMinPersistentCtas = 32;
inline constexpr int kMaxPersistentCtas = 1024;

inline constexpr std::size_t kInputAlignBytes = 16u;
inline constexpr std::size_t kMinScalarAlignBytes = 2u;
inline constexpr std::size_t kMinGroupBufferBytes = 2048u;

/// Compact GPU-side work plan stored inside caller-owned `a.grp_buf` (`d_grp_`, 6144 B).
/// Zero extra VRAM allocation; per-call buffer guarantees race-free concurrent stream execution.
struct alignas(16) ActiveRowsPlan {
    std::uint32_t gu_cursor;                     // dynamic work-stealing cursor for GU (reset to 0 every replay)
    std::uint32_t dn_cursor;                     // dynamic work-stealing cursor for DOWN (reset to 0 every replay)
    std::int32_t n_hot_groups;                   // unique resident GPU experts (0 .. rr), multi-token first
    std::int32_t n_hot_entries;                  // routed occurrences belonging to resident GPU experts
    std::int32_t n_cold_slots;                   // routed slots needing +0.0f zeroing (CPU placeholder or invalid)
    std::int32_t n_invalid_slots;                // subset of cold slots with id < 0 or table[id] == nullptr
    std::int32_t total_slots;                    // total routed slots == rr
    std::uint32_t reserved;
    std::int32_t hot_expert[kMaxActiveSlots];    // expert ID for hot group g in [0, n_hot_groups)
    std::uint16_t hot_start[kMaxActiveSlots + 1];// entry slice [hot_start[g], hot_start[g+1]) in hot_slot/hot_tok/hq
    std::uint16_t hot_slot[kMaxActiveSlots];     // original routed slot 0..rr-1 for entry e
    std::uint16_t hot_tok[kMaxActiveSlots];      // token index 0..n_tok-1 for entry e
    std::uint16_t cold_slot[kMaxActiveSlots];    // original routed slot 0..rr-1 for cold/invalid zeroing
};

static_assert(sizeof(ActiveRowsPlan) <= kMinGroupBufferBytes,
              "ActiveRowsPlan must fit comfortably inside kPolyMoeGroupBytes (6144 B)");

/// Operating mode selected via MOE_TURBO_ACTIVE_ROWS (default Off).
enum class Mode : std::uint8_t {
    Off = 0,          // Default: 100% disabled, exact original code path, zero overhead.
    Compact = 1,      // Active-hot compaction + heavy-first + persistent work-stealing (4 CTAs/SM).
    Static = 2,       // Active-hot compaction + heavy-first + persistent static-strided (4 CTAs/SM, 0 atomics).
    CompactWide = 3,  // Active-hot compaction + heavy-first + persistent work-stealing (6 CTAs/SM).
};

inline constexpr const char* mode_name(Mode m) noexcept {
    switch (m) {
        case Mode::Off: return "off";
        case Mode::Compact: return "compact";
        case Mode::Static: return "static";
        case Mode::CompactWide: return "compact_wide";
    }
    return "off";
}

struct PolicyConfig {
    Mode mode = Mode::Off;
    bool trace = false;

    constexpr bool enabled() const noexcept { return mode != Mode::Off; }
    constexpr bool uses_work_stealing() const noexcept {
        return mode == Mode::Compact || mode == Mode::CompactWide;
    }
    constexpr int ctas_per_sm() const noexcept {
        return mode == Mode::CompactWide ? kWideCtasPerSm : kDefaultCtasPerSm;
    }
};

/// Exact host-side fallback / bypass taxonomy.
enum class BypassReason : std::uint8_t {
    None = 0,
    Disabled,
    ArchUnsupported,
    FormatUnsupported,
    RowsOrSlotsOutOfRange,
    GeometryUnsupported,
    OffsetUnaligned,
    BufferOrPointerInvalid,
    GroupBufferMissing,
    SingleRowNoPlaceholder,
    LaunchFailed,
    Count
};

inline constexpr std::size_t bypass_index(BypassReason r) noexcept {
    return static_cast<std::size_t>(r);
}

inline constexpr const char* bypass_name(BypassReason r) noexcept {
    switch (r) {
        case BypassReason::None: return "none";
        case BypassReason::Disabled: return "disabled";
        case BypassReason::ArchUnsupported: return "arch_unsupported";
        case BypassReason::FormatUnsupported: return "format_unsupported";
        case BypassReason::RowsOrSlotsOutOfRange: return "slots_out_of_range";
        case BypassReason::GeometryUnsupported: return "geometry_unsupported";
        case BypassReason::OffsetUnaligned: return "offset_unaligned";
        case BypassReason::BufferOrPointerInvalid: return "pointer_invalid";
        case BypassReason::GroupBufferMissing: return "grp_buf_missing";
        case BypassReason::SingleRowNoPlaceholder: return "single_row_no_placeholder";
        case BypassReason::LaunchFailed: return "launch_failed";
        case BypassReason::Count: break;
    }
    return "unknown";
}

/// Pure input descriptor evaluated by the host eligibility gate.
struct DispatchInput {
    bool sm_ok = false;
    int sm_count = 0;
    int gu_type = 0;
    int d_type = 0;
    int n_tok = 0;
    int n_used = 0;
    int n_embd = 0;
    int n_ff = 0;
    std::size_t up_off = 0;
    std::size_t down_off = 0;
    std::uintptr_t xq_addr = 0;
    std::uintptr_t hq_addr = 0;
    std::uintptr_t out_addr = 0;
    std::uintptr_t grp_addr = 0;
    std::size_t grp_bytes = 0;
    bool has_table = false;
    bool has_ids = false;
    bool has_cpu_placeholder = false;
};

/// Deterministic launch plan returned when evaluate_dispatch() succeeds.
struct LaunchPlan {
    int rr = 0;
    int gu_tiles_x = 0;
    int dn_tiles_x = 0;
    int gu_grid_ctas = 0;
    int dn_grid_ctas = 0;
    int baseline_gu_ctas = 0;
    int baseline_dn_ctas = 0;
    int plan_threads = 0;
    bool down_single_step = false;
    bool work_steal = true;
    bool trace = false;

    constexpr bool valid() const noexcept {
        return rr > 0 && gu_grid_ctas > 0 && dn_grid_ctas > 0 && plan_threads > 0;
    }
};

/// Device-side replay counters (populated when MOE_TURBO_ACTIVE_ROWS_TRACE=1).
struct DeviceCounters {
    std::uint64_t plan_execs = 0;
    std::uint64_t hot_groups_sum = 0;
    std::uint64_t hot_entries_sum = 0;
    std::uint64_t cold_slots_sum = 0;
    std::uint64_t invalid_slots_sum = 0;
    std::uint64_t all_cold_execs = 0;
    std::uint64_t all_hot_execs = 0;
    std::uint64_t gu_active_tiles = 0;
    std::uint64_t dn_active_tiles = 0;
};

/// Snapshot of host-side submission telemetry (plus optional device replay counters).
struct TelemetrySnapshot {
    std::uint64_t hits = 0;
    std::uint64_t hits_single_step = 0;
    std::uint64_t hits_multi_step = 0;
    std::uint64_t fallbacks = 0;
    std::uint64_t launched_gu_ctas = 0;
    std::uint64_t launched_dn_ctas = 0;
    std::uint64_t baseline_gu_ctas = 0;
    std::uint64_t baseline_dn_ctas = 0;
    std::uint64_t hits_by_rows[17] = {};  // indexed by clamped n_tok in [1..16]
    std::uint64_t fallbacks_by_reason[static_cast<std::size_t>(BypassReason::Count)] = {};
    bool device_counters_ok = false;
    DeviceCounters device{};
};

}  // namespace moe_turbo::experts::compute::active_rows
