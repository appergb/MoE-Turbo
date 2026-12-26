#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define MOE_TURBO_VOCAB_HD __host__ __device__
#else
#define MOE_TURBO_VOCAB_HD
#endif

namespace moe_turbo::speculation::vocabulary {

inline constexpr int kMaxTrackedSlots = 65;
inline constexpr std::int32_t kDefaultNarrowRows = 65536;
inline constexpr std::int32_t kMinNarrowRows = 4096;
inline constexpr std::int32_t kMaxNarrowRows = 131072;
inline constexpr std::int32_t kDefaultCooldownSteps = 64;
inline constexpr std::int32_t kDefaultConfirmSteps = 2;
inline constexpr std::int32_t kDefaultWideAsciiBurst = 3;
inline constexpr std::int32_t kMaxControlTailTiles = 16;
inline constexpr std::int32_t kScreenTileRows = 32;

/// Per-token encoding & shortlist coverage class derived from verified model vocabulary metadata.
/// Deliberately fits in 1 byte so host and optional GPU device lookup tables stay compact (~242 KiB for 248K vocab).
enum class TokenClass : std::uint8_t {
    Control = 0,        ///< Verified special/protocol control token (e.g. <|im_end|>, </think>, <tool_call>). Neutral.
    NarrowAscii = 1,    ///< Pure ASCII token covered by the active narrow 2-bit shortlist band.
    WideAscii = 2,      ///< Pure ASCII token outside the active narrow band (covered only in wide/full band).
    Cjk = 3,            ///< Valid UTF-8 containing any CJK ideograph, kana, hangul, bopomofo, or CJK punctuation.
    NonAsciiOther = 4,  ///< Valid UTF-8 containing non-ASCII, non-CJK script/symbol (Cyrillic, Arabic, accented, emoji).
    PartialUtf8 = 5,    ///< Raw byte-level BPE fragment that is not standalone valid UTF-8 (uncertain / multi-byte lead).
    Unknown = 6,        ///< Out-of-range, unmapped, empty, or reserved non-control slot. Always fails closed to Wide.
};

/// Runtime operating mode for dynamic draft vocabulary screening.
enum class VocabularyMode : std::uint8_t {
    Off = 0,               ///< Default: completely disabled, 100% identical to upstream draft head behavior.
    DynamicHysteresis = 1, ///< Opt-in EN/CJK 2-bit shortlist hysteresis for DFlash2 draft head only.
};

/// Active scan band state of the EN/CJK hysteresis machine.
enum class BandState : std::uint8_t {
    Wide = 0,   ///< Full vocabulary (or larger verified draft vocabulary). Safe initial/fallback state.
    Narrow = 1, ///< Fast 64K (or verified EN prefix) 2-bit shortlist + optional verified control tail tiles.
};

/// Reason for the most recent escalation to Wide mode (for diagnostics / telemetry).
enum class EscalationReason : std::uint8_t {
    None = 0,
    InitialUncertain = 1,
    CjkToken = 2,
    NonAsciiToken = 3,
    PartialUtf8Token = 4,
    UnknownToken = 5,
    WideAsciiBurst = 6,
    StochasticGuard = 7,
    DraftTokenEscalation = 8,
    PositionRewind = 9,
};

/// Immutable validated policy configuration parsed from MOE_TURBO_DRAFT_VOCAB.
struct VocabularyConfig {
    VocabularyMode mode = VocabularyMode::Off;
    bool valid = true;                     ///< False when an invalid env spec failed closed to Off.
    std::int32_t narrow_rows = kDefaultNarrowRows;
    std::int32_t cooldown_steps = kDefaultCooldownSteps;
    std::int32_t confirm_steps = kDefaultConfirmSteps;
    std::int32_t wide_ascii_burst = kDefaultWideAsciiBurst;
    bool include_control_tail = true;
    bool greedy_only = false;              ///< When true, forces Wide whenever stochastic draw_temp > 0.
    bool observe_drafts = true;            ///< When true, inspects completed draft tokens to pre-empt CJK switches.
    std::string source_path;               ///< Optional explicit path to tiktoken.model / .gguf / .dvcls.

    MOE_TURBO_VOCAB_HD bool active() const noexcept {
        return valid && mode == VocabularyMode::DynamicHysteresis;
    }
};

/// Compact POD subset of VocabularyConfig safe to pass by value into CUDA kernels.
struct DeviceHysteresisConfig {
    std::int32_t cooldown_steps = kDefaultCooldownSteps;
    std::int32_t confirm_steps = kDefaultConfirmSteps;
    std::int32_t wide_ascii_burst = kDefaultWideAsciiBurst;
    std::uint8_t greedy_only = 0;
    std::uint8_t pad[3] = {0, 0, 0};
};

/// Verified narrow vs wide scan geometry computed once at DFlash2Drafter::bind_head().
struct BandGeometry {
    std::int32_t total_rows = 0;          ///< Total rows packed in the 2-bit shortlist table.
    std::int32_t narrow_primary_rows = 0; ///< Rows in [0, narrow_primary_rows) scanned during Narrow mode.
    std::int32_t tail_tile_begin = 0;     ///< Optional disjoint tail tile start for verified control tokens.
    std::int32_t tail_tile_end = 0;       ///< Exclusive tail tile end (tail_tile_end == tail_tile_begin => none).
    std::uint8_t enabled = 0;             ///< Non-zero iff geometry supports safe narrow <-> wide switching.
    std::uint8_t is_curated_subset = 0;   ///< Non-zero when built over an explicit --draft-vocab-file subset.
    std::uint8_t pad[2] = {0, 0};

    MOE_TURBO_VOCAB_HD bool valid() const noexcept {
        return enabled != 0 && total_rows > 0 && narrow_primary_rows > 0 && narrow_primary_rows < total_rows;
    }

    MOE_TURBO_VOCAB_HD std::int32_t total_tiles() const noexcept {
        return total_rows > 0 ? ((total_rows + kScreenTileRows - 1) / kScreenTileRows) : 0;
    }

    MOE_TURBO_VOCAB_HD std::int32_t narrow_tiles() const noexcept {
        if (!valid()) return total_tiles();
        const std::int32_t pt = (narrow_primary_rows + kScreenTileRows - 1) / kScreenTileRows;
        const std::int32_t tt = (tail_tile_end > tail_tile_begin) ? (tail_tile_end - tail_tile_begin) : 0;
        return pt + tt;
    }

    /// Fraction of 2-bit table tiles skipped in Narrow mode (e.g. ~0.736 for 64K / 248K).
    double narrow_bandwidth_savings() const noexcept {
        const std::int32_t tot = total_tiles();
        if (!valid() || tot <= 0) return 0.0;
        const std::int32_t nt = narrow_tiles();
        return nt < tot ? (1.0 - static_cast<double>(nt) / static_cast<double>(tot)) : 0.0;
    }
};

/// 16-byte POD scan plan consumed directly by draft_head_screen_topk_range on GPU without breaking CUDA graphs.
struct ScreenBandPlan {
    std::int32_t primary_rows = 0;
    std::int32_t tail_tile_begin = 0;
    std::int32_t tail_tile_end = 0;
    std::int32_t flags = 0;  ///< 0 = Wide/Full, 1 = Narrow

    MOE_TURBO_VOCAB_HD bool is_narrow() const noexcept { return flags != 0; }
};

static_assert(sizeof(ScreenBandPlan) == 16, "ScreenBandPlan must remain 16-byte POD");

/// Per-sequence POD hysteresis state shared identically between host C++ and GPU mega-graph kernel.
struct HysteresisState {
    std::int32_t cooldown_remaining = 0;
    std::int32_t ascii_confirm_streak = 0;
    std::int32_t wide_ascii_streak = 0;
    std::int32_t last_pos = -1;
    std::uint8_t band = static_cast<std::uint8_t>(BandState::Wide);
    std::uint8_t last_reason = static_cast<std::uint8_t>(EscalationReason::InitialUncertain);
    std::uint8_t confirmed_once = 0;
    std::uint8_t pad = 0;
    std::uint64_t narrow_rounds = 0;
    std::uint64_t wide_rounds = 0;
    std::uint64_t escalations = 0;

    MOE_TURBO_VOCAB_HD BandState current_band() const noexcept {
        return static_cast<BandState>(band);
    }

    MOE_TURBO_VOCAB_HD EscalationReason reason() const noexcept {
        return static_cast<EscalationReason>(last_reason);
    }
};

static_assert(sizeof(HysteresisState) == 48, "HysteresisState must remain compact trivially copyable POD");

/// Intrinsic vocabulary classification table loaded from a verified model source (before narrow-band resolution).
struct VocabClassificationData {
    std::int32_t vocab_size = 0;
    std::int32_t decoded_count = 0;
    std::int32_t control_count = 0;
    std::int32_t ascii_count = 0;
    std::int32_t cjk_count = 0;
    std::int32_t non_ascii_other_count = 0;
    std::int32_t partial_utf8_count = 0;
    std::vector<std::uint8_t> token_classes;  ///< Indexed by token ID [0..vocab_size-1], values from TokenClass.
    std::string source_description;

    bool valid() const noexcept {
        return vocab_size > 0 && static_cast<std::int64_t>(token_classes.size()) == vocab_size && decoded_count > 0;
    }
};

/// Diagnostic snapshot of the runtime vocabulary controller.
struct RuntimeSnapshot {
    bool active = false;
    VocabularyMode mode = VocabularyMode::Off;
    BandGeometry geometry{};
    std::uint64_t total_narrow_rounds = 0;
    std::uint64_t total_wide_rounds = 0;
    std::uint64_t total_escalations = 0;
    std::int32_t vocab_size = 0;
    std::int32_t cjk_tokens = 0;
    std::int32_t control_tokens = 0;
    std::string source_description;
    std::string fallback_reason;
};

}  // namespace moe_turbo::speculation::vocabulary
