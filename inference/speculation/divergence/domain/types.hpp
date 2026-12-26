#pragma once

#include <climits>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace moe_turbo::speculation::divergence {

inline constexpr int kMaxWindowNodes = 16;
inline constexpr int kMaxRouteExperts = 16;
inline constexpr int kDefaultMaxRounds = 8;
inline constexpr int kHardMaxRounds = 256;
inline constexpr int kDefaultMaxLayers = 64;
inline constexpr int32_t kDefaultExpectedLayers = 40;

enum class Q80MmaMode : uint8_t {
    Off = 0,     // Keep upstream dispatch (ncols >= 4 -> run_q80_8blk, ncols < 4 -> native_mmvq).
    Mma = 1,     // Force run_q80_8blk uniformly for 1 <= ncols <= 8 when aligned.
    Native = 2,  // Force native_mmvq uniformly for 1 <= ncols <= 8.
};

enum class Verdict : uint8_t {
    Pass = 0,          // Complete proof: unambiguous exact parity over all committed positions.
    Divergence = 1,    // Measured first divergence on a known common prefix.
    Inconclusive = 2,  // Cannot prove: empty, incomplete, malformed, or ambiguous input.
};

enum class DivergenceKind : uint8_t {
    None = 0,
    PrefixMismatch = 1,
    KvKeyNumericDiff = 2,
    QsaSelDiff = 3,
    AttnNumericDiff = 4,
    FfnInNumericDiff = 5,
    RouteIdsDiff = 6,
    RouteWeightsDiff = 7,
    LayerOutNumericDiff = 8,
    LogitArgmaxDiff = 9,
    LogitTop1BitsDiff = 10,
    EmptyCapture = 11,
    UnsyncedPrefix = 12,
    RunMismatch = 13,
    DuplicateConflict = 14,
    MissingRow = 15,
    MissingLayers = 16,
    MissingField = 17,
    MissingPick = 18,
    MalformedRecord = 19,
    InvalidQsaRemap = 20,
    MissingTreeBranch = 21,
    NonLinearReference = 22,
    MissingRange = 23,
};

inline const char* q80_mma_mode_name(Q80MmaMode mode) noexcept {
    switch (mode) {
        case Q80MmaMode::Off: return "off";
        case Q80MmaMode::Mma: return "mma";
        case Q80MmaMode::Native: return "native";
    }
    return "off";
}

inline const char* verdict_name(Verdict verdict) noexcept {
    switch (verdict) {
        case Verdict::Pass: return "PASS";
        case Verdict::Divergence: return "DIVERGENCE";
        case Verdict::Inconclusive: return "INCONCLUSIVE";
    }
    return "INCONCLUSIVE";
}

inline const char* divergence_kind_name(DivergenceKind kind) noexcept {
    switch (kind) {
        case DivergenceKind::None: return "none";
        case DivergenceKind::PrefixMismatch: return "prefix_mismatch";
        case DivergenceKind::KvKeyNumericDiff: return "kv_key_numeric";
        case DivergenceKind::QsaSelDiff: return "qsa_sel_routing";
        case DivergenceKind::AttnNumericDiff: return "attn_out_numeric";
        case DivergenceKind::FfnInNumericDiff: return "ffn_in_numeric";
        case DivergenceKind::RouteIdsDiff: return "moe_route_ids";
        case DivergenceKind::RouteWeightsDiff: return "moe_route_weights";
        case DivergenceKind::LayerOutNumericDiff: return "layer_out_numeric";
        case DivergenceKind::LogitArgmaxDiff: return "logit_argmax";
        case DivergenceKind::LogitTop1BitsDiff: return "logit_top1_bits";
        case DivergenceKind::EmptyCapture: return "empty_capture";
        case DivergenceKind::UnsyncedPrefix: return "unsynced_prefix";
        case DivergenceKind::RunMismatch: return "run_mismatch";
        case DivergenceKind::DuplicateConflict: return "duplicate_conflict";
        case DivergenceKind::MissingRow: return "missing_row";
        case DivergenceKind::MissingLayers: return "missing_layers";
        case DivergenceKind::MissingField: return "missing_field";
        case DivergenceKind::MissingPick: return "missing_pick";
        case DivergenceKind::MalformedRecord: return "malformed_record";
        case DivergenceKind::InvalidQsaRemap: return "invalid_qsa_remap";
        case DivergenceKind::MissingTreeBranch: return "missing_tree_branch";
        case DivergenceKind::NonLinearReference: return "non_linear_reference";
        case DivergenceKind::MissingRange: return "missing_range";
    }
    return "unknown";
}

inline bool is_routing_divergence(DivergenceKind kind) noexcept {
    return kind == DivergenceKind::QsaSelDiff || kind == DivergenceKind::RouteIdsDiff;
}

inline bool is_inconclusive_kind(DivergenceKind kind) noexcept {
    return static_cast<uint8_t>(kind) >= static_cast<uint8_t>(DivergenceKind::EmptyCapture);
}

inline const char* divergence_category_name(Verdict verdict, DivergenceKind kind) noexcept {
    if (verdict == Verdict::Pass) return "none";
    if (verdict == Verdict::Inconclusive) return "inconclusive";
    if (kind == DivergenceKind::PrefixMismatch) return "prefix";
    if (is_routing_divergence(kind)) return "routing";
    return "numeric";
}

struct CompareOptions {
    bool main_path_only = true;
    int32_t expected_layers = kDefaultExpectedLayers;
    bool require_route = true;
    bool require_tree = false;
    std::optional<int64_t> pos_min = std::nullopt;
    std::optional<int64_t> pos_max = std::nullopt;
};

struct DivergeConfig {
    bool conv_fma_sym = false;  // Default OFF; when true, tree GDN conv4 FMA matches linear.
    Q80MmaMode q80_mma = Q80MmaMode::Off;
    std::string capture_path;  // Empty = capture OFF (zero hot-path overhead).
    int64_t pos_min = 0;
    int64_t pos_max = INT64_MAX;
    int max_rounds = kDefaultMaxRounds;
    int max_layers = kDefaultMaxLayers;
    bool main_only = false;

    bool capture_enabled() const noexcept { return !capture_path.empty() && max_rounds > 0 && max_layers > 0; }
    bool any_active() const noexcept {
        return conv_fma_sym || q80_mma != Q80MmaMode::Off || capture_enabled();
    }
};

struct VecDigest {
    uint32_t count = 0;
    uint64_t fnv64 = 0;
    double sum = 0.0;
    double l2 = 0.0;
    float abs_max = 0.0f;
    uint32_t nonfinite = 0;
    uint32_t first4_bits[4]{};
};

struct KvKeyDigest {
    uint32_t count = 0;
    uint64_t fnv64 = 0;
    uint16_t first4_bits[4]{};
    bool valid = false;
};

struct QsaSelDigest {
    int32_t count = 0;
    uint64_t logical_fnv64 = 0;
    int32_t min_cell = -1;
    int32_t max_cell = -1;
    int32_t invalid_remap = 0;
    bool valid = false;
};

struct RouteSnapshot {
    int32_t n_used = 0;
    int32_t ids[kMaxRouteExperts]{};
    uint32_t wts_bits[kMaxRouteExperts]{};
    uint64_t exact_ids_hash = 0;
    uint64_t sorted_ids_hash = 0;
    uint64_t exact_wts_hash = 0;
    bool valid = false;
};

struct LayerDigest {
    int32_t layer = -1;
    bool is_gdn = false;
    bool has_attn = false;
    VecDigest attn_out{};
    KvKeyDigest kv_key{};
    QsaSelDigest qsa_sel{};
    bool has_ffn_in = false;
    VecDigest ffn_in{};
    RouteSnapshot route{};
    bool has_layer_out = false;
    VecDigest layer_out{};
};

struct NodeCapture {
    int64_t run_seq = 0;
    int64_t round_seq = 0;
    int64_t pos0 = 0;
    int32_t win_n = 0;
    int32_t win_row = 0;
    int64_t logical_pos = 0;
    int32_t token_id = 0;
    uint64_t prefix_hash = 0;
    bool prefix_synced = false;
    bool branched = false;
    bool committed = false;
    bool has_pick = false;
    int32_t argmax_tok = -1;
    uint32_t top1_logit_bits = 0;
    std::vector<LayerDigest> layers;
};

struct FirstDivergenceReport {
    Verdict verdict = Verdict::Inconclusive;  // Fail-closed default.
    bool found = false;                       // True iff verdict == Verdict::Divergence.
    DivergenceKind kind = DivergenceKind::None;
    int64_t run_seq = -1;
    int64_t logical_pos = -1;
    uint64_t prefix_hash = 0;
    int32_t layer = -1;
    bool is_gdn = false;
    int32_t linear_win_n = 0;
    int32_t tree_win_n = 0;
    int32_t linear_row = -1;
    int32_t tree_row = -1;
    bool tree_branched = false;
    bool main_path_pair = false;
    bool upstream_ffn_in_equal = false;
    int32_t route_id_mismatches = 0;
    int32_t linear_ids[kMaxRouteExperts]{};
    int32_t tree_ids[kMaxRouteExperts]{};
    int32_t n_used = 0;
    double delta_l2 = 0.0;
    double delta_sum = 0.0;
    double delta_abs_max = 0.0;
    int32_t linear_argmax = -1;
    int32_t tree_argmax = -1;
    uint32_t linear_top1_logit_bits = 0;
    uint32_t tree_top1_logit_bits = 0;
    int32_t comparable_positions = 0;
    int32_t exact_positions = 0;
    int32_t tree_branched_positions = 0;
    int32_t prefix_mismatched_positions = 0;
    int32_t missing_linear_positions = 0;
    int32_t missing_tree_positions = 0;
    int32_t unsynced_positions = 0;
    int32_t duplicate_conflicts = 0;
    int32_t unpaired_speculative_nodes = 0;
    std::string detail;
};

}  // namespace moe_turbo::speculation::divergence
