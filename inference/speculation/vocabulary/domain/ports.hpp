#pragma once

#include "types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace moe_turbo::speculation::vocabulary {

/// Port: loads and validates intrinsic per-token classification data from a real model vocabulary artifact
/// (e.g. Qwen4 tiktoken.model + tokenizer_config.json, GGUF metadata, or verified .dvcls table).
/// Implementations must never synthesize hardcoded CJK token ID ranges.
class IVocabSourceLoader {
public:
    virtual ~IVocabSourceLoader() = default;

    /// Returns true if this loader recognizes the given path or file header.
    virtual bool supports(const std::string& path) const noexcept = 0;

    /// Loads and strictly validates vocabulary coverage against `expected_vocab_size`.
    /// Fails closed (returns false and sets `err`) on missing, truncated, corrupt, or mismatched inputs.
    virtual bool load(const std::string& path,
                      std::int32_t expected_vocab_size,
                      VocabClassificationData& out,
                      std::string& err) const = 0;
};

/// Port: O(1) runtime classifier mapping a token ID to its resolved TokenClass.
class ITokenClassifier {
public:
    virtual ~ITokenClassifier() = default;

    virtual TokenClass classify(std::int32_t token_id) const noexcept = 0;
    virtual std::int32_t vocab_size() const noexcept = 0;
    virtual const std::uint8_t* raw_table() const noexcept = 0;
    virtual bool valid() const noexcept = 0;
};

/// Port: pure EN/CJK dynamic hysteresis transition policy.
class IHysteresisPolicy {
public:
    virtual ~IHysteresisPolicy() = default;

    /// Advance `state` upon observing a target-verified anchor token at logical position `pos`.
    virtual BandState on_anchor(HysteresisState& state,
                                TokenClass cls,
                                std::int32_t pos,
                                bool is_stochastic,
                                const DeviceHysteresisConfig& cfg) const noexcept = 0;

    /// Escalate immediately on speculative/non-advancing token inspection (e.g. Block 2 anchor or completed drafts)
    /// without falsely decrementing cooldown or incrementing English confirmation streaks.
    virtual void on_speculative_observe(HysteresisState& state,
                                        TokenClass cls,
                                        const DeviceHysteresisConfig& cfg,
                                        EscalationReason reason_override) const noexcept = 0;
};

/// Port: computes verified narrow/wide scan geometry and resolves per-round ScreenBandPlan.
class IBandPlanner {
public:
    virtual ~IBandPlanner() = default;

    /// Compute verified BandGeometry and narrow-resolved per-token class table.
    /// `draft_vocab` is empty for full identity vocabulary (`0..head_rows-1`), or holds the exact
    /// curated token ID list passed to DFlash2Drafter::bind_head().
    virtual bool plan_geometry(const VocabularyConfig& cfg,
                               const VocabClassificationData& intrinsic,
                               std::int32_t head_rows,
                               const std::vector<std::int32_t>& draft_vocab,
                               BandGeometry& geom_out,
                               std::vector<std::uint8_t>& resolved_classes_out,
                               std::string& reason_out) const = 0;

    /// Convert a band decision into a 16-byte ScreenBandPlan consumed by draft_head_screen_topk_range.
    virtual ScreenBandPlan resolve_plan(BandState band, const BandGeometry& geom) const noexcept = 0;
};

}  // namespace moe_turbo::speculation::vocabulary
