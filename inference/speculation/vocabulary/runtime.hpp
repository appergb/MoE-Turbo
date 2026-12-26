#pragma once

#include "adapters/cuda_bridge.hpp"
#include "adapters/env_config.hpp"
#include "classification/table_classifier.hpp"
#include "domain/ports.hpp"
#include "domain/types.hpp"
#include "hysteresis/state_machine.hpp"
#include "planner/band_planner.hpp"
#include "sources/composite_loader.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace moe_turbo::speculation::vocabulary {

/// Single Composition Root for DFlash2 dynamic 2-bit shortlist vocabulary acceleration.
///
/// Wires concrete adapters (`CompositeVocabSourceLoader`, `TableTokenClassifier`,
/// `EnCjkHysteresisPolicy`, `DefaultBandPlanner`) behind pure domain ports (`domain/ports.hpp`).
///
/// Guarantees:
///   - Default OFF unless explicitly enabled via `MOE_TURBO_DRAFT_VOCAB`.
///   - Strict fail-closed fallback to full vocabulary when 2-bit screening is absent,
///     vocabulary metadata is missing/unverified, or geometry yields no safe narrowing.
///   - Zero heap allocations and zero locks on the per-round decode hot path (`observe_*`).
///   - Only alters candidate draft shortlist scan range; never touches target full-vocab
///     verification, sampling, routing, GDN, precision, vocabulary mapping, or mask tokens.
class VocabularyRuntime {
public:
    VocabularyRuntime() : VocabularyRuntime(read_env_vocabulary_config()) {}

    explicit VocabularyRuntime(VocabularyConfig cfg) : cfg_(std::move(cfg)) {
        dev_cfg_ = to_device_config(cfg_);
        reset_all_slots();
    }

    /// Initialize once during `DFlash2Drafter::bind_head()`.
    /// `model_vocab_size` is the full target/draft model vocabulary size (e.g. 248320 from config.json),
    /// while `head_rows` is the active row bound passed to `bind_head()` (may be <= model_vocab_size).
    /// Returns true iff dynamic narrow/wide hysteresis is verified and active.
    /// Returns false (fail-closed, zero side effects) whenever disabled or prerequisites are unmet.
    bool configure(bool has_2bit_screen,
                   std::int32_t model_vocab_size,
                   std::int32_t head_rows,
                   const std::vector<std::int32_t>& draft_vocab,
                   const std::string& draft_model_dir,
                   const IVocabSourceLoader* custom_loader = nullptr,
                   const IBandPlanner* custom_planner = nullptr) {
        deactivate("");
        if (!cfg_.active()) {
            fallback_reason_ = cfg_.valid ? "disabled (default off)" : "invalid MOE_TURBO_DRAFT_VOCAB (failed closed)";
            return false;
        }
        if (!has_2bit_screen) {
            fallback_reason_ = "2-bit draft head screen is not active (requires --draft-screen)";
            return false;
        }
        const std::int32_t expected_vocab = model_vocab_size > 0 ? model_vocab_size : head_rows;
        if (expected_vocab <= 0 || head_rows <= 0 || head_rows > expected_vocab) {
            fallback_reason_ = "invalid model_vocab_size or head_rows";
            return false;
        }

        const std::string src_path =
            CompositeVocabSourceLoader::resolve_candidate_path(cfg_.source_path, draft_model_dir);
        if (src_path.empty()) {
            fallback_reason_ = "no verified vocabulary source found (set MOE_TURBO_DRAFT_VOCAB_SOURCE)";
            return false;
        }

        const IVocabSourceLoader& loader = custom_loader ? *custom_loader : default_loader_;
        VocabClassificationData intrinsic;
        std::string lerr;
        if (!loader.load(src_path, expected_vocab, intrinsic, lerr)) {
            fallback_reason_ = "vocabulary verification failed: " + lerr;
            return false;
        }

        const IBandPlanner& planner = custom_planner ? *custom_planner : default_planner_;
        BandGeometry geom{};
        std::vector<std::uint8_t> resolved_classes;
        std::string perr;
        if (!planner.plan_geometry(cfg_, intrinsic, head_rows, draft_vocab, geom, resolved_classes, perr)) {
            fallback_reason_ = "band planner declined narrowing: " + perr;
            return false;
        }

        classifier_.reset(std::move(resolved_classes));
        geometry_ = geom;
        source_desc_ = intrinsic.source_description;
        cjk_tokens_ = intrinsic.cjk_count;
        control_tokens_ = intrinsic.control_count;
        active_ = true;
        fallback_reason_.clear();
        reset_all_slots();
        return true;
    }

    /// Directly configure from an already-loaded VocabClassificationData (primarily for deterministic tests
    /// and dependency-injected callers).
    bool configure_from_data(bool has_2bit_screen,
                             std::int32_t head_rows,
                             const std::vector<std::int32_t>& draft_vocab,
                             const VocabClassificationData& intrinsic,
                             const IBandPlanner* custom_planner = nullptr) {
        deactivate("");
        if (!cfg_.active()) {
            fallback_reason_ = cfg_.valid ? "disabled (default off)" : "invalid config (failed closed)";
            return false;
        }
        if (!has_2bit_screen || head_rows <= 0 || !intrinsic.valid()) {
            fallback_reason_ = "preconditions not met";
            return false;
        }
        const IBandPlanner& planner = custom_planner ? *custom_planner : default_planner_;
        BandGeometry geom{};
        std::vector<std::uint8_t> resolved_classes;
        std::string perr;
        if (!planner.plan_geometry(cfg_, intrinsic, head_rows, draft_vocab, geom, resolved_classes, perr)) {
            fallback_reason_ = "band planner declined narrowing: " + perr;
            return false;
        }
        classifier_.reset(std::move(resolved_classes));
        geometry_ = geom;
        source_desc_ = intrinsic.source_description;
        cjk_tokens_ = intrinsic.cjk_count;
        control_tokens_ = intrinsic.control_count;
        active_ = true;
        fallback_reason_.clear();
        reset_all_slots();
        return true;
    }

    void deactivate(const std::string& reason) {
        active_ = false;
        geometry_ = BandGeometry{};
        classifier_.clear();
        source_desc_.clear();
        cjk_tokens_ = 0;
        control_tokens_ = 0;
        fallback_reason_ = reason;
        reset_all_slots();
    }

    bool active() const noexcept { return active_; }
    const VocabularyConfig& config() const noexcept { return cfg_; }
    const DeviceHysteresisConfig& device_config() const noexcept { return dev_cfg_; }
    const BandGeometry& geometry() const noexcept { return geometry_; }
    const ITokenClassifier& classifier() const noexcept { return classifier_; }
    const std::uint8_t* device_class_source() const noexcept { return classifier_.raw_table(); }
    std::int32_t vocab_size() const noexcept { return classifier_.vocab_size(); }
    const std::string& fallback_reason() const noexcept { return fallback_reason_; }
    const std::string& source_description() const noexcept { return source_desc_; }

    void reset_slot(int slot) noexcept {
        if (slot < 0 || slot >= kMaxTrackedSlots) return;
        slots_[static_cast<std::size_t>(slot)] = HysteresisState{};
    }

    void copy_slot(int from_slot, int to_slot) noexcept {
        if (from_slot < 0 || from_slot >= kMaxTrackedSlots || to_slot < 0 || to_slot >= kMaxTrackedSlots) return;
        slots_[static_cast<std::size_t>(to_slot)] = slots_[static_cast<std::size_t>(from_slot)];
    }

    void reset_all_slots() noexcept {
        for (auto& st : slots_) st = HysteresisState{};
    }

    HysteresisState slot_state(int slot) const noexcept {
        if (slot < 0 || slot >= kMaxTrackedSlots) return HysteresisState{};
        return slots_[static_cast<std::size_t>(slot)];
    }

    void sync_slot_state(int slot, const HysteresisState& st) noexcept {
        if (slot < 0 || slot >= kMaxTrackedSlots) return;
        slots_[static_cast<std::size_t>(slot)] = st;
    }

    /// Hot-path solo round update: classifies `anchor`, advances hysteresis state for `slot`,
    /// and returns the 16-byte ScreenBandPlan to stage into mapped host memory before graph launch.
    ScreenBandPlan observe_anchor_and_plan(int slot,
                                           std::int32_t anchor,
                                           std::int32_t pos,
                                           bool is_stochastic) noexcept {
        if (!active_) {
            return resolve_screen_band_plan(BandState::Wide, geometry_);
        }
        const int s = clamp_slot(slot);
        const ITokenClassifier& clf = classifier_;
        const IHysteresisPolicy& pol = hysteresis_;
        const IBandPlanner& planner = default_planner_;
        const TokenClass cls = clf.classify(anchor);
        const BandState band = pol.on_anchor(slots_[static_cast<std::size_t>(s)], cls, pos, is_stochastic, dev_cfg_);
        return planner.resolve_plan(band, geometry_);
    }

    /// Hot-path speculative Block-2 chain plan: escalates immediately if `anchor_blk2` is non-ASCII/CJK/uncertain
    /// without double-decrementing cooldown on the speculative extension.
    ScreenBandPlan plan_chain_extension(int slot, std::int32_t anchor_blk2) noexcept {
        if (!active_) {
            return resolve_screen_band_plan(BandState::Wide, geometry_);
        }
        const int s = clamp_slot(slot);
        const TokenClass cls = classifier_.classify(anchor_blk2);
        hysteresis_.on_speculative_observe(slots_[static_cast<std::size_t>(s)], cls, dev_cfg_,
                                           EscalationReason::None);
        return default_planner_.resolve_plan(slots_[static_cast<std::size_t>(s)].current_band(), geometry_);
    }

    /// Hot-path post-sync draft observation (ZERO extra D2H because `drafts` is already in `h_out`).
    /// Pre-emptively escalates to Wide + 64-step cooldown if any drafted token is CJK/non-ASCII/partial-UTF8.
    void observe_completed_drafts(int slot, const std::int32_t* drafts, int count) noexcept {
        if (!active_ || !cfg_.observe_drafts || !drafts || count <= 0) return;
        const int s = clamp_slot(slot);
        for (int i = 0; i < count; ++i) {
            const TokenClass cls = classifier_.classify(drafts[i]);
            if (is_immediate_wide_class(cls)) {
                hysteresis_.on_speculative_observe(slots_[static_cast<std::size_t>(s)], cls, dev_cfg_,
                                                   EscalationReason::DraftTokenEscalation);
                return;
            }
        }
    }

    /// Hot-path concurrent batch (`draft_slots`) update: advances every active slot independently and
    /// returns the conservative batch union plan (Narrow iff EVERY active slot in the batch is Narrow).
    ScreenBandPlan observe_batch_and_plan(const int* slot_ids,
                                          const std::int32_t* anchors,
                                          const std::int32_t* positions,
                                          int n_items,
                                          bool is_stochastic) noexcept {
        if (!active_ || !slot_ids || !anchors || !positions || n_items <= 0) {
            return resolve_screen_band_plan(BandState::Wide, geometry_);
        }
        BandState per_item[kMaxTrackedSlots];
        const int lim = (std::min)(n_items, kMaxTrackedSlots);
        for (int i = 0; i < lim; ++i) {
            const int s = clamp_slot(slot_ids[i]);
            const TokenClass cls = classifier_.classify(anchors[i]);
            per_item[i] =
                hysteresis_.on_anchor(slots_[static_cast<std::size_t>(s)], cls, positions[i], is_stochastic, dev_cfg_);
        }
        const BandState combined = DefaultBandPlanner::combine_batch_bands(per_item, lim);
        return default_planner_.resolve_plan(combined, geometry_);
    }

    /// Always-safe Wide plan (for fail-closed fallbacks).
    ScreenBandPlan wide_plan() const noexcept {
        return resolve_screen_band_plan(BandState::Wide, geometry_);
    }

    RuntimeSnapshot snapshot() const {
        RuntimeSnapshot s{};
        s.active = active_;
        s.mode = cfg_.mode;
        s.geometry = geometry_;
        s.vocab_size = classifier_.vocab_size();
        s.cjk_tokens = cjk_tokens_;
        s.control_tokens = control_tokens_;
        s.source_description = source_desc_;
        s.fallback_reason = fallback_reason_;
        for (const auto& st : slots_) {
            s.total_narrow_rounds += st.narrow_rounds;
            s.total_wide_rounds += st.wide_rounds;
            s.total_escalations += st.escalations;
        }
        return s;
    }

private:
    static int clamp_slot(int slot) noexcept {
        return (slot >= 0 && slot < kMaxTrackedSlots) ? slot : 0;
    }

    VocabularyConfig cfg_{};
    DeviceHysteresisConfig dev_cfg_{};
    BandGeometry geometry_{};
    bool active_ = false;
    std::int32_t cjk_tokens_ = 0;
    std::int32_t control_tokens_ = 0;
    std::string source_desc_;
    std::string fallback_reason_;

    CompositeVocabSourceLoader default_loader_{};
    TableTokenClassifier classifier_{};
    EnCjkHysteresisPolicy hysteresis_{};
    DefaultBandPlanner default_planner_{};
    std::array<HysteresisState, kMaxTrackedSlots> slots_{};
};

}  // namespace moe_turbo::speculation::vocabulary
