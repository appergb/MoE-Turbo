#pragma once

#include "../domain/ports.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace moe_turbo::speculation::vocabulary {

/// Shared __host__ __device__ ScreenBandPlan resolver used by both CPU and GPU mega-graph paths.
MOE_TURBO_VOCAB_HD inline ScreenBandPlan resolve_screen_band_plan(BandState band,
                                                                  const BandGeometry& geom) noexcept {
    ScreenBandPlan plan{};
    if (!geom.valid() || band != BandState::Narrow) {
        plan.primary_rows = geom.total_rows > 0 ? geom.total_rows : 0;
        plan.tail_tile_begin = 0;
        plan.tail_tile_end = 0;
        plan.flags = 0;
        return plan;
    }
    plan.primary_rows = geom.narrow_primary_rows;
    plan.tail_tile_begin = geom.tail_tile_begin;
    plan.tail_tile_end = geom.tail_tile_end;
    plan.flags = 1;
    return plan;
}

/// Concrete IBandPlanner computing verified disjoint narrow + control-tail scan geometry without
/// ever altering target vocabulary mapping, mask tokens, or curated `draft_vocab` row order.
class DefaultBandPlanner final : public IBandPlanner {
public:
    bool plan_geometry(const VocabularyConfig& cfg,
                       const VocabClassificationData& intrinsic,
                       std::int32_t head_rows,
                       const std::vector<std::int32_t>& draft_vocab,
                       BandGeometry& geom_out,
                       std::vector<std::uint8_t>& resolved_classes_out,
                       std::string& reason_out) const override {
        geom_out = BandGeometry{};
        resolved_classes_out.clear();
        reason_out.clear();

        if (!intrinsic.valid()) {
            reason_out = "intrinsic vocabulary classification data is invalid";
            return false;
        }
        if (head_rows <= 0 || head_rows > intrinsic.vocab_size) {
            reason_out = "head_rows out of verified vocabulary bounds";
            return false;
        }

        if (draft_vocab.empty()) {
            return plan_identity_full(cfg, intrinsic, head_rows, geom_out, resolved_classes_out, reason_out);
        }
        return plan_curated_subset(cfg, intrinsic, head_rows, draft_vocab, geom_out, resolved_classes_out, reason_out);
    }

    ScreenBandPlan resolve_plan(BandState band, const BandGeometry& geom) const noexcept override {
        return resolve_screen_band_plan(band, geom);
    }

    /// Conservative multi-slot batch union: uses Narrow iff EVERY active slot in the batch is Narrow.
    static BandState combine_batch_bands(const BandState* slot_bands, int n_items) noexcept {
        if (!slot_bands || n_items <= 0) return BandState::Wide;
        for (int i = 0; i < n_items; ++i) {
            if (slot_bands[i] != BandState::Narrow) return BandState::Wide;
        }
        return BandState::Narrow;
    }

private:
    static bool plan_identity_full(const VocabularyConfig& cfg,
                                   const VocabClassificationData& intrinsic,
                                   std::int32_t head_rows,
                                   BandGeometry& geom_out,
                                   std::vector<std::uint8_t>& resolved_classes_out,
                                   std::string& reason_out) {
        const std::int32_t narrow = cfg.narrow_rows;
        if (narrow < kMinNarrowRows || narrow >= head_rows) {
            reason_out = "active draft head rows (" + std::to_string(head_rows) +
                         ") is not larger than narrow shortlist (" + std::to_string(narrow) + ")";
            return false;
        }
        // Require a real wide fallback containing non-ASCII/CJK or meaningful extra rows (>= 15% savings).
        const std::int32_t narrow_primary_tiles = (narrow + kScreenTileRows - 1) / kScreenTileRows;
        const std::int32_t total_tiles = (head_rows + kScreenTileRows - 1) / kScreenTileRows;

        std::int32_t tail_begin = 0;
        std::int32_t tail_end = 0;
        if (cfg.include_control_tail) {
            std::int32_t min_ctrl = head_rows;
            std::int32_t max_ctrl = -1;
            for (std::int32_t id = narrow; id < head_rows; ++id) {
                if (intrinsic.token_classes[static_cast<std::size_t>(id)] ==
                    static_cast<std::uint8_t>(TokenClass::Control)) {
                    if (id < min_ctrl) min_ctrl = id;
                    if (id > max_ctrl) max_ctrl = id;
                }
            }
            if (max_ctrl >= min_ctrl) {
                const std::int32_t tb = (std::max)(narrow_primary_tiles, min_ctrl / kScreenTileRows);
                const std::int32_t te = (std::min)(total_tiles, (max_ctrl / kScreenTileRows) + 1);
                if (te > tb && (te - tb) <= kMaxControlTailTiles) {
                    tail_begin = tb;
                    tail_end = te;
                }
            }
        }

        const std::int32_t eff_narrow_tiles = narrow_primary_tiles + (tail_end - tail_begin);
        if (eff_narrow_tiles >= total_tiles) {
            reason_out = "narrow tile count is not smaller than full table";
            return false;
        }

        // Resolve NarrowAscii vs WideAscii across the full vocabulary.
        resolved_classes_out = intrinsic.token_classes;
        for (std::int32_t id = narrow; id < intrinsic.vocab_size; ++id) {
            auto& slot = resolved_classes_out[static_cast<std::size_t>(id)];
            if (slot == static_cast<std::uint8_t>(TokenClass::NarrowAscii)) {
                slot = static_cast<std::uint8_t>(TokenClass::WideAscii);
            }
        }

        geom_out.total_rows = head_rows;
        geom_out.narrow_primary_rows = narrow;
        geom_out.tail_tile_begin = tail_begin;
        geom_out.tail_tile_end = tail_end;
        geom_out.enabled = 1;
        geom_out.is_curated_subset = 0;
        return true;
    }

    static bool plan_curated_subset(const VocabularyConfig& cfg,
                                    const VocabClassificationData& intrinsic,
                                    std::int32_t head_rows,
                                    const std::vector<std::int32_t>& draft_vocab,
                                    BandGeometry& geom_out,
                                    std::vector<std::uint8_t>& resolved_classes_out,
                                    std::string& reason_out) {
        const std::int32_t n = static_cast<std::int32_t>(draft_vocab.size());
        if (n <= kMinNarrowRows) {
            reason_out = "curated draft_vocab too small for dynamic narrowing";
            return false;
        }
        // Validate IDs and uniqueness against verified vocabulary.
        std::vector<std::uint8_t> seen(static_cast<std::size_t>(intrinsic.vocab_size), 0u);
        for (std::int32_t id : draft_vocab) {
            if (id < 0 || id >= head_rows || id >= intrinsic.vocab_size || seen[static_cast<std::size_t>(id)]) {
                reason_out = "curated draft_vocab contains invalid or duplicate token ID";
                return false;
            }
            seen[static_cast<std::size_t>(id)] = 1u;
        }

        // Find the longest trailing non-ASCII/CJK suffix (e.g. draft_vocab.bin = EN base + CJK suffix).
        std::int32_t split = n;
        while (split > 0) {
            const std::int32_t id = draft_vocab[static_cast<std::size_t>(split - 1)];
            const auto cls = static_cast<TokenClass>(intrinsic.token_classes[static_cast<std::size_t>(id)]);
            if (cls == TokenClass::Cjk || cls == TokenClass::NonAsciiOther) {
                --split;
            } else {
                break;
            }
        }

        const std::int32_t suffix_len = n - split;
        if (split < kMinNarrowRows || split > cfg.narrow_rows || suffix_len < kMinNarrowRows) {
            reason_out = "curated draft_vocab has no verifiable narrow EN prefix + non-ASCII suffix";
            return false;
        }

        // Verify prefix covers >= 90% of all ASCII tokens present in the curated file.
        std::int32_t ascii_total = 0;
        std::int32_t ascii_prefix = 0;
        std::vector<std::uint8_t> in_narrow(static_cast<std::size_t>(intrinsic.vocab_size), 0u);
        for (std::int32_t r = 0; r < n; ++r) {
            const std::int32_t id = draft_vocab[static_cast<std::size_t>(r)];
            const auto cls = static_cast<TokenClass>(intrinsic.token_classes[static_cast<std::size_t>(id)]);
            if (r < split) in_narrow[static_cast<std::size_t>(id)] = 1u;
            if (cls == TokenClass::NarrowAscii) {
                ++ascii_total;
                if (r < split) ++ascii_prefix;
            }
        }
        if (ascii_total == 0 || ascii_prefix * 100LL < static_cast<std::int64_t>(ascii_total) * 90LL) {
            reason_out = "curated draft_vocab prefix ASCII coverage below 90%";
            return false;
        }

        resolved_classes_out = intrinsic.token_classes;
        for (std::int32_t id = 0; id < intrinsic.vocab_size; ++id) {
            auto& slot = resolved_classes_out[static_cast<std::size_t>(id)];
            if (slot == static_cast<std::uint8_t>(TokenClass::NarrowAscii) &&
                in_narrow[static_cast<std::size_t>(id)] == 0u) {
                slot = static_cast<std::uint8_t>(TokenClass::WideAscii);
            }
        }

        geom_out.total_rows = n;
        geom_out.narrow_primary_rows = split;
        geom_out.tail_tile_begin = 0;
        geom_out.tail_tile_end = 0;
        geom_out.enabled = 1;
        geom_out.is_curated_subset = 1;
        return true;
    }
};

}  // namespace moe_turbo::speculation::vocabulary
