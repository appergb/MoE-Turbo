#pragma once

#include "../domain/ports.hpp"
#include "../domain/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace moe_turbo::lens {

enum class RankOutcome : uint8_t {
    candidates_ready = 0,
    all_hot = 1,
    low_confidence = 2,
};

/// Pure, allocation-free cold-expert candidate ranker for Router Lens.
///
/// Crucially scores ALL `n_expert` experts (both hot VRAM-resident and cold host-backed)
/// per token row so hot experts properly establish each row's Top-`n_used` competition
/// boundary and softmax denominator. Only genuinely COLD experts (`resolver.resolve().cold`)
/// that beat the cutoff and satisfy margin + multi-row consensus gates are emitted.
class ColdCandidateRanker {
public:
    template <BackingResolver Resolver>
    static RankOutcome rank(int target_layer, int rows, int n_expert, int n_used,
                            const float* scores, const Config& cfg,
                            const Resolver& resolver,
                            std::array<RankedCandidate, kMaxRanked>& out_ranked,
                            int& out_count,
                            std::array<CandidateDetail, kMaxRanked>* out_details = nullptr) noexcept {
        out_count = 0;
        if (!scores || rows <= 0 || rows > kMaxLensRows ||
            n_expert <= 0 || n_expert > kMaxExperts || n_used <= 0) {
            return RankOutcome::low_confidence;
        }

        const int clamped_used = (std::min)(n_used, (std::min)(n_expert, kMaxTopM));
        const int requested_top = (cfg.top_m > 0) ? static_cast<int>(cfg.top_m) : clamped_used;
        const int cutoff = (std::max)(1, (std::min)(requested_top, (std::min)(n_expert, kMaxTopM)));
        const int scan_k = (std::min)(n_expert, (std::max)(cutoff, clamped_used) + 1);

        struct TopEntry {
            float logit = 0.0f;
            int16_t expert = -1;
        };
        struct Agg {
            bool touched = false;
            uint8_t row_hits = 0;
            uint8_t best_rank = 255;
            float max_margin = -1e30f;
            float prob_mass = 0.0f;
            float score = 0.0f;
        };

        std::array<int8_t, kMaxExperts> cold_cache{};
        cold_cache.fill(-1);
        auto is_cold = [&](int e) noexcept -> bool {
            int8_t& c = cold_cache[static_cast<std::size_t>(e)];
            if (c < 0) {
                const BackingView v = resolver.resolve(target_layer, e);
                c = v.cold ? 1 : 0;
            }
            return c == 1;
        };

        std::array<Agg, kMaxExperts> agg{};
        std::array<uint16_t, kMaxExperts> touched_ids{};
        int n_touched = 0;
        bool any_cold_in_topk = false;

        for (int r = 0; r < rows; ++r) {
            const float* row_s = scores + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_expert);
            std::array<TopEntry, kMaxTopM + 1> top{};
            int m = 0;

            for (int e = 0; e < n_expert; ++e) {
                const float s = row_s[e];
                if (!std::isfinite(s)) continue;
                if (m == scan_k && s <= top[static_cast<std::size_t>(scan_k - 1)].logit) continue;
                int pos = (m < scan_k) ? m++ : (scan_k - 1);
                while (pos > 0) {
                    const TopEntry& prev = top[static_cast<std::size_t>(pos - 1)];
                    if (s < prev.logit || (s == prev.logit && e > prev.expert)) break;
                    top[static_cast<std::size_t>(pos)] = prev;
                    --pos;
                }
                top[static_cast<std::size_t>(pos)] = {s, static_cast<int16_t>(e)};
            }
            if (m == 0) continue;

            // Boundary logit is the best non-selected expert (rank == n_used) when available.
            const int boundary_idx = (m > clamped_used) ? clamped_used : (m - 1);
            const float boundary_logit = top[static_cast<std::size_t>(boundary_idx)].logit;

            // Local softmax over Top-m logits (numerically stable, allocation-free).
            const float max_logit = top[0].logit;
            std::array<float, kMaxTopM + 1> exps{};
            float sum_exp = 0.0f;
            for (int i = 0; i < m; ++i) {
                const float d = top[static_cast<std::size_t>(i)].logit - max_logit;
                const float ev = (d > -60.0f) ? std::exp(d) : 0.0f;
                exps[static_cast<std::size_t>(i)] = ev;
                sum_exp += ev;
            }
            const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

            const int lim = (std::min)(cutoff, m);
            for (int rk = 0; rk < lim; ++rk) {
                const int e = static_cast<int>(top[static_cast<std::size_t>(rk)].expert);
                if (e < 0 || e >= n_expert) continue;
                if (!is_cold(e)) continue;

                any_cold_in_topk = true;
                const float margin = top[static_cast<std::size_t>(rk)].logit - boundary_logit;
                const float prob = exps[static_cast<std::size_t>(rk)] * inv_sum;
                const float rank_bonus =
                    static_cast<float>(cutoff - rk) / static_cast<float>(cutoff);
                const float clamped_margin =
                    (margin > 0.0f) ? ((margin < 4.0f) ? margin : 4.0f) : 0.0f;

                Agg& a = agg[static_cast<std::size_t>(e)];
                if (!a.touched) {
                    a.touched = true;
                    touched_ids[static_cast<std::size_t>(n_touched++)] = static_cast<uint16_t>(e);
                }
                if (a.row_hits < 255u) ++a.row_hits;
                if (static_cast<uint8_t>(rk) < a.best_rank) a.best_rank = static_cast<uint8_t>(rk);
                if (margin > a.max_margin) a.max_margin = margin;
                a.prob_mass += prob;
                a.score += 1.0f + 0.5f * rank_bonus + prob + 0.1f * clamped_margin;
            }
        }

        if (!any_cold_in_topk) return RankOutcome::all_hot;

        const uint8_t req_rows = static_cast<uint8_t>((std::min<int>)(cfg.min_rows, rows));
        const float min_margin = cfg.min_margin();

        std::array<CandidateDetail, kMaxRanked> details{};
        int n_out = 0;

        for (int i = 0; i < n_touched; ++i) {
            const uint16_t e = touched_ids[static_cast<std::size_t>(i)];
            const Agg& a = agg[static_cast<std::size_t>(e)];
            if (a.row_hits < req_rows) continue;
            if (a.max_margin < min_margin) continue;

            const CandidateDetail cand{e, a.row_hits, a.best_rank, a.max_margin, a.prob_mass, a.score};
            int pos = n_out;
            while (pos > 0) {
                const CandidateDetail& prev = details[static_cast<std::size_t>(pos - 1)];
                const bool better =
                    (cand.score > prev.score) ||
                    (cand.score == prev.score && cand.row_hits > prev.row_hits) ||
                    (cand.score == prev.score && cand.row_hits == prev.row_hits &&
                     cand.max_margin > prev.max_margin) ||
                    (cand.score == prev.score && cand.row_hits == prev.row_hits &&
                     cand.max_margin == prev.max_margin && cand.expert < prev.expert);
                if (!better) break;
                if (pos < kMaxRanked) details[static_cast<std::size_t>(pos)] = prev;
                --pos;
            }
            if (pos < kMaxRanked) {
                details[static_cast<std::size_t>(pos)] = cand;
                if (n_out < kMaxRanked) ++n_out;
            }
        }

        if (n_out == 0) return RankOutcome::low_confidence;

        for (int i = 0; i < n_out; ++i) {
            const CandidateDetail& d = details[static_cast<std::size_t>(i)];
            const float scaled = d.score * 1024.0f;
            const uint16_t qscore =
                scaled >= 65535.0f ? 65535u : (scaled <= 1.0f ? 1u : static_cast<uint16_t>(scaled));
            int conf = static_cast<int>(d.row_hits) + (d.best_rank < 2 ? 2 : 1) +
                       (d.max_margin >= 0.5f ? 1 : 0);
            if (conf > 16) conf = 16;
            out_ranked[static_cast<std::size_t>(i)] =
                RankedCandidate{d.expert, qscore, static_cast<uint8_t>(conf)};
            if (out_details) (*out_details)[static_cast<std::size_t>(i)] = d;
        }
        out_count = n_out;
        return RankOutcome::candidates_ready;
    }
};

}  // namespace moe_turbo::lens
