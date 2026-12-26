#pragma once

#include "../domain/types.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace moe_turbo::runahead {

/// Allocation-free multi-row history & multi-candidate next-layer predictor.
///
/// Replaces single-miss ColdHistory (which inspected only bell->e[0] and predicted
/// at most 1 expert) with two complementary signals over the full multi-row bell batch:
///   1. Per-layer recency-weighted EWMA + consecutive-step streak over a compact
///      top-16 active cold pool (captures temporal locality across DFlash2 8-windows).
///   2. 2-way saturating cross-layer transitions (il -> il + 1) trained across the
///      dominant cold experts of consecutive layers (captures topic/token shifts).
///
/// Advisory only: no activations, token text, router logits, or residency mutations
/// ever enter this table. Fixed footprint (~110 KiB), zero dynamic allocation.
class MultiRowHistory {
public:
    static constexpr int kActivePool = 16;
    static constexpr int kTransWays = 2;
    static constexpr int kMaxDominant = 6;
    static constexpr int kTrainPairs = 4;

    MultiRowHistory() noexcept { reset(); }

    void reset() noexcept {
        for (int l = 0; l < kMaxLayers; ++l) {
            layer_epoch_[static_cast<std::size_t>(l)] = 0;
            ewma_[static_cast<std::size_t>(l)].fill(0);
            last_epoch_[static_cast<std::size_t>(l)].fill(0);
            streak_[static_cast<std::size_t>(l)].fill(0);
            active_pool_[static_cast<std::size_t>(l)].fill(-1);
            for (int e = 0; e < kMaxExperts; ++e) {
                trans_[static_cast<std::size_t>(l)][static_cast<std::size_t>(e)] = {};
            }
        }
        step_epoch_ = 1;
        prev_layer_ = -1;
        prev_step_ = 0;
        prev_dom_count_ = 0;
    }

    uint32_t step_epoch() const noexcept { return step_epoch_; }

    /// Observe all cold misses for `layer` in the current bell batch, update history,
    /// and rank up to `kMaxRanked` predicted cold candidates for `layer + 1`.
    /// Returns number of candidates written to `out` (sorted score DESC, expert ASC).
    int observe_and_rank(int layer, int n_layers, const int32_t* cold_ids, int n_cold,
                         uint8_t min_confidence, std::array<RankedCandidate, kMaxRanked>& out) noexcept {
        if (layer < 0 || layer >= kMaxLayers || n_layers <= 0 || !cold_ids || n_cold <= 0) {
            return 0;
        }
        if (prev_layer_ >= 0 && layer <= prev_layer_) {
            ++step_epoch_;
        }

        // Deduplicate cold expert IDs and tally multi-row multiplicity (O(n_cold), stack only).
        std::array<uint8_t, kMaxExperts> mult{};
        std::array<uint8_t, kMaxExperts> unique_ids{};
        int n_unique = 0;
        for (int i = 0; i < n_cold; ++i) {
            const int32_t id = cold_ids[i];
            if (id < 0 || id >= kMaxExperts) continue;
            const auto u = static_cast<std::size_t>(id);
            if (mult[u] == 0) unique_ids[static_cast<std::size_t>(n_unique++)] = static_cast<uint8_t>(id);
            if (mult[u] < 255u) ++mult[u];
        }
        if (n_unique == 0) return 0;

        // Extract top dominant cold experts of this layer (multiplicity DESC, expert ASC).
        std::array<Dom, kMaxDominant> cur_dom{};
        int cur_dom_count = 0;
        for (int i = 0; i < n_unique; ++i) {
            const uint8_t e = unique_ids[static_cast<std::size_t>(i)];
            const uint8_t m = mult[static_cast<std::size_t>(e)];
            int pos = cur_dom_count;
            while (pos > 0) {
                const Dom& prev = cur_dom[static_cast<std::size_t>(pos - 1)];
                if (m < prev.mult || (m == prev.mult && e > prev.expert)) break;
                if (pos < kMaxDominant) cur_dom[static_cast<std::size_t>(pos)] = prev;
                --pos;
            }
            if (pos < kMaxDominant) {
                cur_dom[static_cast<std::size_t>(pos)] = {e, m};
                if (cur_dom_count < kMaxDominant) ++cur_dom_count;
            }
        }

        // 1. Train cross-layer transitions when immediately following prev_layer == layer - 1.
        if (prev_layer_ >= 0 && prev_layer_ + 1 == layer && prev_step_ == step_epoch_) {
            const int n_src = (std::min)(prev_dom_count_, kTrainPairs);
            const int n_dst = (std::min)(cur_dom_count, kTrainPairs);
            auto& layer_trans = trans_[static_cast<std::size_t>(prev_layer_)];
            for (int si = 0; si < n_src; ++si) {
                auto& slots = layer_trans[static_cast<std::size_t>(prev_dom_[static_cast<std::size_t>(si)].expert)];
                for (int di = 0; di < n_dst; ++di) {
                    const Dom& d = cur_dom[static_cast<std::size_t>(di)];
                    const uint8_t boost = d.mult >= 2 ? 2u : 1u;
                    train_transition(slots, d.expert, boost);
                }
            }
        }

        // 2. Update per-layer EWMA, recency epoch, streak, and top-16 active cold pool.
        const auto ul = static_cast<std::size_t>(layer);
        const uint16_t cur_ep = static_cast<uint16_t>(layer_epoch_[ul] + 1u);
        layer_epoch_[ul] = cur_ep;
        auto& l_ewma = ewma_[ul];
        auto& l_last = last_epoch_[ul];
        auto& l_streak = streak_[ul];
        auto& l_pool = active_pool_[ul];

        for (int i = 0; i < n_unique; ++i) {
            const uint8_t e = unique_ids[static_cast<std::size_t>(i)];
            const auto ue = static_cast<std::size_t>(e);
            const uint8_t m = mult[ue];
            const uint16_t prev_ep = l_last[ue];
            const uint16_t age = (prev_ep == 0) ? 15u : clamp_age(cur_ep, prev_ep);
            const uint16_t decayed = decay_q8(l_ewma[ue], age);
            const uint16_t extra = static_cast<uint16_t>((std::min<int>(m - 1, 7)) * 32);
            const uint16_t gain = static_cast<uint16_t>(64u + extra);
            const uint16_t updated = static_cast<uint16_t>((std::min<uint32_t>)(static_cast<uint32_t>(decayed) + gain, 4095u));

            l_ewma[ue] = updated;
            l_last[ue] = cur_ep;
            if (prev_ep != 0 && age == 1u) {
                if (l_streak[ue] < 15u) ++l_streak[ue];
            } else {
                l_streak[ue] = 1u;
            }
            refresh_pool(l_pool, l_ewma, l_last, cur_ep, e, updated);
        }

        prev_layer_ = layer;
        prev_step_ = step_epoch_;
        prev_dom_count_ = cur_dom_count;
        for (int i = 0; i < cur_dom_count; ++i) prev_dom_[static_cast<std::size_t>(i)] = cur_dom[static_cast<std::size_t>(i)];

        // 3. Rank multi-candidate predictions for layer + 1.
        const int next_layer = layer + 1;
        if (next_layer >= n_layers || next_layer >= kMaxLayers) return 0;

        return rank_next_layer(layer, next_layer, cur_dom, cur_dom_count, min_confidence, out);
    }

private:
    struct Dom {
        uint8_t expert = 0;
        uint8_t mult = 0;
    };

    struct TransSlot {
        uint8_t dst = 0;
        uint8_t conf = 0;
    };

    static constexpr std::array<uint16_t, 16> kDecayNum = {
        256, 192, 144, 108, 81, 61, 45, 34, 26, 19, 14, 11, 8, 6, 4, 3,
    };

    static constexpr uint16_t clamp_age(uint16_t cur_ep, uint16_t prev_ep) noexcept {
        const uint16_t diff = static_cast<uint16_t>(cur_ep - prev_ep);
        return diff > 15u ? 15u : diff;
    }

    static constexpr uint16_t decay_q8(uint16_t value, uint16_t age) noexcept {
        const std::size_t idx = age > 15u ? 15u : static_cast<std::size_t>(age);
        return static_cast<uint16_t>((static_cast<uint32_t>(value) * kDecayNum[idx]) >> 8);
    }

    static void train_transition(std::array<TransSlot, kTransWays>& slots, uint8_t dst, uint8_t boost) noexcept {
        for (int w = 0; w < kTransWays; ++w) {
            auto& s = slots[static_cast<std::size_t>(w)];
            if (s.conf > 0 && s.dst == dst) {
                const int next = static_cast<int>(s.conf) + static_cast<int>(boost);
                s.conf = static_cast<uint8_t>(next > 15 ? 15 : next);
                return;
            }
        }
        int weak = 0;
        for (int w = 0; w < kTransWays; ++w) {
            if (slots[static_cast<std::size_t>(w)].conf == 0) {
                slots[static_cast<std::size_t>(w)] = {dst, static_cast<uint8_t>(boost + 1u)};
                return;
            }
            if (slots[static_cast<std::size_t>(w)].conf < slots[static_cast<std::size_t>(weak)].conf) {
                weak = w;
            }
        }
        auto& victim = slots[static_cast<std::size_t>(weak)];
        if (victim.conf > 1u) {
            --victim.conf;
        } else {
            victim = {dst, 1u};
        }
    }

    static void refresh_pool(std::array<int16_t, kActivePool>& pool,
                             const std::array<uint16_t, kMaxExperts>& ewma,
                             const std::array<uint16_t, kMaxExperts>& last_ep,
                             uint16_t cur_ep, uint8_t expert, uint16_t score) noexcept {
        int empty_slot = -1;
        int min_slot = -1;
        uint16_t min_score = 0xFFFFu;
        for (int i = 0; i < kActivePool; ++i) {
            const int16_t cur = pool[static_cast<std::size_t>(i)];
            if (cur == static_cast<int16_t>(expert)) return;
            if (cur < 0) {
                if (empty_slot < 0) empty_slot = i;
                continue;
            }
            const auto uc = static_cast<std::size_t>(cur);
            const uint16_t age = last_ep[uc] == 0 ? 15u : clamp_age(cur_ep, last_ep[uc]);
            const uint16_t s = decay_q8(ewma[uc], age);
            if (s < min_score) {
                min_score = s;
                min_slot = i;
            }
        }
        if (empty_slot >= 0) {
            pool[static_cast<std::size_t>(empty_slot)] = static_cast<int16_t>(expert);
        } else if (min_slot >= 0 && score >= min_score) {
            pool[static_cast<std::size_t>(min_slot)] = static_cast<int16_t>(expert);
        }
    }

    int rank_next_layer(int cur_layer, int next_layer,
                        const std::array<Dom, kMaxDominant>& cur_dom, int cur_dom_count,
                        uint8_t min_confidence, std::array<RankedCandidate, kMaxRanked>& out) const noexcept {
        // Combine active_pool[next_layer] (<=16) and cross-layer votes (<=12) in stack scratch.
        constexpr int kScratchCap = kActivePool + kMaxDominant * kTransWays;
        std::array<uint8_t, kScratchCap> ids{};
        std::array<uint32_t, kScratchCap> scores{};
        std::array<uint8_t, kScratchCap> confs{};
        int count = 0;

        auto add_candidate = [&](uint8_t e, uint32_t add_score, uint8_t add_conf) noexcept {
            for (int i = 0; i < count; ++i) {
                if (ids[static_cast<std::size_t>(i)] == e) {
                    scores[static_cast<std::size_t>(i)] += add_score;
                    const int c = static_cast<int>(confs[static_cast<std::size_t>(i)]) + static_cast<int>(add_conf);
                    confs[static_cast<std::size_t>(i)] = static_cast<uint8_t>(c > 16 ? 16 : c);
                    return;
                }
            }
            if (count < kScratchCap) {
                ids[static_cast<std::size_t>(count)] = e;
                scores[static_cast<std::size_t>(count)] = add_score;
                confs[static_cast<std::size_t>(count)] = add_conf > 16 ? 16 : add_conf;
                ++count;
            }
        };

        // Signal 1: Next-layer temporal EWMA + recency + streak.
        const auto un = static_cast<std::size_t>(next_layer);
        const uint16_t next_ep = layer_epoch_[un];
        if (next_ep > 0) {
            const auto& n_pool = active_pool_[un];
            const auto& n_ewma = ewma_[un];
            const auto& n_last = last_epoch_[un];
            const auto& n_streak = streak_[un];
            for (int i = 0; i < kActivePool; ++i) {
                const int16_t raw_e = n_pool[static_cast<std::size_t>(i)];
                if (raw_e < 0 || raw_e >= kMaxExperts) continue;
                const auto ue = static_cast<std::size_t>(raw_e);
                const uint16_t prev_ep = n_last[ue];
                if (prev_ep == 0) continue;
                const uint16_t age = clamp_age(next_ep, prev_ep);
                const uint16_t dec = decay_q8(n_ewma[ue], age);
                if (dec < 24u) continue;
                const uint32_t streak_bonus = (age <= 1u) ? (static_cast<uint32_t>(n_streak[ue]) * 24u) : 0u;
                const uint32_t recency_bonus = (age == 0u) ? 48u : (age == 1u ? 16u : 0u);
                uint8_t conf = 0;
                if (dec >= 96u) conf = 2;
                else if (dec >= 48u) conf = 1;
                if (age == 0u && n_streak[ue] >= 2u) ++conf;
                add_candidate(static_cast<uint8_t>(raw_e), static_cast<uint32_t>(dec) + streak_bonus + recency_bonus, conf);
            }
        }

        // Signal 2: Cross-layer transitions from current layer's dominant cold misses.
        const auto& c_trans = trans_[static_cast<std::size_t>(cur_layer)];
        for (int si = 0; si < cur_dom_count; ++si) {
            const Dom& src = cur_dom[static_cast<std::size_t>(si)];
            const uint32_t src_w = 16u + static_cast<uint32_t>((std::min<int>(src.mult, 4)) * 8);
            const auto& slots = c_trans[static_cast<std::size_t>(src.expert)];
            for (int w = 0; w < kTransWays; ++w) {
                const TransSlot& ts = slots[static_cast<std::size_t>(w)];
                if (ts.conf < 2u) continue;
                const uint32_t vote = static_cast<uint32_t>(ts.conf) * src_w;
                const uint8_t conf = ts.conf >= 4u ? 2u : 1u;
                add_candidate(ts.dst, vote, conf);
            }
        }

        // Filter by confidence and insertion-sort into deterministic top-kMaxRanked order.
        int n_out = 0;
        for (int i = 0; i < count; ++i) {
            if (confs[static_cast<std::size_t>(i)] < min_confidence) continue;
            const uint16_t clamped_score =
                scores[static_cast<std::size_t>(i)] > 65535u ? 65535u : static_cast<uint16_t>(scores[static_cast<std::size_t>(i)]);
            const RankedCandidate cand{ids[static_cast<std::size_t>(i)], clamped_score, confs[static_cast<std::size_t>(i)]};
            int pos = n_out;
            while (pos > 0) {
                const RankedCandidate& prev = out[static_cast<std::size_t>(pos - 1)];
                if (cand.score < prev.score || (cand.score == prev.score && cand.expert > prev.expert)) break;
                if (pos < kMaxRanked) out[static_cast<std::size_t>(pos)] = prev;
                --pos;
            }
            if (pos < kMaxRanked) {
                out[static_cast<std::size_t>(pos)] = cand;
                if (n_out < kMaxRanked) ++n_out;
            }
        }
        return n_out;
    }

    std::array<uint16_t, kMaxLayers> layer_epoch_{};
    std::array<std::array<uint16_t, kMaxExperts>, kMaxLayers> ewma_{};
    std::array<std::array<uint16_t, kMaxExperts>, kMaxLayers> last_epoch_{};
    std::array<std::array<uint8_t, kMaxExperts>, kMaxLayers> streak_{};
    std::array<std::array<int16_t, kActivePool>, kMaxLayers> active_pool_{};
    std::array<std::array<std::array<TransSlot, kTransWays>, kMaxExperts>, kMaxLayers> trans_{};

    uint32_t step_epoch_ = 1;
    int prev_layer_ = -1;
    uint32_t prev_step_ = 0;
    std::array<Dom, kMaxDominant> prev_dom_{};
    int prev_dom_count_ = 0;
};

}  // namespace moe_turbo::runahead
