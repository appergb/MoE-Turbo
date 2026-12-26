#pragma once

#include "inference/kv/anticipation/config.hpp"
#include "inference/kv/anticipation/metrics.hpp"
#include "inference/kv/anticipation/ports.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace moe_turbo::kv::anticipation {

struct PredictionCandidate {
    BlockKey key;
    HintSource source = HintSource::temporal_evicted;
    std::uint32_t score = 0;
};

// Exponentially decaying feedback precision gate for a single speculative source.
// Strictly uses REAL consumption (ready_hit + late_join) vs retired predictions.
// Never treats `issued` as `hit`.
class PrecisionGate {
public:
    PrecisionGate() = default;
    PrecisionGate(std::uint32_t min_prec_bp, std::uint32_t target_prec_bp,
                  std::uint32_t warmup_retirements, std::uint32_t cooldown_waves,
                  std::size_t probe_blocks) noexcept
        : min_prec_bp_(min_prec_bp),
          target_prec_bp_(std::max(min_prec_bp, target_prec_bp)),
          warmup_retirements_(warmup_retirements),
          cooldown_waves_(std::max<std::uint32_t>(1u, cooldown_waves)),
          probe_blocks_(std::max<std::size_t>(1u, probe_blocks)) {}

    void record_outcome(bool consumed_hit) noexcept {
        ++total_retired_;
        ++ewma_total_;
        if (consumed_hit) ++ewma_hits_;
        // Bounded-window exponential decay (3/4 at 32 samples) responds rapidly to
        // workload phase shifts (prefill -> decode or random -> structured) while
        // preventing integer overflow.
        if (ewma_total_ >= 32u) {
            ewma_total_ = (ewma_total_ * 3u) / 4u;
            ewma_hits_ = (ewma_hits_ * 3u) / 4u;
            if (ewma_total_ == 0) ewma_total_ = 1;
            if (ewma_hits_ > ewma_total_) ewma_hits_ = ewma_total_;
        }
    }

    std::uint32_t precision_bp() const noexcept {
        if (ewma_total_ == 0) return 10000u;
        return static_cast<std::uint32_t>((ewma_hits_ * 10000ull) / ewma_total_);
    }

    bool throttled() const noexcept { return throttled_; }

    // Computes the allowed speculative block budget for the next wave.
    // Returns 0 while circuit-broken during cooldown; emits a tiny probe wave after cooldown.
    std::size_t allowed_budget(std::size_t max_budget, bool& out_throttled,
                               bool& out_probe) noexcept {
        out_throttled = false;
        out_probe = false;
        if (max_budget == 0) return 0;

        if (total_retired_ < warmup_retirements_) {
            throttled_ = false;
            return std::min(max_budget, std::max(probe_blocks_, max_budget / 2u));
        }

        const std::uint32_t prec = precision_bp();
        if (prec >= target_prec_bp_) {
            throttled_ = false;
            cooldown_remaining_ = 0;
            return max_budget;
        }
        if (prec >= min_prec_bp_) {
            throttled_ = false;
            cooldown_remaining_ = 0;
            const std::uint32_t span = target_prec_bp_ - min_prec_bp_;
            if (span == 0) return max_budget;
            const std::size_t floor_b = std::min(probe_blocks_, max_budget);
            const std::size_t scaled =
                floor_b + ((max_budget - floor_b) * (prec - min_prec_bp_)) / span;
            return std::clamp(scaled, floor_b, max_budget);
        }

        // Precision fell below min_prec_bp_: engage circuit breaker with periodic probe.
        throttled_ = true;
        if (cooldown_remaining_ > 0) {
            --cooldown_remaining_;
            out_throttled = true;
            return 0;
        }
        cooldown_remaining_ = cooldown_waves_;
        out_probe = true;
        return std::min(probe_blocks_, max_budget);
    }

    void reset() noexcept {
        total_retired_ = 0;
        ewma_hits_ = 0;
        ewma_total_ = 0;
        cooldown_remaining_ = 0;
        throttled_ = false;
    }

private:
    std::uint32_t min_prec_bp_ = 2500u;
    std::uint32_t target_prec_bp_ = 5000u;
    std::uint32_t warmup_retirements_ = 32u;
    std::uint32_t cooldown_waves_ = 8u;
    std::size_t probe_blocks_ = 8u;

    std::uint64_t total_retired_ = 0;
    std::uint64_t ewma_hits_ = 0;
    std::uint64_t ewma_total_ = 0;
    std::uint32_t cooldown_remaining_ = 0;
    bool throttled_ = false;
};

// Lightweight per-layer shadow model of GPU `hk_ent` (kWays-way set-associative LRU).
// Used solely to:
// 1) Skip NVMe speculative prefetches for blocks predicted to still be hot in VRAM.
// 2) Surface recurring blocks that were recently evicted from VRAM as high-value
//    inter-layer temporal anticipation candidates.
class ShadowVramDir {
public:
    ShadowVramDir(std::size_t slots = 2048, std::size_t ways = 32)
        : ways_(ways), sets_(ways > 0 ? slots / ways : 0) {
        if (sets_ > 0 && ways_ > 0) {
            entries_.assign(sets_ * ways_, Slot{});
        }
    }

    bool enabled() const noexcept { return sets_ > 0 && ways_ > 0; }

    bool likely_resident(std::int32_t block) const noexcept {
        if (!enabled() || block < 0) return false;
        const std::size_t base = set_index(block) * ways_;
        for (std::size_t w = 0; w < ways_; ++w) {
            if (entries_[base + w].age != 0 && entries_[base + w].block == block) return true;
        }
        return false;
    }

    // Touch/insert a block that was actually accessed by the layer.
    // Returns the evicted block id (>= 0) if a live entry was displaced, else -1.
    std::int32_t touch(std::int32_t block) noexcept {
        if (!enabled() || block < 0) return -1;
        const std::size_t base = set_index(block) * ways_;
        std::size_t victim = 0;
        std::uint64_t oldest_age = UINT64_MAX;
        for (std::size_t w = 0; w < ways_; ++w) {
            Slot& s = entries_[base + w];
            if (s.age != 0 && s.block == block) {
                s.age = ++clock_;
                return -1;
            }
            if (s.age < oldest_age) {
                oldest_age = s.age;
                victim = w;
            }
        }
        Slot& v = entries_[base + victim];
        const std::int32_t evicted = v.age != 0 ? v.block : -1;
        v.block = block;
        v.age = ++clock_;
        return evicted;
    }

    void invalidate_chunk(std::int32_t chunk, std::int32_t blocks_per_chunk) noexcept {
        if (!enabled() || blocks_per_chunk <= 0) return;
        const std::int32_t lo = chunk * blocks_per_chunk;
        const std::int32_t hi = lo + blocks_per_chunk;
        for (auto& s : entries_) {
            if (s.age != 0 && s.block >= lo && s.block < hi) s = Slot{};
        }
    }

    void invalidate_from_chunk(std::int32_t first_chunk, std::int32_t blocks_per_chunk) noexcept {
        if (!enabled() || blocks_per_chunk <= 0) return;
        const std::int32_t lo = first_chunk * blocks_per_chunk;
        for (auto& s : entries_) {
            if (s.age != 0 && s.block >= lo) s = Slot{};
        }
    }

    void reset() noexcept {
        std::fill(entries_.begin(), entries_.end(), Slot{});
        clock_ = 0;
    }

private:
    struct Slot {
        std::int32_t block = -1;
        std::uint64_t age = 0;
    };

    std::size_t set_index(std::int32_t block) const noexcept {
        // Mirrors hk_shared_set modulo sets_ (bijective for consecutive blocks).
        return static_cast<std::size_t>(block) % sets_;
    }

    std::size_t ways_ = 0;
    std::size_t sets_ = 0;
    std::uint64_t clock_ = 0;
    std::vector<Slot> entries_;
};

// Real-selection-driven inter-layer anticipator.
// Observes ONLY the model's genuine cold selections per layer (never alters selection)
// and predicts upcoming cold NVMe misses for `next_layer` during the 3-GDN + MoE gap:
//   1) `temporal_evicted`: blocks with recurring history in `next_layer` that were
//      evicted from `next_layer`'s shadow VRAM directory (or recurring across steps
//      when shadow VRAM filtering is disabled / epoch bumped).
//   2) `spatial_neighbor`: bounded continuation around `next_layer`'s active cold
//      clusters (preferring contiguous runs and verified strides).
// Both speculative sources are guarded by independent `PrecisionGate`s.
class SelectionPredictor {
public:
    static constexpr std::size_t kMaxHistoryPerLayer = 1024;
    static constexpr std::size_t kMaxRecentEvictedPerLayer = 256;
    static constexpr std::size_t kMaxLastWavePerLayer = 512;

    SelectionPredictor(std::int32_t layer_count, const AnticipationConfig& cfg)
        : config_(cfg),
          temporal_gate_(cfg.min_precision_bp, cfg.target_precision_bp, cfg.warmup_retirements,
                         cfg.cooldown_waves, cfg.probe_blocks),
          spatial_gate_(cfg.min_precision_bp, cfg.target_precision_bp, cfg.warmup_retirements,
                        cfg.cooldown_waves, cfg.probe_blocks) {
        layers_.reserve(static_cast<std::size_t>(std::max<std::int32_t>(0, layer_count)));
        for (std::int32_t i = 0; i < layer_count; ++i) {
            layers_.emplace_back(cfg.vram_cache_slots, cfg.vram_cache_ways);
        }
    }

    // Observe the model's REAL cold block demands for `layer` during one attention call.
    void observe_real_demands(std::int32_t layer, const std::vector<std::int32_t>& blocks) {
        if (layer < 0 || static_cast<std::size_t>(layer) >= layers_.size() || blocks.empty()) {
            return;
        }
        LayerState& st = layers_[static_cast<std::size_t>(layer)];
        const std::uint64_t step = ++st.step_counter;

        st.last_wave.clear();
        st.last_wave.reserve(std::min(blocks.size(), kMaxLastWavePerLayer));

        for (std::int32_t blk : blocks) {
            if (blk < 0) continue;
            if (st.last_wave.size() < kMaxLastWavePerLayer) st.last_wave.push_back(blk);

            // Update per-layer working-set frequency & recency.
            auto it = st.history.find(blk);
            if (it == st.history.end()) {
                if (st.history.size() >= kMaxHistoryPerLayer) evict_oldest_history(st);
                st.history.emplace(blk, HistoryEntry{step, 1u, false});
                st.history_order.push_back({blk, step});
            } else {
                it->second.last_step = step;
                if (it->second.hits < 65535u) ++it->second.hits;
                it->second.evicted_from_vram = false;
                st.history_order.push_back({blk, step});
            }

            // Update shadow VRAM directory and flag newly evicted blocks.
            if (st.shadow_vram.enabled()) {
                const std::int32_t evicted = st.shadow_vram.touch(blk);
                if (evicted >= 0) {
                    auto eit = st.history.find(evicted);
                    if (eit != st.history.end()) {
                        eit->second.evicted_from_vram = true;
                    }
                    st.recent_evicted.push_back(evicted);
                    if (st.recent_evicted.size() > kMaxRecentEvictedPerLayer) {
                        st.recent_evicted.pop_front();
                    }
                }
            }
        }
    }

    // Notify predictor that a speculative hint retired (consumed hit vs wasted/cancelled).
    void record_speculative_outcome(HintSource source, bool consumed_hit) noexcept {
        if (source == HintSource::temporal_evicted) {
            temporal_gate_.record_outcome(consumed_hit);
        } else if (source == HintSource::spatial_neighbor) {
            spatial_gate_.record_outcome(consumed_hit);
        }
    }

    // Generate ranked, deduplicated speculative candidates for `target_layer`,
    // already filtered against sealed status, shadow VRAM residency, and `skip_pred(BlockKey)`.
    template <class SkipPred>
    std::vector<PredictionCandidate> predict_for_layer(std::int32_t target_layer,
                                                       const ChunkStatePort& chunks,
                                                       SkipPred&& skip_pred,
                                                       AnticipationMetrics& metrics) {
        std::vector<PredictionCandidate> out;
        if (!config_.temporal_interlayer && config_.spatial_radius == 0) return out;
        if (config_.max_speculative_hints == 0) return out;
        if (target_layer < 0 || static_cast<std::size_t>(target_layer) >= layers_.size()) {
            return out;
        }

        const LayerState& st = layers_[static_cast<std::size_t>(target_layer)];
        if (st.history.empty() && st.last_wave.empty()) return out;

        const std::int32_t bpc = chunks.blocks_per_chunk();
        if (bpc <= 0) return out;

        std::unordered_set<std::int32_t> picked;
        picked.reserve(config_.max_speculative_hints * 2);

        auto eligible = [&](std::int32_t blk, HintSource src) -> bool {
            if (blk < 0 || picked.count(blk)) return false;
            const std::int32_t c = blk / bpc;
            if (c < 0 || c >= chunks.chunk_count() || !chunks.is_sealed(target_layer, c)) {
                return false;
            }
            if (st.shadow_vram.enabled() && st.shadow_vram.likely_resident(blk)) {
                ++metrics.source(src).suppressed_resident;
                return false;
            }
            if (skip_pred(BlockKey{target_layer, blk})) {
                ++metrics.source(src).suppressed_resident;
                return false;
            }
            return true;
        };

        // 1) Temporal-evicted candidates for `target_layer` (own real selection history).
        if (config_.temporal_interlayer) {
            const std::size_t temporal_cap = config_.max_speculative_hints;
            bool throttled = false;
            bool probe = false;
            const std::size_t budget = temporal_gate_.allowed_budget(temporal_cap, throttled, probe);
            if (throttled) {
                ++metrics.gate_throttles;
                ++metrics.source(HintSource::temporal_evicted).suppressed_gate;
            }
            if (probe) ++metrics.gate_probes;

            if (budget > 0) {
                std::vector<PredictionCandidate> temp;
                temp.reserve(st.history.size());

                // First prioritize blocks explicitly observed evicted from shadow VRAM,
                // weighted by recurrence (`hits`) and recency.
                for (auto it = st.recent_evicted.rbegin(); it != st.recent_evicted.rend(); ++it) {
                    const std::int32_t blk = *it;
                    auto hit = st.history.find(blk);
                    if (hit == st.history.end()) continue;
                    if (!eligible(blk, HintSource::temporal_evicted)) continue;
                    const std::uint64_t age =
                        st.step_counter >= hit->second.last_step ? (st.step_counter - hit->second.last_step) : 0;
                    const std::uint32_t recency = age < 32u ? static_cast<std::uint32_t>(32u - age) : 1u;
                    const std::uint32_t score = hit->second.hits * 64u + recency * 4u + 128u;
                    temp.push_back({BlockKey{target_layer, blk}, HintSource::temporal_evicted, score});
                    picked.insert(blk);
                }

                // Also consider recurring working-set blocks not currently in shadow VRAM
                // (e.g. after epoch bump or when shadow VRAM is disabled).
                for (const auto& kv : st.history) {
                    const std::int32_t blk = kv.first;
                    const HistoryEntry& he = kv.second;
                    if (he.hits < 2u && st.shadow_vram.enabled() && !he.evicted_from_vram) continue;
                    if (!eligible(blk, HintSource::temporal_evicted)) continue;
                    const std::uint64_t age =
                        st.step_counter >= he.last_step ? (st.step_counter - he.last_step) : 0;
                    if (age > 64u) continue;
                    const std::uint32_t recency = age < 64u ? static_cast<std::uint32_t>(64u - age) : 1u;
                    const std::uint32_t score = he.hits * 64u + recency * 2u;
                    temp.push_back({BlockKey{target_layer, blk}, HintSource::temporal_evicted, score});
                    picked.insert(blk);
                }

                std::sort(temp.begin(), temp.end(),
                          [](const PredictionCandidate& a, const PredictionCandidate& b) {
                              return a.score > b.score ||
                                     (a.score == b.score && a.key.block < b.key.block);
                          });
                const std::size_t take = std::min(budget, temp.size());
                for (std::size_t i = 0; i < take; ++i) out.push_back(temp[i]);
                // Allow unselected blocks to be reconsidered if needed by spatial.
                for (std::size_t i = take; i < temp.size(); ++i) picked.erase(temp[i].key.block);
            }
        }

        // 2) Spatial cluster continuation around `target_layer`'s latest real cold wave.
        const std::size_t remaining_budget =
            config_.max_speculative_hints > out.size() ? config_.max_speculative_hints - out.size() : 0;
        if (config_.spatial_radius > 0 && remaining_budget > 0 && !st.last_wave.empty()) {
            bool throttled = false;
            bool probe = false;
            const std::size_t budget =
                spatial_gate_.allowed_budget(remaining_budget, throttled, probe);
            if (throttled) {
                ++metrics.gate_throttles;
                ++metrics.source(HintSource::spatial_neighbor).suppressed_gate;
            }
            if (probe) ++metrics.gate_probes;

            if (budget > 0) {
                std::vector<std::int32_t> sorted_wave = st.last_wave;
                std::sort(sorted_wave.begin(), sorted_wave.end());
                sorted_wave.erase(std::unique(sorted_wave.begin(), sorted_wave.end()),
                                  sorted_wave.end());

                std::vector<PredictionCandidate> spat;
                spat.reserve(sorted_wave.size() * config_.spatial_radius);

                for (std::size_t i = 0; i < sorted_wave.size();) {
                    std::size_t j = i + 1;
                    const std::int32_t chunk = sorted_wave[i] / bpc;
                    while (j < sorted_wave.size() && sorted_wave[j] / bpc == chunk &&
                           sorted_wave[j] == sorted_wave[j - 1] + 1) {
                        ++j;
                    }
                    const std::uint32_t run_len = static_cast<std::uint32_t>(j - i);
                    const std::int32_t run_end = sorted_wave[j - 1];
                    const std::int32_t run_start = sorted_wave[i];
                    const std::int32_t chunk_lo = chunk * bpc;
                    const std::int32_t chunk_hi = chunk_lo + bpc;

                    // Forward continuation (run_end + 1 .. run_end + radius) weighted by run length.
                    for (std::size_t d = 1; d <= config_.spatial_radius; ++d) {
                        const std::int32_t cand = run_end + static_cast<std::int32_t>(d);
                        if (cand >= chunk_hi) break;
                        if (!eligible(cand, HintSource::spatial_neighbor)) continue;
                        const std::uint32_t score =
                            run_len * 32u + static_cast<std::uint32_t>((config_.spatial_radius + 1u - d) * 8u);
                        spat.push_back({BlockKey{target_layer, cand}, HintSource::spatial_neighbor, score});
                        picked.insert(cand);
                    }
                    // For multi-block clusters (run_len >= 2), also consider immediate predecessor.
                    if (run_len >= 2u && run_start > chunk_lo) {
                        const std::int32_t prev = run_start - 1;
                        if (eligible(prev, HintSource::spatial_neighbor)) {
                            const std::uint32_t score = run_len * 16u + 4u;
                            spat.push_back(
                                {BlockKey{target_layer, prev}, HintSource::spatial_neighbor, score});
                            picked.insert(prev);
                        }
                    }
                    i = j;
                }

                std::sort(spat.begin(), spat.end(),
                          [](const PredictionCandidate& a, const PredictionCandidate& b) {
                              return a.score > b.score ||
                                     (a.score == b.score && a.key.block < b.key.block);
                          });
                const std::size_t take = std::min(budget, spat.size());
                for (std::size_t i = 0; i < take; ++i) out.push_back(spat[i]);
            }
        }

        return out;
    }

    // Call when GPU hk_ent epoch is bumped (e.g. sequence reset or large rewind)
    // so shadow VRAM stops assuming old entries remain resident in VRAM.
    void on_vram_epoch_bump() noexcept {
        for (auto& st : layers_) {
            st.shadow_vram.reset();
            for (auto& kv : st.history) kv.second.evicted_from_vram = true;
        }
    }

    void invalidate_chunk(std::int32_t layer, std::int32_t chunk,
                          std::int32_t blocks_per_chunk) noexcept {
        if (layer < 0 || static_cast<std::size_t>(layer) >= layers_.size() || blocks_per_chunk <= 0) {
            return;
        }
        LayerState& st = layers_[static_cast<std::size_t>(layer)];
        const std::int32_t lo = chunk * blocks_per_chunk;
        const std::int32_t hi = lo + blocks_per_chunk;
        st.shadow_vram.invalidate_chunk(chunk, blocks_per_chunk);
        for (auto it = st.history.begin(); it != st.history.end();) {
            if (it->first >= lo && it->first < hi) it = st.history.erase(it);
            else ++it;
        }
        st.recent_evicted.erase(
            std::remove_if(st.recent_evicted.begin(), st.recent_evicted.end(),
                           [=](std::int32_t b) { return b >= lo && b < hi; }),
            st.recent_evicted.end());
        st.last_wave.erase(
            std::remove_if(st.last_wave.begin(), st.last_wave.end(),
                           [=](std::int32_t b) { return b >= lo && b < hi; }),
            st.last_wave.end());
    }

    void invalidate_from_chunk(std::int32_t first_chunk, std::int32_t blocks_per_chunk) noexcept {
        if (blocks_per_chunk <= 0) return;
        const std::int32_t lo = first_chunk * blocks_per_chunk;
        for (auto& st : layers_) {
            st.shadow_vram.invalidate_from_chunk(first_chunk, blocks_per_chunk);
            for (auto it = st.history.begin(); it != st.history.end();) {
                if (it->first >= lo) it = st.history.erase(it);
                else ++it;
            }
            st.recent_evicted.erase(
                std::remove_if(st.recent_evicted.begin(), st.recent_evicted.end(),
                               [=](std::int32_t b) { return b >= lo; }),
                st.recent_evicted.end());
            st.last_wave.erase(
                std::remove_if(st.last_wave.begin(), st.last_wave.end(),
                               [=](std::int32_t b) { return b >= lo; }),
                st.last_wave.end());
        }
    }

    void reset() noexcept {
        for (auto& st : layers_) {
            st.shadow_vram.reset();
            st.history.clear();
            st.history_order.clear();
            st.recent_evicted.clear();
            st.last_wave.clear();
            st.step_counter = 0;
        }
        temporal_gate_.reset();
        spatial_gate_.reset();
    }

    std::uint32_t temporal_precision_bp() const noexcept { return temporal_gate_.precision_bp(); }
    std::uint32_t spatial_precision_bp() const noexcept { return spatial_gate_.precision_bp(); }
    bool temporal_throttled() const noexcept { return temporal_gate_.throttled(); }
    bool spatial_throttled() const noexcept { return spatial_gate_.throttled(); }

private:
    struct HistoryEntry {
        std::uint64_t last_step = 0;
        std::uint32_t hits = 0;
        bool evicted_from_vram = false;
    };

    struct LayerState {
        LayerState(std::size_t vram_slots, std::size_t vram_ways)
            : shadow_vram(vram_slots, vram_ways) {}

        ShadowVramDir shadow_vram;
        std::uint64_t step_counter = 0;
        std::unordered_map<std::int32_t, HistoryEntry> history;
        std::deque<std::pair<std::int32_t, std::uint64_t>> history_order;
        std::deque<std::int32_t> recent_evicted;
        std::vector<std::int32_t> last_wave;
    };

    static void evict_oldest_history(LayerState& st) noexcept {
        while (!st.history_order.empty()) {
            const auto oldest = st.history_order.front();
            st.history_order.pop_front();
            auto it = st.history.find(oldest.first);
            if (it != st.history.end() && it->second.last_step == oldest.second) {
                st.history.erase(it);
                return;
            }
        }
        if (!st.history.empty()) st.history.erase(st.history.begin());
    }

    AnticipationConfig config_;
    PrecisionGate temporal_gate_;
    PrecisionGate spatial_gate_;
    std::vector<LayerState> layers_;
};

}  // namespace moe_turbo::kv::anticipation
