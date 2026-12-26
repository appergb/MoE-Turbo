#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace moe_turbo {

enum class Pipeline { stock, tiles, forecast, demand, predict };

inline Pipeline pipeline(const char* value) noexcept {
    if (!value) return Pipeline::stock;
    if (!std::strcmp(value, "tiles")) return Pipeline::tiles;
    if (!std::strcmp(value, "forecast")) return Pipeline::forecast;
    if (!std::strcmp(value, "demand")) return Pipeline::demand;
    if (!std::strcmp(value, "predict")) return Pipeline::predict;
    return Pipeline::stock;
}

constexpr bool fixed_dma(Pipeline mode) noexcept {
    return mode == Pipeline::demand || mode == Pipeline::predict;
}

constexpr bool host_hints(Pipeline mode) noexcept {
    return mode == Pipeline::tiles || mode == Pipeline::forecast;
}

struct Selection {
    int expert = -1;
    int uses = 0;
    explicit operator bool() const noexcept { return expert >= 0; }
};

// Only the target router's actual cold jobs determine placement. A predicted
// arrival is never an input. Each row can contribute once to an expert.
template<class Eligible>
inline Selection most_reused(const int32_t* ids, int count, int min_uses, Eligible eligible) {
    std::array<uint16_t, 256> uses{};
    Selection best{};
    if (count < min_uses || count > 256 || min_uses < 1 || !ids) return best;
    for (int i = 0; i < count; ++i) {
        const int e = ids[i];
        if (static_cast<unsigned>(e) >= uses.size()) return {};
        const int times = ++uses[e];
        if (times < min_uses || times < best.uses ||
            (times == best.uses && e >= best.expert) || !eligible(i, e)) continue;
        best = {e, times};
    }
    return best;
}

// A prediction can nominate a copy, never a route. Stronger cross-row
// agreement wins; a recent same-layer observation breaks ties.
template<class Eligible>
inline int forecast_dma(const int32_t* top, const int* lengths, int rows, int stride,
                        int previous, Eligible eligible) {
    if (!top || !lengths || rows < 2 || rows > 16 || stride < 1 || stride > 16) return -1;
    std::array<uint8_t, 256> votes{};
    std::array<uint16_t, 256> scores{};
    int winner = -1, score = 0;
    for (int r = 0; r < rows; ++r) {
        if (lengths[r] < 0 || lengths[r] > stride) return -1;
        for (int k = 0; k < lengths[r]; ++k) {
            const int e = top[r * stride + k];
            if (static_cast<unsigned>(e) >= votes.size()) return -1;
            const int support = ++votes[e];
            scores[e] += static_cast<uint16_t>(stride - k);
            if (support < 2 || !eligible(e)) continue;
            const int weight = (support << 10) + 2 * scores[e] + int(e == previous);
            if (weight > score || (weight == score && e < winner)) {
                winner = e;
                score = weight;
            }
        }
    }
    return winner;
}

// Measured windows throttle speculative traffic only. Demand loads cannot
// be suppressed by the budget, congestion or a low hit rate.
class Window {
public:
    void observe(double elapsed_us) noexcept {
        if (!(elapsed_us > 0. && elapsed_us < 50000.)) return;
        average_us_ = average_us_ == 0. ? elapsed_us : (average_us_ * 7. + elapsed_us) / 8.;
    }
    bool permits(std::size_t bytes, double gb_per_s, bool busy) const noexcept {
        return !busy && bytes > 0 && gb_per_s > 0. && average_us_ > 0. &&
               static_cast<double>(bytes) <= 0.75 * average_us_ * gb_per_s * 1000.;
    }
private:
    double average_us_ = 0.;
};

// The host sees only cold Doorbell jobs. Retain a short same-layer history
// and one observed successor for each first miss. No activation or token text
// enters this table. The table is owned by one engine, reset with a new sequence.
class ColdHistory {
    struct Last {
        int16_t expert = -1;
        uint8_t confidence = 0;
        void train(int next) noexcept {
            if (next == expert) {
                if (confidence < 8) ++confidence;
            } else if (confidence > 1) {
                --confidence;
            } else {
                expert = static_cast<int16_t>(next);
                confidence = next >= 0 ? 1 : 0;
            }
        }
    };
    struct Layer {
        Last recent;
        std::array<Last, 256> successors;
    };
    std::array<Layer, 40> layers_{};
    int previous_layer_ = -1, previous_miss_ = -1;

public:
    int advance(int layer, int first_miss) noexcept {
        if (static_cast<unsigned>(layer) >= layers_.size() ||
            static_cast<unsigned>(first_miss) >= 256) {
            previous_layer_ = -1;
            return -1;
        }
        if (previous_layer_ >= 0 && previous_layer_ + 1 == layer)
            layers_[previous_layer_].successors[previous_miss_].train(first_miss);
        auto& now = layers_[layer];
        now.recent.train(first_miss);
        previous_layer_ = layer;
        previous_miss_ = first_miss;
        if (layer == 39) return -1;
        const auto& next = layers_[layer + 1].recent;
        const auto& cross = now.successors[first_miss];
        const auto& pick = cross.confidence >= next.confidence ? cross : next;
        return pick.confidence >= 2 ? pick.expert : -1;
    }
};

} // namespace moe_turbo
