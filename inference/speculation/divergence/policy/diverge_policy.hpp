#pragma once

#include "inference/speculation/divergence/domain/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace moe_turbo::speculation::divergence {

inline constexpr uint64_t kFnvOffset64 = 14695981039346656037ULL;
inline constexpr uint64_t kFnvPrime64 = 1099511628211ULL;

inline uint64_t fnv1a_u32(uint64_t h, uint32_t v) noexcept {
    h ^= (v & 0xffu);
    h *= kFnvPrime64;
    h ^= ((v >> 8) & 0xffu);
    h *= kFnvPrime64;
    h ^= ((v >> 16) & 0xffu);
    h *= kFnvPrime64;
    h ^= ((v >> 24) & 0xffu);
    h *= kFnvPrime64;
    return h;
}

inline uint64_t fnv1a_u16(uint64_t h, uint16_t v) noexcept {
    h ^= (v & 0xffu);
    h *= kFnvPrime64;
    h ^= ((v >> 8) & 0xffu);
    h *= kFnvPrime64;
    return h;
}

inline uint64_t splitmix64_mix(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t prefix_hash_step(uint64_t prev_hash, int64_t pos, int32_t token_id) noexcept {
    const uint64_t mixed_pos = splitmix64_mix(static_cast<uint64_t>(pos) ^ 0x517cc1b727220a95ULL);
    const uint64_t mixed_tok = splitmix64_mix(static_cast<uint64_t>(static_cast<uint32_t>(token_id)) ^ 0xa0761d6478bd642fULL);
    return splitmix64_mix(prev_hash ^ mixed_pos ^ (mixed_tok * 0x9e3779b185ebca87ULL));
}

// Parity fix 1: eliminate asymmetric conv_fma=tree between linear and tree GDN conv4 kernels.
inline bool resolve_conv_fma_tree_ordered(bool linear_ordered, bool tree_ordered, bool sym_override) noexcept {
    return sym_override ? linear_ordered : tree_ordered;
}

// Parity fix 2: unify Q8_0 narrow MMVQ vs 8-block MMA dispatch across 1 <= ncols <= 8.
inline bool resolve_q80_mma_narrow(Q80MmaMode mode, bool allow_narrow_q80, int ggml_type,
                                   int ncols, int n_in, int k_wide_q8k) noexcept {
    if (!allow_narrow_q80 || ggml_type != 8 || k_wide_q8k <= 0 || n_in <= 0 || (n_in % k_wide_q8k) != 0) {
        return false;
    }
    if (ncols < 1 || ncols > 8) return false;
    switch (mode) {
        case Q80MmaMode::Off: return ncols >= 4;
        case Q80MmaMode::Mma: return true;
        case Q80MmaMode::Native: return false;
    }
    return ncols >= 4;
}

inline bool should_capture_window(const DivergeConfig& cfg, int64_t pos0, int captured_rounds,
                                  int bound_seq, bool is_split, bool is_recording) noexcept {
    if (!cfg.capture_enabled()) return false;
    if (bound_seq != 0 || is_split || is_recording) return false;
    if (captured_rounds < 0 || captured_rounds >= cfg.max_rounds) return false;
    if (pos0 < cfg.pos_min || pos0 >= cfg.pos_max) return false;
    return true;
}

inline VecDigest hash_f32_vector(const float* data, uint32_t count) noexcept {
    VecDigest out{};
    out.count = count;
    if (!data || count == 0) return out;
    uint64_t h = kFnvOffset64;
    double sum = 0.0;
    double sq = 0.0;
    float abs_max = 0.0f;
    uint32_t nonfinite = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const float v = data[i];
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        h = fnv1a_u32(h, bits);
        if (i < 4) out.first4_bits[i] = bits;
        if (!std::isfinite(v)) {
            ++nonfinite;
        } else {
            const double dv = static_cast<double>(v);
            sum += dv;
            sq += dv * dv;
            const float av = std::fabs(v);
            if (av > abs_max) abs_max = av;
        }
    }
    out.fnv64 = h;
    out.sum = sum;
    out.l2 = std::sqrt(sq);
    out.abs_max = abs_max;
    out.nonfinite = nonfinite;
    return out;
}

inline KvKeyDigest hash_f16_kv_row(const uint16_t* data, uint32_t count) noexcept {
    KvKeyDigest out{};
    if (!data || count == 0) return out;
    uint64_t h = kFnvOffset64;
    for (uint32_t i = 0; i < count; ++i) {
        h = fnv1a_u16(h, data[i]);
        if (i < 4) out.first4_bits[i] = data[i];
    }
    out.count = count;
    out.fnv64 = h;
    out.valid = true;
    return out;
}

// Normalizes physical KV cell IDs (including remapped tree branch slots >= pos0) to logical positions
// so linear and tree QSA selections at identical (logical_pos, prefix_hash) are directly comparable.
inline QsaSelDigest hash_qsa_sel_logical(const int32_t* sel_ids, int32_t count, int64_t pos0,
                                         bool is_tree, int depth, const int8_t* anc_row) noexcept {
    QsaSelDigest out{};
    if (!sel_ids || count < 0) return out;
    int phys_to_depth[kMaxWindowNodes];
    for (int i = 0; i < kMaxWindowNodes; ++i) phys_to_depth[i] = -1;
    if (is_tree && anc_row && depth >= 0 && depth < kMaxWindowNodes) {
        for (int d = 0; d <= depth; ++d) {
            const int node = static_cast<int>(anc_row[d]);
            if (node >= 0 && node < kMaxWindowNodes) phys_to_depth[node] = d;
        }
    }
    uint64_t h = kFnvOffset64;
    int32_t min_c = INT32_MAX;
    int32_t max_c = INT32_MIN;
    int32_t invalid = 0;
    for (int32_t i = 0; i < count; ++i) {
        int64_t logical_c = static_cast<int64_t>(sel_ids[i]);
        if (is_tree && logical_c >= pos0) {
            const int64_t rel = logical_c - pos0;
            if (rel >= 0 && rel < kMaxWindowNodes && phys_to_depth[rel] >= 0) {
                logical_c = pos0 + static_cast<int64_t>(phys_to_depth[rel]);
            } else {
                logical_c = -2;
                ++invalid;
            }
        }
        const int32_t lc32 = static_cast<int32_t>(logical_c);
        h = fnv1a_u32(h, static_cast<uint32_t>(lc32));
        if (lc32 < min_c) min_c = lc32;
        if (lc32 > max_c) max_c = lc32;
    }
    out.count = count;
    out.logical_fnv64 = h;
    out.min_cell = count > 0 ? min_c : -1;
    out.max_cell = count > 0 ? max_c : -1;
    out.invalid_remap = invalid;
    out.valid = true;
    return out;
}

inline RouteSnapshot hash_route(const int32_t* ids, const float* wts, int32_t n_used) noexcept {
    RouteSnapshot out{};
    if (!ids || !wts || n_used <= 0) return out;
    const int32_t k = std::min(n_used, static_cast<int32_t>(kMaxRouteExperts));
    out.n_used = k;
    int32_t sorted[kMaxRouteExperts]{};
    uint64_t h_ids = kFnvOffset64;
    uint64_t h_wts = kFnvOffset64;
    for (int32_t i = 0; i < k; ++i) {
        out.ids[i] = ids[i];
        sorted[i] = ids[i];
        uint32_t wb = 0;
        std::memcpy(&wb, &wts[i], sizeof(wb));
        out.wts_bits[i] = wb;
        h_ids = fnv1a_u32(h_ids, static_cast<uint32_t>(ids[i]));
        h_wts = fnv1a_u32(h_wts, wb);
    }
    std::sort(sorted, sorted + k);
    uint64_t h_sorted = kFnvOffset64;
    for (int32_t i = 0; i < k; ++i) {
        h_sorted = fnv1a_u32(h_sorted, static_cast<uint32_t>(sorted[i]));
    }
    out.exact_ids_hash = h_ids;
    out.sorted_ids_hash = h_sorted;
    out.exact_wts_hash = h_wts;
    out.valid = true;
    return out;
}

// Tracks committed single-sequence token prefix hashes with exact rewind/truncation and discontinuity detection.
class PrefixHashTracker {
public:
    void reset() noexcept {
        after_pos_.clear();
        synced_ = true;
    }

    int64_t committed_len() const noexcept { return static_cast<int64_t>(after_pos_.size()); }
    bool synced() const noexcept { return synced_; }

    void commit_at(int64_t pos0, const int32_t* tokens, int n) {
        if (n <= 0 || !tokens || pos0 < 0) return;
        if (pos0 == 0) {
            after_pos_.clear();
            synced_ = true;
        } else if (pos0 < static_cast<int64_t>(after_pos_.size())) {
            after_pos_.resize(static_cast<size_t>(pos0));
        } else if (pos0 > static_cast<int64_t>(after_pos_.size())) {
            synced_ = false;
            return;
        }
        uint64_t cur = after_pos_.empty() ? kFnvOffset64 : after_pos_.back();
        after_pos_.reserve(after_pos_.size() + static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            cur = prefix_hash_step(cur, pos0 + i, tokens[i]);
            after_pos_.push_back(cur);
        }
    }

    std::pair<uint64_t, bool> hash_before(int64_t pos0) const noexcept {
        if (!synced_ || pos0 < 0 || pos0 > static_cast<int64_t>(after_pos_.size())) {
            return {0ULL, false};
        }
        if (pos0 == 0) return {kFnvOffset64, true};
        return {after_pos_[static_cast<size_t>(pos0 - 1)], true};
    }

    std::pair<uint64_t, bool> hash_window_node(int64_t pos0, const int32_t* win_tokens, int win_n,
                                               bool is_tree, int win_row, int depth,
                                               const int8_t* anc_row) const noexcept {
        if (!win_tokens || win_row < 0 || win_row >= win_n) return {0ULL, false};
        const auto [base_h, ok] = hash_before(pos0);
        if (!ok) return {0ULL, false};
        uint64_t h = base_h;
        if (!is_tree) {
            for (int d = 0; d <= win_row; ++d) {
                h = prefix_hash_step(h, pos0 + d, win_tokens[d]);
            }
            return {h, true};
        }
        if (!anc_row || depth < 0 || depth >= win_n || depth >= kMaxWindowNodes) return {0ULL, false};
        for (int d = 0; d <= depth; ++d) {
            const int node = static_cast<int>(anc_row[d]);
            if (node < 0 || node >= win_n) return {0ULL, false};
            h = prefix_hash_step(h, pos0 + d, win_tokens[node]);
        }
        return {h, true};
    }

private:
    std::vector<uint64_t> after_pos_;
    bool synced_ = true;
};

}  // namespace moe_turbo::speculation::divergence
