#pragma once

#include "../domain/ports.hpp"
#include "../domain/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace moe_turbo::lens {

/// Host-RAM packed Q8_32 router weight table populated ONCE during model load
/// (`Engine::load_moe`, pass 2 when `dense_ != nullptr`) before `upload()` drops
/// mmap file pages. Zero dynamic allocation occurs during decode/inference.
///
/// Memory footprint for Qwen3.5/Qwen3.6/Qwen4 (40 layers, 256 experts, 2048 dim):
///   40 * 64 quads * 64 blocks * 160 B = ~25.0 MiB host RAM (0 bytes VRAM).
/// When MOE_TURBO_ROUTER_LENS is OFF, this object is never constructed (0 bytes).
class RouterWeightTable {
public:
    RouterWeightTable() noexcept = default;

    void clear() noexcept {
        for (auto& slot : layers_) {
            slot.quads.clear();
            slot.bias.clear();
            slot.n_expert = 0;
            slot.n_embd = 0;
            slot.n_blocks = 0;
            slot.n_quads = 0;
            slot.loaded = false;
        }
        loaded_layers_ = 0;
        total_bytes_ = 0;
    }

    /// Quantize and pack one layer's router matrix `w_f32` of shape `[n_expert, n_embd]`
    /// (row-major: expert `e` occupies `[e * n_embd, (e + 1) * n_embd)`).
    /// Optional `bias_f32` has length `n_expert` (e.g., `exp_probs_b.bias`).
    /// Optional `in_scale_f32` has length `n_embd` (e.g., Gemma4 `ffn_gate_inp.scale`),
    /// folded at load time with zero runtime cost.
    /// Optional `global_scale` scales all weights uniformly (default 1.0f).
    ///
    /// Returns false without modifying existing state if shape or inputs are unsupported.
    bool ingest_f32_matrix(int layer, int n_expert, int n_embd,
                           const float* w_f32,
                           const float* bias_f32 = nullptr,
                           const float* in_scale_f32 = nullptr,
                           float global_scale = 1.0f) noexcept {
        if (!w_f32 || layer < 0 || layer >= kMaxLayers) return false;
        if (n_expert <= 0 || n_expert > kMaxExperts) return false;
        if (n_embd < kBlockSize || n_embd > kMaxEmbd || (n_embd % kBlockSize) != 0) return false;
        if (!std::isfinite(global_scale) || global_scale == 0.0f) return false;

        const int n_blocks = n_embd / kBlockSize;
        const int n_quads = (n_expert + kQuadSize - 1) / kQuadSize;
        const std::size_t quad_count = static_cast<std::size_t>(n_quads) * static_cast<std::size_t>(n_blocks);

        std::vector<QuadBlock> packed;
        std::vector<float> bias;
        try {
            packed.assign(quad_count, QuadBlock{});
            if (bias_f32) {
                bias.assign(static_cast<std::size_t>(n_quads * kQuadSize), 0.0f);
                for (int e = 0; e < n_expert; ++e) {
                    const float b = bias_f32[e];
                    bias[static_cast<std::size_t>(e)] = std::isfinite(b) ? b : 0.0f;
                }
            }
        } catch (...) {
            return false;
        }

        for (int e = 0; e < n_expert; ++e) {
            const int q = e / kQuadSize;
            const int lane = e % kQuadSize;
            const float* row = w_f32 + static_cast<std::size_t>(e) * static_cast<std::size_t>(n_embd);
            for (int b = 0; b < n_blocks; ++b) {
                const int k0 = b * kBlockSize;
                float vals[kBlockSize];
                float amax = 0.0f;
                bool finite_ok = true;
                for (int i = 0; i < kBlockSize; ++i) {
                    float v = row[k0 + i] * global_scale;
                    if (in_scale_f32) v *= in_scale_f32[k0 + i];
                    if (!std::isfinite(v)) {
                        finite_ok = false;
                        break;
                    }
                    vals[i] = v;
                    const float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
                QuadBlock& dst = packed[static_cast<std::size_t>(q) * static_cast<std::size_t>(n_blocks) +
                                        static_cast<std::size_t>(b)];
                if (!finite_ok || amax == 0.0f) {
                    dst.scale[lane] = 0.0f;
                    for (int i = 0; i < kBlockSize; ++i) dst.w[lane][i] = 0;
                    continue;
                }
                const float scale = amax / 127.0f;
                const float inv = 127.0f / amax;
                dst.scale[lane] = scale;
                for (int i = 0; i < kBlockSize; ++i) {
                    const float scaled = vals[i] * inv;
                    int qi = static_cast<int>(std::nearbyint(scaled));
                    if (qi > 127) qi = 127;
                    if (qi < -127) qi = -127;
                    dst.w[lane][i] = static_cast<int8_t>(qi);
                }
            }
        }

        LayerStorage& slot = layers_[static_cast<std::size_t>(layer)];
        if (slot.loaded) {
            total_bytes_ -= slot.quads.size() * sizeof(QuadBlock) + slot.bias.size() * sizeof(float);
        } else {
            ++loaded_layers_;
        }
        slot.quads = std::move(packed);
        slot.bias = std::move(bias);
        slot.n_expert = n_expert;
        slot.n_embd = n_embd;
        slot.n_blocks = n_blocks;
        slot.n_quads = n_quads;
        slot.loaded = true;
        total_bytes_ += slot.quads.size() * sizeof(QuadBlock) + slot.bias.size() * sizeof(float);
        return true;
    }

    /// Streaming row-by-row ingestion helper (avoids allocating a full FP32 `[n_expert, n_embd]`
    /// buffer when converting BF16/F16/quantized GGUF router tensors during `load_moe`).
    /// `row_loader(int expert_idx, float* dst_row)` fills `n_embd` floats for expert `expert_idx`.
    template <class RowLoader>
    bool ingest_rows(int layer, int n_expert, int n_embd, RowLoader&& row_loader,
                     const float* bias_f32 = nullptr,
                     const float* in_scale_f32 = nullptr,
                     float global_scale = 1.0f) noexcept {
        if (layer < 0 || layer >= kMaxLayers) return false;
        if (n_expert <= 0 || n_expert > kMaxExperts) return false;
        if (n_embd < kBlockSize || n_embd > kMaxEmbd || (n_embd % kBlockSize) != 0) return false;
        if (!std::isfinite(global_scale) || global_scale == 0.0f) return false;

        const int n_blocks = n_embd / kBlockSize;
        const int n_quads = (n_expert + kQuadSize - 1) / kQuadSize;
        const std::size_t quad_count = static_cast<std::size_t>(n_quads) * static_cast<std::size_t>(n_blocks);

        std::vector<QuadBlock> packed;
        std::vector<float> bias;
        std::vector<float> row_buf;
        try {
            packed.assign(quad_count, QuadBlock{});
            row_buf.assign(static_cast<std::size_t>(n_embd), 0.0f);
            if (bias_f32) {
                bias.assign(static_cast<std::size_t>(n_quads * kQuadSize), 0.0f);
                for (int e = 0; e < n_expert; ++e) {
                    const float b = bias_f32[e];
                    bias[static_cast<std::size_t>(e)] = std::isfinite(b) ? b : 0.0f;
                }
            }
        } catch (...) {
            return false;
        }

        for (int e = 0; e < n_expert; ++e) {
            if (!row_loader(e, row_buf.data())) return false;
            const int q = e / kQuadSize;
            const int lane = e % kQuadSize;
            for (int b = 0; b < n_blocks; ++b) {
                const int k0 = b * kBlockSize;
                float vals[kBlockSize];
                float amax = 0.0f;
                bool finite_ok = true;
                for (int i = 0; i < kBlockSize; ++i) {
                    float v = row_buf[static_cast<std::size_t>(k0 + i)] * global_scale;
                    if (in_scale_f32) v *= in_scale_f32[k0 + i];
                    if (!std::isfinite(v)) {
                        finite_ok = false;
                        break;
                    }
                    vals[i] = v;
                    const float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
                QuadBlock& dst = packed[static_cast<std::size_t>(q) * static_cast<std::size_t>(n_blocks) +
                                        static_cast<std::size_t>(b)];
                if (!finite_ok || amax == 0.0f) {
                    dst.scale[lane] = 0.0f;
                    for (int i = 0; i < kBlockSize; ++i) dst.w[lane][i] = 0;
                    continue;
                }
                const float scale = amax / 127.0f;
                const float inv = 127.0f / amax;
                dst.scale[lane] = scale;
                for (int i = 0; i < kBlockSize; ++i) {
                    const float scaled = vals[i] * inv;
                    int qi = static_cast<int>(std::nearbyint(scaled));
                    if (qi > 127) qi = 127;
                    if (qi < -127) qi = -127;
                    dst.w[lane][i] = static_cast<int8_t>(qi);
                }
            }
        }

        LayerStorage& slot = layers_[static_cast<std::size_t>(layer)];
        if (slot.loaded) {
            total_bytes_ -= slot.quads.size() * sizeof(QuadBlock) + slot.bias.size() * sizeof(float);
        } else {
            ++loaded_layers_;
        }
        slot.quads = std::move(packed);
        slot.bias = std::move(bias);
        slot.n_expert = n_expert;
        slot.n_embd = n_embd;
        slot.n_blocks = n_blocks;
        slot.n_quads = n_quads;
        slot.loaded = true;
        total_bytes_ += slot.quads.size() * sizeof(QuadBlock) + slot.bias.size() * sizeof(float);
        return true;
    }

    bool has_layer(int layer) const noexcept {
        return layer >= 0 && layer < kMaxLayers && layers_[static_cast<std::size_t>(layer)].loaded;
    }

    LayerWeightView layer_view(int layer) const noexcept {
        LayerWeightView v{};
        if (!has_layer(layer)) return v;
        const LayerStorage& s = layers_[static_cast<std::size_t>(layer)];
        v.quads = s.quads.data();
        v.bias = s.bias.empty() ? nullptr : s.bias.data();
        v.n_expert = s.n_expert;
        v.n_embd = s.n_embd;
        v.n_blocks = s.n_blocks;
        v.n_quads = s.n_quads;
        return v;
    }

    int loaded_layers() const noexcept { return loaded_layers_; }
    std::size_t total_bytes() const noexcept { return total_bytes_; }

private:
    struct LayerStorage {
        std::vector<QuadBlock> quads;
        std::vector<float> bias;
        int n_expert = 0;
        int n_embd = 0;
        int n_blocks = 0;
        int n_quads = 0;
        bool loaded = false;
    };

    std::array<LayerStorage, kMaxLayers> layers_{};
    int loaded_layers_ = 0;
    std::size_t total_bytes_ = 0;
};

static_assert(RouterWeightSource<RouterWeightTable>);

}  // namespace moe_turbo::lens
