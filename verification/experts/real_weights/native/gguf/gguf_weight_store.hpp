#pragma once

#include "domain/ports.hpp"

#include <memory>
#include <string>
#include <vector>

namespace strata {
class GgufModel;
}

namespace moe_turbo::real_weights {

// Concrete IWeightStore adapter backed by read-only mmap via strata::GgufModel::open().
// Strictly validates multi-shard completeness, architecture metadata (when present),
// layer count, expert count, 2048x512 matrix shapes, allowed quant types (Q4_K/Q5_K/Q6_K),
// CPU dot-product compatibility, and exact per-expert byte bounds without faulting payloads.
class GgufWeightStore final : public IWeightStore {
public:
    GgufWeightStore(const std::string& any_shard_path, const ModelContract& contract);
    ~GgufWeightStore() override;

    GgufWeightStore(const GgufWeightStore&) = delete;
    GgufWeightStore& operator=(const GgufWeightStore&) = delete;

    const ModelInfo& info() const noexcept override { return info_; }
    const LayerWeightView& layer(int layer_idx) const override;

private:
    std::unique_ptr<strata::GgufModel> model_;
    ModelInfo info_;
    std::vector<LayerWeightView> layers_;
};

}  // namespace moe_turbo::real_weights
