#pragma once

#include "domain/ports.hpp"

#include <memory>
#include <string>
#include <vector>

namespace strata::poly {
struct CpuExpert;
class Workers;
}

namespace moe_turbo::real_weights {

// Concrete IBenchKernel adapter wrapping strata::poly::Workers and strata::poly::cpu_experts().
class CpuExpertKernel final : public IBenchKernel {
public:
    CpuExpertKernel(int threads, const std::string& pin_workers);
    ~CpuExpertKernel() override;

    CpuExpertKernel(const CpuExpertKernel&) = delete;
    CpuExpertKernel& operator=(const CpuExpertKernel&) = delete;

    int threads() const noexcept override;
    int pinned_count() const noexcept override { return pinned_count_; }
    ActiveFlags active_flags() const override;
    bool is_wave_eligible(const LayerWeightView& layer, int rows, int unique_experts, int n_embd,
                          int n_ff) const noexcept override;
    void execute(const KernelCall& call) override;
    uint64_t flush_caches(uint8_t* scratch, size_t bytes, uint64_t epoch) override;

private:
    std::unique_ptr<strata::poly::Workers> workers_;
    std::vector<strata::poly::CpuExpert> scratch_jobs_;
    int pinned_count_ = 0;
};

}  // namespace moe_turbo::real_weights
