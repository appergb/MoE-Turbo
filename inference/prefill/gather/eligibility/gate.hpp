#pragma once

// Fail-closed eligibility gate for the opt-in CUDA prefill MoE gather-add path.
//
// Rejects disabled/malformed configs, non-CUDA backends, invalid/empty shapes,
// null pointers, non-multiple-of-4 embedding widths, unaligned float4 buffers,
// and unsupported compute capabilities, guaranteeing clean fallback to stock
// moe_gather_add_vec4_kernel / moe_gather_add_kernel.

#include "../domain/ports.hpp"

#include <cstdint>

namespace moe_turbo::prefill::gather {

class GatherEligibilityGate final : public IGatherEligibilityGate {
public:
    EligibilityDecision evaluate(const Config& cfg, const LaunchRequest& req) const noexcept override {
        EligibilityDecision d{};
        if (cfg.malformed) {
            d.reason = FallbackReason::MalformedEnv;
            return d;
        }
        if (!cfg.enabled) {
            d.reason = FallbackReason::Disabled;
            return d;
        }
        if (!req.cuda_backend) {
            d.reason = FallbackReason::NonCudaBackend;
            return d;
        }
        if (req.n_embd <= 0 || req.n_tok <= 0 || req.n_rows <= 0) {
            d.reason = FallbackReason::EmptyWork;
            return d;
        }
        if (req.acc_rows <= 0) {
            d.reason = FallbackReason::InvalidAccRows;
            return d;
        }
        if (!req.dx || !req.tok_ids || !req.tok_off || !req.row_idx || !req.row_w || !req.acc) {
            d.reason = FallbackReason::NullPointer;
            return d;
        }
        if ((req.n_embd & 3) != 0) {
            d.reason = FallbackReason::UnalignedDim;
            return d;
        }
        const std::uintptr_t dx_addr = reinterpret_cast<std::uintptr_t>(req.dx);
        const std::uintptr_t acc_addr = reinterpret_cast<std::uintptr_t>(req.acc);
        if (((dx_addr | acc_addr) & 15u) != 0u) {
            d.reason = FallbackReason::UnalignedPointer;
            return d;
        }
        const int min_major = (cfg.cache == CachePolicy::kL2EvictFirst) ? 8 : 7;
        if (req.compute_major < min_major) {
            d.reason = FallbackReason::ComputeCapability;
            return d;
        }

        d.eligible = true;
        d.reason = FallbackReason::Eligible;
        d.n4 = req.n_embd >> 2;
        d.fast_512 = (d.n4 == kFastN4);
        d.variant = cfg.variant;
        d.cache = cfg.cache;
        d.order = cfg.order;
        return d;
    }
};

}  // namespace moe_turbo::prefill::gather
