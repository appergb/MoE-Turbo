#pragma once

// Fail-closed eligibility and stage-cap policy for opt-in CUDA Prefill Hybrid Ring Streaming.
//
// Uploads must preserve the native grouping throughout a window. A change to
// the group boundaries changes the order of the weighted reductions.

#include "../domain/ports.hpp"
#include "../domain/types.hpp"

#include <cstddef>
#include <cstdint>

namespace moe_turbo::prefill::streaming {

inline constexpr std::size_t align_up_pow2(std::size_t n, std::size_t align) noexcept {
    return (n + align - 1u) & ~(align - 1u);
}

inline constexpr int resolve_ring_slots(const Config& cfg, int engine_ring_stage) noexcept {
    if (cfg.ring_slots >= kRingSlotsMin && cfg.ring_slots <= kRingSlotsMax) {
        return cfg.ring_slots;
    }
    if (engine_ring_stage >= kRingSlotsMin && engine_ring_stage <= kRingSlotsMax) {
        return engine_ring_stage;
    }
    return kRingSlotsDefault;
}

// Exact parity with strata::poly::cuda_agg_ring_slot_stride().
inline constexpr std::size_t compute_slot_stride(std::size_t stage_bytes, int k_slots) noexcept {
    if (k_slots < kRingSlotsMin || k_slots > kRingSlotsMax) return 0;
    return (stage_bytes / static_cast<std::size_t>(k_slots)) & ~(kSlotAlignBytes - 1u);
}

inline constexpr const char* partition_bypass(const Config& cfg, bool native_ring,
                                               int slots, int cap_mib, std::size_t stage_bytes,
                                               std::size_t stride) noexcept {
    if (!native_ring) return "whole_layer";
    if (resolve_ring_slots(cfg, slots) != slots) return "slots";
    if (!stride || compute_slot_stride(stage_bytes, slots) != stride) return "stride";
    if (cfg.cap_stage && cfg.stage_cap_mib != 0) {
        const int limit = cfg.stage_cap_mib > 0 ? cfg.stage_cap_mib :
                          cap_mib > 0 ? cap_mib : kStageCapAutoMib;
        if (stage_bytes > (static_cast<std::size_t>(limit) << 20)) return "cap";
    }
    return nullptr;
}

// Exact parity with strata::poly::cuda_agg_ring_per_slot().
inline constexpr int compute_per_slot(std::size_t slot_stride, std::size_t gu_step, std::size_t d_bytes,
                                      std::size_t tail_bytes = kTailAlignBytes) noexcept {
    constexpr std::size_t kMaxSz = ~std::size_t(0);
    if (gu_step == 0 || d_bytes == 0 || gu_step > kMaxSz - d_bytes) return 0;
    const std::size_t expert_bytes = gu_step + d_bytes;
    if (tail_bytes > kMaxSz - kSlotAlignBytes) return 0;
    const std::size_t overhead = tail_bytes + kSlotAlignBytes;
    if (slot_stride <= overhead) return 0;
    const std::size_t fit = (slot_stride - overhead) / expert_bytes;
    return fit > static_cast<std::size_t>(0x7fffffff) ? 0x7fffffff : static_cast<int>(fit);
}

// Exact parity with strata::poly::cuda_agg_capped_stage_bytes().
inline constexpr std::size_t compute_capped_stage_bytes(std::size_t wide, std::size_t narrow,
                                                        std::size_t cap_bytes, int k_slots,
                                                        std::size_t max_exp_bytes,
                                                        std::size_t tail_bytes) noexcept {
    if (cap_bytes == 0 || wide <= narrow) return wide;
    std::size_t min_ring_bytes = 0;
    if (k_slots >= kRingSlotsMin && max_exp_bytes > 0) {
        constexpr std::size_t kMaxSz = ~std::size_t(0);
        const std::size_t pad_overhead =
            (tail_bytes <= kMaxSz - kSlotAlignBytes) ? (tail_bytes + kSlotAlignBytes) : kMaxSz;
        if (pad_overhead > kMaxSz - (kSlotAlignBytes - 1u) ||
            max_exp_bytes > kMaxSz - pad_overhead - (kSlotAlignBytes - 1u)) {
            return wide;
        }
        const std::size_t min_slot_stride = align_up_pow2(max_exp_bytes + pad_overhead, kSlotAlignBytes);
        const std::size_t k = static_cast<std::size_t>(k_slots);
        if (min_slot_stride > kMaxSz / k) return wide;
        min_ring_bytes = k * min_slot_stride;
    }
    const std::size_t floor_bytes = narrow > min_ring_bytes ? narrow : min_ring_bytes;
    const std::size_t target = cap_bytes > floor_bytes ? cap_bytes : floor_bytes;
    return wide < target ? wide : target;
}

class StreamingEligibilityGate final : public IStreamingEligibilityGate {
public:
    StageCapResult resolve_stage_cap(const Config& cfg, const StageCapRequest& req) const noexcept override {
        StageCapResult res{};
        if (cfg.malformed) {
            res.reason = FallbackReason::MalformedEnv;
            return res;
        }
        if (!cfg.enabled || !cfg.cap_stage) {
            res.reason = FallbackReason::Disabled;
            return res;
        }
        if (!req.cuda_backend) {
            res.reason = FallbackReason::NonCudaBackend;
            return res;
        }
        if (!req.cuda_agg_plan_ok || !req.win_outer_or_single) {
            res.reason = FallbackReason::NotWinOuter;
            return res;
        }
        if (req.all_cached) {
            res.reason = FallbackReason::AllCached;
            return res;
        }
        if (req.full_mirror_active) {
            res.reason = FallbackReason::FullMirrorActive;
            return res;
        }
        if (!req.has_upload_stream) {
            res.reason = FallbackReason::MissingUploadStream;
            return res;
        }

        int cap_mib = 0;
        if (cfg.stage_cap_mib == 0) {
            res.reason = FallbackReason::Disabled;
            return res;
        } else if (cfg.stage_cap_mib > 0) {
            cap_mib = cfg.stage_cap_mib;
        } else if (req.engine_ring_cap_mib > 0) {
            cap_mib = req.engine_ring_cap_mib;
        } else {
            cap_mib = kStageCapAutoMib;
        }

        const int k_slots = resolve_ring_slots(cfg, req.engine_ring_stage);
        const std::size_t cap_bytes = static_cast<std::size_t>(cap_mib) << 20;
        const std::size_t target = compute_capped_stage_bytes(
            req.natural_wide_bytes, req.narrow_bytes, cap_bytes, k_slots, req.max_expert_bytes, req.tail_bytes);
        res.ring_slots = k_slots;
        res.target_stage_bytes = target;
        if (target > 0 && target < req.natural_wide_bytes) {
            res.applied = true;
            res.saved_bytes = req.natural_wide_bytes - target;
            res.reason = FallbackReason::Eligible;
        } else {
            res.applied = false;
            res.saved_bytes = 0;
            res.reason = FallbackReason::Eligible;
        }
        return res;
    }

    EligibilityDecision evaluate_window(const Config& cfg,
                                        const WindowEligibilityRequest& req) const noexcept override {
        EligibilityDecision dec{};
        if (cfg.malformed) {
            dec.reason = FallbackReason::MalformedEnv;
            return dec;
        }
        if (!cfg.enabled) {
            dec.reason = FallbackReason::Disabled;
            return dec;
        }
        if (!req.cuda_backend) {
            dec.reason = FallbackReason::NonCudaBackend;
            return dec;
        }
        if (!req.win_outer) {
            dec.reason = FallbackReason::NotWinOuter;
            return dec;
        }
        if (!req.win_is_agg) {
            dec.reason = FallbackReason::NotAggWindow;
            return dec;
        }
        if (req.all_cached) {
            dec.reason = FallbackReason::AllCached;
            return dec;
        }
        if (req.full_mirror_active) {
            dec.reason = FallbackReason::FullMirrorActive;
            return dec;
        }
        if (req.stage_decode_lent) {
            dec.reason = FallbackReason::StageDecodeLent;
            return dec;
        }
        if (!req.has_stage) {
            dec.reason = FallbackReason::MissingStageBuffer;
            return dec;
        }
        if (!req.has_upload_stream) {
            dec.reason = FallbackReason::MissingUploadStream;
            return dec;
        }
        if (!req.has_host_bounce) {
            dec.reason = FallbackReason::MissingHostBounce;
            return dec;
        }
        if (req.n_layers <= 0) {
            dec.reason = FallbackReason::InvalidLayerCount;
            return dec;
        }
        if ((req.stage_addr & (kSlotAlignBytes - 1u)) != 0u) {
            dec.reason = FallbackReason::StageMisaligned;
            return dec;
        }

        const int k_slots = resolve_ring_slots(cfg, req.engine_ring_stage);
        const std::size_t stride = compute_slot_stride(req.stage_bytes, k_slots);
        if (stride <= kSlotAlignBytes + kTailAlignBytes) {
            dec.reason = FallbackReason::StageTooSmall;
            return dec;
        }

        dec.eligible = true;
        dec.reason = FallbackReason::Eligible;
        dec.ring_slots = k_slots;
        dec.slot_stride = stride;
        return dec;
    }

    EligibilityDecision evaluate_layer(const Config& cfg, const LayerEligibilityRequest& req) const noexcept override {
        EligibilityDecision dec{};
        if (cfg.malformed) {
            dec.reason = FallbackReason::MalformedEnv;
            return dec;
        }
        if (!cfg.enabled) {
            dec.reason = FallbackReason::Disabled;
            return dec;
        }
        if (!req.is_moe || !req.has_mmq) {
            dec.reason = FallbackReason::NotMoeMmqLayer;
            return dec;
        }
        if (req.ring_slots < kRingSlotsMin || req.ring_slots > kRingSlotsMax || req.slot_stride == 0) {
            dec.reason = FallbackReason::StageTooSmall;
            return dec;
        }
        constexpr std::size_t kMaxSz = ~std::size_t(0);
        if (req.gu_step == 0 || req.d_bytes == 0 || req.gu_step > kMaxSz - req.d_bytes) {
            dec.reason = FallbackReason::BounceBufferTooSmall;
            return dec;
        }
        const std::size_t one_expert = req.gu_step + req.d_bytes;
        if (req.chunk_bytes < one_expert) {
            dec.reason = FallbackReason::BounceBufferTooSmall;
            return dec;
        }
        const int per_slot = compute_per_slot(req.slot_stride, req.gu_step, req.d_bytes, req.tail_bytes);
        if (per_slot < 1) {
            dec.reason = FallbackReason::StageTooSmall;
            return dec;
        }

        dec.eligible = true;
        dec.reason = FallbackReason::Eligible;
        dec.ring_slots = req.ring_slots;
        dec.slot_stride = req.slot_stride;
        dec.per_slot = per_slot;
        return dec;
    }
};

}  // namespace moe_turbo::prefill::streaming
