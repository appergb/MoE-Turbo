#pragma once

// Fail-closed eligibility gate and WDDM-bounded stage-buffer cap policy for
// Exact-Order Async Sub-Batch Ring Staging.

#include "../domain/ports.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace moe_turbo::prefill::aggregate {

constexpr std::size_t align_up_256(std::size_t n) noexcept {
    constexpr std::size_t kMax = (std::numeric_limits<std::size_t>::max)();
    if (n > kMax - 255u) return kMax;
    return (n + 255u) & ~std::size_t(255u);
}

constexpr int resolve_ring_slots(const Config& cfg, int engine_ring_stage) noexcept {
    if (cfg.slots >= kMinRingSlots && cfg.slots <= kMaxRingSlots) return cfg.slots;
    if (engine_ring_stage >= kMinRingSlots && engine_ring_stage <= kMaxRingSlots) return engine_ring_stage;
    return kDefaultRingSlots;
}

constexpr int resolve_cap_mib(const Config& cfg, int engine_ring_cap_mib) noexcept {
    if (!cfg.cap_stage) return 0;
    if (cfg.cap_mib >= kMinCapMib && cfg.cap_mib <= kMaxCapMib) return cfg.cap_mib;
    if (engine_ring_cap_mib >= kMinCapMib && engine_ring_cap_mib <= kMaxCapMib) return engine_ring_cap_mib;
    return kDefaultCapMib;
}

constexpr std::size_t compute_slot_stride(std::size_t stage_bytes, int ring_slots) noexcept {
    if (ring_slots < kMinRingSlots || ring_slots > kMaxRingSlots) return 0;
    return (stage_bytes / static_cast<std::size_t>(ring_slots)) & ~std::size_t(255u);
}

constexpr int compute_per_slot(std::size_t slot_stride, std::size_t gu_step, std::size_t d_bytes,
                               std::size_t tail_bytes = kDefaultTailBytes) noexcept {
    const std::size_t exp_bytes = gu_step + d_bytes;
    if (exp_bytes == 0 || exp_bytes < gu_step) return 0;
    if (slot_stride <= tail_bytes + 256u) return 0;
    const std::size_t fit = (slot_stride - tail_bytes - 256u) / exp_bytes;
    return fit > static_cast<std::size_t>(0x7fffffff) ? 0x7fffffff : static_cast<int>(fit);
}

constexpr int compute_per_pin(std::size_t chunk_bytes, std::size_t gu_step, std::size_t d_bytes) noexcept {
    const std::size_t exp_bytes = gu_step + d_bytes;
    if (exp_bytes == 0 || exp_bytes < gu_step || chunk_bytes < exp_bytes) return 0;
    const std::size_t fit = chunk_bytes / exp_bytes;
    return fit > static_cast<std::size_t>(0x7fffffff) ? 0x7fffffff : static_cast<int>(fit);
}

constexpr int resolve_first_chunk_cap(const Config& cfg, int per_slot) noexcept {
    if (per_slot <= 0) return 0;
    if (cfg.first_experts > 0) {
        return cfg.first_experts < per_slot ? cfg.first_experts : per_slot;
    }
    const int half = per_slot / 2;
    return half >= 1 ? half : 1;
}

class EligibilityGate final : public IEligibilityGate {
public:
    StageCapResult resolve_stage_cap(const Config& cfg, const StageCapRequest& req) const noexcept override {
        StageCapResult out{};
        if (cfg.malformed) {
            out.reason = FallbackReason::MalformedEnv;
            return out;
        }
        if (!cfg.enabled) {
            out.reason = FallbackReason::Disabled;
            return out;
        }
        if (!req.cuda_backend) {
            out.reason = FallbackReason::UnsupportedBackend;
            return out;
        }
        if (req.all_cached) {
            out.reason = FallbackReason::AllCached;
            return out;
        }
        if (req.nonblocking_mirror_active) {
            out.reason = FallbackReason::NonblockingMirrorActive;
            return out;
        }
        if (!req.cuda_agg_plan_ok || !req.win_outer_or_single) {
            out.reason = FallbackReason::NotWindowOuter;
            return out;
        }
        if (!req.has_upload_stream) {
            out.reason = FallbackReason::MissingStageOrStream;
            return out;
        }
        const int slots = resolve_ring_slots(cfg, req.engine_ring_stage);
        if (slots < kMinRingSlots || slots > kMaxRingSlots) {
            out.reason = FallbackReason::InvalidRingSlots;
            return out;
        }
        const int cap_mib = resolve_cap_mib(cfg, req.engine_ring_cap_mib);
        if (cap_mib <= 0 || req.natural_wide_bytes <= req.narrow_bytes) {
            out.reason = FallbackReason::Eligible;
            out.ring_slots = slots;
            out.target_stage_bytes = req.natural_wide_bytes;
            return out;
        }

        constexpr std::size_t kMaxSz = (std::numeric_limits<std::size_t>::max)();
        std::size_t min_ring_bytes = 0;
        if (req.max_expert_bytes > 0) {
            const std::size_t pad_overhead = (req.tail_bytes <= kMaxSz - 256u) ? (req.tail_bytes + 256u) : kMaxSz;
            if (pad_overhead > kMaxSz - 255u || req.max_expert_bytes > kMaxSz - pad_overhead - 255u) {
                out.reason = FallbackReason::SlotTooSmall;
                return out;
            }
            const std::size_t min_slot_stride = align_up_256(req.max_expert_bytes + pad_overhead);
            const std::size_t k = static_cast<std::size_t>(slots);
            if (min_slot_stride > kMaxSz / k) {
                out.reason = FallbackReason::SlotTooSmall;
                return out;
            }
            min_ring_bytes = k * min_slot_stride;
        }

        const std::size_t cap_bytes = static_cast<std::size_t>(cap_mib) << 20;
        const std::size_t floor_bytes = req.narrow_bytes > min_ring_bytes ? req.narrow_bytes : min_ring_bytes;
        const std::size_t target = cap_bytes > floor_bytes ? cap_bytes : floor_bytes;
        const std::size_t capped = req.natural_wide_bytes < target ? req.natural_wide_bytes : target;

        out.applied = capped < req.natural_wide_bytes;
        out.reason = FallbackReason::Eligible;
        out.ring_slots = slots;
        out.target_stage_bytes = capped;
        out.saved_bytes = req.natural_wide_bytes > capped ? (req.natural_wide_bytes - capped) : 0u;
        return out;
    }

    EligibilityDecision evaluate_window(const Config& cfg,
                                        const WindowEligibilityRequest& req) const noexcept override {
        EligibilityDecision out{};
        if (cfg.malformed) {
            out.reason = FallbackReason::MalformedEnv;
            return out;
        }
        if (!cfg.enabled) {
            out.reason = FallbackReason::Disabled;
            return out;
        }
        if (!req.cuda_backend) {
            out.reason = FallbackReason::UnsupportedBackend;
            return out;
        }
        if (!req.win_outer) {
            out.reason = FallbackReason::NotWindowOuter;
            return out;
        }
        if (!req.win_is_agg) {
            out.reason = FallbackReason::WindowNotAggregated;
            return out;
        }
        if (req.all_cached) {
            out.reason = FallbackReason::AllCached;
            return out;
        }
        if (req.nonblocking_mirror_active) {
            out.reason = FallbackReason::NonblockingMirrorActive;
            return out;
        }
        if (!req.has_stage || !req.has_upload_stream || !req.has_host_pins) {
            out.reason = FallbackReason::MissingStageOrStream;
            return out;
        }
        const int slots = resolve_ring_slots(cfg, req.engine_ring_stage);
        if (slots < kMinRingSlots || slots > kMaxRingSlots) {
            out.reason = FallbackReason::InvalidRingSlots;
            return out;
        }
        const std::size_t stride = compute_slot_stride(req.stage_bytes, slots);
        if (stride == 0) {
            out.reason = FallbackReason::SlotTooSmall;
            return out;
        }
        if ((req.stage_addr & 15u) != 0 || (stride & 15u) != 0) {
            out.reason = FallbackReason::UnalignedStage;
            return out;
        }
        out.eligible = true;
        out.reason = FallbackReason::Eligible;
        out.ring_slots = slots;
        out.slot_stride = stride;
        return out;
    }

    EligibilityDecision evaluate_layer(const Config& cfg,
                                       const LayerEligibilityRequest& req) const noexcept override {
        EligibilityDecision out{};
        if (cfg.malformed) {
            out.reason = FallbackReason::MalformedEnv;
            return out;
        }
        if (!cfg.enabled) {
            out.reason = FallbackReason::Disabled;
            return out;
        }
        if (!req.is_moe || !req.has_mmq) {
            out.reason = FallbackReason::UnsupportedBackend;
            return out;
        }
        if (req.use_nvfp4_scatter) {
            out.reason = FallbackReason::Nvfp4ScatterActive;
            return out;
        }
        if (req.ring_slots < kMinRingSlots || req.ring_slots > kMaxRingSlots) {
            out.reason = FallbackReason::InvalidRingSlots;
            return out;
        }
        const int per_slot = compute_per_slot(req.slot_stride, req.gu_step, req.d_bytes, req.tail_bytes);
        if (per_slot < 1) {
            out.reason = FallbackReason::SlotTooSmall;
            return out;
        }
        const int per_pin = compute_per_pin(req.chunk_bytes, req.gu_step, req.d_bytes);
        if (per_pin < 1) {
            out.reason = FallbackReason::PinBufferTooSmall;
            return out;
        }
        out.eligible = true;
        out.reason = FallbackReason::Eligible;
        out.ring_slots = req.ring_slots;
        out.slot_stride = req.slot_stride;
        out.per_slot = per_slot;
        out.per_pin = per_pin;
        return out;
    }
};

}  // namespace moe_turbo::prefill::aggregate
