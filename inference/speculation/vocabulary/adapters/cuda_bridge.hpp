#pragma once

#include "../domain/types.hpp"
#include "../hysteresis/state_machine.hpp"
#include "../planner/band_planner.hpp"

#include <cstdint>

namespace moe_turbo::speculation::vocabulary {

/// Shared __host__ __device__ mega-graph single-step evaluator.
/// Runs directly on GPU inside `exec_mega` using the real device anchor (`d_meta[16]`) and
/// logical position (`d_meta[17]`) written by `q4_mega_accept_df2`, with ZERO synchronous D2H
/// and bit-identical transitions to the host path.
MOE_TURBO_VOCAB_HD inline ScreenBandPlan evaluate_mega_step_device(
    HysteresisState& state_inout,
    std::int32_t anchor_tok,
    std::int32_t anchor_pos,
    const std::uint8_t* token_classes,
    std::int32_t vocab_size,
    const BandGeometry& geom,
    const DeviceHysteresisConfig& cfg,
    bool is_stochastic) noexcept {
    TokenClass cls = TokenClass::Unknown;
    if (token_classes != nullptr && anchor_tok >= 0 && anchor_tok < vocab_size) {
        const std::uint8_t raw = token_classes[anchor_tok];
        if (raw <= static_cast<std::uint8_t>(TokenClass::Unknown)) {
            cls = static_cast<TokenClass>(raw);
        }
    }
    const BandState next_band = advance_hysteresis_anchor(state_inout, cls, anchor_pos, is_stochastic, cfg);
    return resolve_screen_band_plan(next_band, geom);
}

}  // namespace moe_turbo::speculation::vocabulary
