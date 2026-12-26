#pragma once

#include "../domain/ports.hpp"

#include <cstdint>

namespace moe_turbo::speculation::vocabulary {

/// Returns true for any token class that requires immediate escalation to Wide (full vocabulary)
/// with full cooldown: CJK, any other non-ASCII script/symbol, incomplete UTF-8 byte fragment, or Unknown.
MOE_TURBO_VOCAB_HD inline bool is_immediate_wide_class(TokenClass cls) noexcept {
    return cls == TokenClass::Cjk || cls == TokenClass::NonAsciiOther ||
           cls == TokenClass::PartialUtf8 || cls == TokenClass::Unknown;
}

MOE_TURBO_VOCAB_HD inline EscalationReason escalation_reason_for_class(TokenClass cls) noexcept {
    switch (cls) {
    case TokenClass::Cjk: return EscalationReason::CjkToken;
    case TokenClass::NonAsciiOther: return EscalationReason::NonAsciiToken;
    case TokenClass::PartialUtf8: return EscalationReason::PartialUtf8Token;
    case TokenClass::Unknown: return EscalationReason::UnknownToken;
    case TokenClass::WideAscii: return EscalationReason::WideAsciiBurst;
    default: return EscalationReason::None;
    }
}

MOE_TURBO_VOCAB_HD inline void escalate_hysteresis_now(HysteresisState& st,
                                                       std::int32_t cooldown_cfg,
                                                       EscalationReason why) noexcept {
    if (st.current_band() == BandState::Narrow) {
        ++st.escalations;
    }
    st.band = static_cast<std::uint8_t>(BandState::Wide);
    st.cooldown_remaining = cooldown_cfg;
    st.ascii_confirm_streak = 0;
    st.wide_ascii_streak = 0;
    st.last_reason = static_cast<std::uint8_t>(why);
}

/// Pure, allocation-free, __host__ __device__ EN/CJK hysteresis transition function.
/// Guarantees identical state transitions between CPU (`draft_launch`) and GPU (`draft_launch_mega`).
///
/// Safety invariants:
///   1. Starts in Wide (Uncertain) after reset/rewind; never guesses Narrow before observing
///      `confirm_steps` consecutive verified NarrowAscii anchors.
///   2. Any Cjk / NonAsciiOther / PartialUtf8 / Unknown anchor IMMEDIATELY forces Wide and arms
///      the full `cooldown_steps` (default 64) countdown.
///   3. Isolated WideAscii tokens (e.g. rare >=64K English identifiers like "CUDA") do not thrash
///      mode; `wide_ascii_burst` (default 3) consecutive WideAscii anchors escalate to Wide + cooldown.
///   4. Verified Control tokens (e.g. `<think>`, `</think>`, `<tool_call>`) preserve confirmed state
///      and stay Wide while Uncertain.
///   5. Position rewind (`pos >= 0 && state.last_pos >= 0 && pos < state.last_pos`) resets to Wide/Uncertain.
///   6. Optional `greedy_only` guard forces Wide whenever `is_stochastic` is true without touching sampling.
MOE_TURBO_VOCAB_HD inline BandState advance_hysteresis_anchor(HysteresisState& st,
                                                              TokenClass cls,
                                                              std::int32_t pos,
                                                              bool is_stochastic,
                                                              const DeviceHysteresisConfig& cfg) noexcept {
    const std::int32_t cooldown_cfg = cfg.cooldown_steps > 0 ? cfg.cooldown_steps : kDefaultCooldownSteps;
    const std::int32_t confirm_cfg = cfg.confirm_steps > 0 ? cfg.confirm_steps : 1;

    // Detect silent conversation switch or prefix rewind when caller reuses a slot without reset().
    if (pos >= 0 && st.last_pos >= 0 && pos < st.last_pos) {
        st.band = static_cast<std::uint8_t>(BandState::Wide);
        st.cooldown_remaining = 0;
        st.ascii_confirm_streak = 0;
        st.wide_ascii_streak = 0;
        st.confirmed_once = 0;
        st.last_reason = static_cast<std::uint8_t>(EscalationReason::PositionRewind);
    }
    if (pos >= 0) {
        st.last_pos = pos;
    }

    if (is_immediate_wide_class(cls)) {
        escalate_hysteresis_now(st, cooldown_cfg, escalation_reason_for_class(cls));
    } else if (cls == TokenClass::WideAscii) {
        ++st.wide_ascii_streak;
        // Do not advance cooldown or English confirmation on out-of-shortlist ASCII tokens.
        if (cfg.wide_ascii_burst > 0 && st.wide_ascii_streak >= cfg.wide_ascii_burst) {
            escalate_hysteresis_now(st, cooldown_cfg, EscalationReason::WideAsciiBurst);
        }
    } else if (cls == TokenClass::NarrowAscii) {
        st.wide_ascii_streak = 0;
        if (st.current_band() == BandState::Wide) {
            if (st.cooldown_remaining > 0) {
                --st.cooldown_remaining;
            } else {
                ++st.ascii_confirm_streak;
                if (st.ascii_confirm_streak >= confirm_cfg) {
                    st.band = static_cast<std::uint8_t>(BandState::Narrow);
                    st.confirmed_once = 1;
                    st.last_reason = static_cast<std::uint8_t>(EscalationReason::None);
                }
            }
        }
    } else {
        // TokenClass::Control — neutral boundary token: preserves confirmed state, stays Wide if still Uncertain.
        st.wide_ascii_streak = 0;
        if (st.confirmed_once == 0) {
            st.band = static_cast<std::uint8_t>(BandState::Wide);
        }
    }

    // Optional greedy-only guard: never narrows during stochastic sampling when greedy_only=1.
    BandState effective = st.current_band();
    if (cfg.greedy_only != 0 && is_stochastic) {
        effective = BandState::Wide;
        st.last_reason = static_cast<std::uint8_t>(EscalationReason::StochasticGuard);
    }

    if (effective == BandState::Narrow) {
        ++st.narrow_rounds;
    } else {
        ++st.wide_rounds;
    }
    return effective;
}

/// Pure, non-advancing escalation helper for speculative inspection (e.g. completed draft block `h_out`
/// or Block-2 chain anchor): immediately arms Wide + cooldown on any non-ASCII/CJK/uncertain token,
/// without decrementing cooldown or advancing English confirmation streaks.
MOE_TURBO_VOCAB_HD inline void escalate_hysteresis_speculative(HysteresisState& st,
                                                               TokenClass cls,
                                                               const DeviceHysteresisConfig& cfg,
                                                               EscalationReason reason_override) noexcept {
    if (!is_immediate_wide_class(cls)) return;
    const std::int32_t cooldown_cfg = cfg.cooldown_steps > 0 ? cfg.cooldown_steps : kDefaultCooldownSteps;
    if (st.current_band() == BandState::Narrow) {
        ++st.escalations;
    }
    st.band = static_cast<std::uint8_t>(BandState::Wide);
    st.cooldown_remaining = cooldown_cfg;
    st.ascii_confirm_streak = 0;
    st.wide_ascii_streak = 0;
    st.last_reason = static_cast<std::uint8_t>(
        reason_override != EscalationReason::None ? reason_override : escalation_reason_for_class(cls));
}

/// Concrete IHysteresisPolicy adapter delegating to the shared __host__ __device__ state machine.
class EnCjkHysteresisPolicy final : public IHysteresisPolicy {
public:
    BandState on_anchor(HysteresisState& state,
                        TokenClass cls,
                        std::int32_t pos,
                        bool is_stochastic,
                        const DeviceHysteresisConfig& cfg) const noexcept override {
        return advance_hysteresis_anchor(state, cls, pos, is_stochastic, cfg);
    }

    void on_speculative_observe(HysteresisState& state,
                                TokenClass cls,
                                const DeviceHysteresisConfig& cfg,
                                EscalationReason reason_override) const noexcept override {
        escalate_hysteresis_speculative(state, cls, cfg, reason_override);
    }
};

}  // namespace moe_turbo::speculation::vocabulary
