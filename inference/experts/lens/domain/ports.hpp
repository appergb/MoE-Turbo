#pragma once

#include "types.hpp"
#include "../../runahead/domain/ports.hpp"

#include <concepts>
#include <cstdint>

namespace moe_turbo::lens {

/// Preemption callback type for SIMD/scalar scoring kernels (C-ABI-friendly so
/// separately compiled AVX2/AVX-VNNI units need zero template instantiation).
using PreemptCallbackFn = bool (*)(void* ctx) noexcept;

/// Activation quantization kernel signature: converts `rows` FP32 vectors of length
/// `n_blocks * 32` into block-32 symmetric int8 (`[-127, 127]`), unsigned abs (`[0, 127]`),
/// and FP32 block scales. Non-finite blocks zero cleanly.
using QuantizeKernelFn = void (*)(const float* x_f32, int rows, int n_blocks,
                                  int8_t* x_s8, uint8_t* x_abs, float* x_scale) noexcept;

/// Router Lens GEMV kernel signature: computes
///   `out_scores[r * n_expert + e] = dot_q8_32(W[e], x[r]) + (bias ? bias[e] : 0)`
/// for `r in [0, rows)`, `e in [0, n_expert)`.
/// Returns `true` if completed, `false` if aborted early by `preempt_fn`.
using ScoreKernelFn = bool (*)(const QuadBlock* quads, int n_expert, int n_blocks,
                               const int8_t* x_s8, const uint8_t* x_abs, const float* x_scale,
                               int rows, const float* bias, float* out_scores,
                               PreemptCallbackFn preempt_fn, void* preempt_ctx) noexcept;

/// Clean Architecture compute port injected at the Composition Root.
/// Decouples RouterLensRuntime from x86 ISA symbols so standalone C++20 offline
/// tests and ARM64 builds compile with zero x86 link dependencies, while Windows
/// x64 production builds inject AVX-VNNI or AVX2 kernels based on runtime CPU caps.
struct ScoreBackend {
    const char* name = "scalar";
    ScoreKernelFn score = nullptr;
    QuantizeKernelFn quantize = nullptr;

    bool valid() const noexcept { return score != nullptr && quantize != nullptr; }
};

/// Clean Architecture input port for querying immutable packed router weights.
template <class T>
concept RouterWeightSource = requires(const T& src, int layer) {
    { src.layer_view(layer) } noexcept -> std::same_as<LayerWeightView>;
    { src.has_layer(layer) } noexcept -> std::convertible_to<bool>;
};

// Re-export runahead's Clean Architecture ports for BackingResolver and PreemptSignal.
using moe_turbo::runahead::BackingResolver;
using moe_turbo::runahead::BackingView;
using moe_turbo::runahead::MappedRange;
using moe_turbo::runahead::Plan;
using moe_turbo::runahead::PreemptSignal;
using moe_turbo::runahead::RankedCandidate;

}  // namespace moe_turbo::lens
