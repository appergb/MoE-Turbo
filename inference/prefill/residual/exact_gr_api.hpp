#pragma once

// Launch declarations for the exact GR prefill kernels implemented in
// exact_gr.cuh (compiled into qwen4.cu on CUDA builds).

#include "policy.hpp"

#include <cstddef>

namespace moe_turbo::prefill::residual {

// Exact counterpart of q4_gr_write_norm_quant's scalar CUDA path for
// WRITE_PREV=true, n_embd=2048, hc=4, xq==nullptr: one CTA per token owns all
// 4 streams, loading block_out once and preserving every stream's original
// summation order. Writes updated r and xn; returns false before launching if
// preconditions fail.
bool write_norm_grouped_2048(float* r, const float* block_out, const float* prev_inject, const float* w_norm,
                             float* xn, int rows, float eps, void* stream);

// Exact fused scalar norm + prefill_q8 q8_planes activation writer. Writes
// updated r, rs[t*hc+c] (inverse RMS) and the exact q8_act bytes that
// prefill_q8::quantize_f32 would produce from the baseline xn. Does not write
// xn. Returns false before launching if preconditions fail.
bool norm_q8act_2048(float* r, const float* block_out, const float* prev_inject, const float* w_norm, float* rs,
                     void* q8_act, int rows, float eps, void* stream);

// Exact fused SiLU(/split) + prefill_q8 q8_planes activation writer for
// hc_lr=256. split=false: src stride 256 (lo in-place in baseline), optional
// `lo` receives the baseline silued FP32 row, inject is unused. split=true:
// src stride 256+hc, inject receives src[256..256+hc) when non-null, optional
// `lo` receives silued row. Writes q8_act matching quantize_f32(lo, rows,256).
bool silu_q8act_256(const float* src, float* lo, float* inject, int hc, int rows, bool split, void* q8_act,
                    void* stream);

// Exact gate_mean with Q8_1 output for hc=4, n_embd=2048 using 128-bit
// loads/stores and shared-memory staging to keep the baseline scalar FP32
// arithmetic and Q8_1 lane/reduction layout.
bool gate_mean_vector_2048(const float* xn, const float* gate, float* mixed, void* mixed_xq, int rows, void* stream);

// Exact replacements for gate_mean when gr_xn_ was not stored: xn is
// recomputed per element as (r * inv) * w_norm, matching the norm's bits.
bool gate_mean_recompute_scalar_2048(const float* r, const float* rs, const float* w_norm, const float* gate,
                                     float* mixed, void* mixed_xq, int rows, void* stream);
bool gate_mean_recompute_vector_2048(const float* r, const float* rs, const float* w_norm, const float* gate,
                                     float* mixed, void* mixed_xq, int rows, void* stream);

}  // namespace moe_turbo::prefill::residual
