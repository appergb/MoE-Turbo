#pragma once

// CUDA orchestration for the exact GR large-batch modes. Included by
// qwen4.cpp after qwen4.hpp / dense_tc.hpp / prefill_q8_gemm.hpp, so the
// inline Qwen4 methods below can access existing members and helpers without
// changing any public entry point.

#include "exact_gr_api.hpp"
#include "policy.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace strata::poly {

inline bool Qwen4::try_gr_residual_up_q8(const GrWeights& w, const float* lo_src, float* out_inj, int n, bool split,
                                         const void* lo_xq_buf, bool r_fused) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    namespace rsd = moe_turbo::prefill::residual;
    const int mode = rsd::mode_mask();
    if ((mode & rsd::kModeSiluQ8) == 0) return false;
    auto bypass = [&](rsd::Bypass why) {
        rsd::note_bypass(rsd::kModeSiluQ8, why);
        return false;
    };
    if (r_fused) return bypass(rsd::Bypass::UpNotFused);
    if (lo_xq_buf != nullptr) return bypass(rsd::Bypass::UpQuantActive);
    if (opt_.dump || recording_ || draft_graph_rec_ ||
        (in_step_ && cuda_step_r64_active() && n <= cuda_step_r64_cap()))
        return bypass(rsd::Bypass::RecordingOrStep);
    if (hc_fp8_active() || q4_gr_planes_mma_enabled() || q4_cuda_gr_prefill_opt_enabled() ||
        gr_norm_q8_fused_enabled())
        return bypass(rsd::Bypass::ExistingOptEnabled);
    if (n < rsd::kMinRows) return bypass(rsd::Bypass::RowsBelowMin);
    if (n > buf_rows_ || n_embd_ != rsd::kNormEmbed || hc_ != rsd::kHc || hc_lr_ != rsd::kHcLr ||
        hc_dim_ != rsd::kHcDim)
        return bypass(rsd::Bypass::Shape);
    if (!dense_tc_ || !blas_ || !lo_src || !w.up.p || !gr_gate_) return bypass(rsd::Bypass::PointerNull);
    if (out_inj != nullptr && out_inj == lo_src) return bypass(rsd::Bypass::Alignment);
    if (!rsd::is_q8_weight_type((int)w.up.type)) return bypass(rsd::Bypass::WeightType);
    if (w.up.n_in != hc_lr_ || w.up.n_out != hc_dim_) return bypass(rsd::Bypass::WeightShape);
    if (w.up.scale != 1.0f) return bypass(rsd::Bypass::WeightScale);
    if (mat_uses_q8_1(w.up, n)) return bypass(rsd::Bypass::UpQuantActive);
    if ((int)w.up.type == rsd::kQ8PlanesType && !rsd::aligned_to(w.up.p, 16))
        return bypass(rsd::Bypass::Alignment);
    if (!dense_tc_->supported((int)w.up.type, hc_lr_, hc_dim_, n))
        return bypass(rsd::Bypass::DenseTcUnsupported);

    const int max_planes = (int)w.up.type == rsd::kQ8PlanesType ? w.up.n_out : 0;
    void* q8_act = dense_tc_->prepare_q8_act(n, hc_lr_, max_planes, st_);
    if (!q8_act || !rsd::aligned_to(q8_act, 16)) return bypass(rsd::Bypass::Scratch);
    if (!rsd::silu_q8act_256(lo_src, nullptr, out_inj, hc_, n, split, q8_act, st_))
        return bypass(rsd::Bypass::Other);
    if (!dense_tc_->mul_q8_prepared((int) w.up.type, w.up.p, 1.0f, hc_lr_, hc_dim_, gr_gate_, n, st_))
        return bypass(rsd::Bypass::Other);
    rsd::note_hit(rsd::kModeSiluQ8);
    return true;
#else
    (void)w; (void)lo_src; (void)out_inj; (void)n; (void)split; (void)lo_xq_buf; (void)r_fused;
    return false;
#endif
}

inline bool Qwen4::try_gr_residual_exact(const GrWeights& w, float* r_io, const float* block_out,
                                         const float* prev_inj, float* out_mixed, void* out_xq, float* out_inj,
                                         int n, bool q_first) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    namespace rsd = moe_turbo::prefill::residual;
    const int mode = rsd::mode_mask();
    if ((mode & rsd::kModeNormQ8) == 0) return false;
    auto bypass = [&](rsd::Bypass why) {
        rsd::note_bypass(rsd::kModeNormQ8, why);
        return false;
    };
    if (opt_.dump || recording_ || draft_graph_rec_ ||
        (in_step_ && cuda_step_r64_active() && n <= cuda_step_r64_cap()))
        return bypass(rsd::Bypass::RecordingOrStep);
    if (hc_fp8_active() || q4_gr_planes_mma_enabled() || q4_cuda_gr_prefill_opt_enabled() ||
        gr_norm_q8_fused_enabled())
        return bypass(rsd::Bypass::ExistingOptEnabled);
    if (n < rsd::kMinRows) return bypass(rsd::Bypass::RowsBelowMin);
    if (n_embd_ != rsd::kNormEmbed || hc_ != rsd::kHc || hc_lr_ != rsd::kHcLr || hc_dim_ != rsd::kHcDim)
        return bypass(rsd::Bypass::Shape);
    if (!dense_tc_ || !blas_) return bypass(rsd::Bypass::DenseTcUnsupported);
    if (!r_io || !block_out || !prev_inj || !out_mixed || !out_xq || !w.norm.p || !w.up.p || !gr_xn_ ||
        !gr_lo_ || !gr_gate_ || n > buf_rows_)
        return bypass(rsd::Bypass::PointerNull);
    if (!rsd::aligned_to(out_xq, 4) || out_mixed == gr_xn_ || out_inj == gr_xn_ || out_mixed == r_io ||
        out_mixed == block_out || out_mixed == prev_inj || out_mixed == gr_gate_ ||
        (out_inj != nullptr && (out_inj == r_io || out_inj == out_mixed || out_inj == gr_gate_)) ||
        out_xq == r_io || out_xq == gr_gate_ || out_xq == gr_xn_ || out_xq == out_mixed ||
        (out_inj != nullptr && out_xq == out_inj))
        return bypass(rsd::Bypass::Alignment);
    if (q_first) return bypass(rsd::Bypass::QFirstActive);
    if (mat_uses_q8_1(w.up, n)) return bypass(rsd::Bypass::UpQuantActive);

    const bool merged = w.down_inject.p != nullptr;
    auto weight_ok = [&](const Dev& d, int n_in, int n_out) {
        if (!d.p) return rsd::Bypass::PointerNull;
        if (!rsd::is_q8_weight_type((int)d.type)) return rsd::Bypass::WeightType;
        if (d.n_in != n_in || d.n_out != n_out) return rsd::Bypass::WeightShape;
        if (d.scale != 1.0f) return rsd::Bypass::WeightScale;
        if ((int)d.type == rsd::kQ8PlanesType && !rsd::aligned_to(d.p, 16)) return rsd::Bypass::Alignment;
        if (!dense_tc_->supported((int)d.type, n_in, n_out, n)) return rsd::Bypass::DenseTcUnsupported;
        return rsd::Bypass::None;
    };
    if (merged) {
        const rsd::Bypass why = weight_ok(w.down_inject, hc_dim_, hc_lr_ + hc_);
        if (why != rsd::Bypass::None) return bypass(why);
        if (!gr_lo_inj_) return bypass(rsd::Bypass::PointerNull);
    } else {
        const rsd::Bypass why = weight_ok(w.down, hc_dim_, hc_lr_);
        if (why != rsd::Bypass::None) return bypass(why);
        if (w.inject.p && out_inj) return bypass(rsd::Bypass::InjectUnmerged);
    }

    bool up_fused = false;
    if ((mode & rsd::kModeSiluQ8) != 0) {
        const bool up_ok =
            w.up.scale == 1.0f && rsd::is_q8_weight_type((int)w.up.type) && w.up.n_in == hc_lr_ &&
            w.up.n_out == hc_dim_ && ((int)w.up.type != rsd::kQ8PlanesType || rsd::aligned_to(w.up.p, 16)) &&
            dense_tc_->supported((int)w.up.type, hc_lr_, hc_dim_, n);
        if (up_ok)
            up_fused = true;
        else
            rsd::note_bypass(rsd::kModeSiluQ8, rsd::Bypass::UpNotFused);
    }

    // Pre-size all DenseTc activation/scale scratch before any model buffer is
    // modified. prepare_q8_act only grows scratch; it launches no kernels.
    if (up_fused && (int)w.up.type == rsd::kQ8PlanesType) {
        void* up_act = dense_tc_->prepare_q8_act(n, hc_lr_, w.up.n_out, st_);
        if (!up_act || !rsd::aligned_to(up_act, 16)) {
            rsd::note_bypass(rsd::kModeSiluQ8, rsd::Bypass::Scratch);
            return bypass(rsd::Bypass::Scratch);
        }
    }
    int max_planes_down = 0;
    if (merged) {
        if ((int)w.down_inject.type == rsd::kQ8PlanesType)
            max_planes_down = std::max(max_planes_down, w.down_inject.n_out);
    } else if ((int)w.down.type == rsd::kQ8PlanesType) {
        max_planes_down = std::max(max_planes_down, w.down.n_out);
    }
    void* q8_act = dense_tc_->prepare_q8_act(n, hc_dim_, max_planes_down, st_);
    if (!q8_act || !rsd::aligned_to(q8_act, 16)) {
        if (up_fused) rsd::note_bypass(rsd::kModeSiluQ8, rsd::Bypass::Scratch);
        return bypass(rsd::Bypass::Scratch);
    }

    if (!rsd::norm_q8act_2048(r_io, block_out, prev_inj, fp(w.norm), gr_xn_, q8_act, n, rms_eps_, st_))
        return bypass(rsd::Bypass::Other);

    bool down_ok = false;
    if (merged) {
        down_ok = dense_tc_->mul_q8_prepared((int)w.down_inject.type, w.down_inject.p, 1.0f, hc_dim_,
                                             hc_lr_ + hc_, gr_lo_inj_, n, st_);
    } else {
        down_ok = dense_tc_->mul_q8_prepared((int)w.down.type, w.down.p, 1.0f, hc_dim_, hc_lr_, gr_lo_, n, st_);
    }
    if (!down_ok) throw std::logic_error("mt_gr_exact_prefill: mul_q8_prepared(down) failed");

    if (merged) {
        if (up_fused) {
            if (!rsd::silu_q8act_256(gr_lo_inj_, nullptr, out_inj, hc_, n, true, q8_act, st_))
                throw std::logic_error("mt_gr_exact_prefill: silu_q8act(split) refused");
            if (!dense_tc_->mul_q8_prepared((int)w.up.type, w.up.p, 1.0f, hc_lr_, hc_dim_, gr_gate_, n, st_))
                throw std::logic_error("mt_gr_exact_prefill: mul_q8_prepared(up) failed");
            rsd::note_hit(rsd::kModeSiluQ8);
        } else {
            q4_gr_split_silu_quant(gr_lo_inj_, gr_lo_, nullptr, out_inj, hc_lr_, hc_, n, st_, nullptr);
            lin(w.up, gr_lo_, gr_gate_, n, nullptr);
        }
    } else {
        if (up_fused) {
            if (!rsd::silu_q8act_256(gr_lo_, nullptr, nullptr, hc_, n, false, q8_act, st_))
                throw std::logic_error("mt_gr_exact_prefill: silu_q8act refused");
            if (!dense_tc_->mul_q8_prepared((int)w.up.type, w.up.p, 1.0f, hc_lr_, hc_dim_, gr_gate_, n, st_))
                throw std::logic_error("mt_gr_exact_prefill: mul_q8_prepared(up) failed");
            rsd::note_hit(rsd::kModeSiluQ8);
        } else {
            q4_gr_silu_quant(gr_lo_, nullptr, hc_lr_, hc_, n, st_, nullptr);
            lin(w.up, gr_lo_, gr_gate_, n, nullptr);
        }
    }

    // gr_xn_ now holds rs[rows*hc] (the norm's inverse RMS); gate_mean
    // recomputes xn = (r * inv) * w_norm bit-for-bit instead of reading xn.
    bool gate_vec = false;
    if ((mode & rsd::kModeGateVector) != 0) {
        const bool aligned = rsd::aligned_to(r_io, 16) && rsd::aligned_to(gr_gate_, 16) &&
                             rsd::aligned_to(out_mixed, 16) && rsd::aligned_to(fp(w.norm), 16);
        if (aligned && rsd::gate_mean_recompute_vector_2048(r_io, gr_xn_, fp(w.norm), gr_gate_, out_mixed, out_xq, n,
                                                             st_)) {
            gate_vec = true;
            rsd::note_hit(rsd::kModeGateVector);
        } else {
            rsd::note_bypass(rsd::kModeGateVector, aligned ? rsd::Bypass::Other : rsd::Bypass::Alignment);
        }
    }
    if (!gate_vec) {
        if (!rsd::gate_mean_recompute_scalar_2048(r_io, gr_xn_, fp(w.norm), gr_gate_, out_mixed, out_xq, n, st_))
            throw std::logic_error("mt_gr_exact_prefill: gate_mean_recompute refused");
    }
    rsd::note_hit(rsd::kModeNormQ8);
    return true;
#else
    (void)w; (void)r_io; (void)block_out; (void)prev_inj; (void)out_mixed; (void)out_xq; (void)out_inj; (void)n;
    (void)q_first;
    return false;
#endif
}

}  // namespace strata::poly
