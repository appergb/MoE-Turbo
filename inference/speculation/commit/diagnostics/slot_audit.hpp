#pragma once

#include "../domain/ports.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace moe_turbo::speculation::commit {

namespace detail {

inline std::uint32_t float_bits(float v) noexcept {
    std::uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

inline float bits_to_float(std::uint32_t b) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

inline std::uint32_t float_ulp_diff(float a, float b) noexcept {
    if (std::isnan(a) || std::isnan(b)) return 0xffffffffu;
    const std::uint32_t ba = float_bits(a);
    const std::uint32_t bb = float_bits(b);
    if (ba == bb) return 0u;
    const std::uint32_t oa = (ba & 0x80000000u) ? ~ba : (ba | 0x80000000u);
    const std::uint32_t ob = (bb & 0x80000000u) ? ~bb : (bb | 0x80000000u);
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}

/// Exact IEEE-754 binary16 round-to-nearest-even from FP32 (matching CUDA __half2float(__float2half_rn(clamped))).
inline float round_f32_via_f16_clamped(float x) noexcept {
    if (std::isnan(x)) return x;
    constexpr float kF16Max = 65504.0f;
    if (x < -kF16Max) x = -kF16Max;
    if (x > kF16Max) x = kF16Max;

    const std::uint32_t bits = float_bits(x);
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xffu) - 127;
    std::uint32_t mant = bits & 0x007fffffu;

    std::uint16_t h = 0;
    if (exp < -24) {
        h = static_cast<std::uint16_t>(sign);
    } else if (exp < -14) {
        // Subnormal binary16
        mant |= 0x00800000u;
        const int shift = -14 - exp + 13;
        const std::uint32_t frac = mant >> shift;
        const std::uint32_t rem = mant & ((1u << shift) - 1u);
        const std::uint32_t half_bit = 1u << (shift - 1);
        const std::uint32_t rounded = frac + ((rem > half_bit || (rem == half_bit && (frac & 1u))) ? 1u : 0u);
        h = static_cast<std::uint16_t>(sign | rounded);
    } else {
        const std::uint32_t frac = mant >> 13;
        const std::uint32_t rem = mant & 0x1fffu;
        std::uint32_t rounded = frac + ((rem > 0x1000u || (rem == 0x1000u && (frac & 1u))) ? 1u : 0u);
        std::int32_t hexp = exp + 15;
        if (rounded == 0x400u) {
            rounded = 0;
            ++hexp;
        }
        if (hexp >= 31) {
            h = static_cast<std::uint16_t>(sign | 0x7bffu);
        } else {
            h = static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(hexp) << 10) | rounded);
        }
    }

    // Decode binary16 -> binary32
    const std::uint32_t hs = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t he = (h >> 10) & 0x1fu;
    const std::uint32_t hm = h & 0x03ffu;
    if (he == 0) {
        if (hm == 0) return bits_to_float(hs);
        std::uint32_t m = hm;
        std::int32_t e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03ffu;
        return bits_to_float(hs | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13));
    }
    return bits_to_float(hs | ((he + 112u) << 23) | (hm << 13));
}

/// Exact 32-lane warp_sum pairing order matching CUDA `__shfl_xor_sync(0xffffffff, v, 16..1)`.
inline float warp_sum_32(const float lane_val[32]) noexcept {
    float a[32];
    for (int i = 0; i < 32; ++i) a[i] = lane_val[i];
    for (int off = 16; off >= 1; off >>= 1) {
        float b[32];
        for (int i = 0; i < 32; ++i) b[i] = a[i] + a[i ^ off];
        for (int i = 0; i < 32; ++i) a[i] = b[i];
    }
    return a[0];
}

}  // namespace detail

/// Deterministic host-side verifier for opt-in commit-slot audits (zero hot-path cost when audit=0).
class SlotAuditEngine final : public ICommitAuditEngine {
public:
    std::uint64_t hash_bytes(const void* data, std::size_t nbytes) const noexcept override {
        constexpr std::uint64_t kOffset = 14695981039346656037ull;
        constexpr std::uint64_t kPrime = 1099511628211ull;
        const auto* p = static_cast<const std::uint8_t*>(data);
        std::uint64_t h = kOffset;
        if (!p) return h;
        for (std::size_t i = 0; i < nbytes; ++i) {
            h ^= static_cast<std::uint64_t>(p[i]);
            h *= kPrime;
        }
        return h;
    }

    std::uint64_t count_compacted_byte_mismatches(const std::uint8_t* pre_rows,
                                                  const std::uint8_t* post_rows,
                                                  std::size_t row_bytes,
                                                  int n_keep,
                                                  const std::int8_t* path_idx) const noexcept override {
        if (!pre_rows || !post_rows || !path_idx || row_bytes == 0 || n_keep <= 0) return 0;
        std::uint64_t mismatches = 0;
        for (int step = 0; step < n_keep; ++step) {
            const int src = static_cast<int>(path_idx[step]);
            const std::uint8_t* expected = pre_rows + static_cast<std::size_t>(src) * row_bytes;
            const std::uint8_t* got = post_rows + static_cast<std::size_t>(step) * row_bytes;
            if (std::memcmp(expected, got, row_bytes) != 0) ++mismatches;
        }
        return mismatches;
    }

    std::uint64_t count_gdn_conv_shift_mismatches(const float* pre_past,
                                                  const float* post_past,
                                                  const float* pre_raw_qkv,
                                                  int conv_dim,
                                                  int n_keep,
                                                  const std::int8_t* path_idx) const noexcept override {
        if (!pre_past || !post_past || !pre_raw_qkv || !path_idx || conv_dim <= 0 || n_keep <= 0) return 0;
        std::uint64_t mismatches = 0;
        for (int c = 0; c < conv_dim; ++c) {
            const std::size_t base = static_cast<std::size_t>(c) * 3u;
            float s0 = pre_past[base + 0u];
            float s1 = pre_past[base + 1u];
            float s2 = pre_past[base + 2u];
            for (int step = 0; step < n_keep; ++step) {
                const int row = static_cast<int>(path_idx[step]);
                const float v = pre_raw_qkv[static_cast<std::size_t>(row) * static_cast<std::size_t>(conv_dim) +
                                            static_cast<std::size_t>(c)];
                s0 = s1;
                s1 = s2;
                s2 = v;
            }
            if (detail::float_bits(post_past[base + 0u]) != detail::float_bits(s0) ||
                detail::float_bits(post_past[base + 1u]) != detail::float_bits(s1) ||
                detail::float_bits(post_past[base + 2u]) != detail::float_bits(s2)) {
                ++mismatches;
            }
        }
        return mismatches;
    }

    std::uint64_t count_gdn_rec_column_mismatches(const float* pre_col,
                                                  const float* post_col,
                                                  const float* pre_qkv,
                                                  const float* pre_alpha,
                                                  const float* pre_beta,
                                                  int v_heads,
                                                  int k_heads,
                                                  int h,
                                                  int j,
                                                  int n_keep,
                                                  const std::int8_t* path_idx,
                                                  float& max_abs_err_out,
                                                  std::uint32_t& max_ulp_out) const noexcept override {
        max_abs_err_out = 0.0f;
        max_ulp_out = 0u;
        if (!pre_col || !post_col || !pre_qkv || !pre_alpha || !pre_beta || !path_idx ||
            v_heads <= 0 || k_heads <= 0 || h < 0 || h >= v_heads || j < 0 || j >= kGdnSdim || n_keep <= 0) {
            return 0;
        }
        const int hk = h % k_heads;
        const std::size_t keys = static_cast<std::size_t>(kGdnSdim) * static_cast<std::size_t>(k_heads);
        const std::size_t d_inner = static_cast<std::size_t>(kGdnSdim) * static_cast<std::size_t>(v_heads);
        const std::size_t row_n = 2u * keys + d_inner;

        float c[kGdnSdim];
        for (int i = 0; i < kGdnSdim; ++i) c[i] = pre_col[i];

        for (int step = 0; step < n_keep; ++step) {
            const int row = static_cast<int>(path_idx[step]);
            const float* x = pre_qkv + static_cast<std::size_t>(row) * row_n;
            const float va = x[2u * keys + static_cast<std::size_t>(h) * static_cast<std::size_t>(kGdnSdim) +
                               static_cast<std::size_t>(j)];
            const float da = pre_alpha[static_cast<std::size_t>(row) * static_cast<std::size_t>(v_heads) +
                                       static_cast<std::size_t>(h)];
            const float sa = pre_beta[static_cast<std::size_t>(row) * static_cast<std::size_t>(v_heads) +
                                      static_cast<std::size_t>(h)];

            float lane_sk[32];
            for (int lane = 0; lane < 32; ++lane) {
                float sk = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    const int idx = lane + k * 32;
                    const float ka = x[keys + static_cast<std::size_t>(hk) * static_cast<std::size_t>(kGdnSdim) +
                                       static_cast<std::size_t>(idx)];
                    sk = std::fmaf(da * c[idx], ka, sk);
                }
                lane_sk[lane] = sk;
            }
            const float sk_total = detail::warp_sum_32(lane_sk);
            const float delta = (va - sk_total) * sa;
            for (int lane = 0; lane < 32; ++lane) {
                for (int k = 0; k < 4; ++k) {
                    const int idx = lane + k * 32;
                    const float ka = x[keys + static_cast<std::size_t>(hk) * static_cast<std::size_t>(kGdnSdim) +
                                       static_cast<std::size_t>(idx)];
                    c[idx] = std::fmaf(da, c[idx], ka * delta);
                }
            }
        }

        std::uint64_t mismatches = 0;
        for (int i = 0; i < kGdnSdim; ++i) {
            const float got = post_col[i];
            const float ref = c[i];
            if (!std::isfinite(got) || !std::isfinite(ref)) {
                ++mismatches;
                max_ulp_out = 0xffffffffu;
                continue;
            }
            const float err = std::fabs(got - ref);
            if (err > max_abs_err_out) max_abs_err_out = err;
            const std::uint32_t ulp = detail::float_ulp_diff(got, ref);
            if (ulp > max_ulp_out) max_ulp_out = ulp;
            if (ulp > 2u && err > 1e-5f) ++mismatches;
        }
        return mismatches;
    }

    std::uint64_t count_ple_hist_shift_mismatches(const float* pre_hist,
                                                  const float* post_hist,
                                                  const float* pre_ro_in,
                                                  int channels,
                                                  int hlen,
                                                  int n_keep,
                                                  const std::int8_t* path_idx) const noexcept override {
        if (!pre_hist || !post_hist || !pre_ro_in || !path_idx || channels <= 0 ||
            hlen <= 0 || hlen > 16 || n_keep <= 0) {
            return 0;
        }
        std::uint64_t mismatches = 0;
        float h[16];
        for (int c = 0; c < channels; ++c) {
            const std::size_t base = static_cast<std::size_t>(c) * static_cast<std::size_t>(hlen);
            for (int r = 0; r < hlen; ++r) h[r] = pre_hist[base + static_cast<std::size_t>(r)];
            for (int step = 0; step < n_keep; ++step) {
                const int row = static_cast<int>(path_idx[step]);
                for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
                h[hlen - 1] = pre_ro_in[static_cast<std::size_t>(row) * static_cast<std::size_t>(channels) +
                                        static_cast<std::size_t>(c)];
            }
            for (int r = 0; r < hlen; ++r) {
                if (detail::float_bits(post_hist[base + static_cast<std::size_t>(r)]) != detail::float_bits(h[r])) {
                    ++mismatches;
                    break;
                }
            }
        }
        return mismatches;
    }

    std::uint64_t count_qsa_pool_block_mismatches(const float* pre_raw_ring,
                                                  const float* compacted_kraw,
                                                  const float* w_k_norm,
                                                  const float* post_pool_f32,
                                                  int idx_dim,
                                                  int idx_block,
                                                  int n_rot,
                                                  float theta_scale,
                                                  float eps,
                                                  std::int64_t pos0,
                                                  std::int64_t turn0,
                                                  std::int64_t p_end,
                                                  bool pool_is_fp16,
                                                  float abs_tol,
                                                  float& max_abs_err_out) const noexcept override {
        max_abs_err_out = 0.0f;
        if (!pre_raw_ring || !compacted_kraw || !w_k_norm || !post_pool_f32 ||
            idx_dim <= 0 || idx_dim > 256 || (idx_dim & 31) != 0 || idx_block <= 0 ||
            n_rot < 0 || n_rot > idx_dim || (n_rot & 1) != 0) {
            return 0;
        }
        float mean_v[256] = {};
        float s_vec[256] = {};
        const float inv_b = 1.0f / static_cast<float>(idx_block);
        for (int d = 0; d < idx_dim; ++d) {
            float sum = 0.0f;
            for (int k = 0; k < idx_block; ++k) {
                const std::int64_t pk = p_end - static_cast<std::int64_t>(idx_block - 1 - k);
                const float* src = (pk >= pos0)
                    ? (compacted_kraw + static_cast<std::size_t>(pk - pos0) * static_cast<std::size_t>(idx_dim))
                    : (pre_raw_ring + static_cast<std::size_t>(pk & (kIdxRawRingSize - 1)) * static_cast<std::size_t>(idx_dim));
                sum += src[d];
            }
            mean_v[d] = sum * inv_b;
        }
        const int n_warps = idx_dim >> 5;
        float total_ss = 0.0f;
        for (int w = 0; w < n_warps; ++w) {
            float lane_sq[32];
            for (int l = 0; l < 32; ++l) {
                const float mv = mean_v[w * 32 + l];
                lane_sq[l] = mv * mv;
            }
            total_ss += detail::warp_sum_32(lane_sq);
        }
        const float inv = 1.0f / std::sqrt(total_ss / static_cast<float>(idx_dim) + eps);
        for (int d = 0; d < idx_dim; ++d) s_vec[d] = mean_v[d] * inv * w_k_norm[d];

        float ref_pool[256] = {};
        const int half = n_rot >> 1;
        const std::int64_t turn_first = turn0 + (p_end - pos0) - static_cast<std::int64_t>(idx_block - 1);
        for (int d = 0; d < half; ++d) {
            const float theta = static_cast<float>(turn_first) * std::pow(theta_scale, static_cast<float>(d));
            const float c = std::cos(theta);
            const float s = std::sin(theta);
            const float x0 = s_vec[d];
            const float x1 = s_vec[d + half];
            float v0 = x0 * c - x1 * s;
            float v1 = x0 * s + x1 * c;
            if (pool_is_fp16) {
                v0 = detail::round_f32_via_f16_clamped(v0);
                v1 = detail::round_f32_via_f16_clamped(v1);
            }
            ref_pool[d] = v0;
            ref_pool[d + half] = v1;
        }
        for (int d = n_rot; d < idx_dim; ++d) {
            ref_pool[d] = pool_is_fp16 ? detail::round_f32_via_f16_clamped(s_vec[d]) : s_vec[d];
        }

        std::uint64_t mismatches = 0;
        for (int d = 0; d < idx_dim; ++d) {
            const float got = post_pool_f32[d];
            const float ref = ref_pool[d];
            if (!std::isfinite(got) || !std::isfinite(ref)) {
                ++mismatches;
                continue;
            }
            const float err = std::fabs(got - ref);
            if (err > max_abs_err_out) max_abs_err_out = err;
            if (err > abs_tol) ++mismatches;
        }
        return mismatches;
    }
};

}  // namespace moe_turbo::speculation::commit
