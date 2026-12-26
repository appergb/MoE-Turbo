#pragma once

// Pure host-side L2 warm-plan builder and gate for front_l2_warm.
// Zero CUDA calls, zero env reads, zero global state.
//
// Invariants enforced by this policy:
//   1. Strict inward 128-byte alignment: every emitted WarmSlice [ptr, ptr+bytes)
//      satisfies raw_start <= ptr && ptr + bytes <= raw_start + raw_len, so the
//      GPU kernel can never read a single out-of-bounds byte.
//   2. Exact format byte sizes for Q8Planes (1002, scales emitted BEFORE codes),
//      Q8_0 (8, 34 B per 32 weights), and Q6_K (14, 210 B per 256 weights).
//   3. Strict L2 budget cap (default 28 MiB <= 32 MiB AD106 L2) preventing L2
//      self-eviction of activations and early slices.
//   4. Deterministic priority order matching real GPU consumption order:
//        - Normal layer L -> L+1:
//            (a) hc_attn (down_inject/down + up, ~4.49 MB, runs immediately!)
//            (b) QKV projections (scales then codes, ~26.88 MB GDN / ~21.44 MB QSA)
//            (c) optional B.wo tail if budget remains and cfg.include_wo_tail
//        - Final layer L == n_layer - 1 -> output head:
//            (a) out_hc (down_inject/down + up, ~4.49 MB)
//            (b) output_ Q6_K LM head prefix (fills remaining L2 budget)

#include "../domain/types.hpp"

#include <cstdint>

namespace moe_turbo::speculation::front_l2_warm {

inline constexpr std::uint64_t align_up_128(std::uint64_t addr) noexcept {
    return (addr + (kL2LineBytes - 1u)) & ~std::uint64_t(kL2LineBytes - 1u);
}

inline constexpr std::uint64_t align_down_128(std::uint64_t addr) noexcept {
    return addr & ~std::uint64_t(kL2LineBytes - 1u);
}

inline constexpr bool valid_grid_blocks(int blocks) noexcept {
    return blocks == 4 || blocks == 8 || blocks == 12 || blocks == 16 || blocks == 24 || blocks == 32;
}

struct MatrixByteLayout {
    bool ok = false;
    BypassReason error = BypassReason::None;
    std::uint64_t first_off = 0;
    std::uint64_t first_len = 0;
    std::uint64_t second_off = 0;
    std::uint64_t second_len = 0;
};

/// Compute exact byte ranges for one immutable device weight matrix.
/// For Q8Planes (1002), scales are placed first so a partial budget never strands scales.
inline MatrixByteLayout inspect_matrix_bytes(const MatrixSpec& m) noexcept {
    MatrixByteLayout out{};
    if (m.ptr == nullptr) {
        out.error = BypassReason::MissingWeight;
        return out;
    }
    if (m.n_in <= 0 || m.n_out <= 0) {
        out.error = BypassReason::InvalidShape;
        return out;
    }
    const std::uintptr_t raw = reinterpret_cast<std::uintptr_t>(m.ptr);
    if (m.type == kTypeQ8Planes) {
        if (m.n_in < 256 || (m.n_in & 255) != 0 || (m.n_out & (kQ8Block - 1)) != 0) {
            out.error = BypassReason::InvalidShape;
            return out;
        }
        if ((raw & 7u) != 0u) {
            out.error = BypassReason::UnalignedWeight;
            return out;
        }
        const std::uint64_t codes = static_cast<std::uint64_t>(m.n_out) * static_cast<std::uint64_t>(m.n_in);
        const std::uint64_t scales =
            static_cast<std::uint64_t>(m.n_out) * static_cast<std::uint64_t>(m.n_in / kQ8Block) * 2u;
        if (codes + scales > UINTPTR_MAX - raw) {
            out.error = BypassReason::InvalidShape;
            return out;
        }
        out.ok = true;
        out.first_off = codes;
        out.first_len = scales;
        out.second_off = 0;
        out.second_len = codes;
        return out;
    }
    if (m.type == kTypeQ8_0) {
        if ((m.n_in & (kQ8Block - 1)) != 0) {
            out.error = BypassReason::InvalidShape;
            return out;
        }
        const std::uint64_t total =
            static_cast<std::uint64_t>(m.n_out) * static_cast<std::uint64_t>(m.n_in / kQ8Block) *
            static_cast<std::uint64_t>(kQ8_0BlockBytes);
        if (total > UINTPTR_MAX - raw) {
            out.error = BypassReason::InvalidShape;
            return out;
        }
        out.ok = true;
        out.first_off = 0;
        out.first_len = total;
        return out;
    }
    if (m.type == kTypeQ6_K) {
        if ((m.n_in & (kQ6KBlock - 1)) != 0) {
            out.error = BypassReason::InvalidShape;
            return out;
        }
        const std::uint64_t total =
            static_cast<std::uint64_t>(m.n_out) * static_cast<std::uint64_t>(m.n_in / kQ6KBlock) *
            static_cast<std::uint64_t>(kQ6KBlockBytes);
        if (total > UINTPTR_MAX - raw) {
            out.error = BypassReason::InvalidShape;
            return out;
        }
        out.ok = true;
        out.first_off = 0;
        out.first_len = total;
        return out;
    }
    out.error = BypassReason::UnsupportedType;
    return out;
}

struct PlanInputs {
    TargetSite site = TargetSite::None;
    int rows = 0;
    const MatrixSpec* hc_mats = nullptr;
    int n_hc = 0;
    const MatrixSpec* primary_mats = nullptr;
    int n_primary = 0;
    const MatrixSpec* tail_mats = nullptr;
    int n_tail = 0;
};

/// Build a bounded, 128B-inward-trimmed WarmPlan.
/// Returns BypassReason::None iff `out.valid()` is true.
inline BypassReason build_warm_plan(const Config& cfg, const PlanInputs& in, WarmPlan& out) noexcept {
    out.clear();
    if (!cfg.enabled()) return BypassReason::Disabled;
    if (in.rows < 1 || in.rows > kMaxVerifyRows) return BypassReason::RowsOutOfRange;
    const std::uint64_t budget = cfg.budget_bytes();
    if (budget < kL2LineBytes) return BypassReason::BudgetZero;
    if (in.site == TargetSite::None) return BypassReason::LayerOrder;
    if (in.site == TargetSite::OutputHead && !cfg.include_output_head()) return BypassReason::LayerOrder;

    out.rows = static_cast<std::uint16_t>(in.rows);
    out.site = static_cast<std::uint8_t>(in.site);
    out.mode = static_cast<std::uint8_t>(cfg.mode);

    std::uint64_t remaining = budget;
    int valid_mats = 0;
    int unsupported_mats = 0;
    bool overflowed = false;

    const auto append_span = [&](const void* base_ptr, std::uint64_t off, std::uint64_t len,
                                 std::uint32_t& bucket) noexcept -> bool {
        if (len < kL2LineBytes || remaining < kL2LineBytes) return true;
        const std::uint64_t raw = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(base_ptr)) + off;
        const std::uint64_t start = align_up_128(raw);
        const std::uint64_t end = align_down_128(raw + len);
        if (end <= start) return true;
        const std::uint64_t avail = end - start;
        std::uint64_t take = avail < remaining ? avail : remaining;
        take = align_down_128(take);
        if (take < kL2LineBytes) return true;
        if (out.n_slices >= static_cast<std::uint32_t>(kMaxSlices)) {
            overflowed = true;
            return false;
        }
        // Guard against 32-bit slice length overflow (max budget <= 32 MiB << 4 GiB).
        out.slices[out.n_slices].ptr = start;
        out.slices[out.n_slices].bytes = static_cast<std::uint32_t>(take);
        ++out.n_slices;
        out.total_bytes += static_cast<std::uint32_t>(take);
        bucket += static_cast<std::uint32_t>(take);
        remaining -= take;
        return true;
    };

    const auto ingest_group = [&](const MatrixSpec* mats, int n, std::uint32_t& bucket,
                                  bool strict_error) noexcept -> BypassReason {
        if (mats == nullptr || n <= 0) return BypassReason::None;
        for (int i = 0; i < n && remaining >= kL2LineBytes; ++i) {
            const MatrixSpec& m = mats[i];
            if (m.ptr == nullptr) continue;
            const MatrixByteLayout lay = inspect_matrix_bytes(m);
            if (!lay.ok) {
                if (lay.error == BypassReason::UnsupportedType) {
                    ++unsupported_mats;
                    continue;
                }
                if (strict_error) return lay.error;
                continue;
            }
            ++valid_mats;
            if (!append_span(m.ptr, lay.first_off, lay.first_len, bucket)) break;
            if (lay.second_len > 0 && remaining >= kL2LineBytes) {
                if (!append_span(m.ptr, lay.second_off, lay.second_len, bucket)) break;
            }
        }
        return BypassReason::None;
    };

    // 1. High-priority hc_attn (or out_hc on layer 39): consumed IMMEDIATELY after bell_add.
    if (cfg.include_hc_attn()) {
        const BypassReason err = ingest_group(in.hc_mats, in.n_hc, out.hc_bytes, /*strict_error=*/false);
        if (err != BypassReason::None) {
            out.clear();
            return err;
        }
    }

    // 2. Primary payload: QKV projections (next layer) or output_ LM head prefix (layer 39).
    {
        std::uint32_t& primary_bucket =
            (in.site == TargetSite::OutputHead) ? out.head_bytes : out.qkv_bytes;
        const BypassReason err =
            ingest_group(in.primary_mats, in.n_primary, primary_bucket, /*strict_error=*/true);
        if (err != BypassReason::None) {
            out.clear();
            return err;
        }
    }

    // 3. Optional tail (e.g. QSA B.wo when hc_attn + QKV leave spare L2 budget).
    if (cfg.include_wo_tail && in.site == TargetSite::NextLayerFront && remaining >= kL2LineBytes) {
        (void) ingest_group(in.tail_mats, in.n_tail, out.wo_bytes, /*strict_error=*/false);
    }

    if (valid_mats == 0) {
        out.clear();
        return unsupported_mats > 0 ? BypassReason::UnsupportedType : BypassReason::MissingWeight;
    }
    if (out.n_slices == 0) {
        out.clear();
        return overflowed ? BypassReason::SlicesOverflow : BypassReason::BudgetZero;
    }
    return BypassReason::None;
}

}  // namespace moe_turbo::speculation::front_l2_warm
