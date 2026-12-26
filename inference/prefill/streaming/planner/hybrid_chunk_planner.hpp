#pragma once

// Exact chunk & hybrid DMA/bounce run planner for opt-in CUDA Prefill Hybrid Ring Streaming.
//
// Guarantees:
// 1. plan_balanced_ring_chunks(n_ahead, per_slot) matches strata::poly::plan_cuda_agg_ring_chunks()
//    bit-for-bit, preserving identical L.ahead chunk boundaries and FP32 reduction order.
// 2. partition_hybrid_chunk() separates contiguous bulk_pin_ zero-copy DMA runs (both GU and Down
//    planes) from unpinned rest indices so mixed chunks fire pinned DMA first while the worker
//    copies unpinned experts into h_stage_ concurrently.
// 3. coalesce_bounce_runs() merges contiguous unpinned destination slots into minimal planar H2D
//    transfers (exact parity with stage_rest_coalesce.hpp).

#include "../domain/ports.hpp"
#include "../domain/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace moe_turbo::prefill::streaming {

inline std::vector<ChunkSlice> plan_balanced_ring_chunks(int n_ahead, int per_slot) {
    std::vector<ChunkSlice> out;
    if (n_ahead <= 0 || per_slot <= 0) return out;
    const int num_chunks = (n_ahead + per_slot - 1) / per_slot;
    const int base = n_ahead / num_chunks;
    const int rem = n_ahead % num_chunks;
    out.reserve(static_cast<std::size_t>(num_chunks));
    int off = 0;
    for (int i = 0; i < num_chunks; ++i) {
        const int cnt = base + (i < rem ? 1 : 0);
        out.push_back(ChunkSlice{off, cnt});
        off += cnt;
    }
    return out;
}

inline void partition_hybrid_chunk(const std::int32_t* experts, int count, std::size_t gu_step, std::size_t d_bytes,
                                   const std::uint8_t* const* gu_ptrs, const std::uint8_t* const* d_ptrs, int n_expert,
                                   std::vector<PinnedDmaRun>& gu_runs_out, std::vector<PinnedDmaRun>& d_runs_out,
                                   std::vector<int>& rest_indices_out) {
    gu_runs_out.clear();
    d_runs_out.clear();
    rest_indices_out.clear();
    if (!experts || count <= 0) return;

    const bool have_tables = (gu_ptrs != nullptr && d_ptrs != nullptr && n_expert > 0);
    for (int j = 0; j < count; ++j) {
        const std::int32_t e = experts[j];
        const std::uint8_t* gu = (have_tables && e >= 0 && e < n_expert) ? gu_ptrs[e] : nullptr;
        const std::uint8_t* dn = (have_tables && e >= 0 && e < n_expert) ? d_ptrs[e] : nullptr;
        if (!gu || !dn) {
            rest_indices_out.push_back(j);
            continue;
        }
        if (gu_step > 0 && !gu_runs_out.empty()) {
            PinnedDmaRun& back = gu_runs_out.back();
            if (back.j0 + back.count == j && back.src + static_cast<std::size_t>(back.count) * gu_step == gu) {
                ++back.count;
            } else {
                gu_runs_out.push_back(PinnedDmaRun{j, 1, gu});
            }
        } else {
            gu_runs_out.push_back(PinnedDmaRun{j, 1, gu});
        }

        if (d_bytes > 0 && !d_runs_out.empty()) {
            PinnedDmaRun& back = d_runs_out.back();
            if (back.j0 + back.count == j && back.src + static_cast<std::size_t>(back.count) * d_bytes == dn) {
                ++back.count;
            } else {
                d_runs_out.push_back(PinnedDmaRun{j, 1, dn});
            }
        } else {
            d_runs_out.push_back(PinnedDmaRun{j, 1, dn});
        }
    }
}

inline void coalesce_bounce_runs(const int* rest_slice, std::size_t count, std::vector<BounceRun>& out) {
    out.clear();
    if (!rest_slice || count == 0) return;
    std::size_t k0 = 0;
    int j0 = rest_slice[0];
    int prev = j0;
    for (std::size_t k = 1; k < count; ++k) {
        const int cur = rest_slice[k];
        if (static_cast<std::int64_t>(cur) == static_cast<std::int64_t>(prev) + 1) {
            prev = cur;
        } else {
            out.push_back(BounceRun{k0, j0, k - k0});
            k0 = k;
            j0 = cur;
            prev = cur;
        }
    }
    out.push_back(BounceRun{k0, j0, count - k0});
}

inline constexpr std::size_t bounce_planar_chunk_cap(std::size_t chunk_bytes, std::size_t step,
                                                     std::size_t d_bytes) noexcept {
    constexpr std::size_t kMaxSz = ~std::size_t(0);
    if (step == 0 || d_bytes == 0 || d_bytes > kMaxSz - step) return 0;
    const std::size_t one = step + d_bytes;
    if (chunk_bytes < one) return 0;
    return chunk_bytes / one;
}

inline constexpr std::size_t bounce_gu_run_bytes(std::size_t count, std::size_t step, std::size_t gu2) noexcept {
    if (count == 0) return 0;
    return (count - 1u) * step + gu2;
}

class HybridChunkPlanner final : public IHybridChunkPlanner {
public:
    std::vector<ChunkSlice> plan_chunks(int n_ahead, int per_slot) const override {
        return plan_balanced_ring_chunks(n_ahead, per_slot);
    }

    void partition_hybrid_chunk(const std::int32_t* experts, int count, std::size_t gu_step, std::size_t d_bytes,
                                const std::uint8_t* const* gu_ptrs, const std::uint8_t* const* d_ptrs, int n_expert,
                                std::vector<PinnedDmaRun>& gu_runs_out, std::vector<PinnedDmaRun>& d_runs_out,
                                std::vector<int>& rest_indices_out) const override {
        moe_turbo::prefill::streaming::partition_hybrid_chunk(experts, count, gu_step, d_bytes, gu_ptrs, d_ptrs,
                                                              n_expert, gu_runs_out, d_runs_out, rest_indices_out);
    }

    void coalesce_bounce(const int* rest_slice, std::size_t count, std::vector<BounceRun>& runs_out) const override {
        coalesce_bounce_runs(rest_slice, count, runs_out);
    }
};

}  // namespace moe_turbo::prefill::streaming
