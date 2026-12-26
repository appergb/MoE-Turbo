#pragma once

// Exact-order ring chunk planner for CUDA token-aggregated MoE prefill.
//
// Given the exact sub-batch plan from strata::poly::plan_cuda_agg_subbatches(),
// produces a bounded sequence of RingChunks (<= per_slot distinct experts each)
// that preserves 100% bit-identical floating-point reduction order:
//   1. Sub-batches execute in their exact original order 0 .. M-1.
//   2. Slices within each sub-batch execute in their exact original order.
//   3. Consecutive slices of a heavy expert (count > rr_cap) are deduplicated
//      within the same ring slot so the expert weight is transferred only once.
//   4. Any oversized tail sub-batch with unique_experts > per_slot is split
//      into consecutive ring segments that write disjoint rows into dx_, with
//      a single moe_gather_add emitted only on the final segment over full dx_.
//   5. Optional ramp-up caps the first `ramp_chunks` chunks to `first_chunk_cap`
//      so Chunk 0 completes H2D rapidly behind last-pack moe_shared / cached work.

#include "../domain/ports.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace moe_turbo::prefill::aggregate {

class ExactOrderChunkPlanner final : public IChunkPlanner {
public:
    RingPlan plan(const std::vector<SubbatchSpec>& subbatches, int per_slot, int first_chunk_cap,
                  int ramp_chunks) const override {
        RingPlan out{};
        if (subbatches.empty() || per_slot <= 0) return out;

        const int eff_first = (first_chunk_cap > 0 && first_chunk_cap < per_slot) ? first_chunk_cap : per_slot;
        const int eff_ramp = ramp_chunks > 0 ? ramp_chunks : 0;

        auto find_in = [](const std::vector<std::int32_t>& vec, std::int32_t id) noexcept -> int {
            for (std::size_t i = 0; i < vec.size(); ++i) {
                if (vec[i] == id) return static_cast<int>(i);
            }
            return -1;
        };

        auto count_unique_in_subbatch = [&](const SubbatchSpec& sb) -> int {
            std::vector<std::int32_t> uniq;
            uniq.reserve(sb.slices.size());
            for (const SliceSpec& sl : sb.slices) {
                if (find_in(uniq, sl.expert_id) < 0) uniq.push_back(sl.expert_id);
            }
            return static_cast<int>(uniq.size());
        };

        RingChunk cur{};
        auto flush_cur = [&]() {
            if (cur.ops.empty()) return;
            out.total_unique_experts_staged += static_cast<int>(cur.experts.size());
            out.chunks.push_back(std::move(cur));
            cur = RingChunk{};
        };

        for (int sbi = 0; sbi < static_cast<int>(subbatches.size()); ++sbi) {
            const SubbatchSpec& sb = subbatches[static_cast<std::size_t>(sbi)];
            if (sb.slices.empty()) continue;
            ++out.total_subbatches;

            const int uniq_sb = count_unique_in_subbatch(sb);
            if (uniq_sb > per_slot) {
                // Oversized tail sub-batch: flush prior chunk and emit disjoint dx_ segments
                // with moe_gather_add deferred strictly to the final segment.
                flush_cur();
                ++out.segmented_subbatches;

                const int m_sub = static_cast<int>(sb.slices.size());
                int j = 0;
                int row_off = 0;
                while (j < m_sub) {
                    RingChunk seg_chunk{};
                    seg_chunk.experts.reserve(static_cast<std::size_t>(per_slot));
                    RingChunkOp op{};
                    op.subbatch_idx = sbi;
                    op.slice_begin = j;
                    op.dx_row_offset = row_off;
                    op.is_segmented = true;

                    int seg_rows = 0;
                    while (j < m_sub) {
                        const SliceSpec& sl = sb.slices[static_cast<std::size_t>(j)];
                        int idx = find_in(seg_chunk.experts, sl.expert_id);
                        if (idx < 0) {
                            if (static_cast<int>(seg_chunk.experts.size()) >= per_slot) break;
                            idx = static_cast<int>(seg_chunk.experts.size());
                            seg_chunk.experts.push_back(sl.expert_id);
                        } else {
                            ++out.heavy_dedup_saved;
                        }
                        op.local_slot_indices.push_back(idx);
                        seg_rows += sl.len;
                        ++j;
                    }
                    op.slice_end = j;
                    op.emit_gather_add = (j == m_sub);
                    row_off += seg_rows;

                    out.total_unique_experts_staged += static_cast<int>(seg_chunk.experts.size());
                    ++out.segmented_chunks;
                    seg_chunk.ops.push_back(std::move(op));
                    out.chunks.push_back(std::move(seg_chunk));
                }
                continue;
            }

            // Normal or heavy-sliced sub-batch that fits within per_slot.
            const int cur_chunk_idx = static_cast<int>(out.chunks.size());
            const int target_cap = (cur_chunk_idx < eff_ramp) ? eff_first : per_slot;

            // Count how many experts from `sb` are not already present in `cur.experts`.
            int new_experts = 0;
            std::vector<std::int32_t> seen_new;
            seen_new.reserve(sb.slices.size());
            for (const SliceSpec& sl : sb.slices) {
                if (find_in(cur.experts, sl.expert_id) < 0 && find_in(seen_new, sl.expert_id) < 0) {
                    seen_new.push_back(sl.expert_id);
                    ++new_experts;
                }
            }

            if (!cur.experts.empty() && static_cast<int>(cur.experts.size()) + new_experts > target_cap) {
                flush_cur();
            }

            RingChunkOp op{};
            op.subbatch_idx = sbi;
            op.slice_begin = 0;
            op.slice_end = static_cast<int>(sb.slices.size());
            op.dx_row_offset = 0;
            op.is_segmented = false;
            op.emit_gather_add = true;
            op.local_slot_indices.reserve(sb.slices.size());

            for (const SliceSpec& sl : sb.slices) {
                int idx = find_in(cur.experts, sl.expert_id);
                if (idx < 0) {
                    idx = static_cast<int>(cur.experts.size());
                    cur.experts.push_back(sl.expert_id);
                } else {
                    ++out.heavy_dedup_saved;
                }
                op.local_slot_indices.push_back(idx);
            }
            cur.ops.push_back(std::move(op));
        }

        flush_cur();
        return out;
    }
};

/// Independently verifies that `plan` is a 100% reduction-order-preserving,
/// slot-bounded decomposition of `subbatches`.
inline bool verify_plan_exactness(const std::vector<SubbatchSpec>& subbatches, int per_slot, const RingPlan& plan,
                                  std::string* err_out = nullptr) {
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };

    if (per_slot <= 0) return fail("per_slot must be positive");

    int expected_sb = 0;
    while (expected_sb < static_cast<int>(subbatches.size()) &&
           subbatches[static_cast<std::size_t>(expected_sb)].slices.empty()) {
        ++expected_sb;
    }
    int expected_slice = 0;
    int expected_dx_off = 0;
    int gathered_sbs = 0;

    for (const RingChunk& ch : plan.chunks) {
        if (ch.experts.empty()) return fail("empty chunk experts");
        if (static_cast<int>(ch.experts.size()) > per_slot) return fail("chunk exceeds per_slot");
        if (ch.ops.empty()) return fail("chunk has no ops");
        for (std::size_t a = 0; a < ch.experts.size(); ++a) {
            for (std::size_t b = a + 1; b < ch.experts.size(); ++b) {
                if (ch.experts[a] == ch.experts[b]) return fail("duplicate expert inside chunk");
            }
        }
        for (const RingChunkOp& op : ch.ops) {
            if (expected_sb >= static_cast<int>(subbatches.size())) return fail("extra op past end of subbatches");
            if (op.subbatch_idx != expected_sb) return fail("subbatch index out of order");
            const SubbatchSpec& sb = subbatches[static_cast<std::size_t>(expected_sb)];
            const int m_sub = static_cast<int>(sb.slices.size());
            if (op.slice_begin != expected_slice) return fail("slice_begin gap or overlap");
            if (op.slice_end <= op.slice_begin || op.slice_end > m_sub) return fail("invalid slice_end");
            if (op.dx_row_offset != expected_dx_off) return fail("dx_row_offset mismatch");
            const int seg_len = op.slice_end - op.slice_begin;
            if (static_cast<int>(op.local_slot_indices.size()) != seg_len) {
                return fail("local_slot_indices length mismatch");
            }
            for (int k = 0; k < seg_len; ++k) {
                const int slot_idx = op.local_slot_indices[static_cast<std::size_t>(k)];
                if (slot_idx < 0 || slot_idx >= static_cast<int>(ch.experts.size())) {
                    return fail("local_slot_indices out of bounds");
                }
                const SliceSpec& sl = sb.slices[static_cast<std::size_t>(op.slice_begin + k)];
                if (ch.experts[static_cast<std::size_t>(slot_idx)] != sl.expert_id) {
                    return fail("local slot expert mismatch");
                }
                expected_dx_off += sl.len;
            }
            const bool full_sb = (op.slice_begin == 0 && op.slice_end == m_sub);
            if (op.is_segmented == full_sb) return fail("is_segmented flag inconsistent");
            const bool completes_sb = (op.slice_end == m_sub);
            if (op.emit_gather_add != completes_sb) return fail("emit_gather_add inconsistent with slice_end");

            expected_slice = op.slice_end;
            if (completes_sb) {
                if (expected_dx_off != sb.total_rows) return fail("subbatch total_rows mismatch");
                ++gathered_sbs;
                ++expected_sb;
                while (expected_sb < static_cast<int>(subbatches.size()) &&
                       subbatches[static_cast<std::size_t>(expected_sb)].slices.empty()) {
                    ++expected_sb;
                }
                expected_slice = 0;
                expected_dx_off = 0;
            }
        }
    }

    if (expected_sb != static_cast<int>(subbatches.size()) || expected_slice != 0) {
        return fail("unconsumed subbatches or slices remain");
    }
    if (gathered_sbs != plan.total_subbatches) {
        return fail("total_subbatches count mismatch");
    }
    return true;
}

}  // namespace moe_turbo::prefill::aggregate
