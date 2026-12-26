#pragma once

#include "inference/kv/anticipation/metrics.hpp"
#include "inference/kv/anticipation/ports.hpp"
#include "inference/kv/cold/page_layout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace moe_turbo::kv::anticipation {

struct PlannedRequest {
    BlockKey key;
    std::int32_t destination = -1;  // >= 0 for real demand scatter index; -1 for anticipation
    HintSource source = HintSource::exact_substep;
    std::uint8_t priority = 2u;
};

struct ExtentMember {
    BlockKey key;
    std::int32_t destination = -1;
    HintSource source = HintSource::exact_substep;
    std::uint8_t priority = 0u;
    bool is_gap_bridge = false;
    std::size_t offset_in_buffer = 0;
};

struct CoalescedExtent {
    std::int32_t layer = 0;
    std::int32_t chunk = 0;
    std::int32_t first_block = 0;
    std::int32_t block_count = 0;
    std::uint64_t chunk_version = 0;
    std::uint64_t page_offset = 0;
    std::size_t page_bytes = 0;
    std::size_t gap_blocks = 0;
    std::size_t gap_bridge_bytes = 0;
    std::uint8_t max_priority = 0;
    bool has_demand = false;
    std::vector<ExtentMember> members;
};

// Pure domain planner: deduplicates, filters sealed blocks, sorts by physical LBA
// (layer, chunk, block), and coalesces contiguous or bounded-gap blocks within a
// single sealed chunk into 4 KiB-aligned NVMe extents.
// Never skips any demanded block, never alters demand scatter indices, and never
// bridges across unsealed chunks or layer/chunk boundaries.
class ExtentCoalescer {
public:
    static std::vector<CoalescedExtent> plan(const std::vector<PlannedRequest>& raw,
                                             const ChunkStatePort& chunks,
                                             std::size_t max_span,
                                             std::size_t max_gap_blocks,
                                             bool include_gap_members) {
        std::vector<CoalescedExtent> extents;
        if (raw.empty() || max_span == 0) return extents;

        const std::int32_t bpc = chunks.blocks_per_chunk();
        const std::size_t blk_bytes = chunks.block_bytes();
        if (bpc <= 0 || blk_bytes == 0) return extents;

        // Deduplicate while preserving demand destination and highest priority.
        std::unordered_map<BlockKey, PlannedRequest, BlockKeyHash> dedup;
        dedup.reserve(raw.size());
        for (const auto& r : raw) {
            if (r.key.layer < 0 || r.key.layer >= chunks.layer_count() || r.key.block < 0) {
                continue;
            }
            const std::int32_t c = r.key.block / bpc;
            if (c < 0 || c >= chunks.chunk_count() || !chunks.is_sealed(r.key.layer, c)) {
                continue;
            }
            auto it = dedup.find(r.key);
            if (it == dedup.end()) {
                dedup.emplace(r.key, r);
            } else {
                // Real demand always wins over anticipation; higher priority wins among hints.
                if (r.destination >= 0 && it->second.destination < 0) {
                    it->second = r;
                } else if (it->second.destination < 0 && r.priority > it->second.priority) {
                    it->second = r;
                }
            }
        }
        if (dedup.empty()) return extents;

        std::vector<PlannedRequest> sorted;
        sorted.reserve(dedup.size());
        for (const auto& kv : dedup) sorted.push_back(kv.second);
        std::sort(sorted.begin(), sorted.end(), [](const PlannedRequest& a, const PlannedRequest& b) {
            return a.key < b.key;
        });

        extents.reserve(sorted.size());
        std::size_t i = 0;
        while (i < sorted.size()) {
            const std::int32_t layer = sorted[i].key.layer;
            const std::int32_t chunk = sorted[i].key.block / bpc;
            const std::int32_t first_block = sorted[i].key.block;
            std::int32_t last_block = first_block;
            std::size_t j = i + 1;

            while (j < sorted.size()) {
                const BlockKey& next = sorted[j].key;
                if (next.layer != layer) break;
                if (next.block / bpc != chunk) break;
                const std::size_t gap = static_cast<std::size_t>(next.block - last_block - 1);
                const std::size_t span = static_cast<std::size_t>(next.block - first_block + 1);
                if (gap > max_gap_blocks || span > max_span) break;
                last_block = next.block;
                ++j;
            }

            const std::int32_t first_local = first_block % bpc;
            const std::int32_t block_count = last_block - first_block + 1;
            const BlockLocation loc = locate_packed_blocks(
                static_cast<std::uint64_t>(first_local),
                static_cast<std::uint64_t>(block_count),
                static_cast<std::uint64_t>(blk_bytes));

            CoalescedExtent ext;
            ext.layer = layer;
            ext.chunk = chunk;
            ext.first_block = first_block;
            ext.block_count = block_count;
            ext.chunk_version = chunks.chunk_version(layer, chunk);
            ext.page_offset = chunks.chunk_offset_bytes(layer, chunk) + loc.page_offset;
            ext.page_bytes = static_cast<std::size_t>(loc.page_bytes);
            ext.members.reserve(static_cast<std::size_t>(block_count));

            const std::size_t req_count = j - i;
            ext.gap_blocks = static_cast<std::size_t>(block_count) - req_count;
            ext.gap_bridge_bytes = ext.gap_blocks * blk_bytes;

            std::size_t cursor = i;
            for (std::int32_t b = first_block; b <= last_block; ++b) {
                const std::size_t off_in_buf =
                    static_cast<std::size_t>(loc.offset_in_page) +
                    static_cast<std::size_t>(b - first_block) * blk_bytes;
                if (cursor < j && sorted[cursor].key.block == b) {
                    const auto& req = sorted[cursor++];
                    ExtentMember m;
                    m.key = req.key;
                    m.destination = req.destination;
                    m.source = req.source;
                    m.priority = req.priority;
                    m.is_gap_bridge = false;
                    m.offset_in_buffer = off_in_buf;
                    if (req.destination >= 0) ext.has_demand = true;
                    if (req.priority > ext.max_priority) ext.max_priority = req.priority;
                    ext.members.push_back(m);
                } else if (include_gap_members) {
                    ExtentMember gap_m;
                    gap_m.key = BlockKey{layer, b};
                    gap_m.destination = -1;
                    gap_m.source = HintSource::gap_bridge;
                    gap_m.priority = source_priority(HintSource::gap_bridge);
                    gap_m.is_gap_bridge = true;
                    gap_m.offset_in_buffer = off_in_buf;
                    ext.members.push_back(gap_m);
                }
            }

            extents.push_back(std::move(ext));
            i = j;
        }
        return extents;
    }
};

}  // namespace moe_turbo::kv::anticipation
