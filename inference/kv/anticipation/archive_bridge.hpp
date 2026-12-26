#pragma once

#include "inference/kv/anticipation/cold_file_adapter.hpp"
#include "inference/kv/anticipation/config.hpp"
#include "inference/kv/anticipation/metrics.hpp"
#include "inference/kv/anticipation/scheduler.hpp"
#include "inference/kv/spill/archive.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <vector>

namespace moe_turbo::kv::anticipation {

// Adapts the scheduler to the same versioned blocks and IOCP handle as Archive.
class ArchiveAnticipationBridge {
public:
    ArchiveAnticipationBridge(const AnticipationConfig& config, ColdFile& file,
                              std::int32_t layers, std::int32_t chunks,
                              std::int32_t blocks_per_chunk, std::size_t block_bytes,
                              const std::vector<std::uint8_t>& stored,
                              const std::vector<std::uint32_t>& checksum)
        : config_(config),
          storage_adapter_(file),
          chunk_adapter_(layers, chunks, blocks_per_chunk, block_bytes, stored, checksum),
          scheduler_(config_, storage_adapter_, chunk_adapter_, chunk_adapter_) {}

    bool active() const noexcept { return scheduler_.active(); }
    const AnticipationConfig& config() const noexcept { return scheduler_.config(); }

    void on_sealed(std::int32_t layer, std::int32_t chunk) noexcept {
        chunk_adapter_.bump_version(layer, chunk);
    }

    void on_unsealed(std::int32_t layer, std::int32_t chunk) {
        chunk_adapter_.bump_version(layer, chunk);
        scheduler_.invalidate_chunk(layer, chunk);
    }

    void on_rewind_from_chunk(std::int32_t first_chunk) {
        chunk_adapter_.bump_from_chunk(first_chunk);
        scheduler_.invalidate_from_chunk(first_chunk);
    }

    void on_reset() {
        chunk_adapter_.bump_all();
        scheduler_.reset();
    }

    void on_vram_epoch_bump() { scheduler_.on_vram_epoch_bump(); }

    void drain_for_barrier() { (void)scheduler_.cancel_speculative(/*drain=*/true); }

    std::size_t submit_exact(std::int32_t layer, const std::int32_t* blocks, std::size_t count,
                             HintSource source = HintSource::exact_qkv_overlap) {
        return scheduler_.submit_exact(layer, blocks, count, source);
    }

    GatherSummary gather(std::int32_t layer, const std::int32_t* blocks, std::size_t count,
                         std::uint8_t* output, ExactLookahead exact_next = {},
                         std::int32_t next_qsa_layer = -1) {
        return scheduler_.gather(layer, blocks, count, output, exact_next, next_qsa_layer);
    }

    AnticipationMetrics metrics() const { return scheduler_.metrics(); }

    // The legacy "joined" field counts extra logical blocks per submitted I/O.
    // It is distinct from a late demand joining a pending prediction.
    void overlay_archive_stats(ArchiveStats& out) const {
        const auto m = scheduler_.metrics();
        out.requested = m.demand_blocks;
        out.reused = m.demand_reuse_hits;
        out.hints = m.total_issued();
        out.used = m.total_used();
        out.ready = m.demand_ready_hits;
        out.overlapped = m.overlapped_hints;
        out.reads = m.total_io_ops();
        out.hint_reads = m.anticipation_io_ops;
        out.bytes_read = m.total_io_bytes();
        out.joined = m.coalesced_blocks;
        out.shared = m.shared_demands;
    }

    void log_summary(std::FILE* out = stderr) const {
        if (active()) scheduler_.metrics().format_stderr(out);
    }

    void close() noexcept { scheduler_.close(); }

private:
    AnticipationConfig config_;
    ColdFileBlockAdapter storage_adapter_;
    ArchiveChunkAdapter chunk_adapter_;
    AnticipationScheduler scheduler_;
};

}  // namespace moe_turbo::kv::anticipation
