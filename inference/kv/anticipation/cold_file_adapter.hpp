#pragma once

#include "inference/kv/anticipation/ports.hpp"
#include "inference/kv/cold/cold_file.hpp"
#include "inference/kv/cold/crc32c.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace moe_turbo::kv::anticipation {

inline IoStatus map_cold_error(ColdErrorCode code) noexcept {
    switch (code) {
        case ColdErrorCode::ok: return IoStatus::ok;
        case ColdErrorCode::busy: return IoStatus::busy;
        case ColdErrorCode::closed: return IoStatus::closed;
        case ColdErrorCode::cancelled: return IoStatus::cancelled;
        case ColdErrorCode::short_read: return IoStatus::short_read;
        case ColdErrorCode::short_write:
        case ColdErrorCode::io_error:
        case ColdErrorCode::bad_header:
        case ColdErrorCode::version_mismatch:
        case ColdErrorCode::checksum_mismatch:
        case ColdErrorCode::size_mismatch: return IoStatus::io_error;
    }
    return IoStatus::io_error;
}

inline std::uint32_t fast_block_crc32c(const std::uint8_t* data, std::size_t bytes) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    static const bool accelerated = [] {
        int cpu[4]{};
        __cpuid(cpu, 1);
        return (cpu[2] & (1 << 20)) != 0;
    }();
    if (accelerated && (bytes & 7u) == 0u) {
        std::uint64_t result = 0xffffffffu;
        for (std::size_t i = 0; i < bytes; i += 8) {
            std::uint64_t v = 0;
            std::memcpy(&v, data + i, sizeof(v));
            result = _mm_crc32_u64(result, v);
        }
        return ~static_cast<std::uint32_t>(result);
    }
#endif
    return crc32c(data, bytes);
}

// Adapter (Clean Architecture): binds BlockStoragePort directly to existing ColdFile
// (Windows unbuffered OVERLAPPED IOCP / POSIX pread worker pool).
class ColdFileBlockAdapter final : public BlockStoragePort {
public:
    explicit ColdFileBlockAdapter(ColdFile& file) noexcept : file_(file) {}

    IoSubmission try_read(std::uint64_t offset, AlignedBuffer buffer) override {
        ColdSubmission sub = file_.try_read(offset, std::move(buffer));
        IoSubmission out;
        out.id = sub.id;
        out.status = map_cold_error(sub.status.code);
        out.buffer = std::move(sub.buffer);
        return out;
    }

    std::size_t ready_count() const noexcept override { return file_.ready_count(); }

    bool poll(IoCompletion& out) override {
        ColdCompletion c;
        if (!file_.poll(c)) return false;
        out = convert(std::move(c));
        return true;
    }

    bool wait(IoCompletion& out) override {
        ColdCompletion c;
        if (!file_.wait(c)) return false;
        out = convert(std::move(c));
        return true;
    }

    bool cancel(IoRequestId id) override { return file_.cancel(id); }
    std::size_t cancel_all() override { return file_.cancel_all(); }

    std::uint64_t generation() const noexcept override { return file_.generation(); }
    std::uint64_t capacity_bytes() const noexcept override { return file_.capacity_bytes(); }
    std::size_t max_inflight() const noexcept override { return file_.max_inflight(); }
    bool unbuffered() const noexcept override { return file_.unbuffered(); }

private:
    static IoCompletion convert(ColdCompletion c) noexcept {
        IoCompletion out;
        out.id = c.id;
        out.offset = c.offset;
        out.bytes = c.bytes;
        out.bytes_transferred = static_cast<std::size_t>(c.status.bytes_transferred);
        out.status = map_cold_error(c.status.code);
        out.os_error = c.status.os_error;
        out.generation = c.generation;
        out.buffer = std::move(c.buffer);
        return out;
    }

    ColdFile& file_;
};

// Adapter (Clean Architecture): binds ChunkStatePort + ChecksumPort to an existing
// Archive's (stored_, checksum_) tables while maintaining monotonic per-chunk versions
// so stale completions from prior generations/rewinds can never be published.
class ArchiveChunkAdapter final : public ChunkStatePort, public ChecksumPort {
public:
    ArchiveChunkAdapter(std::int32_t layers, std::int32_t chunks, std::int32_t blocks_per_chunk,
                        std::size_t block_bytes, const std::vector<std::uint8_t>& stored,
                        const std::vector<std::uint32_t>& checksum)
        : layers_(layers),
          chunks_(chunks),
          blocks_per_chunk_(blocks_per_chunk),
          block_bytes_(block_bytes),
          chunk_bytes_(static_cast<std::uint64_t>(blocks_per_chunk) * block_bytes),
          stored_(stored),
          checksum_(checksum),
          versions_(static_cast<std::size_t>(layers) * static_cast<std::size_t>(chunks), 1u) {}

    bool is_sealed(std::int32_t layer, std::int32_t chunk) const noexcept override {
        if (layer < 0 || layer >= layers_ || chunk < 0 || chunk >= chunks_) return false;
        return stored_[flat(layer, chunk)] != 0;
    }

    std::uint64_t chunk_version(std::int32_t layer, std::int32_t chunk) const noexcept override {
        if (layer < 0 || layer >= layers_ || chunk < 0 || chunk >= chunks_) return 0;
        return versions_[flat(layer, chunk)];
    }

    std::uint64_t chunk_offset_bytes(std::int32_t layer,
                                     std::int32_t chunk) const noexcept override {
        return static_cast<std::uint64_t>(flat(layer, chunk)) * chunk_bytes_;
    }

    std::int32_t layer_count() const noexcept override { return layers_; }
    std::int32_t chunk_count() const noexcept override { return chunks_; }
    std::int32_t blocks_per_chunk() const noexcept override { return blocks_per_chunk_; }
    std::size_t block_bytes() const noexcept override { return block_bytes_; }

    bool verify(BlockKey key, const std::uint8_t* data, std::size_t bytes) const override {
        if (!data || bytes != block_bytes_ || key.layer < 0 || key.layer >= layers_ ||
            key.block < 0) {
            return false;
        }
        const std::int32_t chunk = key.block / blocks_per_chunk_;
        if (chunk < 0 || chunk >= chunks_) return false;
        const std::size_t idx =
            flat(key.layer, chunk) * static_cast<std::size_t>(blocks_per_chunk_) +
            static_cast<std::size_t>(key.block % blocks_per_chunk_);
        return fast_block_crc32c(data, bytes) == checksum_[idx];
    }

    void bump_version(std::int32_t layer, std::int32_t chunk) noexcept {
        if (layer >= 0 && layer < layers_ && chunk >= 0 && chunk < chunks_) {
            ++versions_[flat(layer, chunk)];
        }
    }

    void bump_from_chunk(std::int32_t first_chunk) noexcept {
        for (std::int32_t l = 0; l < layers_; ++l) {
            for (std::int32_t c = std::max<std::int32_t>(0, first_chunk); c < chunks_; ++c) {
                ++versions_[flat(l, c)];
            }
        }
    }

    void bump_all() noexcept {
        for (auto& v : versions_) ++v;
    }

private:
    std::size_t flat(std::int32_t layer, std::int32_t chunk) const noexcept {
        return static_cast<std::size_t>(layer) * static_cast<std::size_t>(chunks_) +
               static_cast<std::size_t>(chunk);
    }

    std::int32_t layers_ = 0;
    std::int32_t chunks_ = 0;
    std::int32_t blocks_per_chunk_ = 0;
    std::size_t block_bytes_ = 0;
    std::uint64_t chunk_bytes_ = 0;
    const std::vector<std::uint8_t>& stored_;
    const std::vector<std::uint32_t>& checksum_;
    std::vector<std::uint64_t> versions_;
};

}  // namespace moe_turbo::kv::anticipation
