#pragma once

#include "inference/kv/cold/aligned_buffer.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>

namespace moe_turbo::kv::anticipation {

struct BlockKey {
    std::int32_t layer = 0;
    std::int32_t block = 0;

    bool operator==(const BlockKey& other) const noexcept {
        return layer == other.layer && block == other.block;
    }
    bool operator!=(const BlockKey& other) const noexcept { return !(*this == other); }
    bool operator<(const BlockKey& other) const noexcept {
        return layer < other.layer || (layer == other.layer && block < other.block);
    }
};

struct BlockKeyHash {
    std::size_t operator()(const BlockKey& k) const noexcept {
        const std::uint64_t x =
            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.layer)) << 32) |
            static_cast<std::uint32_t>(k.block);
        // SplitMix64 finalizer for low-collision hash table distribution.
        std::uint64_t h = x + 0x9E3779B97F4A7C15ull;
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
        return static_cast<std::size_t>(h ^ (h >> 31));
    }
};

using IoRequestId = std::uint64_t;

enum class IoStatus : std::uint8_t {
    ok = 0,
    busy,
    closed,
    cancelled,
    short_read,
    io_error,
};

struct IoSubmission {
    IoRequestId id = 0;
    IoStatus status = IoStatus::ok;
    AlignedBuffer buffer;  // Returned intact on busy/closed rejection

    explicit operator bool() const noexcept { return id != 0 && status == IoStatus::ok; }
};

struct IoCompletion {
    IoRequestId id = 0;
    std::uint64_t offset = 0;
    std::size_t bytes = 0;
    std::size_t bytes_transferred = 0;
    IoStatus status = IoStatus::ok;
    std::uint32_t os_error = 0;
    std::uint64_t generation = 0;
    AlignedBuffer buffer;

    bool ok() const noexcept {
        return status == IoStatus::ok && bytes > 0 && bytes_transferred == bytes &&
               buffer.size() == bytes;
    }
};

// Port 1 (DIP): Asynchronous page-aligned block storage (e.g., ColdFile IOCP or test double).
class BlockStoragePort {
public:
    virtual ~BlockStoragePort() = default;

    virtual IoSubmission try_read(std::uint64_t offset, AlignedBuffer buffer) = 0;
    virtual std::size_t ready_count() const noexcept = 0;
    virtual bool poll(IoCompletion& out) = 0;
    virtual bool wait(IoCompletion& out) = 0;
    virtual bool cancel(IoRequestId id) = 0;
    virtual std::size_t cancel_all() = 0;

    virtual std::uint64_t generation() const noexcept = 0;
    virtual std::uint64_t capacity_bytes() const noexcept = 0;
    virtual std::size_t max_inflight() const noexcept = 0;
    virtual bool unbuffered() const noexcept = 0;
};

// Port 2 (DIP): Read-only geometry and chunk residency/version state.
// Chunk versions advance monotonically on every seal/unseal/invalidate/reset so
// late completions from an earlier chunk generation are never published.
class ChunkStatePort {
public:
    virtual ~ChunkStatePort() = default;

    virtual bool is_sealed(std::int32_t layer, std::int32_t chunk) const noexcept = 0;
    virtual std::uint64_t chunk_version(std::int32_t layer, std::int32_t chunk) const noexcept = 0;
    virtual std::uint64_t chunk_offset_bytes(std::int32_t layer,
                                             std::int32_t chunk) const noexcept = 0;

    virtual std::int32_t layer_count() const noexcept = 0;
    virtual std::int32_t chunk_count() const noexcept = 0;
    virtual std::int32_t blocks_per_chunk() const noexcept = 0;
    virtual std::size_t block_bytes() const noexcept = 0;
};

// Port 3 (DIP): Per-block integrity verification (e.g., CRC32C against Archive's checksum table).
class ChecksumPort {
public:
    virtual ~ChecksumPort() = default;

    virtual bool verify(BlockKey key, const std::uint8_t* data, std::size_t bytes) const = 0;
};

}  // namespace moe_turbo::kv::anticipation
