#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace moe_turbo::kv {

// Cold-tier I/O granularity. Every ColdFile payload offset, request length and
// aligned buffer address is a multiple of kPageBytes. 4096 satisfies both
// 512-byte and 4096-byte logical sector volumes for Windows unbuffered I/O.
inline constexpr std::size_t kPageBytes = 4096;

inline constexpr bool is_page_aligned(std::uint64_t value) noexcept {
    return (value & (static_cast<std::uint64_t>(kPageBytes) - 1u)) == 0u;
}

inline constexpr bool is_page_multiple(std::uint64_t bytes) noexcept {
    return bytes > 0u && is_page_aligned(bytes);
}

namespace detail {

inline std::uint64_t checked_add(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a)
        throw std::overflow_error("kv::layout: uint64 addition overflows");
    return a + b;
}

inline std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b) {
    if (a != 0u && b > std::numeric_limits<std::uint64_t>::max() / a)
        throw std::overflow_error("kv::layout: uint64 multiplication overflows");
    return a * b;
}

inline std::uint64_t round_up_pages(std::uint64_t bytes) {
    constexpr std::uint64_t kMask = static_cast<std::uint64_t>(kPageBytes) - 1u;
    if (bytes > std::numeric_limits<std::uint64_t>::max() - kMask)
        throw std::overflow_error("kv::layout: page rounding overflows");
    return (bytes + kMask) & ~kMask;
}

}  // namespace detail

// A payload-relative byte range that starts and ends on page boundaries.
struct AlignedPageRange {
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
};

inline bool operator==(const AlignedPageRange& a, const AlignedPageRange& b) noexcept {
    return a.offset == b.offset && a.bytes == b.bytes;
}

inline bool operator!=(const AlignedPageRange& a, const AlignedPageRange& b) noexcept {
    return !(a == b);
}

// Lookup result for a logical byte span: no data, no ownership. Callers read
// `page_offset .. page_offset + page_bytes` (page aligned) into an AlignedBuffer
// and find the requested bytes at `byte_offset - page_offset` inside it.
struct BlockLocation {
    std::uint64_t byte_offset = 0;     // exact first payload byte
    std::uint64_t byte_len = 0;        // exact requested payload bytes
    std::uint64_t page_offset = 0;     // page-aligned first byte of the covering range
    std::uint64_t page_bytes = 0;      // page-aligned covering length (may include neighbours)
    std::uint32_t offset_in_page = 0;  // byte_offset - page_offset, < kPageBytes
    std::uint64_t page_count = 0;      // page_bytes / kPageBytes
};

inline bool operator==(const BlockLocation& a, const BlockLocation& b) noexcept {
    return a.byte_offset == b.byte_offset && a.byte_len == b.byte_len &&
           a.page_offset == b.page_offset && a.page_bytes == b.page_bytes &&
           a.offset_in_page == b.offset_in_page && a.page_count == b.page_count;
}

inline bool operator!=(const BlockLocation& a, const BlockLocation& b) noexcept {
    return !(a == b);
}

// Smallest page-aligned range covering [byte_offset, byte_offset + byte_len).
// byte_len must be > 0. Throws std::overflow_error on uint64 overflow and
// std::invalid_argument for an empty range.
inline AlignedPageRange cover_pages(std::uint64_t byte_offset, std::uint64_t byte_len) {
    if (byte_len == 0u) throw std::invalid_argument("kv::cover_pages: empty byte range");
    const std::uint64_t end = detail::checked_add(byte_offset, byte_len);
    const std::uint64_t page_offset =
        byte_offset & ~(static_cast<std::uint64_t>(kPageBytes) - 1u);
    const std::uint64_t page_end = detail::round_up_pages(end);
    return {page_offset, page_end - page_offset};
}

// Continuously packed logical blocks: block i occupies [i * block_bytes, (i+1) * block_bytes)
// with no per-block padding, so payload bytes are stored verbatim and in order.
// A 4-cell Q8_0 QSA block is 4 * 1088 = 4352 bytes: 16 blocks fill exactly 17 pages.
// The covering page range of a single block can overlap its neighbours; writes
// must batch whole page ranges, reads may read the covering range and copy out
// `byte_len` bytes starting at `offset_in_page`.
inline BlockLocation locate_packed_blocks(std::uint64_t first_block, std::uint64_t block_count,
                                          std::uint64_t block_bytes) {
    if (block_bytes == 0u) throw std::invalid_argument("kv::locate_packed_blocks: zero block_bytes");
    if (block_count == 0u) throw std::invalid_argument("kv::locate_packed_blocks: zero block_count");
    const std::uint64_t byte_offset = detail::checked_mul(first_block, block_bytes);
    const std::uint64_t byte_len = detail::checked_mul(block_count, block_bytes);
    const AlignedPageRange cover = cover_pages(byte_offset, byte_len);
    BlockLocation loc;
    loc.byte_offset = byte_offset;
    loc.byte_len = byte_len;
    loc.page_offset = cover.offset;
    loc.page_bytes = cover.bytes;
    loc.offset_in_page = static_cast<std::uint32_t>(byte_offset - cover.offset);
    loc.page_count = cover.bytes / static_cast<std::uint64_t>(kPageBytes);
    return loc;
}

// Sorts and merges page ranges that overlap or touch, so a batch read of
// several blocks touches each needed page once. Inputs must be non-empty and
// page aligned; throws std::invalid_argument otherwise.
inline std::vector<AlignedPageRange> coalesce_pages(std::vector<AlignedPageRange> ranges) {
    for (const AlignedPageRange& r : ranges) {
        if (r.bytes == 0u || !is_page_aligned(r.offset) || !is_page_aligned(r.bytes))
            throw std::invalid_argument("kv::coalesce_pages: range must be non-empty and page aligned");
        (void)detail::checked_add(r.offset, r.bytes);
    }
    std::sort(ranges.begin(), ranges.end(), [](const AlignedPageRange& a, const AlignedPageRange& b) {
        return a.offset < b.offset || (a.offset == b.offset && a.bytes < b.bytes);
    });
    std::vector<AlignedPageRange> merged;
    merged.reserve(ranges.size());
    for (const AlignedPageRange& r : ranges) {
        if (!merged.empty()) {
            AlignedPageRange& last = merged.back();
            const std::uint64_t last_end = last.offset + last.bytes;
            // Touch or overlap: gap is zero because both sides are page aligned.
            if (r.offset <= last_end) {
                const std::uint64_t r_end = r.offset + r.bytes;
                if (r_end > last_end) last.bytes = r_end - last.offset;
                continue;
            }
        }
        merged.push_back(r);
    }
    return merged;
}

}  // namespace moe_turbo::kv
