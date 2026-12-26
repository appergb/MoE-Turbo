#pragma once

#include <cstddef>
#include <cstdint>

namespace moe_turbo::kv {

// CRC32C (Castagnoli, reflected polynomial 0x82F63B78). Small bitwise
// implementation: used once per header validation, not in any hot loop.
inline std::uint32_t crc32c(const std::uint8_t* data, std::size_t len) noexcept {
    std::uint32_t crc = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0x82F63B78u & (0u - (crc & 1u)));
    }
    return ~crc;
}

}  // namespace moe_turbo::kv
