#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace moe_turbo::real_weights {

// Compact, dependency-free FIPS-180-4 SHA-256 for bitwise float output & manifest verification.
class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        state_ = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
        };
        bit_len_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (!data || len == 0) return;
        size_t offset = 0;
        if (buf_len_ > 0) {
            const size_t take = (len < (64u - buf_len_)) ? len : (64u - buf_len_);
            std::memcpy(buf_.data() + buf_len_, data, take);
            buf_len_ += take;
            offset += take;
            if (buf_len_ == 64u) {
                compress(buf_.data());
                bit_len_ += 512u;
                buf_len_ = 0;
            }
        }
        while (offset + 64u <= len) {
            compress(data + offset);
            bit_len_ += 512u;
            offset += 64u;
        }
        if (offset < len) {
            buf_len_ = len - offset;
            std::memcpy(buf_.data(), data + offset, buf_len_);
        }
    }

    void update_floats_le(const float* values, size_t count) noexcept {
        if (!values || count == 0) return;
        // Serialize canonical IEEE-754 little-endian bytes per float regardless of host endianness.
        uint8_t chunk[256];
        size_t pos = 0;
        for (size_t i = 0; i < count; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, values + i, sizeof(bits));
            chunk[pos + 0] = static_cast<uint8_t>(bits & 0xFFu);
            chunk[pos + 1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
            chunk[pos + 2] = static_cast<uint8_t>((bits >> 16) & 0xFFu);
            chunk[pos + 3] = static_cast<uint8_t>((bits >> 24) & 0xFFu);
            pos += 4u;
            if (pos == sizeof(chunk)) {
                update(chunk, pos);
                pos = 0;
            }
        }
        if (pos > 0) update(chunk, pos);
    }

    std::array<uint8_t, 32> digest() noexcept {
        const uint64_t total_bits = bit_len_ + static_cast<uint64_t>(buf_len_) * 8u;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            std::memset(buf_.data() + buf_len_, 0, 64u - buf_len_);
            compress(buf_.data());
            buf_len_ = 0;
        }
        std::memset(buf_.data() + buf_len_, 0, 56u - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56u + static_cast<size_t>(i)] =
                static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xFFu);
        }
        compress(buf_.data());
        std::array<uint8_t, 32> out{};
        for (size_t i = 0; i < 8u; ++i) {
            out[4u * i + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
            out[4u * i + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
            out[4u * i + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
            out[4u * i + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
        }
        reset();
        return out;
    }

    std::string hex_digest() noexcept {
        static constexpr char kHex[] = "0123456789abcdef";
        const auto d = digest();
        std::string s;
        s.resize(64u);
        for (size_t i = 0; i < 32u; ++i) {
            s[2u * i] = kHex[(d[i] >> 4) & 0xFu];
            s[2u * i + 1] = kHex[d[i] & 0xFu];
        }
        return s;
    }

    static std::string hash_bytes_hex(const uint8_t* data, size_t len) noexcept {
        Sha256 h;
        h.update(data, len);
        return h.hex_digest();
    }

    static std::string hash_floats_le_hex(const float* values, size_t count) noexcept {
        Sha256 h;
        h.update_floats_le(values, count);
        return h.hex_digest();
    }

private:
    static constexpr uint32_t rotr(uint32_t x, unsigned n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[4u * i + 0]) << 24) |
                   (static_cast<uint32_t>(block[4u * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4u * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4u * i + 3]);
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    uint64_t bit_len_ = 0;
    std::array<uint8_t, 64> buf_{};
    size_t buf_len_ = 0;
};

}  // namespace moe_turbo::real_weights
