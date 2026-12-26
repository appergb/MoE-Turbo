#pragma once

#include "../domain/ports.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace moe_turbo::speculation::vocabulary {

/// Verified compact binary token-class table format (`.dvcls`):
///   Bytes  0..7 : magic "MTVOCLS1" (8 bytes)
///   Bytes  8..11: format version = 1 (uint32 LE)
///   Bytes 12..15: vocab_size (uint32 LE)
///   Bytes 16..23: FNV-1a 64-bit checksum over payload bytes [24 .. 24 + vocab_size)
///   Bytes 24..  : vocab_size raw uint8 TokenClass values
///
/// Allows pre-generating and checksum-verifying the real Qwen4 classification table offline
/// (e.g. from tiktoken.model + tokenizer_config.json or GGUF) with instant < 1 ms load at startup.
class BinaryTableCodec final : public IVocabSourceLoader {
public:
    static constexpr char kMagic[8] = {'M', 'T', 'V', 'O', 'C', 'L', 'S', '1'};
    static constexpr std::uint32_t kVersion = 1u;
    static constexpr std::size_t kHeaderBytes = 24u;

    static std::uint64_t fnv1a64(const std::uint8_t* data, std::size_t n) noexcept {
        std::uint64_t h = 14695981039346656037ull;
        for (std::size_t i = 0; i < n; ++i) {
            h ^= static_cast<std::uint64_t>(data[i]);
            h *= 1099511628211ull;
        }
        return h;
    }

    static bool write_file(const std::string& path,
                           const VocabClassificationData& data,
                           std::string& err) {
        if (!data.valid()) {
            err = "dvcls write: invalid VocabClassificationData";
            return false;
        }
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) {
            err = "dvcls write: cannot open '" + path + "'";
            return false;
        }
        std::uint8_t hdr[kHeaderBytes] = {};
        std::memcpy(hdr, kMagic, 8u);
        write_u32_le(hdr + 8u, kVersion);
        write_u32_le(hdr + 12u, static_cast<std::uint32_t>(data.vocab_size));
        const std::uint64_t hash = fnv1a64(data.token_classes.data(), data.token_classes.size());
        write_u64_le(hdr + 16u, hash);
        out.write(reinterpret_cast<const char*>(hdr), static_cast<std::streamsize>(kHeaderBytes));
        out.write(reinterpret_cast<const char*>(data.token_classes.data()),
                  static_cast<std::streamsize>(data.token_classes.size()));
        if (!out.good()) {
            err = "dvcls write: failed writing '" + path + "'";
            return false;
        }
        return true;
    }

    bool supports(const std::string& path) const noexcept override {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        char magic[8] = {};
        in.read(magic, 8);
        return in.gcount() == 8 && std::memcmp(magic, kMagic, 8u) == 0;
    }

    bool load(const std::string& path,
              std::int32_t expected_vocab_size,
              VocabClassificationData& out,
              std::string& err) const override {
        out = VocabClassificationData{};
        if (expected_vocab_size <= 0) {
            err = "dvcls load: expected_vocab_size must be positive";
            return false;
        }
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) {
            err = "dvcls load: cannot open '" + path + "'";
            return false;
        }
        const std::streamoff sz = in.tellg();
        if (sz < static_cast<std::streamoff>(kHeaderBytes)) {
            err = "dvcls load: file truncated";
            return false;
        }
        in.seekg(0, std::ios::beg);
        std::uint8_t hdr[kHeaderBytes] = {};
        in.read(reinterpret_cast<char*>(hdr), static_cast<std::streamsize>(kHeaderBytes));
        if (in.gcount() != static_cast<std::streamsize>(kHeaderBytes) ||
            std::memcmp(hdr, kMagic, 8u) != 0) {
            err = "dvcls load: invalid magic";
            return false;
        }
        const std::uint32_t version = read_u32_le(hdr + 8u);
        if (version != kVersion) {
            err = "dvcls load: unsupported format version " + std::to_string(version);
            return false;
        }
        const std::uint32_t vocab_size = read_u32_le(hdr + 12u);
        if (static_cast<std::int64_t>(vocab_size) != static_cast<std::int64_t>(expected_vocab_size)) {
            err = "dvcls load: vocab size mismatch (file=" + std::to_string(vocab_size) +
                  ", expected=" + std::to_string(expected_vocab_size) + ")";
            return false;
        }
        if (static_cast<std::uint64_t>(sz) != kHeaderBytes + static_cast<std::uint64_t>(vocab_size)) {
            err = "dvcls load: payload size mismatch";
            return false;
        }
        const std::uint64_t expect_hash = read_u64_le(hdr + 16u);
        std::vector<std::uint8_t> payload(vocab_size);
        in.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(vocab_size));
        if (in.gcount() != static_cast<std::streamsize>(vocab_size)) {
            err = "dvcls load: failed reading payload";
            return false;
        }
        if (fnv1a64(payload.data(), payload.size()) != expect_hash) {
            err = "dvcls load: integrity checksum mismatch";
            return false;
        }

        out.vocab_size = static_cast<std::int32_t>(vocab_size);
        out.token_classes = std::move(payload);
        for (std::uint8_t raw : out.token_classes) {
            if (raw > static_cast<std::uint8_t>(TokenClass::Unknown)) {
                out = VocabClassificationData{};
                err = "dvcls load: invalid TokenClass value in payload";
                return false;
            }
            const auto cls = static_cast<TokenClass>(raw);
            if (cls != TokenClass::Unknown) ++out.decoded_count;
            switch (cls) {
            case TokenClass::Control: ++out.control_count; break;
            case TokenClass::NarrowAscii:
            case TokenClass::WideAscii: ++out.ascii_count; break;
            case TokenClass::Cjk: ++out.cjk_count; break;
            case TokenClass::NonAsciiOther: ++out.non_ascii_other_count; break;
            case TokenClass::PartialUtf8: ++out.partial_utf8_count; break;
            case TokenClass::Unknown: break;
            }
        }
        if (out.decoded_count * 100LL < static_cast<std::int64_t>(expected_vocab_size) * 95LL) {
            out = VocabClassificationData{};
            err = "dvcls load: decoded token coverage below 95%";
            return false;
        }
        out.source_description = "dvcls:" + path;
        return true;
    }

private:
    static void write_u32_le(std::uint8_t* p, std::uint32_t v) noexcept {
        p[0] = static_cast<std::uint8_t>(v & 0xFFu);
        p[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
        p[2] = static_cast<std::uint8_t>((v >> 16) & 0xFFu);
        p[3] = static_cast<std::uint8_t>((v >> 24) & 0xFFu);
    }
    static void write_u64_le(std::uint8_t* p, std::uint64_t v) noexcept {
        write_u32_le(p, static_cast<std::uint32_t>(v & 0xFFFFFFFFull));
        write_u32_le(p + 4, static_cast<std::uint32_t>(v >> 32));
    }
    static std::uint32_t read_u32_le(const std::uint8_t* p) noexcept {
        return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
               (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
    }
    static std::uint64_t read_u64_le(const std::uint8_t* p) noexcept {
        return static_cast<std::uint64_t>(read_u32_le(p)) |
               (static_cast<std::uint64_t>(read_u32_le(p + 4)) << 32);
    }
};

}  // namespace moe_turbo::speculation::vocabulary
