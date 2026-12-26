#pragma once

#include "../classification/unicode_classifier.hpp"
#include "../domain/ports.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace moe_turbo::speculation::vocabulary {

namespace detail {

inline const std::array<std::int8_t, 256>& base64_decode_lut() noexcept {
    static const std::array<std::int8_t, 256> kLut = [] {
        std::array<std::int8_t, 256> t{};
        t.fill(-1);
        for (int i = 0; i < 26; ++i) t[static_cast<std::size_t>('A' + i)] = static_cast<std::int8_t>(i);
        for (int i = 0; i < 26; ++i) t[static_cast<std::size_t>('a' + i)] = static_cast<std::int8_t>(26 + i);
        for (int i = 0; i < 10; ++i) t[static_cast<std::size_t>('0' + i)] = static_cast<std::int8_t>(52 + i);
        t[static_cast<std::size_t>('+')] = 62;
        t[static_cast<std::size_t>('/')] = 63;
        return t;
    }();
    return kLut;
}

inline bool decode_base64_strict(const char* src, std::size_t len, std::vector<std::uint8_t>& out) {
    out.clear();
    if (len == 0 || (len & 3u) != 0u) return false;
    const auto& lut = base64_decode_lut();
    out.reserve((len / 4u) * 3u);

    for (std::size_t i = 0; i < len; i += 4u) {
        const unsigned char c0 = static_cast<unsigned char>(src[i]);
        const unsigned char c1 = static_cast<unsigned char>(src[i + 1]);
        const unsigned char c2 = static_cast<unsigned char>(src[i + 2]);
        const unsigned char c3 = static_cast<unsigned char>(src[i + 3]);

        const std::int8_t v0 = lut[c0];
        const std::int8_t v1 = lut[c1];
        if (v0 < 0 || v1 < 0) return false;

        const bool pad2 = (c2 == '=');
        const bool pad3 = (c3 == '=');
        if (pad2 && !pad3) return false;
        if ((pad2 || pad3) && (i + 4u != len)) return false;

        const std::int8_t v2 = pad2 ? 0 : lut[c2];
        const std::int8_t v3 = pad3 ? 0 : lut[c3];
        if ((!pad2 && v2 < 0) || (!pad3 && v3 < 0)) return false;

        const std::uint32_t triple = (static_cast<std::uint32_t>(v0) << 18) |
                                     (static_cast<std::uint32_t>(v1) << 12) |
                                     (static_cast<std::uint32_t>(v2) << 6) |
                                     static_cast<std::uint32_t>(v3);
        out.push_back(static_cast<std::uint8_t>((triple >> 16) & 0xFFu));
        if (!pad2) out.push_back(static_cast<std::uint8_t>((triple >> 8) & 0xFFu));
        if (!pad3) out.push_back(static_cast<std::uint8_t>(triple & 0xFFu));
    }
    return !out.empty();
}

/// Minimal strict JSON scanner to extract numeric keys inside `"added_tokens_decoder": { "<id>": { ... }, ... }`.
/// Avoids any regex or third-party JSON dependency and ignores nested keys cleanly by tracking brace depth.
inline void parse_added_token_ids_from_tokenizer_config(const std::string& json_text,
                                                        std::int32_t vocab_size,
                                                        std::vector<std::int32_t>& out_ids) {
    out_ids.clear();
    const std::size_t n = json_text.size();
    auto skip_ws = [&](std::size_t& p) {
        while (p < n && (json_text[p] == ' ' || json_text[p] == '\t' || json_text[p] == '\r' || json_text[p] == '\n')) {
            ++p;
        }
    };
    auto read_json_string = [&](std::size_t& p, std::string& s) -> bool {
        if (p >= n || json_text[p] != '"') return false;
        ++p;
        s.clear();
        while (p < n) {
            const char c = json_text[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= n) return false;
                s.push_back(json_text[p++]);
            } else {
                s.push_back(c);
            }
        }
        return false;
    };

    const std::string needle = "\"added_tokens_decoder\"";
    std::size_t pos = json_text.find(needle);
    if (pos == std::string::npos) return;
    pos += needle.size();
    skip_ws(pos);
    if (pos >= n || json_text[pos] != ':') return;
    ++pos;
    skip_ws(pos);
    if (pos >= n || json_text[pos] != '{') return;
    ++pos;

    int depth = 1;
    std::string tok;
    while (pos < n && depth > 0) {
        skip_ws(pos);
        if (pos >= n) break;
        const char c = json_text[pos];
        if (c == '"') {
            if (!read_json_string(pos, tok)) return;
            skip_ws(pos);
            // Direct child key inside added_tokens_decoder object (depth == 1) followed by ':'
            if (depth == 1 && pos < n && json_text[pos] == ':') {
                bool digits_only = !tok.empty() && tok.size() <= 9;
                std::int64_t id = 0;
                for (char ch : tok) {
                    if (ch < '0' || ch > '9') {
                        digits_only = false;
                        break;
                    }
                    id = id * 10 + (ch - '0');
                }
                if (digits_only && id >= 0 && id < static_cast<std::int64_t>(vocab_size)) {
                    out_ids.push_back(static_cast<std::int32_t>(id));
                }
            }
        } else if (c == '{') {
            ++depth;
            ++pos;
        } else if (c == '}') {
            --depth;
            ++pos;
        } else {
            ++pos;
        }
    }
}

}  // namespace detail

/// Concrete IVocabSourceLoader for Qwen4's native `tiktoken.model` (+ optional sibling `tokenizer_config.json`).
/// Decodes every base64 BPE token entry to its exact raw byte sequence and classifies every codepoint via
/// `classify_token_bytes()` without any hardcoded CJK token ID ranges.
class TiktokenSourceLoader final : public IVocabSourceLoader {
public:
    bool supports(const std::string& path) const noexcept override {
        if (path.empty()) return false;
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            // Reject GGUF / .dvcls binary headers immediately.
            if (line.size() >= 4 && line[0] == 'G' && line[1] == 'G' && line[2] == 'U' && line[3] == 'F') return false;
            if (line.size() >= 8 && line.compare(0, 8, "MTVOCLS1") == 0) return false;
            const std::size_t sp = line.find(' ');
            if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size()) return false;
            std::vector<std::uint8_t> tmp;
            if (!detail::decode_base64_strict(line.data(), sp, tmp)) return false;
            for (std::size_t i = sp + 1; i < line.size(); ++i) {
                if (line[i] < '0' || line[i] > '9') return false;
            }
            return true;
        }
        return false;
    }

    bool load(const std::string& path,
              std::int32_t expected_vocab_size,
              VocabClassificationData& out,
              std::string& err) const override {
        out = VocabClassificationData{};
        if (expected_vocab_size <= 0) {
            err = "tiktoken load: expected_vocab_size must be positive";
            return false;
        }
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            err = "tiktoken load: cannot open '" + path + "'";
            return false;
        }

        out.vocab_size = expected_vocab_size;
        out.token_classes.assign(static_cast<std::size_t>(expected_vocab_size),
                                 static_cast<std::uint8_t>(TokenClass::Unknown));
        std::vector<std::uint8_t> seen(static_cast<std::size_t>(expected_vocab_size), 0u);
        std::vector<std::uint8_t> raw_bytes;
        std::string line;
        std::size_t line_no = 0;

        while (std::getline(in, line)) {
            ++line_no;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;

            const std::size_t sp = line.find(' ');
            if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size()) {
                out = VocabClassificationData{};
                err = "tiktoken load: malformed line " + std::to_string(line_no);
                return false;
            }
            if (!detail::decode_base64_strict(line.data(), sp, raw_bytes)) {
                out = VocabClassificationData{};
                err = "tiktoken load: invalid base64 on line " + std::to_string(line_no);
                return false;
            }
            std::int64_t rank = 0;
            if (line.size() - (sp + 1) > 9u) {
                out = VocabClassificationData{};
                err = "tiktoken load: rank overflow on line " + std::to_string(line_no);
                return false;
            }
            for (std::size_t i = sp + 1; i < line.size(); ++i) {
                const char ch = line[i];
                if (ch < '0' || ch > '9') {
                    out = VocabClassificationData{};
                    err = "tiktoken load: invalid rank on line " + std::to_string(line_no);
                    return false;
                }
                rank = rank * 10 + (ch - '0');
            }
            if (rank < 0 || rank >= static_cast<std::int64_t>(expected_vocab_size)) {
                out = VocabClassificationData{};
                err = "tiktoken load: token id " + std::to_string(rank) +
                      " out of range [0, " + std::to_string(expected_vocab_size) + ")";
                return false;
            }
            if (seen[static_cast<std::size_t>(rank)]) {
                out = VocabClassificationData{};
                err = "tiktoken load: duplicate token id " + std::to_string(rank);
                return false;
            }
            seen[static_cast<std::size_t>(rank)] = 1u;

            const TokenClass cls = classify_token_bytes(raw_bytes.data(), raw_bytes.size());
            out.token_classes[static_cast<std::size_t>(rank)] = static_cast<std::uint8_t>(cls);
            ++out.decoded_count;
            switch (cls) {
            case TokenClass::NarrowAscii:
            case TokenClass::WideAscii: ++out.ascii_count; break;
            case TokenClass::Cjk: ++out.cjk_count; break;
            case TokenClass::NonAsciiOther: ++out.non_ascii_other_count; break;
            case TokenClass::PartialUtf8: ++out.partial_utf8_count; break;
            case TokenClass::Control: ++out.control_count; break;
            case TokenClass::Unknown: break;
            }
        }

        // Optional sibling tokenizer_config.json supplies verified special/control token IDs.
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path cfg_path = fs::path(path).parent_path() / "tokenizer_config.json";
        if (fs::is_regular_file(cfg_path, ec)) {
            std::ifstream cf(cfg_path, std::ios::binary);
            if (cf) {
                const std::string cfg_text((std::istreambuf_iterator<char>(cf)),
                                           std::istreambuf_iterator<char>());
                std::vector<std::int32_t> special_ids;
                detail::parse_added_token_ids_from_tokenizer_config(cfg_text, expected_vocab_size, special_ids);
                for (std::int32_t sid : special_ids) {
                    const std::size_t idx = static_cast<std::size_t>(sid);
                    if (!seen[idx]) {
                        seen[idx] = 1u;
                        out.token_classes[idx] = static_cast<std::uint8_t>(TokenClass::Control);
                        ++out.decoded_count;
                        ++out.control_count;
                    }
                }
            }
        }

        // Strict coverage gate: refuse mismatched tokenizers (e.g. 128K vocab supplied for 248K model).
        if (out.decoded_count * 100LL < static_cast<std::int64_t>(expected_vocab_size) * 95LL) {
            err = "tiktoken load: vocabulary coverage too low (" + std::to_string(out.decoded_count) +
                  "/" + std::to_string(expected_vocab_size) + ", require >= 95%)";
            out = VocabClassificationData{};
            return false;
        }
        out.source_description = "tiktoken:" + path;
        return true;
    }
};

}  // namespace moe_turbo::speculation::vocabulary
