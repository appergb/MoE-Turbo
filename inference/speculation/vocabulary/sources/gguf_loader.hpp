#pragma once

#include "../classification/unicode_classifier.hpp"
#include "../domain/ports.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace moe_turbo::speculation::vocabulary {

namespace gguf_detail {

enum : std::uint32_t {
    kGgufU8 = 0,
    kGgufI8 = 1,
    kGgufU16 = 2,
    kGgufI16 = 3,
    kGgufU32 = 4,
    kGgufI32 = 5,
    kGgufF32 = 6,
    kGgufBool = 7,
    kGgufString = 8,
    kGgufArray = 9,
    kGgufU64 = 10,
    kGgufI64 = 11,
    kGgufF64 = 12,
};

inline std::size_t scalar_size(std::uint32_t t) noexcept {
    switch (t) {
    case kGgufU8:
    case kGgufI8:
    case kGgufBool: return 1;
    case kGgufU16:
    case kGgufI16: return 2;
    case kGgufU32:
    case kGgufI32:
    case kGgufF32: return 4;
    case kGgufU64:
    case kGgufI64:
    case kGgufF64: return 8;
    default: return 0;
    }
}

class FileReader {
public:
    explicit FileReader(const std::string& path) : in_(path, std::ios::binary) {
        if (!in_.is_open()) return;
        in_.seekg(0, std::ios::end);
        const std::streamoff end = in_.tellg();
        if (end < 0) return;
        size_ = static_cast<std::size_t>(end);
        in_.seekg(0, std::ios::beg);
        ok_ = in_.good();
    }

    bool ok() const noexcept { return ok_; }
    std::size_t remaining() const noexcept { return ok_ ? (size_ - pos_) : 0; }

    bool read_bytes(void* dst, std::size_t n) {
        if (!ok_ || n > size_ - pos_) {
            ok_ = false;
            return false;
        }
        if (n > 0) {
            in_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n));
            if (static_cast<std::size_t>(in_.gcount()) != n) {
                ok_ = false;
                return false;
            }
            pos_ += n;
        }
        return true;
    }

    bool skip_bytes(std::size_t n) {
        if (!ok_ || n > size_ - pos_) {
            ok_ = false;
            return false;
        }
        if (n > 0) {
            in_.seekg(static_cast<std::streamoff>(n), std::ios::cur);
            if (!in_.good()) {
                ok_ = false;
                return false;
            }
            pos_ += n;
        }
        return true;
    }

private:
    std::ifstream in_;
    std::size_t size_ = 0;
    std::size_t pos_ = 0;
    bool ok_ = false;
};

template <class T>
bool read_pod(FileReader& r, T& out) {
    return r.read_bytes(&out, sizeof(T));
}

inline bool read_string(FileReader& r, std::string& out, std::size_t max_len = (16u << 20)) {
    std::uint64_t len = 0;
    if (!read_pod(r, len) || len > max_len || len > r.remaining()) return false;
    out.resize(static_cast<std::size_t>(len));
    return len == 0 || r.read_bytes(out.data(), static_cast<std::size_t>(len));
}

inline bool skip_string(FileReader& r) {
    std::uint64_t len = 0;
    if (!read_pod(r, len) || len > r.remaining()) return false;
    return r.skip_bytes(static_cast<std::size_t>(len));
}

inline bool read_int_scalar(FileReader& r, std::uint32_t type, std::int64_t& out) {
    switch (type) {
    case kGgufU8: { std::uint8_t v = 0; if (!read_pod(r, v)) return false; out = v; return true; }
    case kGgufI8: { std::int8_t v = 0; if (!read_pod(r, v)) return false; out = v; return true; }
    case kGgufU16: { std::uint16_t v = 0; if (!read_pod(r, v)) return false; out = v; return true; }
    case kGgufI16: { std::int16_t v = 0; if (!read_pod(r, v)) return false; out = v; return true; }
    case kGgufU32: { std::uint32_t v = 0; if (!read_pod(r, v)) return false; out = v; return true; }
    case kGgufI32: { std::int32_t v = 0; if (!read_pod(r, v)) return false; out = v; return true; }
    case kGgufU64: {
        std::uint64_t v = 0;
        if (!read_pod(r, v) || v > static_cast<std::uint64_t>((std::numeric_limits<std::int64_t>::max)())) {
            return false;
        }
        out = static_cast<std::int64_t>(v);
        return true;
    }
    case kGgufI64: { std::int64_t v = 0; if (!read_pod(r, v)) return false; out = v; return true; }
    default: return false;
    }
}

inline bool skip_value(FileReader& r, std::uint32_t type, int depth = 0) {
    if (depth > 4) return false;
    const std::size_t sz = scalar_size(type);
    if (sz > 0) return r.skip_bytes(sz);
    if (type == kGgufString) return skip_string(r);
    if (type == kGgufArray) {
        std::uint32_t elem_type = 0;
        std::uint64_t count = 0;
        if (!read_pod(r, elem_type) || !read_pod(r, count)) return false;
        const std::size_t esz = scalar_size(elem_type);
        if (esz > 0) {
            if (count > r.remaining() / esz) return false;
            return r.skip_bytes(static_cast<std::size_t>(count) * esz);
        }
        if (elem_type == kGgufString) {
            if (count > r.remaining() / sizeof(std::uint64_t)) return false;
            for (std::uint64_t i = 0; i < count; ++i) {
                if (!skip_string(r)) return false;
            }
            return true;
        }
        if (elem_type == kGgufArray) {
            if (count > r.remaining() / (sizeof(std::uint32_t) + sizeof(std::uint64_t))) return false;
            for (std::uint64_t i = 0; i < count; ++i) {
                if (!skip_value(r, elem_type, depth + 1)) return false;
            }
            return true;
        }
        return false;
    }
    return false;
}

inline const std::array<std::int16_t, 324>& gpt2_unicode_to_byte() noexcept {
    static const std::array<std::int16_t, 324> kLut = [] {
        std::array<std::int16_t, 324> t{};
        t.fill(-1);
        std::array<bool, 256> direct{};
        for (int b = 0x21; b <= 0x7E; ++b) { direct[static_cast<std::size_t>(b)] = true; t[static_cast<std::size_t>(b)] = static_cast<std::int16_t>(b); }
        for (int b = 0xA1; b <= 0xAC; ++b) { direct[static_cast<std::size_t>(b)] = true; t[static_cast<std::size_t>(b)] = static_cast<std::int16_t>(b); }
        for (int b = 0xAE; b <= 0xFF; ++b) { direct[static_cast<std::size_t>(b)] = true; t[static_cast<std::size_t>(b)] = static_cast<std::int16_t>(b); }
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (!direct[static_cast<std::size_t>(b)]) {
                t[static_cast<std::size_t>(256 + n)] = static_cast<std::int16_t>(b);
                ++n;
            }
        }
        return t;
    }();
    return kLut;
}

inline std::string decode_gpt2_bytes(const std::string& tok) {
    const auto& lut = gpt2_unicode_to_byte();
    std::string out;
    out.reserve(tok.size());
    const auto* p = reinterpret_cast<const std::uint8_t*>(tok.data());
    std::size_t pos = 0;
    while (pos < tok.size()) {
        std::uint32_t cp = 0;
        if (!decode_utf8_next(p, tok.size(), pos, cp)) return tok;
        if (cp >= lut.size() || lut[cp] < 0) return tok;
        out.push_back(static_cast<char>(static_cast<std::uint8_t>(lut[cp])));
    }
    return out;
}

inline int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

inline std::string decode_spm_bytes(const std::string& tok, std::int32_t token_type, bool has_type) {
    if ((!has_type || token_type == 6) && tok.size() == 6 &&
        tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>') {
        const int hi = hex_nibble(tok[3]);
        const int lo = hex_nibble(tok[4]);
        if (hi >= 0 && lo >= 0) {
            return std::string(1, static_cast<char>((hi << 4) | lo));
        }
    }
    std::string out;
    out.reserve(tok.size());
    for (std::size_t i = 0; i < tok.size(); ++i) {
        if (i + 2 < tok.size() &&
            static_cast<std::uint8_t>(tok[i]) == 0xE2u &&
            static_cast<std::uint8_t>(tok[i + 1]) == 0x96u &&
            static_cast<std::uint8_t>(tok[i + 2]) == 0x81u) {
            out.push_back(' ');
            i += 2;
        } else {
            out.push_back(tok[i]);
        }
    }
    return out;
}

}  // namespace gguf_detail

/// Concrete IVocabSourceLoader reading ONLY GGUF v2/v3 metadata (`tokenizer.ggml.{model,pre,tokens,token_type}`).
/// Never reads tensor payloads; supports GPT-2 byte-level BPE (Qwen4) and SentencePiece GGUFs.
class GgufSourceLoader final : public IVocabSourceLoader {
public:
    static constexpr std::uint32_t kGgufMagic = 0x46554747u;  // "GGUF" LE

    bool supports(const std::string& path) const noexcept override {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        std::uint32_t magic = 0;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        return in.gcount() == static_cast<std::streamsize>(sizeof(magic)) && magic == kGgufMagic;
    }

    bool load(const std::string& path,
              std::int32_t expected_vocab_size,
              VocabClassificationData& out,
              std::string& err) const override {
        out = VocabClassificationData{};
        if (expected_vocab_size <= 0) {
            err = "gguf vocab load: expected_vocab_size must be positive";
            return false;
        }
        gguf_detail::FileReader r(path);
        if (!r.ok()) {
            err = "gguf vocab load: cannot open '" + path + "'";
            return false;
        }
        std::uint32_t magic = 0;
        std::uint32_t version = 0;
        std::uint64_t n_tensors = 0;
        std::uint64_t n_kv = 0;
        if (!gguf_detail::read_pod(r, magic) || !gguf_detail::read_pod(r, version) ||
            !gguf_detail::read_pod(r, n_tensors) || !gguf_detail::read_pod(r, n_kv)) {
            err = "gguf vocab load: truncated header";
            return false;
        }
        (void) n_tensors;
        if (magic != kGgufMagic || (version != 2u && version != 3u)) {
            err = "gguf vocab load: invalid GGUF magic or version";
            return false;
        }
        if (n_kv > r.remaining() / 12u) {
            err = "gguf vocab load: invalid KV count";
            return false;
        }

        std::string model_name;
        std::string pre_name;
        std::vector<std::string> raw_tokens;
        std::vector<std::int32_t> token_types;
        constexpr std::uint64_t kMaxVocab = 1u << 23;
        std::string key;

        for (std::uint64_t i = 0; i < n_kv; ++i) {
            if (!gguf_detail::read_string(r, key, 1u << 16)) {
                err = "gguf vocab load: truncated KV key";
                return false;
            }
            std::uint32_t vtype = 0;
            if (!gguf_detail::read_pod(r, vtype)) {
                err = "gguf vocab load: truncated KV type";
                return false;
            }
            if (key == "tokenizer.ggml.model" && vtype == gguf_detail::kGgufString) {
                if (!gguf_detail::read_string(r, model_name, 4096)) {
                    err = "gguf vocab load: truncated tokenizer.ggml.model";
                    return false;
                }
            } else if (key == "tokenizer.ggml.pre" && vtype == gguf_detail::kGgufString) {
                if (!gguf_detail::read_string(r, pre_name, 4096)) {
                    err = "gguf vocab load: truncated tokenizer.ggml.pre";
                    return false;
                }
            } else if (key == "tokenizer.ggml.tokens" && vtype == gguf_detail::kGgufArray) {
                std::uint32_t et = 0;
                std::uint64_t cnt = 0;
                if (!gguf_detail::read_pod(r, et) || !gguf_detail::read_pod(r, cnt) ||
                    et != gguf_detail::kGgufString || cnt == 0 || cnt > kMaxVocab ||
                    cnt > r.remaining() / sizeof(std::uint64_t)) {
                    err = "gguf vocab load: invalid tokenizer.ggml.tokens array";
                    return false;
                }
                raw_tokens.resize(static_cast<std::size_t>(cnt));
                for (std::uint64_t j = 0; j < cnt; ++j) {
                    if (!gguf_detail::read_string(r, raw_tokens[static_cast<std::size_t>(j)], 1u << 16)) {
                        err = "gguf vocab load: truncated token entry";
                        return false;
                    }
                }
            } else if (key == "tokenizer.ggml.token_type" && vtype == gguf_detail::kGgufArray) {
                std::uint32_t et = 0;
                std::uint64_t cnt = 0;
                if (!gguf_detail::read_pod(r, et) || !gguf_detail::read_pod(r, cnt)) {
                    err = "gguf vocab load: truncated token_type header";
                    return false;
                }
                const std::size_t esz = gguf_detail::scalar_size(et);
                if (esz == 0 || et == gguf_detail::kGgufF32 || et == gguf_detail::kGgufF64 ||
                    et == gguf_detail::kGgufBool || cnt > kMaxVocab || cnt > r.remaining() / esz) {
                    err = "gguf vocab load: invalid token_type array";
                    return false;
                }
                token_types.resize(static_cast<std::size_t>(cnt));
                for (std::uint64_t j = 0; j < cnt; ++j) {
                    std::int64_t tv = 0;
                    if (!gguf_detail::read_int_scalar(r, et, tv)) {
                        err = "gguf vocab load: truncated token_type element";
                        return false;
                    }
                    token_types[static_cast<std::size_t>(j)] = static_cast<std::int32_t>(tv);
                }
            } else {
                if (!gguf_detail::skip_value(r, vtype)) {
                    err = "gguf vocab load: failed skipping metadata value";
                    return false;
                }
            }
        }

        if (raw_tokens.empty()) {
            err = "gguf vocab load: tokenizer.ggml.tokens missing";
            return false;
        }
        if (static_cast<std::int64_t>(raw_tokens.size()) > static_cast<std::int64_t>(expected_vocab_size)) {
            err = "gguf vocab load: token array (" + std::to_string(raw_tokens.size()) +
                  ") exceeds expected_vocab_size (" + std::to_string(expected_vocab_size) + ")";
            return false;
        }
        if (static_cast<std::int64_t>(raw_tokens.size()) * 100LL <
            static_cast<std::int64_t>(expected_vocab_size) * 95LL) {
            err = "gguf vocab load: vocabulary coverage below 95%";
            return false;
        }

        const bool is_spm = (pre_name == "gemma4") || (!model_name.empty() && model_name != "gpt2");
        const bool has_types = !token_types.empty();
        out.vocab_size = expected_vocab_size;
        out.token_classes.assign(static_cast<std::size_t>(expected_vocab_size),
                                 static_cast<std::uint8_t>(TokenClass::Unknown));

        for (std::size_t i = 0; i < raw_tokens.size(); ++i) {
            const std::int32_t tt = (has_types && i < token_types.size()) ? token_types[i] : 1;
            TokenClass cls = TokenClass::Unknown;
            if (tt == 2 || tt == 3 || tt == 4 || tt == 5) {
                cls = TokenClass::Control;
            } else {
                const std::string decoded =
                    is_spm ? gguf_detail::decode_spm_bytes(raw_tokens[i], tt, has_types)
                           : gguf_detail::decode_gpt2_bytes(raw_tokens[i]);
                cls = classify_token_bytes(decoded);
            }
            out.token_classes[i] = static_cast<std::uint8_t>(cls);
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
        out.source_description = "gguf:" + path;
        return true;
    }
};

}  // namespace moe_turbo::speculation::vocabulary
