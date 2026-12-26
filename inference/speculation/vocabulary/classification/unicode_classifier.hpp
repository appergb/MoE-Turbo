#pragma once

#include "../domain/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace moe_turbo::speculation::vocabulary {

/// Strict RFC 3629 UTF-8 codepoint decoder.
/// Rejects truncated sequences, lone continuation bytes, overlong encodings, UTF-16 surrogates,
/// and codepoints above U+10FFFF.
inline bool decode_utf8_next(const std::uint8_t* data, std::size_t len, std::size_t& pos, std::uint32_t& cp) noexcept {
    if (pos >= len) return false;
    const std::uint8_t c0 = data[pos];
    if (c0 < 0x80u) {
        cp = c0;
        pos += 1;
        return true;
    }
    if ((c0 & 0xE0u) == 0xC0u) {
        if (pos + 1 >= len) return false;
        const std::uint8_t c1 = data[pos + 1];
        if ((c1 & 0xC0u) != 0x80u) return false;
        const std::uint32_t v = (static_cast<std::uint32_t>(c0 & 0x1Fu) << 6) | static_cast<std::uint32_t>(c1 & 0x3Fu);
        if (v < 0x80u) return false;  // overlong
        cp = v;
        pos += 2;
        return true;
    }
    if ((c0 & 0xF0u) == 0xE0u) {
        if (pos + 2 >= len) return false;
        const std::uint8_t c1 = data[pos + 1];
        const std::uint8_t c2 = data[pos + 2];
        if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
        const std::uint32_t v = (static_cast<std::uint32_t>(c0 & 0x0Fu) << 12) |
                                (static_cast<std::uint32_t>(c1 & 0x3Fu) << 6) |
                                static_cast<std::uint32_t>(c2 & 0x3Fu);
        if (v < 0x800u || (v >= 0xD800u && v <= 0xDFFFu)) return false;  // overlong or surrogate
        cp = v;
        pos += 3;
        return true;
    }
    if ((c0 & 0xF8u) == 0xF0u) {
        if (pos + 3 >= len) return false;
        const std::uint8_t c1 = data[pos + 1];
        const std::uint8_t c2 = data[pos + 2];
        const std::uint8_t c3 = data[pos + 3];
        if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) return false;
        const std::uint32_t v = (static_cast<std::uint32_t>(c0 & 0x07u) << 18) |
                                (static_cast<std::uint32_t>(c1 & 0x3Fu) << 12) |
                                (static_cast<std::uint32_t>(c2 & 0x3Fu) << 6) |
                                static_cast<std::uint32_t>(c3 & 0x3Fu);
        if (v < 0x10000u || v > 0x10FFFFu) return false;  // overlong or out of Unicode range
        cp = v;
        pos += 4;
        return true;
    }
    return false;
}

/// Complete Unicode 16.0 CJK script coverage predicate:
/// Han (BMP + Extensions A-I + Compatibility + Radicals + Strokes), Hiragana, Katakana (incl. halfwidth/ext),
/// Hangul (Syllables + Jamo + Compatibility + Ext A/B), Bopomofo, Kanbun, CJK Symbols/Punctuation,
/// Vertical/Compatibility/Halfwidth/Fullwidth Forms, and Ideographic Symbols.
constexpr bool is_cjk_codepoint(std::uint32_t cp) noexcept {
    if (cp < 0x1100u) return false;
    return (cp >= 0x1100u && cp <= 0x11FFu) ||   // Hangul Jamo
           (cp >= 0x2E80u && cp <= 0x2EFFu) ||   // CJK Radicals Supplement
           (cp >= 0x2F00u && cp <= 0x2FDFu) ||   // Kangxi Radicals
           (cp >= 0x2FF0u && cp <= 0x2FFFu) ||   // Ideographic Description Characters
           (cp >= 0x3000u && cp <= 0x303Fu) ||   // CJK Symbols and Punctuation
           (cp >= 0x3040u && cp <= 0x309Fu) ||   // Hiragana
           (cp >= 0x30A0u && cp <= 0x30FFu) ||   // Katakana
           (cp >= 0x3100u && cp <= 0x312Fu) ||   // Bopomofo
           (cp >= 0x3130u && cp <= 0x318Fu) ||   // Hangul Compatibility Jamo
           (cp >= 0x3190u && cp <= 0x319Fu) ||   // Kanbun
           (cp >= 0x31A0u && cp <= 0x31BFu) ||   // Bopomofo Extended
           (cp >= 0x31C0u && cp <= 0x31EFu) ||   // CJK Strokes
           (cp >= 0x31F0u && cp <= 0x31FFu) ||   // Katakana Phonetic Extensions
           (cp >= 0x3200u && cp <= 0x32FFu) ||   // Enclosed CJK Letters and Months
           (cp >= 0x3300u && cp <= 0x33FFu) ||   // CJK Compatibility
           (cp >= 0x3400u && cp <= 0x4DBFu) ||   // CJK Unified Ideographs Extension A
           (cp >= 0x4E00u && cp <= 0x9FFFu) ||   // CJK Unified Ideographs
           (cp >= 0xA960u && cp <= 0xA97Fu) ||   // Hangul Jamo Extended-A
           (cp >= 0xAC00u && cp <= 0xD7AFu) ||   // Hangul Syllables
           (cp >= 0xD7B0u && cp <= 0xD7FFu) ||   // Hangul Jamo Extended-B
           (cp >= 0xF900u && cp <= 0xFAFFu) ||   // CJK Compatibility Ideographs
           (cp >= 0xFE10u && cp <= 0xFE1Fu) ||   // Vertical Forms
           (cp >= 0xFE30u && cp <= 0xFE4Fu) ||   // CJK Compatibility Forms
           (cp >= 0xFF00u && cp <= 0xFFEFu) ||   // Halfwidth and Fullwidth Forms
           (cp >= 0x16FE0u && cp <= 0x16FFFu) || // Ideographic Symbols and Punctuation
           (cp >= 0x1B000u && cp <= 0x1B2FFu) || // Kana Supplement / Extended-A / Small Kana / Nushu
           (cp >= 0x1F200u && cp <= 0x1F2FFu) || // Enclosed Ideographic Supplement
           (cp >= 0x20000u && cp <= 0x2A6DFu) || // CJK Unified Ideographs Extension B
           (cp >= 0x2A700u && cp <= 0x2B73Fu) || // CJK Unified Ideographs Extension C
           (cp >= 0x2B740u && cp <= 0x2B81Fu) || // CJK Unified Ideographs Extension D
           (cp >= 0x2B820u && cp <= 0x2CEAFu) || // CJK Unified Ideographs Extension E
           (cp >= 0x2CEB0u && cp <= 0x2EBEFu) || // CJK Unified Ideographs Extension F
           (cp >= 0x2EBF0u && cp <= 0x2EE5Fu) || // CJK Unified Ideographs Extension I
           (cp >= 0x2F800u && cp <= 0x2FA1Fu) || // CJK Compatibility Ideographs Supplement
           (cp >= 0x30000u && cp <= 0x3134Fu) || // CJK Unified Ideographs Extension G
           (cp >= 0x31350u && cp <= 0x323AFu);   // CJK Unified Ideographs Extension H
}

/// Classify raw BPE token bytes by complete encoding inspection.
/// Never guesses from token IDs:
///   - empty bytes -> Unknown
///   - all bytes < 0x80 -> NarrowAscii (intrinsic pure ASCII; BandPlanner resolves NarrowAscii vs WideAscii)
///   - invalid/incomplete UTF-8 -> PartialUtf8 (guarantees byte-level BPE CJK/multi-byte fragments trigger Wide)
///   - any CJK codepoint -> Cjk
///   - any other non-ASCII codepoint -> NonAsciiOther
inline TokenClass classify_token_bytes(const std::uint8_t* data, std::size_t len) noexcept {
    if (!data || len == 0) return TokenClass::Unknown;

    bool all_ascii = true;
    for (std::size_t i = 0; i < len; ++i) {
        if (data[i] >= 0x80u) {
            all_ascii = false;
            break;
        }
    }
    if (all_ascii) return TokenClass::NarrowAscii;

    bool has_cjk = false;
    bool has_non_ascii = false;
    std::size_t pos = 0;
    while (pos < len) {
        std::uint32_t cp = 0;
        if (!decode_utf8_next(data, len, pos, cp)) {
            return TokenClass::PartialUtf8;
        }
        if (cp >= 0x80u) {
            has_non_ascii = true;
            if (is_cjk_codepoint(cp)) {
                has_cjk = true;
            }
        }
    }
    if (has_cjk) return TokenClass::Cjk;
    return has_non_ascii ? TokenClass::NonAsciiOther : TokenClass::NarrowAscii;
}

inline TokenClass classify_token_bytes(std::string_view bytes) noexcept {
    return classify_token_bytes(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
}

}  // namespace moe_turbo::speculation::vocabulary
