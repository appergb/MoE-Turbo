// Standalone C++17/C++20 contract suite for inference/speculation/vocabulary/ (zero CUDA dependency).
// Build example (macOS / Linux):
//   c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -I. \
//       verification/speculation/vocabulary/contract.cpp -o /tmp/vocab_contract && /tmp/vocab_contract

#include "inference/speculation/vocabulary/runtime.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace moe_turbo::speculation::vocabulary;

int g_checks = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        throw std::runtime_error(msg);
    }
}

void write_u32(std::vector<std::uint8_t>& buf, std::uint32_t v) {
    buf.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
}

void write_u64(std::vector<std::uint8_t>& buf, std::uint64_t v) {
    write_u32(buf, static_cast<std::uint32_t>(v & 0xFFFFFFFFull));
    write_u32(buf, static_cast<std::uint32_t>(v >> 32));
}

void write_gguf_str(std::vector<std::uint8_t>& buf, const std::string& s) {
    write_u64(buf, s.size());
    buf.insert(buf.end(), s.begin(), s.end());
}

void append_utf8_cp(std::string& out, std::uint32_t cp) {
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

std::string encode_gpt2_bytes_for_test(const std::string& raw) {
    // Inverse of gpt2_unicode_to_byte()
    std::uint32_t byte_to_cp[256] = {};
    bool direct[256] = {};
    for (int b = 0x21; b <= 0x7E; ++b) { direct[b] = true; byte_to_cp[b] = static_cast<std::uint32_t>(b); }
    for (int b = 0xA1; b <= 0xAC; ++b) { direct[b] = true; byte_to_cp[b] = static_cast<std::uint32_t>(b); }
    for (int b = 0xAE; b <= 0xFF; ++b) { direct[b] = true; byte_to_cp[b] = static_cast<std::uint32_t>(b); }
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (!direct[b]) byte_to_cp[b] = static_cast<std::uint32_t>(256 + n++);
    }
    std::string out;
    for (unsigned char c : raw) append_utf8_cp(out, byte_to_cp[c]);
    return out;
}

void test_env_config_parser() {
    // Default OFF and explicit disable tokens.
    for (const char* raw : {static_cast<const char*>(nullptr), "", "   ", "\t\n", "0", "off", "OFF",
                            "disabled", "stock", "none", "full"}) {
        const VocabularyConfig c = parse_vocabulary_config(raw);
        check(!c.active() && c.valid && c.mode == VocabularyMode::Off, "default/off config is Off + valid");
    }

    // Opt-in dynamic presets & overrides.
    {
        const VocabularyConfig c = parse_vocabulary_config("dynamic");
        check(c.active() && c.valid && c.mode == VocabularyMode::DynamicHysteresis, "dynamic preset");
        check(c.narrow_rows == 65536 && c.cooldown_steps == 64 && c.confirm_steps == 2 &&
                  c.wide_ascii_burst == 3 && c.include_control_tail && !c.greedy_only && c.observe_drafts,
              "dynamic defaults match specification");
    }
    {
        const VocabularyConfig c = parse_vocabulary_config(
            "HYSTERESIS,narrow=49152,cooldown=96,confirm=4,oov_burst=0,control_tail=0,greedy_only=1,observe_drafts=0",
            "/tmp/fallback.model");
        check(c.active() && c.valid, "overrides parsed cleanly");
        check(c.narrow_rows == 49152 && c.cooldown_steps == 96 && c.confirm_steps == 4 &&
                  c.wide_ascii_burst == 0 && !c.include_control_tail && c.greedy_only && !c.observe_drafts &&
                  c.source_path == "/tmp/fallback.model",
              "all override values preserved");
    }
    {
        const VocabularyConfig c = parse_vocabulary_config("auto,source=/custom/tiktoken.model", "/ignored.model");
        check(c.active() && c.source_path == "/custom/tiktoken.model", "explicit source= overrides source env");
    }

    // Fail-closed malformed configs.
    const char* bad[] = {
        "garbage",
        "dynamic,",
        "dynamic,,cooldown=64",
        "dynamic,unknown=1",
        "dynamic,narrow=1024",
        "dynamic,narrow=200000",
        "dynamic,cooldown=0",
        "dynamic,cooldown=99999",
        "dynamic,confirm=0",
        "dynamic,confirm=100",
        "dynamic,oov_burst=-1",
        "dynamic,oov_burst=99",
        "dynamic,control_tail=maybe",
        "dynamic,greedy_only=2",
        "dynamic,observe_drafts=",
        "dynamic,=1",
        "dynamic,noequals",
    };
    for (const char* b : bad) {
        const VocabularyConfig c = parse_vocabulary_config(b);
        check(!c.active() && !c.valid && c.mode == VocabularyMode::Off, "malformed config fails closed");
    }
}

void test_unicode_and_utf8_classifier() {
    // Pure ASCII and empty.
    check(classify_token_bytes("") == TokenClass::Unknown, "empty bytes -> Unknown");
    check(classify_token_bytes("def main():\n") == TokenClass::NarrowAscii, "ASCII code -> NarrowAscii");
    check(classify_token_bytes(" \t\r\n!@#$%^&*()_+") == TokenClass::NarrowAscii, "ASCII symbols -> NarrowAscii");

    // Complete CJK coverage across BMP, extensions, kana, hangul, bopomofo, punctuation, fullwidth.
    const char* cjk_samples[] = {
        "\xE4\xB8\xAD\xE6\x96\x87",             // 中文 (BMP Han)
        "\xE3\x90\x80",                         // 㐀 (CJK Ext-A U+3400)
        "\xF0\xA0\x80\x80",                     // 𠀀 (CJK Ext-B U+20000, 4-byte UTF-8)
        "\xF0\xB0\x80\x80",                     // U+30000 (CJK Ext-G)
        "\xE3\x80\x82",                         // 。 (CJK period U+3002)
        "\xEF\xBC\x8C",                         // ， (Fullwidth comma U+FF0C)
        "\xE3\x81\x82",                         // あ (Hiragana)
        "\xE3\x82\xA2",                         // ア (Katakana)
        "\xEF\xBD\xB1",                         // ｱ (Halfwidth Katakana)
        "\xED\x95\x9C",                         // 한 (Hangul Syllable)
        "\xE1\x84\x80",                         // ᄀ (Hangul Jamo)
        "\xE3\x84\x85",                         // ㄅ (Bopomofo)
        "hello\xE4\xB8\xADworld",               // mixed ASCII + Han
    };
    for (const char* s : cjk_samples) {
        check(classify_token_bytes(s) == TokenClass::Cjk, "CJK sample must classify as Cjk");
    }

    // Non-ASCII non-CJK scripts & symbols.
    const char* other_samples[] = {
        "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82",  // Cyrillic Привет
        "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7",          // Arabic مرحبا
        "caf\xC3\xA9",                                       // Accented Latin café
        "\xE2\x80\x94",                                      // Em dash —
        "\xF0\x9F\x9A\x80",                                  // Rocket emoji 🚀
    };
    for (const char* s : other_samples) {
        check(classify_token_bytes(s) == TokenClass::NonAsciiOther, "non-CJK non-ASCII sample -> NonAsciiOther");
    }

    // Every single high byte 0x80..0xFF must classify as PartialUtf8.
    for (int b = 0x80; b <= 0xFF; ++b) {
        const std::uint8_t raw[1] = {static_cast<std::uint8_t>(b)};
        check(classify_token_bytes(raw, 1) == TokenClass::PartialUtf8, "lone high byte -> PartialUtf8");
    }

    // Truncated multi-byte UTF-8, overlong sequences, UTF-16 surrogates, and > U+10FFFF.
    const std::uint8_t trunc_cjk[2] = {0xE4u, 0xB8u};                    // prefix of '中' (E4 B8 AD)
    const std::uint8_t trunc_4b[3] = {0xF0u, 0xA0u, 0x80u};              // prefix of U+20000
    const std::uint8_t overlong_2b[2] = {0xC0u, 0xAFu};                  // overlong '/'
    const std::uint8_t overlong_3b[3] = {0xE0u, 0x80u, 0xAFu};           // overlong 3-byte
    const std::uint8_t surrogate[3] = {0xEDu, 0xA0u, 0x80u};             // U+D800 surrogate
    const std::uint8_t too_large[4] = {0xF4u, 0x90u, 0x80u, 0x80u};      // U+110000
    check(classify_token_bytes(trunc_cjk, sizeof(trunc_cjk)) == TokenClass::PartialUtf8, "truncated CJK -> PartialUtf8");
    check(classify_token_bytes(trunc_4b, sizeof(trunc_4b)) == TokenClass::PartialUtf8, "truncated 4-byte -> PartialUtf8");
    check(classify_token_bytes(overlong_2b, sizeof(overlong_2b)) == TokenClass::PartialUtf8, "overlong 2b -> PartialUtf8");
    check(classify_token_bytes(overlong_3b, sizeof(overlong_3b)) == TokenClass::PartialUtf8, "overlong 3b -> PartialUtf8");
    check(classify_token_bytes(surrogate, sizeof(surrogate)) == TokenClass::PartialUtf8, "surrogate -> PartialUtf8");
    check(classify_token_bytes(too_large, sizeof(too_large)) == TokenClass::PartialUtf8, ">U+10FFFF -> PartialUtf8");
}

void test_gguf_and_binary_codecs() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() /
        ("moe_turbo_vocab_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    check(fs::create_directory(tmp_dir, ec), "create a private fixture directory");

    // Construct a minimal valid GGUF v3 file with 8,192 tokens:
    //   [0..4095]   ASCII GPT-2 tokens
    //   [4096..8187] CJK GPT-2 tokens (UTF-8 encoded via GPT-2 byte-unicode map)
    //   [8188..8189] Partial UTF-8 tokens
    //   [8190..8191] Control tokens (token_type = 3)
    constexpr int kV = 8192;
    std::vector<std::uint8_t> gguf;
    write_u32(gguf, 0x46554747u);  // GGUF
    write_u32(gguf, 3u);           // version 3
    write_u64(gguf, 0u);           // n_tensors
    write_u64(gguf, 3u);           // n_kv: model, tokens, token_type

    write_gguf_str(gguf, "tokenizer.ggml.model");
    write_u32(gguf, 8u);  // string
    write_gguf_str(gguf, "gpt2");

    write_gguf_str(gguf, "tokenizer.ggml.tokens");
    write_u32(gguf, 9u);  // array
    write_u32(gguf, 8u);  // elem = string
    write_u64(gguf, kV);
    const std::string cjk_gpt2 = encode_gpt2_bytes_for_test("\xE4\xB8\xAD\xE6\x96\x87");
    const std::string partial_gpt2 = encode_gpt2_bytes_for_test(std::string("\xE4\xB8", 2));
    for (int i = 0; i < kV; ++i) {
        if (i < 4096) write_gguf_str(gguf, encode_gpt2_bytes_for_test(" tok" + std::to_string(i)));
        else if (i < 8188) write_gguf_str(gguf, cjk_gpt2);
        else if (i < 8190) write_gguf_str(gguf, partial_gpt2);
        else write_gguf_str(gguf, "<|ctrl_" + std::to_string(i) + "|>");
    }

    write_gguf_str(gguf, "tokenizer.ggml.token_type");
    write_u32(gguf, 9u);  // array
    write_u32(gguf, 5u);  // elem = int32
    write_u64(gguf, kV);
    for (int i = 0; i < kV; ++i) {
        write_u32(gguf, (i >= 8190) ? 3u : 1u);
    }

    const fs::path gguf_path = tmp_dir / "synth.gguf";
    {
        std::ofstream out(gguf_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(gguf.data()), static_cast<std::streamsize>(gguf.size()));
    }

    CompositeVocabSourceLoader loader;
    VocabClassificationData data;
    std::string err;
    check(loader.supports(gguf_path.string()), "composite loader detects GGUF");
    check(loader.load(gguf_path.string(), kV, data, err), "GGUF loader parses synthetic vocab");
    check(data.ascii_count == 4096, "GGUF ASCII count exact");
    check(data.cjk_count == 4092, "GGUF CJK count exact");
    check(data.partial_utf8_count == 2, "GGUF partial UTF-8 count exact");
    check(data.control_count == 2, "GGUF control count exact");
    check(static_cast<TokenClass>(data.token_classes[0]) == TokenClass::NarrowAscii, "id 0 -> NarrowAscii");
    check(static_cast<TokenClass>(data.token_classes[5000]) == TokenClass::Cjk, "id 5000 -> Cjk");
    check(static_cast<TokenClass>(data.token_classes[8188]) == TokenClass::PartialUtf8, "id 8188 -> PartialUtf8");
    check(static_cast<TokenClass>(data.token_classes[8191]) == TokenClass::Control, "id 8191 -> Control");

    // Roundtrip .dvcls binary table + tamper rejection.
    const fs::path dvcls_path = tmp_dir / "synth.dvcls";
    check(BinaryTableCodec::write_file(dvcls_path.string(), data, err), "dvcls write succeeds");
    VocabClassificationData reloaded;
    check(loader.load(dvcls_path.string(), kV, reloaded, err), "dvcls reload succeeds");
    check(reloaded.token_classes == data.token_classes, "dvcls roundtrip bit-identical");

    // Corrupt 1 bit in payload -> must fail closed on checksum mismatch.
    {
        std::fstream f(dvcls_path, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg(30, std::ios::beg);
        char b = 0;
        f.read(&b, 1);
        b ^= 1;
        f.seekp(30, std::ios::beg);
        f.write(&b, 1);
    }
    VocabClassificationData bad_reload;
    check(!loader.load(dvcls_path.string(), kV, bad_reload, err), "corrupted dvcls must fail closed");

    fs::remove_all(tmp_dir, ec);
}

void test_real_qwen4_vocabulary_if_present() {
    namespace fs = std::filesystem;
    const fs::path tik_path = ".runtime/model/encoder/tiktoken.model";
    if (!fs::is_regular_file(tik_path)) {
        std::printf("  [skip] %s not present in cwd\n", tik_path.string().c_str());
        return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    VocabularyConfig cfg = parse_vocabulary_config("dynamic");
    cfg.source_path = tik_path.string();

    VocabularyRuntime rt(cfg);
    check(rt.configure(/*has_2bit_screen=*/true, 248320, 248320, {}, ""),
          "real Qwen4 tiktoken.model configures cleanly");
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const auto snap = rt.snapshot();
    std::printf("  real Qwen4 tiktoken load: %.1f ms | vocab=%d | cjk=%d | ctrl=%d | narrow=%d/%d tail=[%d,%d) savings=%.2f%%\n",
                load_ms, snap.vocab_size, snap.cjk_tokens, snap.control_tokens,
                snap.geometry.narrow_primary_rows, snap.geometry.total_rows,
                snap.geometry.tail_tile_begin, snap.geometry.tail_tile_end,
                snap.geometry.narrow_bandwidth_savings() * 100.0);

    // Strict assertions against real Qwen4 vocabulary structure (no hardcoded range cheating!).
    check(snap.vocab_size == 248320, "Qwen4 vocab size == 248320");
    check(snap.cjk_tokens > 65000, "Qwen4 has >65K CJK tokens");
    check(snap.control_tokens == 33, "Qwen4 tokenizer_config.json provides 33 verified control tokens");
    check(snap.geometry.narrow_primary_rows == 65536, "narrow primary rows == 65536");
    check(snap.geometry.tail_tile_begin == 7751 && snap.geometry.tail_tile_end == 7753,
          "derived control tail tiles == [7751, 7753) covering 248044..248076");
    check(snap.geometry.narrow_bandwidth_savings() > 0.735, "narrow saves > 73.5% of 2-bit table traffic");

    // Verify < 64K CJK tokens are classified Cjk (NOT blindly treated as ASCII!).
    check(rt.classifier().classify(1710) == TokenClass::Cjk, "token 1710 ('。') < 64K must be Cjk");
    check(rt.classifier().classify(3709) == TokenClass::Cjk, "token 3709 ('，') < 64K must be Cjk");
    check(rt.classifier().classify(12434) == TokenClass::Cjk, "token 12434 (Hangul '이') < 64K must be Cjk");
    check(rt.classifier().classify(14876) == TokenClass::Cjk, "token 14876 (Hiragana 'は') < 64K must be Cjk");

    // Verify single-byte UTF-8 BPE tokens in [94..255] are PartialUtf8.
    check(rt.classifier().classify(94) == TokenClass::PartialUtf8, "token 94 (high byte) must be PartialUtf8");
    check(rt.classifier().classify(255) == TokenClass::PartialUtf8, "token 255 (high byte) must be PartialUtf8");

    // Verify >= 64K Chinese tokens and >= 64K ASCII tokens are distinguished cleanly.
    check(rt.classifier().classify(96220) == TokenClass::Cjk, "token 96220 ('请') must be Cjk");
    check(rt.classifier().classify(74455) == TokenClass::WideAscii, "token 74455 ('assistant') must be WideAscii");
    check(rt.classifier().classify(0) == TokenClass::NarrowAscii, "token 0 ('!') must be NarrowAscii");

    // Verify control tokens vs reserved/mask token 248077.
    check(rt.classifier().classify(248046) == TokenClass::Control, "<|im_end|> (248046) is Control");
    check(rt.classifier().classify(248068) == TokenClass::Control, "<think> (248068) is Control");
    check(rt.classifier().classify(248069) == TokenClass::Control, "</think> (248069) is Control");
    check(rt.classifier().classify(248077) == TokenClass::Unknown, "<|MASK|> (248077) is Unknown (fail-closed)");

    // Verify partial --draft-vocab 131072 works, while --draft-vocab 65536 fails closed.
    VocabularyRuntime rt_131k(cfg);
    check(rt_131k.configure(true, 248320, 131072, {}, ""), "131K draft_vocab allows 64K<->131K dynamic narrowing");
    check(rt_131k.geometry().total_rows == 131072 && rt_131k.geometry().narrow_primary_rows == 65536,
          "131K geometry matches");
    VocabularyRuntime rt_64k(cfg);
    check(!rt_64k.configure(true, 248320, 65536, {}, ""), "64K draft_vocab fails closed (no wide fallback)");

    // Verify curated upstream draft_vocab.bin (EN+CJK) and draft_vocab_en.bin (EN-only) if present.
    const fs::path dv_cjk = ".work/polystrata/terminal/data/draft_vocab.bin";
    const fs::path dv_en = ".work/polystrata/terminal/data/draft_vocab_en.bin";
    auto read_i32_vec = [](const fs::path& p) {
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        const std::size_t sz = static_cast<std::size_t>(f.tellg());
        f.seekg(0, std::ios::beg);
        std::vector<std::int32_t> v(sz / 4u);
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(sz));
        return v;
    };
    if (fs::is_regular_file(dv_cjk)) {
        const auto ids = read_i32_vec(dv_cjk);
        VocabularyRuntime rt_cur(cfg);
        check(rt_cur.configure(true, 248320, 248320, ids, ""), "curated draft_vocab.bin activates cleanly");
        check(rt_cur.geometry().is_curated_subset == 1, "curated subset flag set");
        check(rt_cur.geometry().narrow_primary_rows == 40525 && rt_cur.geometry().total_rows == 106299,
              "draft_vocab.bin split discovered automatically at 40525/106299");
    }
    if (fs::is_regular_file(dv_en)) {
        const auto ids = read_i32_vec(dv_en);
        VocabularyRuntime rt_en(cfg);
        check(!rt_en.configure(true, 248320, 248320, ids, ""), "EN-only draft_vocab_en.bin fails closed");
    }

    // Mismatched expected vocab size must fail closed.
    VocabularyRuntime rt_mismatch(cfg);
    check(!rt_mismatch.configure(true, 500000, 500000, {}, ""), "mismatched vocab size fails closed");
}

VocabClassificationData make_synthetic_table() {
    VocabClassificationData d;
    d.vocab_size = 131072;
    d.token_classes.assign(static_cast<std::size_t>(d.vocab_size),
                           static_cast<std::uint8_t>(TokenClass::NarrowAscii));
    // Put CJK tokens BOTH < 64K and >= 64K, plus PartialUtf8, NonAsciiOther, Control, Unknown.
    d.token_classes[1710] = static_cast<std::uint8_t>(TokenClass::Cjk);
    d.token_classes[200] = static_cast<std::uint8_t>(TokenClass::PartialUtf8);
    d.token_classes[300] = static_cast<std::uint8_t>(TokenClass::NonAsciiOther);
    for (int i = 70000; i < 120000; ++i) {
        d.token_classes[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(TokenClass::Cjk);
    }
    for (int i = 131040; i < 131070; ++i) {
        d.token_classes[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(TokenClass::Control);
    }
    d.token_classes[131071] = static_cast<std::uint8_t>(TokenClass::Unknown);
    d.decoded_count = d.vocab_size - 1;
    d.control_count = 30;
    d.cjk_count = 50001;
    d.partial_utf8_count = 1;
    d.non_ascii_other_count = 1;
    d.ascii_count = d.decoded_count - d.control_count - d.cjk_count - 2;
    d.source_description = "synthetic:test";
    return d;
}

void test_hysteresis_invariants_and_mega_parity() {
    const auto data = make_synthetic_table();
    VocabularyConfig cfg = parse_vocabulary_config("dynamic,narrow=65536,cooldown=64,confirm=2,oov_burst=3");
    VocabularyRuntime rt(cfg);
    check(rt.configure_from_data(true, 131072, {}, data), "synthetic runtime configured");
    check(rt.geometry().tail_tile_begin == (131040 / 32) && rt.geometry().tail_tile_end == (131072 / 32),
          "synthetic control tail tiles computed");

    // 1. Starts Wide (Uncertain), stays Wide on Control (<think>=131040).
    auto p = rt.observe_anchor_and_plan(0, 131040, 10, false);
    check(!p.is_narrow() && p.primary_rows == 131072, "initial Control stays Wide");

    // 2. Requires confirm=2 NarrowAscii anchors to enter Narrow.
    p = rt.observe_anchor_and_plan(0, 10, 11, false);
    check(!p.is_narrow(), "1st NarrowAscii still Wide (confirm=2)");
    p = rt.observe_anchor_and_plan(0, 11, 12, false);
    check(p.is_narrow() && p.primary_rows == 65536 && p.tail_tile_end > p.tail_tile_begin,
          "2nd NarrowAscii enters Narrow + control tail");

    // 3. Control token after confirmation preserves Narrow.
    p = rt.observe_anchor_and_plan(0, 131041, 13, false);
    check(p.is_narrow(), "Control preserves confirmed Narrow");

    // 4. Isolated WideAscii (id=66000) x2 does NOT escalate; 3rd consecutive WideAscii escalates!
    p = rt.observe_anchor_and_plan(0, 66000, 14, false);
    check(p.is_narrow(), "1st WideAscii stays Narrow");
    p = rt.observe_anchor_and_plan(0, 66001, 15, false);
    check(p.is_narrow(), "2nd WideAscii stays Narrow");
    p = rt.observe_anchor_and_plan(0, 66002, 16, false);
    check(!p.is_narrow() && rt.slot_state(0).cooldown_remaining == 64 &&
              rt.slot_state(0).reason() == EscalationReason::WideAsciiBurst,
          "3rd consecutive WideAscii escalates to Wide + 64 cooldown");

    // 5. Exact 64-step cooldown + 2 confirm steps to return to Narrow.
    std::int32_t pos = 17;
    for (int step = 0; step < 64; ++step) {
        p = rt.observe_anchor_and_plan(0, 42, pos++, false);
        check(!p.is_narrow(), "must remain Wide throughout 64-step cooldown");
    }
    check(rt.slot_state(0).cooldown_remaining == 0, "cooldown reaches 0 after 64 steps");
    p = rt.observe_anchor_and_plan(0, 42, pos++, false);
    check(!p.is_narrow(), "1st post-cooldown confirm step stays Wide");
    p = rt.observe_anchor_and_plan(0, 42, pos++, false);
    check(p.is_narrow(), "2nd post-cooldown confirm step returns to Narrow");

    // 6. Immediate escalation on <64K CJK (1710), PartialUtf8 (200), NonAsciiOther (300), Unknown (131071), OOB (-1).
    for (std::int32_t trig : {1710, 200, 300, 131071, -1, 999999}) {
        // Force back into Narrow first via fresh slot.
        rt.reset_slot(1);
        rt.observe_anchor_and_plan(1, 5, 1, false);
        auto n0 = rt.observe_anchor_and_plan(1, 6, 2, false);
        check(n0.is_narrow(), "slot 1 enters Narrow");
        auto w0 = rt.observe_anchor_and_plan(1, trig, 3, false);
        check(!w0.is_narrow() && rt.slot_state(1).cooldown_remaining == 64,
              "CJK / NonAscii / PartialUtf8 / Unknown / OOB immediately escalates with 64 cooldown");
    }

    // 7. Re-arming cooldown mid-way: CJK at step 30 resets cooldown back to 64.
    rt.reset_slot(2);
    rt.observe_anchor_and_plan(2, 70000, 10, false);
    for (int i = 0; i < 30; ++i) rt.observe_anchor_and_plan(2, 10, 11 + i, false);
    check(rt.slot_state(2).cooldown_remaining == 34, "cooldown decremented to 34");
    rt.observe_anchor_and_plan(2, 70001, 41, false);
    check(rt.slot_state(2).cooldown_remaining == 64, "mid-cooldown CJK re-arms full 64 steps");

    // 8. Position rewind resets to Wide/Uncertain without explicit reset_slot().
    rt.reset_slot(3);
    rt.observe_anchor_and_plan(3, 10, 100, false);
    check(rt.observe_anchor_and_plan(3, 10, 104, false).is_narrow(), "slot 3 Narrow at pos 104");
    const auto rew = rt.observe_anchor_and_plan(3, 10, 5, false);
    check(!rew.is_narrow() && rt.slot_state(3).reason() == EscalationReason::PositionRewind,
          "position rewind resets to Wide/Uncertain");

    // 9. Completed draft observation + chain extension non-decrementing escalation.
    rt.reset_slot(4);
    rt.observe_anchor_and_plan(4, 10, 1, false);
    check(rt.observe_anchor_and_plan(4, 10, 2, false).is_narrow(), "slot 4 Narrow");
    const std::int32_t drafts_with_cjk[4] = {10, 11, 1710, 12};
    rt.observe_completed_drafts(4, drafts_with_cjk, 4);
    check(rt.slot_state(4).current_band() == BandState::Wide && rt.slot_state(4).cooldown_remaining == 64,
          "observe_completed_drafts pre-emptively escalates on <64K CJK punctuation");
    // Chain extension on ASCII does NOT decrement cooldown; on CJK re-arms cooldown.
    const auto ch1 = rt.plan_chain_extension(4, 10);
    check(!ch1.is_narrow() && rt.slot_state(4).cooldown_remaining == 64,
          "chain extension on ASCII does not double-decrement cooldown");

    // 10. Greedy-only guard.
    VocabularyConfig gcfg = parse_vocabulary_config("dynamic,greedy_only=1");
    VocabularyRuntime grt(gcfg);
    check(grt.configure_from_data(true, 131072, {}, data), "greedy_only runtime configured");
    grt.observe_anchor_and_plan(0, 10, 1, false);
    check(grt.observe_anchor_and_plan(0, 10, 2, false).is_narrow(), "greedy_only allows Narrow at T=0");
    check(!grt.observe_anchor_and_plan(0, 10, 3, true).is_narrow(), "greedy_only forces Wide when stochastic");

    // 11. Multi-slot conservative batch union & slot isolation.
    rt.reset_all_slots();
    rt.observe_anchor_and_plan(0, 10, 1, false);
    rt.observe_anchor_and_plan(0, 10, 2, false);  // slot 0 Narrow
    rt.observe_anchor_and_plan(1, 70000, 1, false);  // slot 1 Wide (CJK)
    rt.observe_anchor_and_plan(2, 10, 1, false);
    rt.observe_anchor_and_plan(2, 10, 2, false);  // slot 2 Narrow
    {
        const int sids[2] = {0, 1};
        const std::int32_t ancs[2] = {12, 70005};
        const std::int32_t ps[2] = {3, 2};
        const auto bp = rt.observe_batch_and_plan(sids, ancs, ps, 2, false);
        check(!bp.is_narrow(), "mixed EN+CJK batch MUST stay Wide");
    }
    {
        const int sids[2] = {0, 2};
        const std::int32_t ancs[2] = {13, 14};
        const std::int32_t ps[2] = {4, 3};
        const auto bp = rt.observe_batch_and_plan(sids, ancs, ps, 2, false);
        check(bp.is_narrow(), "all-EN batch uses Narrow");
    }

    // 12. 100% bit-exact parity between host VocabularyRuntime and GPU mega-graph evaluate_mega_step_device.
    rt.reset_slot(5);
    HysteresisState gpu_st{};
    const std::int32_t trace_toks[] = {131040, 10, 11, 12, 66000, 13, 66001, 66002, 66003,
                                       14, 15, 70050, 16, 1710, 200, 300, 131071, 20};
    std::int32_t cur_pos = 1;
    for (int r = 0; r < 240; ++r) {
        const std::int32_t tok = (r < 18) ? trace_toks[r] : ((r == 120) ? 70099 : 25);
        if (r == 180) cur_pos = 3;  // synthetic position rewind
        else cur_pos += 4;
        const auto host_plan = rt.observe_anchor_and_plan(5, tok, cur_pos, false);
        const auto gpu_plan = evaluate_mega_step_device(
            gpu_st, tok, cur_pos, rt.device_class_source(), rt.vocab_size(), rt.geometry(), rt.device_config(), false);
        const auto host_st = rt.slot_state(5);
        check(host_plan.primary_rows == gpu_plan.primary_rows &&
                  host_plan.tail_tile_begin == gpu_plan.tail_tile_begin &&
                  host_plan.tail_tile_end == gpu_plan.tail_tile_end &&
                  host_plan.flags == gpu_plan.flags,
              "host and GPU mega ScreenBandPlan bit-identical");
        check(std::memcmp(&host_st, &gpu_st, sizeof(HysteresisState)) == 0,
              "host and GPU mega HysteresisState bit-identical");
    }
}

void test_dependency_inversion_and_fail_closed() {
    // Custom mock IVocabSourceLoader injected into VocabularyRuntime (proves DIP).
    struct FailingLoader final : IVocabSourceLoader {
        bool supports(const std::string&) const noexcept override { return true; }
        bool load(const std::string&, std::int32_t, VocabClassificationData&, std::string& err) const override {
            err = "injected loader failure";
            return false;
        }
    };

    VocabularyConfig on_cfg = parse_vocabulary_config("dynamic,source=/nonexistent/mock");
    FailingLoader fail_loader;
    VocabularyRuntime rt(on_cfg);
    check(!rt.configure(true, 248320, 248320, {}, "", &fail_loader), "loader failure fails closed");
    check(!rt.active() && !rt.fallback_reason().empty(), "fallback reason populated");

    // Disabled without 2-bit screen.
    check(!rt.configure(false, 248320, 248320, {}, "", &fail_loader), "no 2-bit screen fails closed");

    // Default OFF runtime never activates even with valid data.
    VocabularyRuntime off_rt(parse_vocabulary_config(nullptr));
    check(!off_rt.configure_from_data(true, 131072, {}, make_synthetic_table()), "default OFF stays inactive");
    check(!off_rt.active(), "default OFF active() == false");
}

void test_gpu_tile_range_sanitization_and_disjointness() {
    // Mirrors resolve_screen_range / virtual_to_phys_tile / tile_row_limit in draft_head_screen.cu
    // to verify disjointness, boundary masking, and adversarial input sanitization on host.
    auto emulate_scan = [](const ScreenBandPlan* range, int n_rows) {
        const int tot = (n_rows + 31) / 32;
        int prows = n_rows;
        int ptiles = tot;
        int tb = tot;
        int te = tot;
        if (range) {
            prows = range->primary_rows;
            if (prows < 1) prows = 1;
            if (prows > n_rows) prows = n_rows;
            ptiles = (prows + 31) >> 5;
            tb = range->tail_tile_begin;
            te = range->tail_tile_end;
            if (tb < ptiles) tb = ptiles;
            if (te > tot) te = tot;
        }
        const int ttiles = (te > tb) ? (te - tb) : 0;
        const int eff_tiles = ptiles + ttiles;
        std::vector<int> visited;
        visited.reserve(static_cast<std::size_t>(eff_tiles) * 32u);
        for (int vt = 0; vt < eff_tiles; ++vt) {
            const int tile = (vt < ptiles) ? vt : (tb + (vt - ptiles));
            const int row_lim = (vt < ptiles) ? prows : n_rows;
            check(tile >= 0 && tile < tot, "physical tile strictly in bounds");
            for (int lane = 0; lane < 32; ++lane) {
                const int row = tile * 32 + lane;
                if (row < row_lim) visited.push_back(row);
            }
        }
        return visited;
    };

    // 1. Qwen4 64K narrow + control tail [7751, 7753) over 248,320 rows.
    {
        const ScreenBandPlan p{65536, 7751, 7753, 1};
        const auto rows = emulate_scan(&p, 248320);
        check(rows.size() == 65536u + 64u, "64K + 2 tail tiles covers exactly 65,600 unique rows");
        std::vector<std::uint8_t> seen(248320u, 0u);
        for (int r : rows) {
            check(r >= 0 && r < 248320 && seen[static_cast<std::size_t>(r)] == 0u, "no duplicate or OOB row");
            seen[static_cast<std::size_t>(r)] = 1u;
        }
        for (int sid = 248044; sid <= 248076; ++sid) {
            check(seen[static_cast<std::size_t>(sid)] == 1u, "every Qwen4 special control token covered in narrow mode");
        }
    }

    // 2. Non-multiple-of-32 curated prefix (40,525 / 106,299).
    {
        const ScreenBandPlan p{40525, 0, 0, 1};
        const auto rows = emulate_scan(&p, 106299);
        check(rows.size() == 40525u, "non-multiple-of-32 primary_rows masks trailing tile lanes exactly");
        check(rows.front() == 0 && rows.back() == 40524, "exact [0, 40525) coverage");
    }

    // 3. Adversarial overlapping / out-of-range inputs stay strictly disjoint and in bounds.
    {
        const ScreenBandPlan bad1{65536, 100, 2060, 1};  // overlaps primary tiles [0, 2048)
        const auto r1 = emulate_scan(&bad1, 248320);
        std::vector<std::uint8_t> seen(248320u, 0u);
        for (int r : r1) {
            check(r >= 0 && r < 248320 && seen[static_cast<std::size_t>(r)] == 0u,
                  "overlapping tail clamped strictly disjoint");
            seen[static_cast<std::size_t>(r)] = 1u;
        }
        check(r1.size() == 65536u + (2060u - 2048u) * 32u, "clamped disjoint tail row count exact");

        const ScreenBandPlan bad2{-10, -5, 999999, 1};
        const auto r2 = emulate_scan(&bad2, 1000);
        check(r2.size() == 1000u - 31u, "negative primary clamped to 1, tail clamped to [1, tot)");

        const auto full = emulate_scan(nullptr, 1000);
        check(full.size() == 1000u && full.back() == 999, "nullptr range covers exact full vocab");
    }
}

void test_hot_path_overhead() {
    const auto data = make_synthetic_table();
    VocabularyRuntime rt(parse_vocabulary_config("dynamic"));
    check(rt.configure_from_data(true, 131072, {}, data), "perf runtime configured");
    const std::int32_t drafts[7] = {10, 20, 30, 40, 50, 60, 70};

    const auto t0 = std::chrono::steady_clock::now();
    std::int64_t sink = 0;
    for (int i = 0; i < 100000; ++i) {
        const std::int32_t anc = (i % 500 == 250) ? 70000 : (i % 60000);
        const auto plan = rt.observe_anchor_and_plan(0, anc, i + 1, false);
        rt.observe_completed_drafts(0, drafts, 7);
        sink += plan.primary_rows;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double us_per_round = (ms * 1000.0) / 100000.0;
    std::printf("  hot-path overhead: 100000 rounds in %.2f ms (%.4f us/round, sink=%lld)\n",
                ms, us_per_round, static_cast<long long>(sink));
    check(us_per_round < 1.0, "hot-path overhead strictly < 1 us/round");
}

}  // namespace

int main() {
    test_env_config_parser();
    test_unicode_and_utf8_classifier();
    test_gguf_and_binary_codecs();
    test_real_qwen4_vocabulary_if_present();
    test_hysteresis_invariants_and_mega_parity();
    test_dependency_inversion_and_fail_closed();
    test_gpu_tile_range_sanitization_and_disjointness();
    test_hot_path_overhead();
    std::printf("draft_vocabulary_contract: ALL %d CHECKS PASSED\n", g_checks);
    return 0;
}
