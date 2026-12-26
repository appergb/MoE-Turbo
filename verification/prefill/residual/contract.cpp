// Offline host-only contract for the exact GR residual prefill policy
// (inference/prefill/residual/{policy.hpp,exact_gr_api.hpp}). No CUDA headers.

#include "../../../inference/prefill/residual/exact_gr_api.hpp"
#include "../../../inference/prefill/residual/policy.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace r = moe_turbo::prefill::residual;

namespace {

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    if (_putenv_s(name, value != nullptr ? value : "") != 0) throw std::runtime_error("_putenv_s failed");
#else
    if (value != nullptr) {
        if (setenv(name, value, 1) != 0) throw std::runtime_error("setenv failed");
    } else if (unsetenv(name) != 0) {
        throw std::runtime_error("unsetenv failed");
    }
#endif
    r::reload_mode();
}

void policy_defaults_and_parsing() {
    check(std::strcmp(r::kEnvName, "MOE_TURBO_GR_PREFILL") == 0, "env name");
    check(r::kMinRows == 32 && r::kNormEmbed == 2048 && r::kHc == 4 && r::kHcLr == 256 &&
              r::kHcDim == 8192 && r::kQ8Block == 32 && r::kQ8_0Type == 8 && r::kQ8PlanesType == 1002,
          "shape constants");
    check(r::parse_mode(nullptr) == 0, "null mode");
    check(r::parse_mode("") == 0, "empty mode");
    check(r::parse_mode("0") == 0, "zero mode");
    for (int v = 1; v <= 15; ++v) {
        const std::string s = std::to_string(v);
        check(r::parse_mode(s.c_str()) == v, "decimal mode");
    }
    for (const char* bad : {"-1", "+1", "16", "99", "1x", " 1", "1 ", "0x1", "1.0", "2147483648", "abc"}) {
        check(r::parse_mode(bad) == 0, "malformed mode must fall back to off");
    }
    check(r::parse_mode("01") == 1, "leading zero remains decimal");

    const char* saved = std::getenv(r::kEnvName);
    const std::string keep = saved != nullptr ? saved : "";
    const bool had = saved != nullptr;

    set_env(r::kEnvName, nullptr);
    check(r::mode_mask() == 0 && !r::has_mode(r::kModeNormGrouped) && !r::has_mode(r::kModeGateVector),
          "default off");
    set_env(r::kEnvName, "15");
    check(r::mode_mask() == 15, "all modes");
    for (int bit : {r::kModeNormGrouped, r::kModeNormQ8, r::kModeSiluQ8, r::kModeGateVector})
        check(r::has_mode(bit), "bit selected");
    set_env(r::kEnvName, "10");
    check(r::has_mode(r::kModeNormQ8) && r::has_mode(r::kModeGateVector) &&
              !r::has_mode(r::kModeNormGrouped) && !r::has_mode(r::kModeSiluQ8),
          "decimal bitmask selection");
    for (const char* bad : {"", "16", "1x", "-1", "on", "true"}) {
        set_env(r::kEnvName, bad);
        check(r::mode_mask() == 0, "invalid env must stay off");
    }
    if (had) set_env(r::kEnvName, keep.c_str());
    else set_env(r::kEnvName, nullptr);
}

void bit_indices_and_reasons() {
    check(r::bit_index(r::kModeNormGrouped) == 0, "bit0 index");
    check(r::bit_index(r::kModeNormQ8) == 1, "bit1 index");
    check(r::bit_index(r::kModeSiluQ8) == 2, "bit2 index");
    check(r::bit_index(r::kModeGateVector) == 3, "bit3 index");
    check(r::bit_index(0) == -1 && r::bit_index(16) == -1, "invalid bit");

    const char* expected[] = {
        "none",       "mode-off",         "rows-below-min",  "shape",         "null-pointer",
        "alignment",  "existing-opt-enabled", "recording-or-step", "weight-type", "weight-shape",
        "weight-scale", "dense-tc-unsupported", "scratch",  "inject-unmerged", "up-quant-active",
        "up-not-fused", "q-first-active", "other",
    };
    check(sizeof(expected) / sizeof(expected[0]) == 18, "reason table size");
    for (int i = 0; i < 18; ++i) {
        const auto reason = static_cast<r::Bypass>(i);
        const char* name = r::bypass_name(reason);
        check(name != nullptr && std::strcmp(name, expected[i]) == 0, "bypass reason name");
        for (int j = 0; j < i; ++j)
            check(std::strcmp(name, r::bypass_name(static_cast<r::Bypass>(j))) != 0, "duplicate reason");
    }
    check(std::strcmp(r::bypass_name(static_cast<r::Bypass>(99)), "unknown") == 0, "unknown reason");
}

void geometry_helpers() {
    check(r::shape_ok(32, 2048, 4, 256, 8192), "valid shape");
    check(r::shape_ok(21166, 2048, 4, 256, 8192), "large valid shape");
    check(!r::shape_ok(31, 2048, 4, 256, 8192), "rows below min");
    check(!r::shape_ok(0, 2048, 4, 256, 8192), "zero rows");
    check(!r::shape_ok(64, 1024, 4, 256, 8192), "wrong embedding");
    check(!r::shape_ok(64, 2048, 2, 256, 8192), "wrong hc");
    check(!r::shape_ok(64, 2048, 4, 128, 8192), "wrong hc_lr");
    check(!r::shape_ok(64, 2048, 4, 256, 4096), "wrong hc_dim");
    check(r::is_q8_weight_type(8) && r::is_q8_weight_type(1002), "q8 weight types");
    for (int t : {0, 2, 12, 14, 30, 1001, 1003}) check(!r::is_q8_weight_type(t), "non-q8 type");

    alignas(16) unsigned char buf[64]{};
    check(!r::aligned_to(nullptr, 16), "null not aligned");
    check(r::aligned_to(buf, 16) && r::aligned_to(buf, 4), "aligned");
    check(!r::aligned_to(buf + 1, 4), "misaligned 4");
    check(!r::aligned_to(buf + 4, 16) && r::aligned_to(buf + 4, 4), "misaligned 16");
    check(r::align128(0) == 0 && r::align128(1) == 128 && r::align128(128) == 128 && r::align128(129) == 256,
          "align128");
    check(r::align16(0) == 0 && r::align16(1) == 16 && r::align16(16) == 16 && r::align16(17) == 32,
          "align16");

    for (std::size_t rows : {std::size_t(32), std::size_t(128), std::size_t(129), std::size_t(1024),
                             std::size_t(21166)}) {
        for (std::size_t cols : {std::size_t(256), std::size_t(8192)}) {
            const std::size_t ld = (rows + 127u) & ~std::size_t(127u);
            const std::size_t off = (rows * cols + 15u) & ~std::size_t(15u);
            check(r::act_scale_ld(rows) == ld, "act scale ld");
            check(r::act_scale_off(rows, cols) == off, "act scale off");
            check(r::act_codes_bytes(rows, cols) == rows * cols, "act codes bytes");
            check(r::act_bytes(rows, cols) == off + ld * (cols / 32u) * 4u, "act total bytes");
            check((r::act_scale_off(rows, cols) & 15u) == 0u, "scale plane aligned 16");
        }
    }
    check(r::act_bytes(1024, 8192) == (1024u * 8192u) + 1024u * 256u * 4u, "exact aligned layout");
    check(r::act_bytes(1025, 8192) == (((1025u * 8192u + 15u) & ~15u) + 1152u * 256u * 4u),
          "padded scale tail layout");
}

void telemetry_contract() {
    r::reset_telemetry();
    check(r::g_telemetry.hits[0].load() == 0 && r::g_telemetry.bypass_calls.load() == 0, "reset");
    r::note_hit(r::kModeNormGrouped);
    r::note_hit(r::kModeNormGrouped);
    r::note_hit(r::kModeNormQ8);
    r::note_hit(r::kModeSiluQ8);
    r::note_hit(r::kModeGateVector);
    r::note_hit(3);  // invalid bit ignored
    check(r::g_telemetry.hits[0].load() == 2, "bit0 hits");
    check(r::g_telemetry.hits[1].load() == 1, "bit1 hits");
    check(r::g_telemetry.hits[2].load() == 1, "bit2 hits");
    check(r::g_telemetry.hits[3].load() == 1, "bit3 hits");
    check(r::g_telemetry.bypass_calls.load() == 0, "hits are not bypasses");

    r::note_bypass(r::kModeSiluQ8, r::Bypass::UpNotFused);
    r::note_bypass(r::kModeNormQ8, r::Bypass::Shape);
    check(r::g_telemetry.bypass_calls.load() == 2, "bypass count");
    check(r::g_telemetry.last_bypass_bit.load() == static_cast<std::uint32_t>(r::kModeNormQ8), "last bypass bit");
    check(r::g_telemetry.last_bypass_reason.load() == static_cast<std::uint32_t>(r::Bypass::Shape),
          "last bypass reason");
    r::reset_telemetry();
    check(r::g_telemetry.hits[0].load() == 0 && r::g_telemetry.hits[1].load() == 0 &&
              r::g_telemetry.hits[2].load() == 0 && r::g_telemetry.hits[3].load() == 0 &&
              r::g_telemetry.bypass_calls.load() == 0 && r::g_telemetry.last_bypass_bit.load() == 0 &&
              r::g_telemetry.last_bypass_reason.load() == 0,
          "reset clears all counters");
}

}  // namespace

int main() {
    try {
        policy_defaults_and_parsing();
        bit_indices_and_reasons();
        geometry_helpers();
        telemetry_contract();
    } catch (const std::exception& e) {
        std::cerr << "RESIDUAL CONTRACT FAILURE: " << e.what() << "\n";
        return 1;
    }
    std::cout << "ALL RESIDUAL CONTRACT TESTS PASSED\n";
    return 0;
}
