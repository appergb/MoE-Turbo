// Offline host-only contract for the speculative-verification Q8 projection
// prefetch policy (inference/speculation/projection). No CUDA headers.

#include "../../../inference/speculation/projection/verify_q8_api.hpp"
#include "../../../inference/speculation/projection/verify_q8_policy.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace vq = moe_turbo::speculation::projection;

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
}

bool contains(const char* hay, const char* needle) {
    return std::strstr(hay, needle) != nullptr;
}

void policy_parsing() {
    check(std::strcmp(vq::kEnvName, "MOE_TURBO_VERIFY_Q8") == 0, "env name");
    check(std::strcmp(vq::kBudgetEnvName, "MOE_TURBO_VERIFY_Q8_BUDGET_MIB") == 0, "budget env name");
    check(vq::kMaxVerifyRows == 16 && vq::kDefaultBudgetMiB == 24 && vq::kQ8PlanesType == 1002,
          "policy constants");
    check(vq::parse_enabled(nullptr) == false, "null is off");
    check(vq::parse_enabled("") == false, "empty is off");
    check(vq::parse_enabled("0") == false, "0 is off");
    check(vq::parse_enabled("1") == true, "1 is on");
    for (const char* bad : {"01", "10", "true", "on", "yes", " 1", "1 ", "+1", "-1", "1.0"}) {
        check(vq::parse_enabled(bad) == false, "strict enabled parser");
    }
    check(vq::parse_budget_mib(nullptr) == vq::kDefaultBudgetMiB, "budget default");
    check(vq::parse_budget_mib("") == vq::kDefaultBudgetMiB, "budget empty");
    check(vq::parse_budget_mib("0") == 0, "budget zero");
    check(vq::parse_budget_mib("16") == 16, "budget decimal");
    check(vq::parse_budget_mib("256") == 256, "budget max");
    for (const char* bad : {"-1", "257", "1x", " 8", "8 ", "+8", "1.5", "999999999"}) {
        check(vq::parse_budget_mib(bad) == vq::kDefaultBudgetMiB, "malformed budget falls back");
    }

    set_env(vq::kEnvName, nullptr);
    vq::set_enabled_for_test(1);
    check(vq::enabled(), "test override on");
    vq::set_enabled_for_test(0);
    check(!vq::enabled(), "test override off");
    vq::set_enabled_for_test(-1);
    check(!vq::enabled(), "default off when env unset");
    set_env(vq::kEnvName, "1");
    vq::set_enabled_for_test(-1);
    check(vq::enabled(), "env 1 on");
    set_env(vq::kEnvName, "yes");
    vq::set_enabled_for_test(-1);
    check(!vq::enabled(), "invalid env off");
    set_env(vq::kEnvName, nullptr);
    vq::set_enabled_for_test(1);
}

void builder_gdn_budget_and_order() {
    // Qwen4-35B-A3B production attention projection shapes (q8_planes).
    constexpr int kK = 2048;
    constexpr std::uintptr_t a = 0x1000000u;
    const vq::MatrixMeta mats[] = {
        {reinterpret_cast<const void*>(a), vq::kQ8PlanesType, kK, 12288},
        {reinterpret_cast<const void*>(a + 0x1800000u + 0x180000u), vq::kQ8PlanesType, kK, 64},
    };
    vq::PrefetchDesc d{};
    const int budget = 24 * 1024 * 1024;
    check(vq::build_prefetch_desc(mats, 2, 8, budget, vq::Site::Attn, d) == vq::Bypass::None, "gdn build");
    check(d.valid() && d.rows == 8 && d.site == static_cast<std::uint8_t>(vq::Site::Attn), "gdn desc meta");
    check(d.total_bytes == static_cast<std::uint32_t>(budget), "gdn budget exactly consumed");
    check(d.total_bytes % vq::kPrefetchLineBytes == 0, "line multiple");
    // Scale plane first, then code plane; every slice 128-byte aligned.
    check(d.n_slices == 2, "gdn two slices within budget");
    check(d.slices[0].ptr == a + 0x1800000u, "scales first");
    check(d.slices[0].bytes == 12288u * 64u * 2u, "full scale plane");
    check(d.slices[1].ptr == a, "codes second");
    check(d.slices[1].bytes == 12288u * 2048u - 12288u * 64u * 2u, "trimmed code plane");
    for (std::uint32_t i = 0; i < d.n_slices; ++i) {
        check((d.slices[i].ptr & 127u) == 0u && (d.slices[i].bytes & 127u) == 0u, "slice alignment");
    }

    vq::PrefetchDesc d0{};
    check(vq::build_prefetch_desc(mats, 2, 8, 0, vq::Site::Attn, d0) == vq::Bypass::BudgetZero,
          "zero budget");
    check(!d0.valid(), "budget-zero desc remains empty");
}

void builder_qsa_fits_all() {
    constexpr int kK = 2048;
    constexpr std::uintptr_t base = 0x4000000u;
    const int n_out[] = {8192, 512, 512, 512, 128};
    vq::MatrixMeta mats[5]{};
    std::uintptr_t at = base;
    std::uint64_t expect = 0;
    for (int i = 0; i < 5; ++i) {
        mats[i] = {reinterpret_cast<const void*>(at), vq::kQ8PlanesType, kK, n_out[i]};
        const std::uint64_t bytes = static_cast<std::uint64_t>(n_out[i]) * kK * 34u / 32u;
        expect += bytes;
        at += bytes + 4096u;
    }
    vq::PrefetchDesc d{};
    check(vq::build_prefetch_desc(mats, 5, 15, 24 * 1024 * 1024, vq::Site::Attn, d) == vq::Bypass::None,
          "qsa build");
    check(d.rows == 15, "qsa rows preserved");
    check(d.n_slices == 10, "five matrices scale+code slices");
    check(d.total_bytes == expect, "qsa fits full byte budget");
    for (std::uint32_t i = 0; i < d.n_slices; ++i) {
        check((d.slices[i].ptr & 127u) == 0u && (d.slices[i].bytes & 127u) == 0u, "qsa line alignment");
    }
}

void builder_bypasses() {
    constexpr int kK = 2048;
    const vq::MatrixMeta good[] = {{reinterpret_cast<const void*>(0x800000u), vq::kQ8PlanesType, kK, 512}};
    vq::PrefetchDesc d{};
    check(vq::build_prefetch_desc(good, 1, 0, 1 << 20, vq::Site::Attn, d) == vq::Bypass::RowsOutOfRange,
          "rows 0");
    check(vq::build_prefetch_desc(good, 1, 17, 1 << 20, vq::Site::Attn, d) == vq::Bypass::RowsOutOfRange,
          "rows 17");
    check(vq::build_prefetch_desc(nullptr, 0, 8, 1 << 20, vq::Site::Attn, d) == vq::Bypass::MissingWeight,
          "null mats");
    const vq::MatrixMeta nulls[] = {{nullptr, vq::kQ8PlanesType, kK, 512}};
    check(vq::build_prefetch_desc(nulls, 1, 8, 1 << 20, vq::Site::Attn, d) == vq::Bypass::MissingWeight,
          "null ptr");
    const vq::MatrixMeta raw[] = {{reinterpret_cast<const void*>(0x800000u), 8, kK, 512}};
    check(vq::build_prefetch_desc(raw, 1, 8, 1 << 20, vq::Site::Attn, d) == vq::Bypass::NotQ8Planes,
          "raw q8_0 not planes");
    const vq::MatrixMeta bad_align[] = {{reinterpret_cast<const void*>(0x800004u), vq::kQ8PlanesType, kK, 512}};
    check(vq::build_prefetch_desc(bad_align, 1, 8, 1 << 20, vq::Site::Attn, d) == vq::Bypass::Alignment,
          "misaligned plane");
    const vq::MatrixMeta bad_k[] = {{reinterpret_cast<const void*>(0x800000u), vq::kQ8PlanesType, 1152, 512}};
    check(vq::build_prefetch_desc(bad_k, 1, 8, 1 << 20, vq::Site::Attn, d) == vq::Bypass::Shape,
          "n_in multiple 256 required");
    const vq::MatrixMeta bad_n[] = {{reinterpret_cast<const void*>(0x800000u), vq::kQ8PlanesType, kK, 48}};
    check(vq::build_prefetch_desc(bad_n, 1, 8, 1 << 20, vq::Site::Attn, d) == vq::Bypass::Shape,
          "n_out multiple 32 required");
    vq::MatrixMeta many[9]{};
    for (int i = 0; i < 9; ++i) {
        many[i] = {reinterpret_cast<const void*>(0x1000000u + static_cast<std::uintptr_t>(i) * 0x400000u),
                   vq::kQ8PlanesType, kK, 512};
    }
    check(vq::build_prefetch_desc(many, 9, 8, 64 * 1024 * 1024, vq::Site::Attn, d) ==
              vq::Bypass::SlicesOverflow,
          "slice capacity fallback");
    check(vq::build_prefetch_desc(good, 1, 8, 64, vq::Site::Attn, d) == vq::Bypass::BudgetZero,
          "budget below one line");
}

void telemetry_and_report() {
    vq::reset_telemetry();
    constexpr int kK = 2048;
    const vq::MatrixMeta mats[] = {{reinterpret_cast<const void*>(0xC000000u), vq::kQ8PlanesType, kK, 512}};
    vq::PrefetchDesc d{};
    check(vq::build_prefetch_desc(mats, 1, 8, 1 << 20, vq::Site::Attn, d) == vq::Bypass::None, "build for telemetry");
    vq::note_hit(d);
    vq::note_hit(d);
    vq::note_fallback(vq::Bypass::NoBell);
    vq::note_fallback(vq::Bypass::StalePending);
    char buf[1024];
    vq::render_report(buf, sizeof(buf), 7, 123456, true);
    check(contains(buf, "moe-turbo: verify_q8 scheduled=2"), "report hits");
    check(contains(buf, " fallback=2"), "report fallback");
    check(contains(buf, "device_ok=1 device_execs=7 device_hint_bytes=123456"), "report device counters");
    check(contains(buf, "rows={8:2/"), "report row histogram");
    check(contains(buf, "no-bell:1"), "report no-bell reason");
    check(contains(buf, "stale-pending:1"), "report stale reason");
    vq::reset_telemetry();
    vq::render_report(buf, sizeof(buf), 0, 0, false);
    check(contains(buf, "scheduled=0 bytes=0 slices=0 fallback=0 device_ok=0"), "reset clears counters");
    check(vq::bypass_index(vq::Bypass::NoBell) > 0 &&
              std::strcmp(vq::bypass_name(vq::Bypass::NoBell), "no-bell") == 0,
          "reason naming");
}

}  // namespace

static void verify_grid() {
    for (const auto* raw : {"", "0", "-1", "4 ", "3", "32", "16z", "04", "0016"})
        check(vq::parse_grid(raw) == 1, "invalid grid must preserve the single-block path");
    check(vq::parse_grid(nullptr) == 1, "default grid changed");
    check(vq::parse_hint_spacing(nullptr) == 128, "default spacing changed");
    for (const auto* invalid : {"", "0", "16", "32x", "064", "64 ", "256", "-32"})
        check(vq::parse_hint_spacing(invalid) == 128, "invalid spacing must preserve 128 B");
    for (unsigned blocks : {1u, 2u, 4u, 8u, 16u}) {
        const std::string label = std::to_string(blocks);
        check(vq::parse_grid(label.c_str()) == static_cast<int>(blocks), "wrong projection grid");
        for (const unsigned spacing : {32u, 64u, 128u}) {
            check(vq::parse_hint_spacing(std::to_string(spacing).c_str()) == spacing, "wrong hint spacing");
            const unsigned batch = spacing * 32;
            for (unsigned count : {1u, 31u, 33u, 480u, 2048u, 8193u, (24u << 20) / spacing}) {
                std::vector<unsigned char> touched(count);
                for (unsigned block = 0; block < blocks; ++block)
                    for (unsigned warp = 1; warp < 16; ++warp) {
                        const auto stripe = vq::hint_stripe(block, blocks, warp, spacing);
                        check(stripe.first % batch == 0 && stripe.stride > 0 && stripe.stride % batch == 0,
                              "unaligned projection stripe");
                        for (unsigned i = stripe.first / spacing; i < count; i += stripe.stride / spacing)
                            for (unsigned j = i; j < count && j < i + 32; ++j)
                                check(!touched[j]++, "duplicate hint");
                    }
                for (auto n : touched) check(n == 1, "missing hint");
            }
        }
    }
}

int main() try {
    verify_grid();
    policy_parsing();
    builder_gdn_budget_and_order();
    builder_qsa_fits_all();
    builder_bypasses();
    telemetry_and_report();
    std::cout << "verify_q8_projection_contract: PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "verify_q8_projection_contract: FAIL: " << e.what() << "\n";
    return 1;
}
