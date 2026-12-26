// Exhaustive offline contract tests for front_l2_warm (C++17 & C++20, ASan/UBSan + TSan).
// Exercises strict default-OFF allowlist parsing, inward 128B alignment, Q8_planes/Q8_0/Q6_K
// byte accounting, real Qwen4-35B-A3B GDN/QSA/Layer-39 geometries, all bypass reasons,
// exhaustive disjoint/complete stripe coverage, 0-ULP bell_add merge, and 8-thread concurrency.

#include "inference/speculation/front_l2_warm/reference/cpu_reference.hpp"
#include "inference/speculation/front_l2_warm/runtime.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace fl2 = moe_turbo::speculation::front_l2_warm;
namespace ref = moe_turbo::speculation::front_l2_warm::reference;

namespace {

int g_failures = 0;

void expect_true(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
        ++g_failures;
    }
}

#define CHECK(cond) expect_true((cond), #cond, __LINE__)

void test_config_allowlist() {
    // Default OFF on null, empty, "0", "off", or arbitrary garbage.
    CHECK(fl2::parse_mode(nullptr) == fl2::WarmMode::Off);
    CHECK(fl2::parse_mode("") == fl2::WarmMode::Off);
    CHECK(fl2::parse_mode("0") == fl2::WarmMode::Off);
    CHECK(fl2::parse_mode("off") == fl2::WarmMode::Off);
    CHECK(fl2::parse_mode("true") == fl2::WarmMode::Off);
    CHECK(fl2::parse_mode("SECTOR32") == fl2::WarmMode::Off);
    CHECK(fl2::parse_mode("sector32 ") == fl2::WarmMode::Off);

    // Valid allowlist strings.
    CHECK(fl2::parse_mode("1") == fl2::WarmMode::Sector32);
    CHECK(fl2::parse_mode("sector32") == fl2::WarmMode::Sector32);
    CHECK(fl2::parse_mode("sector32_qkv") == fl2::WarmMode::Sector32QkvOnly);
    CHECK(fl2::parse_mode("bind128") == fl2::WarmMode::Bind128);
    CHECK(fl2::parse_mode("bind256") == fl2::WarmMode::Bind256);
    CHECK(fl2::parse_mode("full16") == fl2::WarmMode::Full16);
    CHECK(fl2::parse_mode("prefetch") == fl2::WarmMode::Prefetch);

    // Grid allowlist: {4, 8, 12, 16, 24, 32}, default 16.
    CHECK(fl2::parse_grid_blocks(nullptr) == 16);
    CHECK(fl2::parse_grid_blocks("") == 16);
    CHECK(fl2::parse_grid_blocks("0") == 16);
    CHECK(fl2::parse_grid_blocks("3") == 16);
    CHECK(fl2::parse_grid_blocks("10") == 16);
    CHECK(fl2::parse_grid_blocks("64") == 16);
    CHECK(fl2::parse_grid_blocks("-8") == 16);
    CHECK(fl2::parse_grid_blocks("16x") == 16);
    for (int g : {4, 8, 12, 16, 24, 32}) {
        const std::string s = std::to_string(g);
        CHECK(fl2::parse_grid_blocks(s.c_str()) == g);
    }

    // Budget strict decimal [1, 32], default 28.
    CHECK(fl2::parse_budget_mib(nullptr) == 28);
    CHECK(fl2::parse_budget_mib("0") == 28);
    CHECK(fl2::parse_budget_mib("33") == 28);
    CHECK(fl2::parse_budget_mib("abc") == 28);
    CHECK(fl2::parse_budget_mib("1") == 1);
    CHECK(fl2::parse_budget_mib("24") == 24);
    CHECK(fl2::parse_budget_mib("32") == 32);

    // Combined parser.
    const fl2::Config off_cfg = fl2::parse_config_strings(nullptr, nullptr, nullptr, nullptr, nullptr);
    CHECK(!off_cfg.enabled());
    CHECK(!off_cfg.include_hc_attn());
    CHECK(!off_cfg.include_output_head());
    CHECK(!off_cfg.include_wo_tail);
    CHECK(!off_cfg.trace);

    const fl2::Config qkv_cfg = fl2::parse_config_strings("sector32_qkv", "24", "30", "1", "1");
    CHECK(qkv_cfg.enabled());
    CHECK(qkv_cfg.mode == fl2::WarmMode::Sector32QkvOnly);
    CHECK(qkv_cfg.grid_blocks == 24);
    CHECK(qkv_cfg.budget_mib == 30);
    CHECK(!qkv_cfg.include_hc_attn());
    CHECK(!qkv_cfg.include_output_head());
    CHECK(qkv_cfg.include_wo_tail);
    CHECK(qkv_cfg.trace);
}

void test_matrix_bytes_and_inward_alignment() {
    // Q8_planes: [12288, 2048] -> codes = 25,165,824, scales = 1,572,864.
    const auto* base = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x10000000ull));
    const fl2::MatrixSpec gdn_wqkv{base, fl2::kTypeQ8Planes, 2048, 12288};
    const fl2::MatrixByteLayout lg = fl2::inspect_matrix_bytes(gdn_wqkv);
    CHECK(lg.ok);
    CHECK(lg.first_off == 25165824ull);
    CHECK(lg.first_len == 1572864ull);
    CHECK(lg.second_off == 0ull);
    CHECK(lg.second_len == 25165824ull);

    // Q8_0: hc_attn.down_inject [260, 8192] -> 260 * 256 * 34 = 2,263,040 B.
    const fl2::MatrixSpec hc_dn{base, fl2::kTypeQ8_0, 8192, 260};
    const fl2::MatrixByteLayout ld = fl2::inspect_matrix_bytes(hc_dn);
    CHECK(ld.ok);
    CHECK(ld.first_off == 0ull);
    CHECK(ld.first_len == 2263040ull);
    CHECK(ld.second_len == 0ull);

    // Q6_K: output_ [248320, 2048] -> 248320 * 8 * 210 = 417,177,600 B.
    const fl2::MatrixSpec lm_head{base, fl2::kTypeQ6_K, 2048, 248320};
    const fl2::MatrixByteLayout l6 = fl2::inspect_matrix_bytes(lm_head);
    CHECK(l6.ok);
    CHECK(l6.first_off == 0ull);
    CHECK(l6.first_len == 417177600ull);

    // Adversarial misaligned pointers must trim strictly INWARD to 128B boundaries!
    fl2::Config cfg{};
    cfg.mode = fl2::WarmMode::Sector32;
    cfg.budget_mib = 28;
    for (std::uintptr_t mis : {1u, 7u, 8u, 16u, 64u, 127u}) {
        const std::uintptr_t raw = 0x20000000ull + mis;
        const fl2::MatrixSpec m{reinterpret_cast<const void*>(raw), fl2::kTypeQ8_0, 256, 4};  // 4 * 8 * 34 = 1088 B
        fl2::PlanInputs pin{};
        pin.site = fl2::TargetSite::NextLayerFront;
        pin.rows = 4;
        pin.primary_mats = &m;
        pin.n_primary = 1;
        fl2::WarmPlan plan{};
        CHECK(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::None);
        CHECK(plan.n_slices == 1u);
        CHECK((plan.slices[0].ptr & 127u) == 0u);
        CHECK((plan.slices[0].bytes & 127u) == 0u);
        CHECK(plan.slices[0].ptr >= raw);
        CHECK(plan.slices[0].ptr + plan.slices[0].bytes <= raw + 1088ull);
    }

    // Tiny tensor (< 128 B usable after inward trim) must NEVER underflow or emit OOB slice!
    {
        const std::uintptr_t raw = 0x30000001ull;
        const fl2::MatrixSpec tiny{reinterpret_cast<const void*>(raw), fl2::kTypeQ8_0, 32, 3};  // 102 B
        fl2::PlanInputs pin{};
        pin.site = fl2::TargetSite::NextLayerFront;
        pin.rows = 1;
        pin.primary_mats = &tiny;
        pin.n_primary = 1;
        fl2::WarmPlan plan{};
        CHECK(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::BudgetZero);
        CHECK(!plan.valid());
    }
}

void test_qwen4_geometries_and_priority() {
    auto ptr_at = [](std::uintptr_t a) { return reinterpret_cast<const void*>(a); };

    // 1. GDN Layer L -> L+1 (hc_attn 4.49 MB + wqkv_gate 26.74 MB + beta_alpha 0.14 MB = 31.37 MB -> capped at 28 MiB).
    fl2::Config cfg{};
    cfg.mode = fl2::WarmMode::Sector32;
    cfg.budget_mib = 28;
    cfg.include_wo_tail = true;

    const fl2::MatrixSpec hc[2] = {
        {ptr_at(0x10000000ull), fl2::kTypeQ8_0, 8192, 260},  // 2,263,040 B (exact 128B multiple)
        {ptr_at(0x11000000ull), fl2::kTypeQ8_0, 256, 8192},  // 2,228,224 B -> exact 128B multiple
    };
    const fl2::MatrixSpec gdn_pri[2] = {
        {ptr_at(0x20000000ull), fl2::kTypeQ8Planes, 2048, 12288},  // scales 1,572,864 + codes 25,165,824
        {ptr_at(0x24000000ull), fl2::kTypeQ8Planes, 2048, 64},
    };
    const fl2::MatrixSpec wo[1] = {
        {ptr_at(0x30000000ull), fl2::kTypeQ8Planes, 4096, 2048},
    };

    fl2::PlanInputs pin{};
    pin.site = fl2::TargetSite::NextLayerFront;
    pin.rows = 8;
    pin.hc_mats = hc;
    pin.n_hc = 2;
    pin.primary_mats = gdn_pri;
    pin.n_primary = 2;
    pin.tail_mats = wo;
    pin.n_tail = 1;

    fl2::WarmPlan plan{};
    CHECK(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::None);
    CHECK(plan.valid());
    CHECK(plan.total_bytes == 28u * 1024u * 1024u);
    CHECK(plan.hc_bytes == 2263040u + 2228224u);
    CHECK(plan.qkv_bytes == plan.total_bytes - plan.hc_bytes);
    CHECK(plan.wo_bytes == 0u);  // GDN consumes full 28 MiB -> B.wo not added!
    // Slice order: hc_dn -> hc_up -> wqkv_gate.scales -> wqkv_gate.codes (trimmed).
    CHECK(plan.n_slices == 4u);
    CHECK(plan.slices[0].ptr == 0x10000000ull);
    CHECK(plan.slices[1].ptr == 0x11000000ull);
    CHECK(plan.slices[2].ptr == 0x20000000ull + 25165824ull);  // scales BEFORE codes!
    CHECK(plan.slices[2].bytes == 1572864u);
    CHECK(plan.slices[3].ptr == 0x20000000ull);

    // 2. QSA Layer L -> L+1 (hc_attn 4.49 MB + QSA QKV+idx 21.44 MB = 25.93 MB < 28 MiB -> spare 3.43 MB fills B.wo!).
    const fl2::MatrixSpec qsa_pri[5] = {
        {ptr_at(0x40000000ull), fl2::kTypeQ8Planes, 2048, 8192},
        {ptr_at(0x42000000ull), fl2::kTypeQ8Planes, 2048, 512},
        {ptr_at(0x43000000ull), fl2::kTypeQ8Planes, 2048, 512},
        {ptr_at(0x44000000ull), fl2::kTypeQ8Planes, 2048, 512},
        {ptr_at(0x45000000ull), fl2::kTypeQ8Planes, 2048, 128},
    };
    pin.primary_mats = qsa_pri;
    pin.n_primary = 5;
    fl2::WarmPlan qsa_plan{};
    CHECK(fl2::build_warm_plan(cfg, pin, qsa_plan) == fl2::BypassReason::None);
    CHECK(qsa_plan.total_bytes == 28u * 1024u * 1024u);
    CHECK(qsa_plan.hc_bytes == 2263040u + 2228224u);
    CHECK(qsa_plan.qkv_bytes > 21000000u);
    CHECK(qsa_plan.wo_bytes > 3000000u);  // Spare L2 budget filled with B.wo!
    CHECK(qsa_plan.n_slices == 14u);      // 2 hc + 10 qsa (5*2) + 2 wo (scales + codes) <= kMaxSlices (16)!

    // With include_wo_tail = false (default), wo_bytes == 0!
    cfg.include_wo_tail = false;
    fl2::WarmPlan qsa_nowo{};
    CHECK(fl2::build_warm_plan(cfg, pin, qsa_nowo) == fl2::BypassReason::None);
    CHECK(qsa_nowo.wo_bytes == 0u);
    CHECK(qsa_nowo.n_slices == 12u);

    // 3. Layer 39 -> Output Head (out_hc 4.49 MB + output_ Q6_K LM head prefix up to 28 MiB!).
    const fl2::MatrixSpec lm[1] = {
        {ptr_at(0x60000000ull), fl2::kTypeQ6_K, 2048, 248320},
    };
    fl2::PlanInputs l39{};
    l39.site = fl2::TargetSite::OutputHead;
    l39.rows = 15;  // dual-bell row count!
    l39.hc_mats = hc;
    l39.n_hc = 2;
    l39.primary_mats = lm;
    l39.n_primary = 1;
    fl2::WarmPlan head_plan{};
    CHECK(fl2::build_warm_plan(cfg, l39, head_plan) == fl2::BypassReason::None);
    CHECK(head_plan.total_bytes == 28u * 1024u * 1024u);
    CHECK(head_plan.hc_bytes == 2263040u + 2228224u);
    CHECK(head_plan.head_bytes == head_plan.total_bytes - head_plan.hc_bytes);
    CHECK(head_plan.qkv_bytes == 0u);
    CHECK(head_plan.n_slices == 3u);
    CHECK(head_plan.slices[2].ptr == 0x60000000ull);

    // 4. Sector32QkvOnly ablation skips hc_attn and bypasses Layer 39 OutputHead.
    fl2::Config qkv_only = cfg;
    qkv_only.mode = fl2::WarmMode::Sector32QkvOnly;
    fl2::WarmPlan p_ablate{};
    CHECK(fl2::build_warm_plan(qkv_only, l39, p_ablate) == fl2::BypassReason::LayerOrder);
    pin.primary_mats = gdn_pri;
    pin.n_primary = 2;
    CHECK(fl2::build_warm_plan(qkv_only, pin, p_ablate) == fl2::BypassReason::None);
    CHECK(p_ablate.hc_bytes == 0u);
    CHECK(p_ablate.qkv_bytes > 26000000u);
}

void test_bypass_reasons() {
    const auto* p = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x10000000ull));
    const fl2::MatrixSpec ok_mat{p, fl2::kTypeQ8Planes, 2048, 512};
    fl2::Config cfg{};
    cfg.mode = fl2::WarmMode::Off;
    fl2::PlanInputs pin{};
    pin.site = fl2::TargetSite::NextLayerFront;
    pin.rows = 4;
    pin.primary_mats = &ok_mat;
    pin.n_primary = 1;

    fl2::WarmPlan plan{};
    CHECK(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::Disabled);

    cfg.mode = fl2::WarmMode::Sector32;
    pin.rows = 0;
    CHECK(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::RowsOutOfRange);
    pin.rows = 17;
    CHECK(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::RowsOutOfRange);

    pin.rows = 4;
    cfg.budget_mib = 0;
    CHECK(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::BudgetZero);
    cfg.budget_mib = 28;

    pin.site = fl2::TargetSite::None;
    CHECK(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::LayerOrder);
    pin.site = fl2::TargetSite::NextLayerFront;

    const fl2::MatrixSpec null_mat{nullptr, fl2::kTypeQ8Planes, 2048, 512};
    pin.primary_mats = &null_mat;
    CHECK(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::MissingWeight);

    const fl2::MatrixSpec bf16_mat{p, 30, 2048, 512};
    pin.primary_mats = &bf16_mat;
    CHECK(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::UnsupportedType);

    const fl2::MatrixSpec bad_shape{p, fl2::kTypeQ8Planes, 128, 512};
    pin.primary_mats = &bad_shape;
    CHECK(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::InvalidShape);

    const fl2::MatrixSpec bad_align{reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x10000004ull)),
                                     fl2::kTypeQ8Planes, 2048, 512};
    pin.primary_mats = &bad_align;
    CHECK(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::UnalignedWeight);
    const auto top = (std::numeric_limits<std::uintptr_t>::max)();
    const fl2::MatrixSpec overflow{reinterpret_cast<const void*>(top - 127),
                                   fl2::kTypeQ8Planes, 2048, 512};
    pin.primary_mats = &overflow;
    CHECK(fl2::build_warm_plan(cfg, pin, plan) == fl2::BypassReason::InvalidShape);
    CHECK(!plan.valid());
    plan.n_slices = fl2::kMaxSlices + 1;
    plan.total_bytes = 128;
    CHECK(!plan.valid());
    plan.n_slices = 1;
    plan.slices[0] = {0u, 128u};
    CHECK(!plan.valid());
    plan.slices[0] = {0x101u, 128u};
    CHECK(!plan.valid());
    plan.slices[0] = {0x100u, 1u};
    CHECK(!plan.valid());
    plan.slices[0] = {0x100u, UINT32_MAX};
    CHECK(!plan.valid());
    plan.slices[0] = {UINT64_MAX - 127u, 128u};
    CHECK(!plan.valid());
    plan.slices[0] = {0x100u, 128u};
    plan.n_slices = 2;
    plan.slices[1] = {0x200u, 128u};
    CHECK(!plan.valid());
    plan.total_bytes = 256;
    CHECK(plan.valid());
}

void test_stripe_coverage_exhaustive() {
    const std::uint32_t grids[] = {4u, 8u, 12u, 16u, 24u, 32u};
    const std::uint32_t sizes[] = {256u, 512u, 4096u, 65536u, 262144u, 2228224u};
    struct ModeCheck {
        fl2::WarmMode mode;
        std::uint32_t load_w;
    };
    const ModeCheck modes[] = {
        {fl2::WarmMode::Full16, 16u},
        {fl2::WarmMode::Sector32, 4u},
        {fl2::WarmMode::Bind128, 4u},
        {fl2::WarmMode::Bind256, 4u},
        {fl2::WarmMode::Prefetch, 1u},
    };

    for (std::uint32_t g : grids) {
        for (const ModeCheck& mc : modes) {
            const std::uint32_t step = fl2::mode_step_bytes(mc.mode);
            for (std::uint32_t sz : sizes) {
                const ref::StripeCoverageReport rep = ref::verify_slice_stripes(sz, g, step, mc.load_w);
                CHECK(rep.in_bounds);
                CHECK(rep.disjoint);
                CHECK(rep.complete);
                CHECK(rep.visited_steps == rep.expected_steps);
                CHECK(rep.oob_steps == 0u);
                CHECK(rep.duplicate_steps == 0u);
            }
        }
    }
}

void test_bell_add_0ulp_parity() {
    const int lengths[] = {1, 2, 3, 4, 5, 7, 15, 16, 31, 33, 255, 256, 257, 2048, 8192, 16384};
    const int grids[] = {4, 8, 16, 32};
    for (int n : lengths) {
        std::vector<float> base_acc(static_cast<std::size_t>(n));
        std::vector<float> hy(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            base_acc[static_cast<std::size_t>(i)] = static_cast<float>((i % 17) - 8) * 0.125f + 1e-6f;
            hy[static_cast<std::size_t>(i)] = static_cast<float>((i % 23) - 11) * 0.0625f;
        }
        // Inject IEEE-754 edge cases when n >= 5.
        if (n >= 5) {
            base_acc[0] = -0.0f;
            hy[0] = -0.0f;
            base_acc[1] = std::numeric_limits<float>::denorm_min();
            hy[1] = std::numeric_limits<float>::denorm_min();
            base_acc[2] = std::numeric_limits<float>::infinity();
            hy[2] = 1.0f;
            base_acc[3] = std::numeric_limits<float>::quiet_NaN();
            hy[3] = 2.0f;
            base_acc[4] = -1e30f;
            hy[4] = 1e30f;
        }

        // seq == 0 must be a strict no-op.
        std::vector<float> noop_ref = base_acc;
        std::vector<float> noop_cand = base_acc;
        ref::bell_add_scalar_ref(0u, hy.data(), noop_ref.data(), n);
        ref::bell_add_vec4_sim(0u, hy.data(), noop_cand.data(), n, 16, true);
        CHECK(ref::exact_bit_equal(base_acc.data(), noop_ref.data(), n));
        CHECK(ref::exact_bit_equal(base_acc.data(), noop_cand.data(), n));

        // Active seq must match scalar bit-for-bit for both aligned and unaligned paths across all grids.
        std::vector<float> scalar_out = base_acc;
        ref::bell_add_scalar_ref(42u, hy.data(), scalar_out.data(), n);
        for (int g : grids) {
            for (bool aligned : {true, false}) {
                std::vector<float> cand = base_acc;
                ref::bell_add_vec4_sim(42u, hy.data(), cand.data(), n, g, aligned);
                int diff = -1;
                CHECK(ref::exact_bit_equal(scalar_out.data(), cand.data(), n, &diff));
            }
        }
    }
}

void test_runtime_di_and_concurrency() {
    fl2::Config cfg{};
    cfg.mode = fl2::WarmMode::Sector32;
    cfg.grid_blocks = 24;
    cfg.budget_mib = 28;
    cfg.trace = true;
    fl2::FixedConfigSource src{cfg};
    fl2::AtomicTelemetrySink sink{};
    fl2::Runtime rt{src, sink};

    const auto* p0 = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x10000000ull));
    const fl2::MatrixSpec mat{p0, fl2::kTypeQ8Planes, 2048, 1024};

    constexpr int kThreads = 8;
    constexpr int kIters = 200;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < kIters; ++i) {
                fl2::PlanInputs pin{};
                pin.site = (i % 5 == 0) ? fl2::TargetSite::OutputHead : fl2::TargetSite::NextLayerFront;
                pin.rows = (t % 8) + 1;
                pin.primary_mats = &mat;
                pin.n_primary = 1;
                fl2::WarmPlan plan{};
                const fl2::BypassReason r = rt.build_plan(pin, plan);
                if (r == fl2::BypassReason::None) {
                    rt.note_scheduled(plan, (i % 7) == 0);
                }
                if ((i % 10) == 0) {
                    rt.note_fallback(fl2::BypassReason::NoBell);
                }
            }
        });
    }
    for (auto& th : threads) th.join();

    const fl2::TelemetrySnapshot snap = rt.snapshot();
    CHECK(snap.scheduled == static_cast<std::uint64_t>(kThreads * kIters));
    CHECK(snap.output_head_hits == static_cast<std::uint64_t>(kThreads * (kIters / 5)));
    CHECK(snap.next_layer_hits == snap.scheduled - snap.output_head_hits);
    CHECK(snap.fallback_total == static_cast<std::uint64_t>(kThreads * (kIters / 10)));

    char buf[1280]{};
    fl2::DeviceCounters dev{};
    dev.execs = 120;
    dev.warmed_bytes = 3500000000ull;
    fl2::render_report(buf, sizeof(buf), cfg, snap, true, dev);
    const std::string line(buf);
    CHECK(line.find("moe-turbo: front_l2_warm mode=sector32 grid=24 budget_mib=28") != std::string::npos);
    CHECK(line.find("dev_ok=1 dev_execs=120") != std::string::npos);
    CHECK(line.find("no-bell:") != std::string::npos);
}

}  // namespace

int main() {
    test_config_allowlist();
    test_matrix_bytes_and_inward_alignment();
    test_qwen4_geometries_and_priority();
    test_bypass_reasons();
    test_stripe_coverage_exhaustive();
    test_bell_add_0ulp_parity();
    test_runtime_di_and_concurrency();

    if (g_failures == 0) {
        std::printf("[PASS] front_l2_warm offline_contract_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] front_l2_warm offline_contract_test: %d failures\n", g_failures);
    return 1;
}
