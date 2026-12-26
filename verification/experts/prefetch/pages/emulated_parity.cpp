// Local bitwise parity using the existing Q4_K/Q5_K/Q6_K scalar emulators:
// real format layouts (Q4_K 144 B / Q5_K 176 B gate+up blocks, Q6_K 210 B down
// blocks), m = 2, run baseline compute, run the cold-pages OFF/ON/Observe
// prefetch paths (actual hardware prefetch on host), recompute and compare all
// output bytes plus weight buffer contents.
#include "cpu_q4k_compute.hpp"
#include "cpu_q6k_compute.hpp"

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include "plan.hpp"
#include "policy.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace m4 = strata::poly::moe_turbo_q4k;
namespace m6 = strata::poly::moe_turbo_q6k;
namespace pp = moe_turbo::prefetch::pages;

extern "C" void moe_turbo_q4k_emu_prefetch(const char*, int) noexcept {}

namespace {

int g_fail = 0;
void check(bool ok, const char* msg) {
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", msg);
    }
}

struct Expert {
    const std::uint8_t* gate = nullptr;
    const std::uint8_t* up = nullptr;
    const std::uint8_t* down = nullptr;
    const std::uint8_t* tmac_gate = nullptr;
    const std::uint8_t* tmac_up = nullptr;
    const std::uint8_t* tmac_down = nullptr;
};

uint16_t half(std::mt19937& rng) {
    return static_cast<uint16_t>(((rng() & 1u) << 15) | ((rng() % 30u) << 10) | (rng() & 0x3FFu));
}

void fill_matrix(int rows, int cols, std::size_t block_bytes, int type, std::uint8_t* p, std::mt19937& rng) {
    const int nb = cols / 256;
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < nb; ++i) {
            std::uint8_t* blk = p + static_cast<std::size_t>(r) * nb * block_bytes +
                                static_cast<std::size_t>(i) * block_bytes;
            for (std::size_t k = 0; k < block_bytes; ++k) blk[k] = static_cast<std::uint8_t>(rng());
            const std::uint16_t s = half(rng);
            std::memcpy(blk + (type == 14 ? 208 : 0), &s, 2);
            if (type == 12 || type == 13) std::memcpy(blk + 2, &s, 2);
        }
    }
}

void fill_act(std::uint8_t* p, int nb, std::mt19937& rng) {
    for (int i = 0; i < nb; ++i) {
        block_q8_K y{};
        y.d = 0.5f + static_cast<float>(rng() % 17u) / 64.0f;
        for (int k = 0; k < 256; ++k) y.qs[k] = static_cast<std::int8_t>(static_cast<int>(rng() % 255u) - 127);
        for (int k = 0; k < 16; ++k) y.bsums[k] = static_cast<std::int16_t>(static_cast<int>(rng() % 2001u) - 1000);
        std::memcpy(p + static_cast<std::size_t>(i) * sizeof(block_q8_K), &y, sizeof(y));
    }
}

void run_case(int gu_type, std::uint32_t seed, int* cases) {
    constexpr int rows = 8, n = 256;
    const std::size_t gb = gu_type == 12 ? 144u : 176u;
    const std::size_t db = 210u;
    const std::size_t g_row = gb, u_row = gb, d_row = db;
    std::mt19937 rng(seed);
    std::vector<std::uint8_t> g(static_cast<std::size_t>(rows) * g_row);
    std::vector<std::uint8_t> u(static_cast<std::size_t>(rows) * u_row);
    std::vector<std::uint8_t> d(static_cast<std::size_t>(rows) * d_row);
    fill_matrix(rows, n, gb, gu_type, g.data(), rng);
    fill_matrix(rows, n, gb, gu_type, u.data(), rng);
    fill_matrix(rows, n, db, 14, d.data(), rng);
    const std::vector<std::uint8_t> g_before = g, u_before = u, d_before = d;
    std::vector<std::uint8_t> act(2 * sizeof(block_q8_K));
    fill_act(act.data(), 1, rng);
    fill_act(act.data() + sizeof(block_q8_K), 1, rng);
    const void* acts[2] = {act.data(), act.data() + sizeof(block_q8_K)};

    auto compute = [&](std::vector<std::uint8_t>& out) {
        const int stride = 16;
        const std::size_t nout = static_cast<std::size_t>(rows) * stride * sizeof(float);
        out.assign(3 * nout + 32, 0xCD);
        float* go = reinterpret_cast<float*>(out.data());
        float* uo = reinterpret_cast<float*>(out.data() + nout);
        float* dow = reinterpret_cast<float*>(out.data() + 2 * nout);
        if (gu_type == 12) {
            m4::q4k_products_avx2(12, n, rows, 2, go, stride, g.data(), g_row, acts, false);
            m4::q4k_products_avx2(12, n, rows, 2, uo, stride, u.data(), u_row, acts, false);
        } else {
            m4::q4k_products_avx2(13, n, rows, 2, go, stride, g.data(), g_row, acts, false);
            m4::q4k_products_avx2(13, n, rows, 2, uo, stride, u.data(), u_row, acts, false);
        }
        m6::q6k_products_avx2(14, n, rows, 2, dow, stride, d.data(), d_row, acts);
    };

    pp::reset_override();
    std::vector<std::uint8_t> base;
    compute(base);

    pp::Config cfg;
    cfg.mode = pp::Mode::On;
    cfg.window = 1;
    cfg.lines = 2;
    cfg.multi_lines = 2;
    cfg.multi_min = 2;
    cfg.budget_kib = 4;
    pp::set_override(cfg);
    const pp::LayerPlan plan = pp::make_layer_plan(true);
    Expert ex[2];
    ex[0] = {g.data(), u.data(), d.data(), nullptr, nullptr, nullptr};
    ex[1] = {g.data(), u.data(), d.data(), nullptr, nullptr, nullptr};
    const int byp[2] = {0, 1};
    const int runp[3] = {0, 1, 2};
    const int orderp[2] = {0, 1};
    pp::reset_telemetry();
    // u=0 run computes; target run1 prefetches actual page-entry lines.
    pp::gu_task(plan, 0, 0, rows, 2, byp, runp, orderp, ex, nullptr, rows, g_row, u_row, pp::HardwareSink{});
    pp::down_task(plan, 0, 0, rows, 2, byp, runp, ex, nullptr, rows, d_row, pp::HardwareSink{});
    const pp::Counters oc = pp::snapshot();
    check(oc.gu_lines > 0 && oc.down_lines > 0, "emulated on activation lines");
    std::vector<std::uint8_t> on;
    compute(on);
    check(on == base, "emulated ON output bitwise");
    check(g == g_before && u == u_before && d == d_before, "emulated ON weights unchanged");

    // Observe prefetch plan records would lines but never writes sink/weights.
    pp::Config obs = cfg;
    obs.mode = pp::Mode::Observe;
    pp::set_override(obs);
    const pp::LayerPlan oplan = pp::make_layer_plan(true);
    pp::reset_telemetry();
    pp::gu_task(oplan, 0, 0, rows, 2, byp, runp, orderp, ex, nullptr, rows, g_row, u_row, pp::HardwareSink{});
    pp::down_task(oplan, 0, 0, rows, 2, byp, runp, ex, nullptr, rows, d_row, pp::HardwareSink{});
    const pp::Counters c2 = pp::snapshot();
    check(c2.would_gu_lines == oc.gu_lines && c2.would_down_lines == oc.down_lines,
          "emulated observe mirrors on lines");
    check(c2.gu_lines == 0 && c2.down_lines == 0, "emulated observe zero issued");
    std::vector<std::uint8_t> off;
    pp::reset_override();
    compute(off);
    check(off == base, "emulated OFF output bitwise");
    ++*cases;
}

}  // namespace

int main() {
    int cases = 0;
    run_case(12, 0x51A7E001u, &cases);
    run_case(13, 0x51A7E002u, &cases);
    pp::reset_override();
    if (g_fail != 0) {
        std::printf("cold_pages_emulated_parity: FAIL (%d)\n", g_fail);
        return 1;
    }
    std::printf("cold_pages_emulated_parity: PASS (%d format cases)\n", cases);
    return 0;
}
