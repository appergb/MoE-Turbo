// batch_parity.cpp - portable emulator bitwise parity for the exact-m2
// row-range consolidation: one multi-token kernel call over nr rows must match
// the original 4-row chunked calls for Q4_K/Q5_K gate/up and Q6_K down, on both
// AVX2 and AVX-VNNI emulators, including unaligned weight offsets, padding,
// extreme blocks and mixed Q4_K gate/up + Q6_K down layouts.
#include "cpu_q4k_compute.hpp"
#include "cpu_q6k_compute.hpp"

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace mt4 = strata::poly::moe_turbo_q4k;
namespace mt6 = strata::poly::moe_turbo_q6k;

extern "C" void moe_turbo_q4k_emu_prefetch(const char*, int) noexcept {}

namespace {

using Q4Fn = void (*)(int, int, int, int, float*, int, const uint8_t*, size_t, const void* const*, bool);
using Q6Fn = void (*)(int, int, int, int, float*, int, const uint8_t*, size_t, const void* const*);

uint16_t finite_half(std::mt19937& rng) {
    const uint16_t sign = static_cast<uint16_t>((rng() & 1u) << 15);
    const uint16_t exp = static_cast<uint16_t>((rng() % 31u) << 10);
    return static_cast<uint16_t>(sign | exp | (rng() & 0x3FFu));
}

void fill_block(int type, uint8_t* blk, std::mt19937& rng, int kind) {
    const size_t bytes = type == 14 ? 210u : type == 12 ? 144u : 176u;
    for (size_t i = 0; i < bytes; ++i) blk[i] = static_cast<uint8_t>(rng());
    const size_t doff = type == 14 ? 208u : 0u;
    const uint16_t d = kind == 1 ? uint16_t(0x3C00u) : finite_half(rng);
    std::memcpy(blk + doff, &d, 2);
    if (type == 12 || type == 13) {
        const uint16_t dm = kind == 1 ? uint16_t(0) : finite_half(rng);
        std::memcpy(blk + 2, &dm, 2);
    }
    if (kind == 2) {
        for (size_t i = 0; i < bytes; ++i) blk[i] = static_cast<uint8_t>((i & 1) ? 0xAAu : 0x55u);
        const uint16_t one = 0x3C00u;
        std::memcpy(blk + doff, &one, 2);
        if (type == 12 || type == 13) std::memcpy(blk + 2, &one, 2);
    }
}

void fill_matrix(int type, int rows, int cols, uint8_t* data, size_t row_bytes, std::mt19937& rng,
                 int kind) {
    const int blck = (type == 14 || type == 12 || type == 13) ? 256 : 32;
    const size_t bb = type == 14 ? 210u : type == 12 ? 144u : 176u;
    const int nb = cols / blck;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < nb; ++i)
            fill_block(type, data + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(i) * bb, rng, kind);
}

void fill_act(uint8_t* data, int nb, std::mt19937& rng, int kind) {
    for (int i = 0; i < nb; ++i) {
        block_q8_K y{};
        y.d = kind == 1 ? 0.f : (static_cast<float>(static_cast<int>(rng() % 2001u) - 1000) / 29.0f);
        for (int k = 0; k < 256; ++k) {
            int v = static_cast<int>(rng() % 256u) - 128;
            if (kind == 1) v = 0;
            else if (kind == 2) v = (k & 1) ? -127 : 127;
            y.qs[k] = static_cast<int8_t>(v);
        }
        for (int k = 0; k < 16; ++k) {
            int16_t v = static_cast<int16_t>(static_cast<int>(rng() % 65536u) - 32768);
            if (kind == 1) v = 0;
            else if (kind == 2) v = static_cast<int16_t>((k & 1) ? -32767 : 32767);
            y.bsums[k] = v;
        }
        std::memcpy(data + static_cast<size_t>(i) * sizeof(block_q8_K), &y, sizeof(y));
    }
}

uint32_t bits(float v) {
    uint32_t b;
    std::memcpy(&b, &v, 4);
    return b;
}

struct Result {
    bool ok = true;
    char why[256] = {};
};

Result compare_q4(int type, int n, int nr, int stride, int kind, size_t w_off, int isa, std::mt19937& rng) {
    Result res;
    const int nb = n / 256;
    const size_t bb = type == 12 ? 144u : 176u;
    const size_t row_bytes = static_cast<size_t>(nb) * bb;
    const size_t w_bytes = static_cast<size_t>(nr) * row_bytes;
    std::vector<uint8_t> wbuf(w_bytes + w_off + 65, 0xA5);
    uint8_t* const w = wbuf.data() + w_off;
    fill_matrix(type, nr, n, w, row_bytes, rng, kind);
    std::vector<uint8_t> abuf(static_cast<size_t>(2) * nb * sizeof(block_q8_K) + 16, 0);
    fill_act(abuf.data() + 16, nb, rng, kind);
    fill_act(abuf.data() + 16 + static_cast<size_t>(nb) * sizeof(block_q8_K), nb, rng, kind);
    const void* act[2] = {abuf.data() + 16,
                          abuf.data() + 16 + static_cast<size_t>(nb) * sizeof(block_q8_K)};
    const int rows_n = nr * stride;
    const float sentinel = -321.25f;
    std::vector<float> ref(static_cast<size_t>(rows_n), sentinel);
    std::vector<float> got(static_cast<size_t>(rows_n), sentinel);
    Q4Fn fn = isa ? &mt4::q4k_products_avxvnni : &mt4::q4k_products_avx2;
    for (int q = 0; q < nr; q += 4) {
        const int chunk = std::min(4, nr - q);
        fn(type, n, chunk, 2, ref.data() + static_cast<size_t>(q) * stride, stride,
           w + static_cast<size_t>(q) * row_bytes, row_bytes, act, false);
    }
    fn(type, n, nr, 2, got.data(), stride, w, row_bytes, act, false);
    for (size_t i = 0; i < ref.size(); ++i) {
        if (bits(ref[i]) != bits(got[i])) {
            std::snprintf(res.why, sizeof(res.why),
                          "q4k type=%d n=%d nr=%d stride=%d kind=%d off=%zu isa=%d idx=%zu ref=%08x got=%08x",
                          type, n, nr, stride, kind, w_off, isa, i, bits(ref[i]), bits(got[i]));
            res.ok = false;
            return res;
        }
    }
    for (size_t i = 0; i < w_off; ++i) {
        if (wbuf[i] != 0xA5) {
            std::snprintf(res.why, sizeof(res.why), "weight canary changed");
            res.ok = false;
            return res;
        }
    }
    return res;
}

Result compare_q6(int n, int nr, int stride, int kind, size_t w_off, int isa, std::mt19937& rng) {
    Result res;
    const int nb = n / 256;
    const size_t row_bytes = static_cast<size_t>(nb) * 210u;
    const size_t w_bytes = static_cast<size_t>(nr) * row_bytes;
    std::vector<uint8_t> wbuf(w_bytes + w_off + 65, 0x5A);
    uint8_t* const w = wbuf.data() + w_off;
    fill_matrix(14, nr, n, w, row_bytes, rng, kind);
    std::vector<uint8_t> abuf(static_cast<size_t>(2) * nb * sizeof(block_q8_K) + 16, 0);
    fill_act(abuf.data() + 16, nb, rng, kind);
    fill_act(abuf.data() + 16 + static_cast<size_t>(nb) * sizeof(block_q8_K), nb, rng, kind);
    const void* act[2] = {abuf.data() + 16,
                          abuf.data() + 16 + static_cast<size_t>(nb) * sizeof(block_q8_K)};
    const float sentinel = -456.5f;
    std::vector<float> ref(static_cast<size_t>(nr * stride), sentinel);
    std::vector<float> got(static_cast<size_t>(nr * stride), sentinel);
    Q6Fn fn = isa ? &mt6::q6k_products_avxvnni : &mt6::q6k_products_avx2;
    for (int q = 0; q < nr; q += 4) {
        const int chunk = std::min(4, nr - q);
        fn(14, n, chunk, 2, ref.data() + static_cast<size_t>(q) * stride, stride,
           w + static_cast<size_t>(q) * row_bytes, row_bytes, act);
    }
    fn(14, n, nr, 2, got.data(), stride, w, row_bytes, act);
    for (size_t i = 0; i < ref.size(); ++i) {
        if (bits(ref[i]) != bits(got[i])) {
            std::snprintf(res.why, sizeof(res.why),
                          "q6k n=%d nr=%d stride=%d kind=%d off=%zu isa=%d idx=%zu ref=%08x got=%08x",
                          n, nr, stride, kind, w_off, isa, i, bits(ref[i]), bits(got[i]));
            res.ok = false;
            return res;
        }
    }
    for (size_t i = 0; i < w_off; ++i) {
        if (wbuf[i] != 0x5A) {
            std::snprintf(res.why, sizeof(res.why), "weight canary changed");
            res.ok = false;
            return res;
        }
    }
    return res;
}

// Real mixed layout: gate/up Q4_K (144 B blocks) and down Q6_K (210 B blocks)
// must use separate, format-sized buffers (not a shared Q4_K-sized allocation).
void test_mixed_layout(std::mt19937& rng, int* cases, int* failures) {
    constexpr int embd = 2048, ffn = 512, rows = 8;
    const size_t g_row = (size_t)(embd / 256) * 144u;
    const size_t d_row = (size_t)(ffn / 256) * 210u;
    const size_t g_bytes = rows * g_row, d_bytes = rows * d_row;
    std::vector<uint8_t> gate(g_bytes + 64, 0xC3), up(g_bytes + 64, 0xC3), down(d_bytes + 64, 0x3C);
    uint8_t* const g = gate.data() + 3;
    uint8_t* const u = up.data() + 5;
    uint8_t* const d = down.data() + 7;
    fill_matrix(12, rows, embd, g, g_row, rng, 0);
    fill_matrix(12, rows, embd, u, g_row, rng, 0);
    fill_matrix(14, rows, ffn, d, d_row, rng, 0);
    std::vector<uint8_t> act(static_cast<size_t>(2) * (embd / 256) * sizeof(block_q8_K), 0);
    fill_act(act.data(), embd / 256, rng, 0);
    fill_act(act.data() + static_cast<size_t>(embd / 256) * sizeof(block_q8_K), embd / 256, rng, 0);
    const void* gact[2] = {act.data(), act.data() + static_cast<size_t>(embd / 256) * sizeof(block_q8_K)};
    std::vector<uint8_t> dact(static_cast<size_t>(2) * (ffn / 256) * sizeof(block_q8_K), 0);
    fill_act(dact.data(), ffn / 256, rng, 0);
    fill_act(dact.data() + static_cast<size_t>(ffn / 256) * sizeof(block_q8_K), ffn / 256, rng, 0);
    const void* dactp[2] = {dact.data(), dact.data() + static_cast<size_t>(ffn / 256) * sizeof(block_q8_K)};
    const auto original_gate = gate, original_up = up, original_down = down;
    const auto original_act = act, original_dact = dact;
    constexpr int stride = 16;
    constexpr float padding = -782.25f;
    for (int isa : {0, 1}) {
        Q4Fn gu_fn = isa ? &mt4::q4k_products_avxvnni : &mt4::q4k_products_avx2;
        Q6Fn dn_fn = isa ? &mt6::q6k_products_avxvnni : &mt6::q6k_products_avx2;
        const auto check_matrix = [&](const char* label, const uint8_t* weights, bool is_down) {
            ++*cases;
            std::vector<float> ref(rows * stride + 2, padding), got(ref);
            const auto run = [&](float* out, int first, int count) {
                if (is_down)
                    dn_fn(14, ffn, count, 2, out, stride, weights + first * d_row, d_row, dactp);
                else
                    gu_fn(12, embd, count, 2, out, stride, weights + first * g_row, g_row, gact, false);
            };
            for (int q = 0; q < rows; q += 4) run(ref.data() + 1 + q * stride, q, 4);
            run(got.data() + 1, 0, rows);
            for (size_t i = 0; i < ref.size(); ++i) {
                const bool guard = i == 0 || i + 1 == ref.size() || (i - 1) % stride >= 2;
                if (bits(ref[i]) != bits(got[i]) || (guard && bits(got[i]) != bits(padding))) {
                    ++*failures;
                    std::printf("MIXED FAIL %s isa=%d offset=%zu\n", label, isa, i);
                    return;
                }
            }
        };
        check_matrix("gate", g, false);
        check_matrix("up", u, false);
        check_matrix("down", d, true);
        if (gate != original_gate || up != original_up || down != original_down ||
            act != original_act || dact != original_dact) {
            ++*failures;
            std::printf("MIXED FAIL input or canary changed isa=%d\n", isa);
        }
    }
}

}  // namespace

int main() {
    std::mt19937 rng(0x50414952u);
    int cases = 0, failed = 0;
    const int nrs[] = {1, 2, 3, 4, 5, 7, 8, 16, 32};
    const int strides[] = {2, 3, 16};
    const size_t offs[] = {0, 1, 3, 7, 64};
    for (int pf : {0, 2, 3, 5}) {
        mt4::override_prefetch(pf);
        for (int isa : {0, 1}) {
            for (int type : {12, 13}) {
                for (int n : {256, 512, 2048}) {
                    for (int nr : nrs) {
                        for (int stride : strides) {
                            for (int kind : {0, 1, 2}) {
                                if ((nr + kind + stride + pf) % 3 != 0 && n != 2048) continue;
                                const size_t off = offs[(nr + kind + pf) % 5];
                                ++cases;
                                const Result r = compare_q4(type, n, nr, stride, kind, off, isa, rng);
                                if (!r.ok) {
                                    ++failed;
                                    std::printf("FAIL %s\n", r.why);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    mt4::override_prefetch(-1);
    for (int pf : {0, 1, 2, 3, 4}) {
        mt6::override_prefetch(pf);
        for (int isa : {0, 1}) {
            for (int n : {512, 2048}) {
                for (int nr : nrs) {
                    for (int stride : strides) {
                        for (int kind : {0, 1, 2}) {
                            if ((nr + kind + stride + pf) % 3 != 0 && n != 512) continue;
                            const size_t off = offs[(nr + kind + pf) % 5];
                            ++cases;
                            const Result r = compare_q6(n, nr, stride, kind, off, isa, rng);
                            if (!r.ok) {
                                ++failed;
                                std::printf("FAIL %s\n", r.why);
                            }
                        }
                    }
                }
            }
        }
    }
    mt6::override_prefetch(-1);
    test_mixed_layout(rng, &cases, &failed);

    std::atomic<int> stress_failed{0};
    std::mutex fail_mu;
    std::vector<std::thread> threads;
    for (int t = 0; t < 16; ++t) {
        threads.emplace_back([&, t] {
            std::mt19937 local(0x9E3779B9u ^ static_cast<uint32_t>(t * 2654435761u));
            for (int it = 0; it < 32; ++it) {
                const bool q6 = (local() & 1u) != 0;
                const int n = (q6 ? ((local() & 1u) ? 512 : 2048) : 2048);
                const int nr = static_cast<int>(1 + local() % 16u);
                const int stride = (local() & 1u) ? 2 : 16;
                const int kind = static_cast<int>(local() % 3u);
                const int isa = static_cast<int>(local() & 1u);
                const size_t off = (local() % 4u);
                const Result r =
                    q6 ? compare_q6(n, nr, stride, kind, off, isa, local)
                       : compare_q4((local() & 1u) ? 12 : 13, n, nr, stride, kind, off, isa, local);
                if (!r.ok) {
                    stress_failed.fetch_add(1, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lock(fail_mu);
                    std::printf("STRESS FAIL thread=%d it=%d %s\n", t, it, r.why);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    failed += stress_failed.load();
    std::printf("pairs_batch_parity: %d cases, %d stress calls (16 threads x 32), %d failed\n", cases,
                16 * 32, failed);
    if (failed != 0) return 1;
    std::printf("pairs_batch_parity: PASS\n");
    return 0;
}
