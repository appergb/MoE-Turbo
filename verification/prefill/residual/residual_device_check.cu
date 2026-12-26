// Windows CUDA 12.8 / sm_89 device A/B check for the exact GR residual
// prefill modes (MOE_TURBO_GR_PREFILL bitmask, default 0 = OFF).
//
// Control: unset/"0" (stock Qwen4 CUDA paths).
// Candidate:
//   bit 0 (1)  q4_gr_write_norm_quant -> token-grouped exact RMSNorm
//   bit 1 (2)  norm_q8act_2048 (fused norm + q8_planes activation)
//   bit 2 (4)  silu_q8act_256  (fused SiLU/split + q8_planes activation)
//   bit 3 (8)  q4_gr_gate_mean_quant -> 128-bit exact gate_mean + Q8_1
//
// Checks (all byte-for-byte, memcmp == 0):
//   - bit 0 via production q4_gr_write_norm_quant, rows 32..1024 + bypass
//   - bit 3 via production q4_gr_gate_mean_quant, rows 32..1024 + bypass
//   - norm_q8act_2048 vs stock norm_rs (r, rs) + prefill_q8::quantize_f32
//   - silu_q8act_256 vs stock q4_gr_silu_quant/split + quantize_f32
//   - gate_mean_recompute_{scalar,vector} vs stock gate_mean on stock xn
//   - full merged GR chain (norm -> DenseTc down -> split-SiLU -> DenseTc up
//     -> recompute gate_mean) vs stock chain using the same DenseTc
//   - post-warmup interleaved medians (gdn_pair) for norm, gate_mean, full chain
//
// Usage: residual_device_check [--require-speedup] [--reps N]
//   --require-speedup  fail if the full-chain candidate median is not faster
//
// Build with the patched engine libs (see verification/prefill/residual/README.md).

#include "../../../inference/prefill/residual/exact_gr_api.hpp"
#include "dense_tc.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_kernels.hpp"
#include "../gdn_timing.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace r = moe_turbo::prefill::residual;
namespace poly = strata::poly;

namespace {

constexpr int kNEmb = 2048;
constexpr int kHc = 4;
constexpr int kHcLr = 256;
constexpr int kHcDim = 8192;
constexpr int kHcInj = kHcLr + kHc;
constexpr int kQ8RowBlocks = kNEmb / 32;
constexpr std::size_t kQ8RowBytes = static_cast<std::size_t>(kQ8RowBlocks) * 36u;
constexpr float kEps = 1e-6f;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void fail(const std::string& message) { throw std::runtime_error(message); }

void set_any_env(const char* key, const char* value) {
#ifdef _WIN32
    if (_putenv_s(key, value ? value : "") != 0) fail("_putenv_s failed");
#else
    if (value != nullptr) {
        if (setenv(key, value, 1) != 0) fail("setenv failed");
    } else if (unsetenv(key) != 0) {
        fail("unsetenv failed");
    }
#endif
}

void set_env(const char* value) {
    set_any_env(r::kEnvName, value);
    r::reload_mode();
}

template <class T>
T* dalloc(std::size_t n, const char* what) {
    T* p = nullptr;
    ck(cudaMalloc(reinterpret_cast<void**>(&p), std::max<std::size_t>(1, n) * sizeof(T)), what);
    return p;
}

template <class T>
void upload(T* dst, const std::vector<T>& src, const char* what) {
    if (!src.empty()) ck(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice), what);
}

void compare_dev_bits(const char* label, const void* a, const void* b, std::size_t bytes, cudaStream_t stream) {
    ck(cudaStreamSynchronize(stream), "sync compare");
    std::vector<std::uint8_t> ha(bytes), hb(bytes);
    if (bytes > 0) {
        ck(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost), "download a");
        ck(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost), "download b");
    }
    if (std::memcmp(ha.data(), hb.data(), bytes) != 0) {
        std::size_t at = 0;
        while (at < bytes && ha[at] == hb[at]) ++at;
        char msg[256];
        std::snprintf(msg, sizeof(msg), "%s bit mismatch at byte %zu (control=0x%02x candidate=0x%02x)", label, at,
                      static_cast<unsigned>(ha[at]), static_cast<unsigned>(hb[at]));
        fail(msg);
    }
}

struct TelemetryCopy {
    std::uint64_t hits[4];
    std::uint64_t bypass;
    std::uint32_t last_bit;
    std::uint32_t last_reason;
};

TelemetryCopy telemetry() {
    TelemetryCopy t{};
    for (int i = 0; i < 4; ++i) t.hits[i] = r::g_telemetry.hits[i].load();
    t.bypass = r::g_telemetry.bypass_calls.load();
    t.last_bit = r::g_telemetry.last_bypass_bit.load();
    t.last_reason = r::g_telemetry.last_bypass_reason.load();
    return t;
}

void expect_counts(const char* label, std::uint64_t hit0, std::uint64_t hit1, std::uint64_t hit2,
                   std::uint64_t hit3, std::uint64_t bypass) {
    const TelemetryCopy t = telemetry();
    if (t.hits[0] != hit0 || t.hits[1] != hit1 || t.hits[2] != hit2 || t.hits[3] != hit3 ||
        t.bypass != bypass) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "%s telemetry mismatch: hits=[%llu,%llu,%llu,%llu] bypass=%llu (want [%llu,%llu,%llu,%llu] %llu)",
                      label, static_cast<unsigned long long>(t.hits[0]), static_cast<unsigned long long>(t.hits[1]),
                      static_cast<unsigned long long>(t.hits[2]), static_cast<unsigned long long>(t.hits[3]),
                      static_cast<unsigned long long>(t.bypass), static_cast<unsigned long long>(hit0),
                      static_cast<unsigned long long>(hit1), static_cast<unsigned long long>(hit2),
                      static_cast<unsigned long long>(hit3), static_cast<unsigned long long>(bypass));
        fail(msg);
    }
}

void expect_last_bypass(const char* label, int bit, r::Bypass reason) {
    const TelemetryCopy t = telemetry();
    if (t.last_bit != static_cast<std::uint32_t>(bit) ||
        t.last_reason != static_cast<std::uint32_t>(reason)) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "%s unexpected bypass last_bit=%u reason=%u (%s)", label, t.last_bit,
                      t.last_reason, r::bypass_name(static_cast<r::Bypass>(t.last_reason)));
        fail(msg);
    }
}

std::vector<float> make_floats(std::size_t n, std::uint32_t seed, float lo = -1.5f, float hi = 1.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t m = i % 4096u;
        if (m == 0u) v[i] = 0.0f;
        else if (m == 1u) v[i] = -0.0f;
        else if (m == 2u) v[i] = 1e-40f;       // subnormal
        else if (m == 3u) v[i] = -1e-35f;      // tiny normal
        else v[i] = dist(rng);
    }
    return v;
}

template <class T>
void free_all(std::initializer_list<T*> ptrs) {
    for (T* p : ptrs) {
        if (p) (void)cudaFree(p);
    }
}

void copy_dev(void* dst, const void* src, std::size_t bytes, cudaStream_t stream, const char* what) {
    ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream), what);
}

void mem_set_dev(void* dst, int value, std::size_t bytes, cudaStream_t stream, const char* what) {
    ck(cudaMemsetAsync(dst, value, bytes, stream), what);
}

// One measured launch chain; resets inputs outside the event window.
template <class Run>
float time_once(cudaEvent_t start, cudaEvent_t stop, cudaStream_t stream, Run&& run) {
    ck(cudaEventRecord(start, stream), "record start");
    run();
    ck(cudaEventRecord(stop, stream), "record stop");
    ck(cudaEventSynchronize(stop), "sync stop");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, start, stop), "elapsed");
    return ms;
}

template <class Prep, class Control, class Candidate>
double benchmark_pair(const char* label, Prep&& prep, Control&& control, Candidate&& candidate,
                      cudaStream_t stream, int reps) {
    cudaEvent_t start = nullptr, stop = nullptr;
    ck(cudaEventCreate(&start), "bench event create");
    ck(cudaEventCreate(&stop), "bench event create");
    const auto medians = moe_turbo::checks::gdn_pair(
        [&](bool cand) {
            prep();
            return static_cast<double>(
                time_once(start, stop, stream, [&] {
                    if (cand) candidate();
                    else control();
                }));
        },
        reps);
    ck(cudaEventDestroy(start), "bench event destroy");
    ck(cudaEventDestroy(stop), "bench event destroy");
    const double delta = medians[0] > 0.0 ? (medians[0] - medians[1]) / medians[0] * 100.0 : 0.0;
    std::printf("[TIME] %-26s control=%8.4f ms candidate=%8.4f ms delta=%+6.2f%%\n", label, medians[0],
                medians[1], delta);
    return medians[1] - medians[0];
}

// ---- 1. bit 0: grouped write+norm via production wrapper ----

void test_norm_grouped(int reps) {
    r::reset_telemetry();
    const int max_rows = 1024;
    const std::size_t rhc = static_cast<std::size_t>(max_rows) * kHc * kNEmb;
    const std::size_t bo_n = static_cast<std::size_t>(max_rows) * kNEmb;
    const std::size_t prev_n = static_cast<std::size_t>(max_rows) * kHc;
    const std::size_t wn_n = static_cast<std::size_t>(kHc) * kNEmb;

    auto r_in = make_floats(rhc, 101);
    auto bo_h = make_floats(bo_n, 102);
    auto prev_h = make_floats(prev_n, 103, -2.0f, 2.0f);
    auto wn_h = make_floats(wn_n, 104, 0.5f, 1.5f);
    // Force a zero token (row 0) to cover total_ss == 0 / rsqrtf(eps).
    std::fill(r_in.begin(), r_in.begin() + kHc * kNEmb, 0.0f);
    std::fill(bo_h.begin(), bo_h.begin() + kNEmb, 0.0f);

    float *r_base = dalloc<float>(rhc, "norm r_base");
    float *r0 = dalloc<float>(rhc, "norm r0");
    float *r1 = dalloc<float>(rhc, "norm r1");
    float *xn0 = dalloc<float>(rhc, "norm xn0");
    float *xn1 = dalloc<float>(rhc, "norm xn1");
    float *bo = dalloc<float>(bo_n, "norm bo");
    float *prev = dalloc<float>(prev_n, "norm prev");
    float *wn = dalloc<float>(wn_n, "norm wn");
    upload(r_base, r_in, "upload norm r");
    upload(bo, bo_h, "upload norm bo");
    upload(prev, prev_h, "upload norm prev");
    upload(wn, wn_h, "upload norm wn");

    cudaStream_t stream = nullptr;
    set_env("0");
    r::reset_telemetry();
    for (int rows : {32, 127, 128, 129, 1024}) {
        const std::size_t bytes = static_cast<std::size_t>(rows) * kHc * kNEmb * sizeof(float);
        copy_dev(r0, r_base, bytes, stream, "reset r0");
        copy_dev(r1, r_base, bytes, stream, "reset r1");
        ck(cudaStreamSynchronize(stream), "sync reset");
        set_env("0");
        poly::q4_gr_write_norm_quant(r0, bo, prev, wn, xn0, nullptr, kNEmb, kHc, rows, kEps, stream, nullptr,
                                     nullptr, 0);
        set_env("1");
        r::reset_telemetry();
        poly::q4_gr_write_norm_quant(r1, bo, prev, wn, xn1, nullptr, kNEmb, kHc, rows, kEps, stream, nullptr,
                                     nullptr, 0);
        ck(cudaStreamSynchronize(stream), "sync norm");
        expect_counts("norm grouped", 1, 0, 0, 0, 0);
        compare_dev_bits("norm grouped r", r0, r1, bytes, stream);
        compare_dev_bits("norm grouped xn", xn0, xn1, bytes, stream);
    }

    // Fallback: rows below kMinRows -> same stock result, bypass counted.
    {
        const int rows = 31;
        const std::size_t bytes = static_cast<std::size_t>(rows) * kHc * kNEmb * sizeof(float);
        copy_dev(r0, r_base, bytes, stream, "reset r0 small");
        copy_dev(r1, r_base, bytes, stream, "reset r1 small");
        ck(cudaStreamSynchronize(stream), "sync small");
        set_env("0");
        poly::q4_gr_write_norm_quant(r0, bo, prev, wn, xn0, nullptr, kNEmb, kHc, rows, kEps, stream, nullptr,
                                     nullptr, 0);
        set_env("1");
        r::reset_telemetry();
        poly::q4_gr_write_norm_quant(r1, bo, prev, wn, xn1, nullptr, kNEmb, kHc, rows, kEps, stream, nullptr,
                                     nullptr, 0);
        ck(cudaStreamSynchronize(stream), "sync norm small");
        expect_counts("norm rows fallback", 0, 0, 0, 0, 1);
        expect_last_bypass("norm rows fallback", r::kModeNormGrouped, r::Bypass::RowsBelowMin);
        compare_dev_bits("norm rows fallback r", r0, r1, bytes, stream);
        compare_dev_bits("norm rows fallback xn", xn0, xn1, bytes, stream);
    }

    // Fallback: shape != (2048, 4) -> same stock result, bypass counted.
    {
        const int rows = 32, n_embd = 1024;
        const std::size_t n = static_cast<std::size_t>(rows) * kHc * n_embd;
        float *rt0 = dalloc<float>(n, "shape r0");
        float *rt1 = dalloc<float>(n, "shape r1");
        float *xt0 = dalloc<float>(n, "shape xn0");
        float *xt1 = dalloc<float>(n, "shape xn1");
        float *bot = dalloc<float>(static_cast<std::size_t>(rows) * n_embd, "shape bo");
        float *wn1024 = dalloc<float>(static_cast<std::size_t>(kHc) * n_embd, "shape wn");
        std::vector<float> hv = make_floats(n, 105);
        upload(rt0, hv, "upload shape r");
        upload(rt1, hv, "upload shape r1");
        std::vector<float> bv = make_floats(static_cast<std::size_t>(rows) * n_embd, 106);
        upload(bot, bv, "upload shape bo");
        std::vector<float> wv = make_floats(static_cast<std::size_t>(kHc) * n_embd, 107, 0.5f, 1.5f);
        upload(wn1024, wv, "upload shape wn");
        set_env("0");
        poly::q4_gr_write_norm_quant(rt0, bot, prev, wn1024, xt0, nullptr, n_embd, kHc, rows, kEps, stream, nullptr,
                                     nullptr, 0);
        set_env("1");
        r::reset_telemetry();
        poly::q4_gr_write_norm_quant(rt1, bot, prev, wn1024, xt1, nullptr, n_embd, kHc, rows, kEps, stream, nullptr,
                                     nullptr, 0);
        ck(cudaStreamSynchronize(stream), "sync shape fallback");
        expect_counts("norm shape fallback", 0, 0, 0, 0, 1);
        expect_last_bypass("norm shape fallback", r::kModeNormGrouped, r::Bypass::Shape);
        compare_dev_bits("norm shape fallback r", rt0, rt1, n * sizeof(float), stream);
        compare_dev_bits("norm shape fallback xn", xt0, xt1, n * sizeof(float), stream);
        free_all<float>({rt0, rt1, xt0, xt1, bot, wn1024});
    }

    // Interleaved post-warmup timing (bit 0 vs stock) at 1024 rows;
    // the per-measure env switch is outside the event window.
    {
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        ck(cudaEventCreate(&e0), "event create");
        ck(cudaEventCreate(&e1), "event create");
        auto measure = [&](bool cand) {
            set_env(cand ? "1" : "0");
            return static_cast<double>(
                time_once(e0, e1, stream, [&] {
                    if (cand)
                        poly::q4_gr_write_norm_quant(r1, bo, prev, wn, xn1, nullptr, kNEmb, kHc, 1024, kEps, stream,
                                                     nullptr, nullptr, 0);
                    else
                        poly::q4_gr_write_norm_quant(r0, bo, prev, wn, xn0, nullptr, kNEmb, kHc, 1024, kEps, stream,
                                                     nullptr, nullptr, 0);
                }));
        };
        const auto med = moe_turbo::checks::gdn_pair(measure, reps);
        const double delta = med[0] > 0.0 ? (med[0] - med[1]) / med[0] * 100.0 : 0.0;
        std::printf("[TIME] %-26s control=%8.4f ms candidate=%8.4f ms delta=%+6.2f%%\n", "norm write 1024 (hook)",
                    med[0], med[1], delta);
        ck(cudaEventDestroy(e0), "event destroy");
        ck(cudaEventDestroy(e1), "event destroy");
    }
    set_env(nullptr);

    free_all<float>({r_base, r0, r1, xn0, xn1, bo, prev, wn});
}

// ---- 2. bit 3: vector gate_mean via production wrapper ----

void test_gate_mean(int reps) {
    r::reset_telemetry();
    const int max_rows = 1024;
    const std::size_t x_n = static_cast<std::size_t>(max_rows) * kHc * kNEmb;
    const std::size_t mix_n = static_cast<std::size_t>(max_rows) * kNEmb;
    const std::size_t xq_bytes = static_cast<std::size_t>(max_rows) * kQ8RowBytes;
    const std::size_t xq_n = xq_bytes / sizeof(std::uint8_t);

    auto xn_h = make_floats(x_n, 201);
    auto gate_h = make_floats(x_n, 202, -4.0f, 4.0f);
    // Zero token (row 0) exercises amax == 0/empty q8_1 block handling.
    std::fill(xn_h.begin(), xn_h.begin() + kHc * kNEmb, 0.0f);

    float *xn = dalloc<float>(x_n, "gate xn");
    float *gate = dalloc<float>(x_n, "gate gate");
    float *mixed0 = dalloc<float>(mix_n, "gate mixed0");
    float *mixed1 = dalloc<float>(mix_n, "gate mixed1");
    std::uint8_t *xq0 = dalloc<std::uint8_t>(xq_n, "gate xq0");
    std::uint8_t *xq1 = dalloc<std::uint8_t>(xq_n, "gate xq1");
    upload(xn, xn_h, "upload gate xn");
    upload(gate, gate_h, "upload gate");

    cudaStream_t stream = nullptr;
    set_env("0");
    r::reset_telemetry();
    for (int rows : {32, 127, 128, 129, 1024}) {
        const std::size_t mbytes = static_cast<std::size_t>(rows) * kNEmb * sizeof(float);
        const std::size_t qbytes = static_cast<std::size_t>(rows) * kQ8RowBytes;
        mem_set_dev(xq0, 0x5A, qbytes, stream, "init xq0");
        mem_set_dev(xq1, 0x5A, qbytes, stream, "init xq1");
        set_env("0");
        poly::q4_gr_gate_mean_quant(xn, gate, mixed0, xq0, kNEmb, kHc, rows, stream);
        set_env("8");
        r::reset_telemetry();
        poly::q4_gr_gate_mean_quant(xn, gate, mixed1, xq1, kNEmb, kHc, rows, stream);
        ck(cudaStreamSynchronize(stream), "sync gate");
        expect_counts("gate vector", 0, 0, 0, 1, 0);
        compare_dev_bits("gate vector mixed", mixed0, mixed1, mbytes, stream);
        compare_dev_bits("gate vector xq", xq0, xq1, qbytes, stream);
    }

    // Fallback: rows below kMinRows.
    {
        const int rows = 31;
        set_env("0");
        poly::q4_gr_gate_mean_quant(xn, gate, mixed0, xq0, kNEmb, kHc, rows, stream);
        set_env("8");
        r::reset_telemetry();
        poly::q4_gr_gate_mean_quant(xn, gate, mixed1, xq1, kNEmb, kHc, rows, stream);
        ck(cudaStreamSynchronize(stream), "sync gate small");
        expect_counts("gate rows fallback", 0, 0, 0, 0, 1);
        expect_last_bypass("gate rows fallback", r::kModeGateVector, r::Bypass::RowsBelowMin);
        compare_dev_bits("gate rows fallback mixed", mixed0, mixed1,
                         static_cast<std::size_t>(rows) * kNEmb * sizeof(float), stream);
        compare_dev_bits("gate rows fallback xq", xq0, xq1, static_cast<std::size_t>(rows) * kQ8RowBytes, stream);
    }

    // Fallback: shape != (2048, 4).
    {
        const int rows = 32, n_embd = 1024;
        const std::size_t g_n = static_cast<std::size_t>(rows) * kHc * n_embd;
        const std::size_t m_n = static_cast<std::size_t>(rows) * n_embd;
        float *gt = dalloc<float>(g_n, "gate shape xn");
        float *gg = dalloc<float>(g_n, "gate shape gate");
        float *m0 = dalloc<float>(m_n, "gate shape m0");
        float *m1 = dalloc<float>(m_n, "gate shape m1");
        std::uint8_t *q0 = dalloc<std::uint8_t>(static_cast<std::size_t>(rows) * (n_embd / 32) * 36u, "gate shape q0");
        std::uint8_t *q1 = dalloc<std::uint8_t>(static_cast<std::size_t>(rows) * (n_embd / 32) * 36u, "gate shape q1");
        std::vector<float> gx = make_floats(g_n, 203), ggv = make_floats(g_n, 204, -4.0f, 4.0f);
        upload(gt, gx, "upload gate shape xn");
        upload(gg, ggv, "upload gate shape gate");
        ck(cudaStreamSynchronize(stream), "sync shape upload");
        set_env("0");
        poly::q4_gr_gate_mean_quant(gt, gg, m0, q0, n_embd, kHc, rows, stream);
        set_env("8");
        r::reset_telemetry();
        poly::q4_gr_gate_mean_quant(gt, gg, m1, q1, n_embd, kHc, rows, stream);
        ck(cudaStreamSynchronize(stream), "sync gate shape");
        expect_counts("gate shape fallback", 0, 0, 0, 0, 1);
        expect_last_bypass("gate shape fallback", r::kModeGateVector, r::Bypass::Shape);
        compare_dev_bits("gate shape fallback mixed", m0, m1, m_n * sizeof(float), stream);
        compare_dev_bits("gate shape fallback xq", q0, q1,
                         static_cast<std::size_t>(rows) * (n_embd / 32) * 36u, stream);
        free_all<float>({gt, gg, m0, m1});
        free_all<std::uint8_t>({q0, q1});
    }

    // Fallback: mixed_xq == nullptr (non-quantized stock kernel).
    {
        set_env("0");
        poly::q4_gr_gate_mean_quant(xn, gate, mixed0, nullptr, kNEmb, kHc, 64, stream);
        set_env("8");
        r::reset_telemetry();
        poly::q4_gr_gate_mean_quant(xn, gate, mixed1, nullptr, kNEmb, kHc, 64, stream);
        ck(cudaStreamSynchronize(stream), "sync gate no xq");
        expect_counts("gate no-xq fallback", 0, 0, 0, 0, 1);
        expect_last_bypass("gate no-xq fallback", r::kModeGateVector, r::Bypass::UpQuantActive);
        compare_dev_bits("gate no-xq fallback mixed", mixed0, mixed1,
                         static_cast<std::size_t>(64) * kNEmb * sizeof(float), stream);
    }

    // Interleaved timing with per-measure env switch outside the event window.
    {
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        ck(cudaEventCreate(&e0), "event create");
        ck(cudaEventCreate(&e1), "event create");
        auto measure = [&](bool cand) {
            set_env(cand ? "8" : "0");
            return static_cast<double>(
                time_once(e0, e1, stream, [&] {
                    if (cand)
                        poly::q4_gr_gate_mean_quant(xn, gate, mixed1, xq1, kNEmb, kHc, 1024, stream);
                    else
                        poly::q4_gr_gate_mean_quant(xn, gate, mixed0, xq0, kNEmb, kHc, 1024, stream);
                }));
        };
        const auto med = moe_turbo::checks::gdn_pair(measure, reps);
        const double delta = med[0] > 0.0 ? (med[0] - med[1]) / med[0] * 100.0 : 0.0;
        std::printf("[TIME] %-26s control=%8.4f ms candidate=%8.4f ms delta=%+6.2f%%\n", "gate_mean 1024", med[0],
                    med[1], delta);
        ck(cudaEventDestroy(e0), "event destroy");
        ck(cudaEventDestroy(e1), "event destroy");
    }
    set_env(nullptr);
    free_all<float>({xn, gate, mixed0, mixed1});
    free_all<std::uint8_t>({xq0, xq1});
}

// ---- 3. norm -> q8_planes activation exactness ----

void test_norm_q8act() {
    r::reset_telemetry();
    const int max_rows = 1024;
    const std::size_t rhc = static_cast<std::size_t>(max_rows) * kHc * kNEmb;
    const std::size_t bo_n = static_cast<std::size_t>(max_rows) * kNEmb;
    const std::size_t prev_n = static_cast<std::size_t>(max_rows) * kHc;
    const std::size_t wn_n = static_cast<std::size_t>(kHc) * kNEmb;
    const std::size_t act_n = poly::prefill_q8::act_bytes(max_rows, kHcDim);

    auto r_h = make_floats(rhc, 301);
    auto bo_h = make_floats(bo_n, 302);
    auto prev_h = make_floats(prev_n, 303, -2.0f, 2.0f);
    auto wn_h = make_floats(wn_n, 304, 0.5f, 1.5f);
    std::fill(r_h.begin(), r_h.begin() + kHc * kNEmb, 0.0f);
    std::fill(bo_h.begin(), bo_h.begin() + kNEmb, 0.0f);

    float *r_ref = dalloc<float>(rhc, "nq r_ref");
    float *r_cand = dalloc<float>(rhc, "nq r_cand");
    float *xn_ref = dalloc<float>(rhc, "nq xn_ref");
    float *rs_ref = dalloc<float>(static_cast<std::size_t>(max_rows) * kHc, "nq rs_ref");
    float *rs_cand = dalloc<float>(static_cast<std::size_t>(max_rows) * kHc, "nq rs_cand");
    float *bo = dalloc<float>(bo_n, "nq bo");
    float *prev = dalloc<float>(prev_n, "nq prev");
    float *wn = dalloc<float>(wn_n, "nq wn");
    std::uint8_t *act_ref = dalloc<std::uint8_t>(act_n, "nq act_ref");
    std::uint8_t *act_cand = dalloc<std::uint8_t>(act_n, "nq act_cand");
    upload(r_ref, r_h, "upload nq r_ref");
    upload(r_cand, r_h, "upload nq r_cand");
    upload(bo, bo_h, "upload nq bo");
    upload(prev, prev_h, "upload nq prev");
    upload(wn, wn_h, "upload nq wn");

    cudaStream_t stream = nullptr;
    set_env("0");
    for (int rows : {32, 127, 128, 129, 257, 1024}) {
        const std::size_t rbytes = static_cast<std::size_t>(rows) * kHc * kNEmb * sizeof(float);
        const std::size_t abytes = poly::prefill_q8::act_bytes(rows, kHcDim);
        mem_set_dev(act_ref, 0x5A, abytes, stream, "init act_ref");
        mem_set_dev(act_cand, 0x5A, abytes, stream, "init act_cand");
        poly::q4_gr_norm_rs_quant(r_ref, bo, prev, wn, rs_ref, xn_ref, nullptr, kNEmb, kHc, rows, kEps, stream);
        ck(cudaStreamSynchronize(stream), "sync stock norm_rs");
        if (!r::norm_q8act_2048(r_cand, bo, prev, wn, rs_cand, act_cand, rows, kEps, stream))
            fail("norm_q8act_2048 refused eligible call");
        poly::prefill_q8::quantize_f32(xn_ref, rows, kHcDim, kHcDim, act_ref, stream);
        ck(cudaStreamSynchronize(stream), "sync norm q8act");
        compare_dev_bits("norm_q8act r", r_ref, r_cand, rbytes, stream);
        compare_dev_bits("norm_q8act rs", rs_ref, rs_cand,
                         static_cast<std::size_t>(rows) * kHc * sizeof(float), stream);
        compare_dev_bits("norm_q8act act", act_ref, act_cand, abytes, stream);
    }

    // Wrapper precondition refusal (misaligned activation plane).
    {
        std::uint8_t *bad = static_cast<std::uint8_t*>(act_cand) + 4;
        if (r::norm_q8act_2048(r_cand, bo, prev, wn, rs_cand, bad, 32, kEps, stream))
            fail("norm_q8act accepted misaligned q8_act");
        if (r::norm_q8act_2048(nullptr, bo, prev, wn, rs_cand, act_cand, 32, kEps, stream))
            fail("norm_q8act accepted null r");
    }

    set_env(nullptr);
    free_all<float>({r_ref, r_cand, xn_ref, rs_ref, rs_cand, bo, prev, wn});
    free_all<std::uint8_t>({act_ref, act_cand});
}

// ---- 4. SiLU(/split) -> q8_planes activation exactness ----

void test_silu_q8act() {
    r::reset_telemetry();
    const int max_rows = 1024;
    const std::size_t split_in_n = static_cast<std::size_t>(max_rows) * kHcInj;
    const std::size_t lr_n = static_cast<std::size_t>(max_rows) * kHcLr;
    const std::size_t inj_n = static_cast<std::size_t>(max_rows) * kHc;
    const std::size_t act_n = poly::prefill_q8::act_bytes(max_rows, kHcLr);

    auto src_split_h = make_floats(split_in_n, 401, -4.0f, 4.0f);
    auto src_flat_h = make_floats(lr_n, 402, -4.0f, 4.0f);
    std::fill(src_split_h.begin(), src_split_h.begin() + kHcInj, 0.0f);
    std::fill(src_flat_h.begin(), src_flat_h.begin() + kHcLr, 0.0f);

    float *src_split = dalloc<float>(split_in_n, "silu src split");
    float *src_flat = dalloc<float>(lr_n, "silu src flat");
    float *lo_ref = dalloc<float>(lr_n, "silu lo_ref");
    float *lo_cand = dalloc<float>(lr_n, "silu lo_cand");
    float *flat_ref = dalloc<float>(lr_n, "silu flat_ref");
    float *inj_ref = dalloc<float>(inj_n, "silu inj_ref");
    float *inj_cand = dalloc<float>(inj_n, "silu inj_cand");
    std::uint8_t *act_ref = dalloc<std::uint8_t>(act_n, "silu act_ref");
    std::uint8_t *act_cand = dalloc<std::uint8_t>(act_n, "silu act_cand");
    upload(src_split, src_split_h, "upload silu src split");
    upload(src_flat, src_flat_h, "upload silu src flat");

    cudaStream_t stream = nullptr;
    set_env("0");
    for (int rows : {32, 127, 128, 129, 1024}) {
        const std::size_t lo_bytes = static_cast<std::size_t>(rows) * kHcLr * sizeof(float);
        const std::size_t inj_bytes = static_cast<std::size_t>(rows) * kHc * sizeof(float);
        const std::size_t abytes = poly::prefill_q8::act_bytes(rows, kHcLr);

        // split=true (merged down_inject output [rows, 260]).
        mem_set_dev(act_ref, 0x5A, abytes, stream, "init split act_ref");
        mem_set_dev(act_cand, 0x5A, abytes, stream, "init split act_cand");
        poly::q4_gr_split_silu_quant(src_split, lo_ref, nullptr, inj_ref, kHcLr, kHc, rows, stream, nullptr);
        poly::prefill_q8::quantize_f32(lo_ref, rows, kHcLr, kHcLr, act_ref, stream);
        if (!r::silu_q8act_256(src_split, lo_cand, inj_cand, kHc, rows, true, act_cand, stream))
            fail("silu_q8act split refused eligible call");
        ck(cudaStreamSynchronize(stream), "sync silu split");
        compare_dev_bits("silu split lo", lo_ref, lo_cand, lo_bytes, stream);
        compare_dev_bits("silu split inject", inj_ref, inj_cand, inj_bytes, stream);
        compare_dev_bits("silu split act", act_ref, act_cand, abytes, stream);

        // split=false (unmerged down output [rows, 256], in-place stock silu).
        copy_dev(flat_ref, src_flat, lo_bytes, stream, "copy flat ref");
        mem_set_dev(act_ref, 0x5A, abytes, stream, "init flat act_ref");
        mem_set_dev(act_cand, 0x5A, abytes, stream, "init flat act_cand");
        ck(cudaStreamSynchronize(stream), "sync flat copy");
        poly::q4_gr_silu_quant(flat_ref, nullptr, kHcLr, kHc, rows, stream, nullptr);
        poly::prefill_q8::quantize_f32(flat_ref, rows, kHcLr, kHcLr, act_ref, stream);
        if (!r::silu_q8act_256(src_flat, lo_cand, nullptr, kHc, rows, false, act_cand, stream))
            fail("silu_q8act flat refused eligible call");
        ck(cudaStreamSynchronize(stream), "sync silu flat");
        compare_dev_bits("silu flat lo", flat_ref, lo_cand, lo_bytes, stream);
        compare_dev_bits("silu flat act", act_ref, act_cand, abytes, stream);
    }

    if (r::silu_q8act_256(src_flat, nullptr, nullptr, 33, 32, false, act_cand, stream))
        fail("silu_q8act accepted hc=33");
    if (r::silu_q8act_256(src_flat, nullptr, nullptr, kHc, 32, false,
                          static_cast<std::uint8_t*>(act_cand) + 4, stream))
        fail("silu_q8act accepted misaligned act");

    set_env(nullptr);
    free_all<float>({src_split, src_flat, lo_ref, lo_cand, flat_ref, inj_ref, inj_cand});
    free_all<std::uint8_t>({act_ref, act_cand});
}

// ---- 5. gate_mean recompute (scalar/vector) exactness ----

void test_gate_recompute() {
    r::reset_telemetry();
    const int max_rows = 257;
    const std::size_t rhc = static_cast<std::size_t>(max_rows) * kHc * kNEmb;
    const std::size_t bo_n = static_cast<std::size_t>(max_rows) * kNEmb;
    const std::size_t prev_n = static_cast<std::size_t>(max_rows) * kHc;
    const std::size_t mix_n = static_cast<std::size_t>(max_rows) * kNEmb;
    const std::size_t xq_bytes = static_cast<std::size_t>(max_rows) * kQ8RowBytes;

    auto r_h = make_floats(rhc, 501);
    auto bo_h = make_floats(bo_n, 502);
    auto prev_h = make_floats(prev_n, 503, -2.0f, 2.0f);
    auto wn_h = make_floats(static_cast<std::size_t>(kHc) * kNEmb, 504, 0.5f, 1.5f);
    auto gate_h = make_floats(rhc, 505, -4.0f, 4.0f);
    std::fill(r_h.begin(), r_h.begin() + kHc * kNEmb, 0.0f);
    std::fill(bo_h.begin(), bo_h.begin() + kNEmb, 0.0f);

    float *r_upd = dalloc<float>(rhc, "gr r_upd");
    float *xn = dalloc<float>(rhc, "gr xn");
    float *rs = dalloc<float>(static_cast<std::size_t>(max_rows) * kHc, "gr rs");
    float *bo = dalloc<float>(bo_n, "gr bo");
    float *prev = dalloc<float>(prev_n, "gr prev");
    float *wn = dalloc<float>(static_cast<std::size_t>(kHc) * kNEmb, "gr wn");
    float *gate = dalloc<float>(rhc, "gr gate");
    float *mixed_ref = dalloc<float>(mix_n, "gr mixed_ref");
    float *mixed_s = dalloc<float>(mix_n, "gr mixed_s");
    float *mixed_v = dalloc<float>(mix_n, "gr mixed_v");
    std::uint8_t *xq_ref = dalloc<std::uint8_t>(xq_bytes, "gr xq_ref");
    std::uint8_t *xq_s = dalloc<std::uint8_t>(xq_bytes, "gr xq_s");
    std::uint8_t *xq_v = dalloc<std::uint8_t>(xq_bytes, "gr xq_v");
    upload(r_upd, r_h, "upload gr r");
    upload(bo, bo_h, "upload gr bo");
    upload(prev, prev_h, "upload gr prev");
    upload(wn, wn_h, "upload gr wn");
    upload(gate, gate_h, "upload gr gate");

    cudaStream_t stream = nullptr;
    set_env("0");
    for (int rows : {32, 127, 128, 129, 257}) {
        const std::size_t rbytes = static_cast<std::size_t>(rows) * kHc * kNEmb * sizeof(float);
        const std::size_t mbytes = static_cast<std::size_t>(rows) * kNEmb * sizeof(float);
        const std::size_t qbytes = static_cast<std::size_t>(rows) * kQ8RowBytes;
        mem_set_dev(xq_ref, 0x5A, qbytes, stream, "init xq_ref");
        mem_set_dev(xq_s, 0x5A, qbytes, stream, "init xq_s");
        mem_set_dev(xq_v, 0x5A, qbytes, stream, "init xq_v");
        poly::q4_gr_norm_rs_quant(r_upd, bo, prev, wn, rs, xn, nullptr, kNEmb, kHc, rows, kEps, stream);
        ck(cudaStreamSynchronize(stream), "sync recompute norm");
        poly::q4_gr_gate_mean_quant(xn, gate, mixed_ref, xq_ref, kNEmb, kHc, rows, stream);
        if (!r::gate_mean_recompute_scalar_2048(r_upd, rs, wn, gate, mixed_s, xq_s, rows, stream))
            fail("gate_mean_recompute_scalar refused");
        if (!r::gate_mean_recompute_vector_2048(r_upd, rs, wn, gate, mixed_v, xq_v, rows, stream))
            fail("gate_mean_recompute_vector refused");
        ck(cudaStreamSynchronize(stream), "sync recompute gate");
        compare_dev_bits("recompute scalar mixed", mixed_ref, mixed_s, mbytes, stream);
        compare_dev_bits("recompute scalar xq", xq_ref, xq_s, qbytes, stream);
        compare_dev_bits("recompute vector mixed", mixed_ref, mixed_v, mbytes, stream);
        compare_dev_bits("recompute vector xq", xq_ref, xq_v, qbytes, stream);
        (void)rbytes;
    }

    if (r::gate_mean_recompute_vector_2048(r_upd + 1, rs, wn, gate, mixed_v, xq_v, 32, stream))
        fail("gate_mean_recompute_vector accepted misaligned r");
    if (r::gate_mean_recompute_scalar_2048(r_upd, rs, wn, gate, mixed_s,
                                           static_cast<std::uint8_t*>(xq_s) + 1, 32, stream))
        fail("gate_mean_recompute_scalar accepted misaligned xq");
    if (r::gate_mean_vector_2048(xn + 1, gate, mixed_v, xq_v, 32, stream))
        fail("gate_mean_vector_2048 accepted misaligned xn");

    set_env(nullptr);
    free_all<float>({r_upd, xn, rs, bo, prev, wn, gate, mixed_ref, mixed_s, mixed_v});
    free_all<std::uint8_t>({xq_ref, xq_s, xq_v});
}

// ---- 6. full merged GR chain through real DenseTc ----

std::vector<std::uint8_t> make_q8_0(int n_out, int n_in, std::uint32_t seed) {
    if ((n_in % 32) != 0) fail("make_q8_0 n_in");
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qdist(-127, 127);
    const std::size_t nb = static_cast<std::size_t>(n_in / 32);
    const std::size_t stride = nb * 34u;
    std::vector<std::uint8_t> out(static_cast<std::size_t>(n_out) * stride, 0u);
    for (int r = 0; r < n_out; ++r) {
        for (std::size_t b = 0; b < nb; ++b) {
            const std::size_t off = static_cast<std::size_t>(r) * stride + b * 34u;
            const std::uint16_t dbits = (rng() & 1u) ? 0x2000u : 0x2400u;  // half 2^-7 / 2^-6
            std::memcpy(out.data() + off, &dbits, 2);
            for (int i = 0; i < 32; ++i) out[off + 2u + static_cast<std::size_t>(i)] =
                static_cast<std::uint8_t>(static_cast<std::int8_t>(qdist(rng)));
        }
    }
    return out;
}

void test_full_chain(int reps, bool require_speedup) {
    r::reset_telemetry();
    if (!poly::DenseTc::enabled() || !poly::prefill_q8::q8_tc_enabled())
        fail("dense TC or prefill_q8 TC disabled (need default-enabled STRATA_POLY_DENSE_TC / STRATA_POLY_Q8_TC)");
    const int rows = 1024;
    const std::size_t rhc = static_cast<std::size_t>(rows) * kHc * kNEmb;
    const std::size_t bo_n = static_cast<std::size_t>(rows) * kNEmb;
    const std::size_t prev_n = static_cast<std::size_t>(rows) * kHc;
    const std::size_t lo_inj_n = static_cast<std::size_t>(rows) * kHcInj;
    const std::size_t lo_n = static_cast<std::size_t>(rows) * kHcLr;
    const std::size_t inj_n = static_cast<std::size_t>(rows) * kHc;
    const std::size_t gate_n = static_cast<std::size_t>(rows) * kHcDim;
    const std::size_t mix_n = static_cast<std::size_t>(rows) * kNEmb;
    const std::size_t xq_bytes = static_cast<std::size_t>(rows) * kQ8RowBytes;

    auto r_h = make_floats(rhc, 601);
    auto bo_h = make_floats(bo_n, 602);
    auto prev_h = make_floats(prev_n, 603, -2.0f, 2.0f);
    auto wn_h = make_floats(static_cast<std::size_t>(kHc) * kNEmb, 604, 0.5f, 1.5f);
    std::fill(r_h.begin(), r_h.begin() + kHc * kNEmb, 0.0f);
    std::fill(bo_h.begin(), bo_h.begin() + kNEmb, 0.0f);
    auto w_down_h = make_q8_0(kHcInj, kHcDim, 605);
    auto w_up_h = make_q8_0(kHcDim, kHcLr, 606);

    float *r_base = dalloc<float>(rhc, "fc r_base");
    float *r_ref = dalloc<float>(rhc, "fc r_ref");
    float *r_cand = dalloc<float>(rhc, "fc r_cand");
    float *xn_ref = dalloc<float>(rhc, "fc xn_ref");
    float *rs = dalloc<float>(static_cast<std::size_t>(rows) * kHc, "fc rs");
    float *bo = dalloc<float>(bo_n, "fc bo");
    float *prev = dalloc<float>(prev_n, "fc prev");
    float *wn = dalloc<float>(static_cast<std::size_t>(kHc) * kNEmb, "fc wn");
    float *lo_inj_ref = dalloc<float>(lo_inj_n, "fc lo_inj_ref");
    float *lo_inj_cand = dalloc<float>(lo_inj_n, "fc lo_inj_cand");
    float *lo_ref = dalloc<float>(lo_n, "fc lo_ref");
    float *inj_ref = dalloc<float>(inj_n, "fc inj_ref");
    float *inj_cand = dalloc<float>(inj_n, "fc inj_cand");
    float *gate_ref = dalloc<float>(gate_n, "fc gate_ref");
    float *gate_cand = dalloc<float>(gate_n, "fc gate_cand");
    float *mixed_ref = dalloc<float>(mix_n, "fc mixed_ref");
    float *mixed_cand = dalloc<float>(mix_n, "fc mixed_cand");
    std::uint8_t *xq_ref = dalloc<std::uint8_t>(xq_bytes, "fc xq_ref");
    std::uint8_t *xq_cand = dalloc<std::uint8_t>(xq_bytes, "fc xq_cand");
    std::uint8_t *w_down = dalloc<std::uint8_t>(w_down_h.size(), "fc w_down");
    std::uint8_t *w_up = dalloc<std::uint8_t>(w_up_h.size(), "fc w_up");
    upload(r_base, r_h, "upload fc r");
    upload(bo, bo_h, "upload fc bo");
    upload(prev, prev_h, "upload fc prev");
    upload(wn, wn_h, "upload fc wn");
    upload(w_down, w_down_h, "upload fc w_down");
    upload(w_up, w_up_h, "upload fc w_up");

    cudaStream_t stream = nullptr;
    set_env("0");
    r::reset_telemetry();

    cublasHandle_t handle = nullptr;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) fail("cublasCreate failed");
    poly::DenseTc tc(false);
    if (!tc.supported(8, kHcDim, kHcInj, rows) || !tc.supported(8, kHcLr, kHcDim, rows))
        fail("DenseTc does not support Q8_0 GR up/down at 1024 rows");
    {
        void* probe = tc.prepare_q8_act(rows, kHcDim, 0, stream);
        if (!probe || (reinterpret_cast<std::uintptr_t>(probe) & 15u) != 0u)
            fail("DenseTc::prepare_q8_act prewarm failed");
    }

    auto stock_chain = [&] {
        poly::q4_gr_write_norm_quant(r_ref, bo, prev, wn, xn_ref, nullptr, kNEmb, kHc, rows, kEps, stream, nullptr,
                                     nullptr, 0);
        if (!tc.mul(handle, 8, w_down, kHcDim, kHcInj, xn_ref, lo_inj_ref, rows, stream))
            fail("stock DenseTc down failed");
        poly::q4_gr_split_silu_quant(lo_inj_ref, lo_ref, nullptr, inj_ref, kHcLr, kHc, rows, stream, nullptr);
        if (!tc.mul(handle, 8, w_up, kHcLr, kHcDim, lo_ref, gate_ref, rows, stream))
            fail("stock DenseTc up failed");
        poly::q4_gr_gate_mean_quant(xn_ref, gate_ref, mixed_ref, xq_ref, kNEmb, kHc, rows, stream);
    };

    auto candidate_chain = [&] {
        void* act = tc.prepare_q8_act(rows, kHcDim, 0, stream);
        if (!act || (reinterpret_cast<std::uintptr_t>(act) & 15u) != 0u) fail("prepare_q8_act failed");
        if (!r::norm_q8act_2048(r_cand, bo, prev, wn, rs, act, rows, kEps, stream))
            fail("norm_q8act chain refused");
        if (!tc.mul_q8_prepared(8, w_down, 1.0f, kHcDim, kHcInj, lo_inj_cand, rows, stream))
            fail("candidate DenseTc down failed");
        if (!r::silu_q8act_256(lo_inj_cand, nullptr, inj_cand, kHc, rows, true, act, stream))
            fail("silu_q8act chain refused");
        if (!tc.mul_q8_prepared(8, w_up, 1.0f, kHcLr, kHcDim, gate_cand, rows, stream))
            fail("candidate DenseTc up failed");
        if (!r::gate_mean_recompute_vector_2048(r_cand, rs, wn, gate_cand, mixed_cand, xq_cand, rows, stream))
            fail("gate recompute vector refused");
    };

    copy_dev(r_ref, r_base, rhc * sizeof(float), stream, "fc reset r_ref");
    stock_chain();
    ck(cudaStreamSynchronize(stream), "sync stock chain");
    copy_dev(r_cand, r_base, rhc * sizeof(float), stream, "fc reset r_cand");
    candidate_chain();
    ck(cudaStreamSynchronize(stream), "sync candidate chain");
    expect_counts("full chain direct APIs", 0, 0, 0, 0, 0);
    compare_dev_bits("full chain r", r_ref, r_cand, rhc * sizeof(float), stream);
    compare_dev_bits("full chain lo_inj", lo_inj_ref, lo_inj_cand, lo_inj_n * sizeof(float), stream);
    compare_dev_bits("full chain inject", inj_ref, inj_cand, inj_n * sizeof(float), stream);
    compare_dev_bits("full chain gate", gate_ref, gate_cand, gate_n * sizeof(float), stream);
    compare_dev_bits("full chain mixed", mixed_ref, mixed_cand, mix_n * sizeof(float), stream);
    compare_dev_bits("full chain xq", xq_ref, xq_cand, xq_bytes, stream);

    const double delta = benchmark_pair(
        "full GR chain 1024",
        [&] {
            copy_dev(r_ref, r_base, rhc * sizeof(float), stream, "fc bench reset r_ref");
            copy_dev(r_cand, r_base, rhc * sizeof(float), stream, "fc bench reset r_cand");
        },
        [&] { stock_chain(); },
        [&] { candidate_chain(); },
        stream, reps);
    (void)delta;
    if (require_speedup && delta >= 0.0) fail("full residual chain candidate was not faster (--require-speedup)");

    tc.release();
    cublasDestroy(handle);
    set_env(nullptr);
    free_all<float>({r_base, r_ref, r_cand, xn_ref, rs, bo, prev, wn, lo_inj_ref, lo_inj_cand, lo_ref, inj_ref,
                     inj_cand, gate_ref, gate_cand, mixed_ref, mixed_cand});
    free_all<std::uint8_t>({xq_ref, xq_cand, w_down, w_up});
}

}  // namespace

int main(int argc, char** argv) {
    bool require_speedup = false;
    int reps = 16;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--require-speedup") == 0) {
            require_speedup = true;
        } else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            reps = std::max(3, std::atoi(argv[++i]));
        } else {
            std::fprintf(stderr, "usage: %s [--require-speedup] [--reps N]\n", argv[0]);
            return 2;
        }
    }
    try {
        int dev = 0;
        ck(cudaGetDevice(&dev), "cudaGetDevice");
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
        if (prop.major < 8) {
            std::printf("[SKIP] residual device check needs sm_80+, device is sm_%d%d\n", prop.major, prop.minor);
            return 77;
        }
        set_env(nullptr);
        set_any_env("STRATA_POLY_CUDA_GR_PREFILL_OPT", "0");
        set_any_env("STRATA_POLY_CUDA_GR_PLANES_MMA", "0");
        set_any_env("STRATA_POLY_GR_NORM_Q8_FUSED", "0");
        if (r::mode_mask() != 0) fail("default mode must be off");
        r::reset_telemetry();

        test_norm_grouped(reps);
        test_gate_mean(reps);
        test_norm_q8act();
        test_silu_q8act();
        test_gate_recompute();
        test_full_chain(reps, require_speedup);
        set_env(nullptr);
        r::reset_telemetry();
        std::printf("ALL RESIDUAL DEVICE CHECKS PASSED\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "RESIDUAL DEVICE CHECK FAILED: %s\n", e.what());
        return 1;
    }
    return 0;
}
