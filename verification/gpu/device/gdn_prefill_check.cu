// Device A/B verification for MOE_TURBO_GDN_PREFILL=1 on the real Qwen4 CUDA
// GDN prompt path. Builds against the patched engine and calls the public
// q4_gdn_prompt_fused() entry point (the path used by Qwen4 prefill).
//
// Control: MOE_TURBO_GDN_PREFILL unset/0 (baseline five-launch path).
// Fused:   MOE_TURBO_GDN_PREFILL=1 (two-launch path).
// Compares output, conv history and full FP32 GDN state byte-for-byte and
// asserts the fused branch telemetry actually advanced.
//
// Usage: gdn_prefill_check [--require-speedup] [--bench-rows N]
//   --require-speedup  fail if the 1024-row A/B median is not faster
//   --bench-rows N     additionally time one extra row count (e.g. 4096)

#include "../../../inference/prefill/gdn/policy.hpp"
#include "qwen4_kernels.hpp"
#include "../../prefill/gdn_timing.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gdn = moe_turbo::prefill::gdn;
namespace poly = strata::poly;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void fail(const std::string& message) { throw std::runtime_error(message); }

void set_env(const char* key, const char* value) {
#ifdef _WIN32
    if (_putenv_s(key, value ? value : "") != 0) fail("setenv failed");
#else
    if (value)
        setenv(key, value, 1);
    else
        unsetenv(key);
#endif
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

template <class T>
void download(std::vector<T>& dst, const T* src, std::size_t n, const char* what) {
    dst.resize(n);
    if (n) ck(cudaMemcpy(dst.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost), what);
}

void compare_bits(const char* label, const void* control, const void* fused, std::size_t bytes, cudaStream_t stream) {
    ck(cudaStreamSynchronize(stream), "sync compare");
    std::vector<std::uint8_t> a(bytes), b(bytes);
    if (bytes) {
        ck(cudaMemcpy(a.data(), control, bytes, cudaMemcpyDeviceToHost), "download control");
        ck(cudaMemcpy(b.data(), fused, bytes, cudaMemcpyDeviceToHost), "download fused");
    }
    if (std::memcmp(a.data(), b.data(), bytes) != 0) {
        std::size_t at = 0;
        while (at < bytes && a[at] == b[at]) ++at;
        char msg[256];
        std::snprintf(msg, sizeof(msg), "%s bit mismatch at byte %zu (control=0x%02x fused=0x%02x)", label, at,
                      static_cast<unsigned>(a[at]), static_cast<unsigned>(b[at]));
        fail(msg);
    }
}

void require_finite(const char* label, const void* ptr, std::size_t floats, cudaStream_t stream) {
    ck(cudaStreamSynchronize(stream), "sync finite");
    std::vector<float> h(floats);
    if (floats) ck(cudaMemcpy(h.data(), ptr, floats * sizeof(float), cudaMemcpyDeviceToHost), "download finite");
    for (std::size_t i = 0; i < floats; ++i) {
        if (!std::isfinite(h[i])) fail(std::string(label) + " contains non-finite value");
    }
}

struct Options {
    bool require_speedup = false;
    int bench_rows = 0;
};

struct Case {
    int total_rows = 0;
    int max_call_rows = 0;
    int v_heads = 48;
    int s_dim = 128;
    int k_heads = 16;
    int conv_dim = 0;
    int d_inner = 0;
    int qkv_stride = 0;
    int ab_stride = 0;
    int conv_channels = 0;
    std::size_t work_bytes = 0;

    std::vector<float> h_proj, h_ab, h_conv, h_dt, h_a, h_gamma, h_state0, h_hist0;

    float *proj = nullptr, *ab = nullptr, *conv = nullptr, *dt = nullptr, *a = nullptr, *gamma = nullptr;
    float *state0 = nullptr, *hist0 = nullptr;
    float *state_c = nullptr, *hist_c = nullptr, *state_f = nullptr, *hist_f = nullptr;
    float *out_c = nullptr, *out_f = nullptr;
    float *gate_tmp = nullptr, *beta_tmp = nullptr;
    void* work = nullptr;

    Case(int rows, int v, std::uint32_t seed, bool zero_all, bool zero_inputs_with_state, bool extreme_gate = false)
        : total_rows(rows), max_call_rows(rows), v_heads(v) {
        conv_dim = 2 * k_heads * s_dim + v_heads * s_dim;
        d_inner = v_heads * s_dim;
        qkv_stride = conv_dim + d_inner;
        ab_stride = 2 * v_heads;
        conv_channels = conv_dim;
        work_bytes = poly::q4_gdn_prompt_work_bytes(rows, v_heads);
        if (!work_bytes) fail("q4_gdn_prompt_work_bytes returned 0");

        h_proj.assign(static_cast<std::size_t>(rows) * qkv_stride, 0.0f);
        h_ab.assign(static_cast<std::size_t>(rows) * ab_stride, 0.0f);
        h_conv.assign(static_cast<std::size_t>(conv_channels) * 4, 0.0f);
        h_dt.assign(static_cast<std::size_t>(v_heads), 0.0f);
        h_a.assign(static_cast<std::size_t>(v_heads), 0.0f);
        h_gamma.assign(static_cast<std::size_t>(s_dim), 0.0f);
        h_state0.assign(static_cast<std::size_t>(v_heads) * s_dim * s_dim, 0.0f);
        h_hist0.assign(static_cast<std::size_t>(conv_channels) * 3, 0.0f);
        if (!zero_all) {
            std::mt19937 rng(seed);
            std::normal_distribution<float> n(0.0f, 0.55f);
            std::uniform_real_distribution<float> u(0.0f, 1.0f);
            const bool zero_inputs = zero_inputs_with_state;
            for (auto& x : h_proj) x = zero_inputs ? 0.0f : n(rng);
            for (auto& x : h_conv) x = zero_inputs ? 0.0f : 0.35f * n(rng);
            for (int r = 0; r < rows; ++r) {
                for (int h = 0; h < v_heads; ++h) {
                    const std::size_t base = static_cast<std::size_t>(r) * ab_stride;
                    h_ab[base + h] = zero_inputs ? 0.0f : n(rng);                         // beta
                    h_ab[base + v_heads + h] = zero_inputs ? 0.0f : 0.6f * n(rng);        // alpha
                }
            }
            if (extreme_gate && !zero_inputs) {
                for (int r = 0; r < rows; ++r)
                    for (int h = 0; h < v_heads; ++h)
                        h_ab[static_cast<std::size_t>(r) * ab_stride + v_heads + h] += 24.0f;
            }
            for (int h = 0; h < v_heads; ++h) h_dt[h] = 0.15f * n(rng);
            for (int h = 0; h < v_heads; ++h) h_a[h] = -(0.08f + 0.6f * u(rng));
            for (auto& x : h_gamma) x = 1.0f + 0.1f * n(rng);
            for (auto& x : h_state0) x = 0.25f * n(rng);
            for (auto& x : h_hist0) x = 0.4f * n(rng);
        }

        proj = dalloc<float>(h_proj.size(), "proj");
        ab = dalloc<float>(h_ab.size(), "ab");
        conv = dalloc<float>(h_conv.size(), "conv");
        dt = dalloc<float>(h_dt.size(), "dt");
        a = dalloc<float>(h_a.size(), "a");
        gamma = dalloc<float>(h_gamma.size(), "gamma");
        state0 = dalloc<float>(h_state0.size(), "state0");
        hist0 = dalloc<float>(h_hist0.size(), "hist0");
        state_c = dalloc<float>(h_state0.size(), "state_c");
        hist_c = dalloc<float>(h_hist0.size(), "hist_c");
        state_f = dalloc<float>(h_state0.size(), "state_f");
        hist_f = dalloc<float>(h_hist0.size(), "hist_f");
        out_c = dalloc<float>(static_cast<std::size_t>(rows) * d_inner, "out_c");
        out_f = dalloc<float>(static_cast<std::size_t>(rows) * d_inner, "out_f");
        gate_tmp = dalloc<float>(static_cast<std::size_t>(rows) * v_heads, "gate_tmp");
        beta_tmp = dalloc<float>(static_cast<std::size_t>(rows) * v_heads, "beta_tmp");
        ck(cudaMalloc(&work, work_bytes + 256), "work");
        upload(proj, h_proj, "upload proj");
        upload(ab, h_ab, "upload ab");
        upload(conv, h_conv, "upload conv");
        upload(dt, h_dt, "upload dt");
        upload(a, h_a, "upload a");
        upload(gamma, h_gamma, "upload gamma");
        upload(state0, h_state0, "upload state0");
        upload(hist0, h_hist0, "upload hist0");
    }

    ~Case() {
        for (float* p : {proj, ab, conv, dt, a, gamma, state0, hist0, state_c, hist_c, state_f, hist_f, out_c, out_f,
                         gate_tmp, beta_tmp})
            if (p) (void) cudaFree(p);
        if (work) (void) cudaFree(work);
    }

    void reset(bool fused, cudaStream_t stream) {
        float* s = fused ? state_f : state_c;
        float* h = fused ? hist_f : hist_c;
        ck(cudaMemcpyAsync(s, state0, h_state0.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream), "reset state");
        ck(cudaMemcpyAsync(h, hist0, h_hist0.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream), "reset hist");
    }

    bool invoke(bool fused, int offset, int count, cudaStream_t stream) {
        const float* qkv = proj + static_cast<std::size_t>(offset) * qkv_stride;
        const float* z = qkv + conv_dim;
        const float* beta = ab + static_cast<std::size_t>(offset) * ab_stride;
        const float* alpha = beta + v_heads;
        float* out = (fused ? out_f : out_c) + static_cast<std::size_t>(offset) * d_inner;
        float* s = fused ? state_f : state_c;
        float* h = fused ? hist_f : hist_c;
        return poly::q4_gdn_prompt_fused(qkv, qkv_stride, z, qkv_stride, alpha, beta, ab_stride, conv, h, dt, a, s,
                                         gamma, out, gate_tmp, beta_tmp, work, work_bytes, s_dim, v_heads, k_heads, count,
                                         1.0e-6f, /*sigmoid_gate=*/true, stream);
    }

    void assert_fused_launch(bool fused, int count, std::uint64_t before_fused, std::uint64_t before_fallback) const {
        const auto& t = gdn::g_telemetry;
        if (fused) {
            if (t.fused_launches.load() != before_fused + 1) fail("fused telemetry did not advance by one launch");
            if (t.last_rows.load() != static_cast<std::uint64_t>(count)) fail("fused telemetry rows mismatch");
            if (t.last_v_heads.load() != static_cast<std::uint32_t>(v_heads)) fail("fused telemetry head mismatch");
            if (t.last_launches.load() != 2) fail("fused telemetry launch count != 2");
            if (static_cast<std::size_t>(t.last_chunk_smem.load()) != gdn::kFusedChunkSmemBytes)
                fail("fused telemetry smem mismatch");
        } else {
            if (t.fused_launches.load() != before_fused) fail("control path entered fused branch");
            if (t.fallback_calls.load() < before_fallback) fail("telemetry counter moved backwards");
        }
    }
};

void run_single(int rows, int v_heads, std::uint32_t seed, bool require_extreme = false) {
    Case c(rows, v_heads, seed, /*zero_all=*/false, /*zero_inputs_with_state=*/false, require_extreme);
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");
    const auto& t = gdn::g_telemetry;

    set_env(gdn::kEnvName, nullptr);
    c.reset(false, stream);
    const std::uint64_t f0 = t.fused_launches.load();
    const std::uint64_t fb0 = t.fallback_calls.load();
    if (!c.invoke(false, 0, rows, stream)) fail("control q4_gdn_prompt_fused returned false");
    ck(cudaStreamSynchronize(stream), "control sync");
    c.assert_fused_launch(false, rows, f0, fb0);

    set_env(gdn::kEnvName, "1");
    c.reset(true, stream);
    const std::uint64_t f1 = t.fused_launches.load();
    const std::uint64_t fb1 = t.fallback_calls.load();
    if (!c.invoke(true, 0, rows, stream)) fail("fused q4_gdn_prompt_fused returned false");
    ck(cudaStreamSynchronize(stream), "fused sync");
    c.assert_fused_launch(true, rows, f1, fb1);

    compare_bits("output", c.out_c, c.out_f, static_cast<std::size_t>(rows) * c.d_inner * sizeof(float), stream);
    compare_bits("history", c.hist_c, c.hist_f, c.h_hist0.size() * sizeof(float), stream);
    compare_bits("state", c.state_c, c.state_f, c.h_state0.size() * sizeof(float), stream);
    require_finite("fused output", c.out_f, static_cast<std::size_t>(rows) * c.d_inner, stream);
    require_finite("fused state", c.state_f, c.h_state0.size(), stream);

    set_env(gdn::kEnvName, nullptr);
    (void)cudaStreamDestroy(stream);
    std::printf("[PASS] rows=%d v_heads=%d bitwise output/history/state + fused branch (%u launches, %zu B smem)\n",
                rows, v_heads, gdn::g_telemetry.last_launches.load(),
                static_cast<std::size_t>(gdn::g_telemetry.last_chunk_smem.load()));
}

void run_zero(int rows, int v_heads, bool zero_state, std::uint32_t seed) {
    Case c(rows, v_heads, seed, /*zero_all=*/zero_state, /*zero_inputs_with_state=*/!zero_state);
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");
    const auto& t = gdn::g_telemetry;

    set_env(gdn::kEnvName, nullptr);
    c.reset(false, stream);
    const std::uint64_t f0 = t.fused_launches.load();
    if (!c.invoke(false, 0, rows, stream)) fail("zero control returned false");
    ck(cudaStreamSynchronize(stream), "zero control sync");
    c.assert_fused_launch(false, rows, f0, t.fallback_calls.load());

    set_env(gdn::kEnvName, "1");
    c.reset(true, stream);
    const std::uint64_t f1 = t.fused_launches.load();
    if (!c.invoke(true, 0, rows, stream)) fail("zero fused returned false");
    ck(cudaStreamSynchronize(stream), "zero fused sync");
    c.assert_fused_launch(true, rows, f1, t.fallback_calls.load());

    compare_bits("zero output", c.out_c, c.out_f, static_cast<std::size_t>(rows) * c.d_inner * sizeof(float), stream);
    compare_bits("zero history", c.hist_c, c.hist_f, c.h_hist0.size() * sizeof(float), stream);
    compare_bits("zero state", c.state_c, c.state_f, c.h_state0.size() * sizeof(float), stream);
    require_finite("zero fused output", c.out_f, static_cast<std::size_t>(rows) * c.d_inner, stream);
    if (zero_state) {
        std::vector<float> out;
        download(out, c.out_f, static_cast<std::size_t>(rows) * c.d_inner, "zero output download");
        for (std::size_t i = 0; i < out.size(); ++i)
            if (out[i] != 0.0f) fail("all-zero fixture produced a non-zero output");
    }
    set_env(gdn::kEnvName, nullptr);
    (void)cudaStreamDestroy(stream);
    std::printf("[PASS] %s rows=%d v_heads=%d bitwise output/history/state\n",
                zero_state ? "all-zero" : "zero-input/nonzero-state", rows, v_heads);
}

void run_window_recovery() {
    // 1024 + 1024 + 17 + 1 + 15 + 33 = 2114 tokens.
    const std::vector<int> calls = {1024, 1024, 17, 1, 15, 33};
    int total = 0;
    for (int x : calls) total += x;
    Case c(total, 48, 0xC0FFEEu, false, false, false);
    c.total_rows = total;
    c.max_call_rows = 1024;
    c.work_bytes = poly::q4_gdn_prompt_work_bytes(c.max_call_rows, c.v_heads);
    // The original work allocation was sized for `total`; reuse it and only
    // pass the per-call bound in invoke below.
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");
    const auto& t = gdn::g_telemetry;

    auto invoke_seq = [&](bool fused, int offset, int count) {
        const std::size_t old_work_bytes = c.work_bytes;
        c.work_bytes = poly::q4_gdn_prompt_work_bytes(count, c.v_heads);
        const bool ok = c.invoke(fused, offset, count, stream);
        c.work_bytes = old_work_bytes;
        return ok;
    };

    // All-control reference.
    set_env(gdn::kEnvName, nullptr);
    c.reset(false, stream);
    std::vector<float> snap_state, snap_hist;
    const int prefix = calls[0] + calls[1];
    int offset = 0;
    for (int count : calls) {
        const std::uint64_t f0 = t.fused_launches.load();
        if (!invoke_seq(false, offset, count)) fail("window control call returned false");
        c.assert_fused_launch(false, count, f0, t.fallback_calls.load());
        offset += count;
        if (offset == prefix) {
            ck(cudaStreamSynchronize(stream), "recovery prefix sync");
            download(snap_state, c.state_c, c.h_state0.size(), "snapshot state");
            download(snap_hist, c.hist_c, c.h_hist0.size(), "snapshot hist");
        }
    }
    ck(cudaStreamSynchronize(stream), "window control sync");

    // All-fused over the same sequence.
    set_env(gdn::kEnvName, "1");
    c.reset(true, stream);
    offset = 0;
    for (int count : calls) {
        const std::uint64_t f0 = t.fused_launches.load();
        if (!invoke_seq(true, offset, count)) fail("window fused call returned false");
        ck(cudaStreamSynchronize(stream), "window fused call sync");
        c.assert_fused_launch(true, count, f0, t.fallback_calls.load());
        offset += count;
    }
    compare_bits("window output", c.out_c, c.out_f, static_cast<std::size_t>(total) * c.d_inner * sizeof(float), stream);
    compare_bits("window history", c.hist_c, c.hist_f, c.h_hist0.size() * sizeof(float), stream);
    compare_bits("window state", c.state_c, c.state_f, c.h_state0.size() * sizeof(float), stream);

    // Keep the full reference intact and invalidate all previous candidate outputs.
    c.reset(true, stream);
    ck(cudaMemsetAsync(c.out_f, 0xff, static_cast<std::size_t>(total) * c.d_inner * sizeof(float), stream),
       "poison recovery output");
    ck(cudaMemcpyAsync(c.state_f, snap_state.data(), snap_state.size() * sizeof(float),
                       cudaMemcpyHostToDevice, stream), "restore state");
    ck(cudaMemcpyAsync(c.hist_f, snap_hist.data(), snap_hist.size() * sizeof(float),
                       cudaMemcpyHostToDevice, stream), "restore hist");
    set_env(gdn::kEnvName, "1");
    offset = prefix;
    for (std::size_t i = 2; i < calls.size(); ++i) {
        const int count = calls[i];
        const std::uint64_t f0 = t.fused_launches.load();
        if (!invoke_seq(true, offset, count)) fail("recovery fused tail returned false");
        ck(cudaStreamSynchronize(stream), "recovery tail sync");
        c.assert_fused_launch(true, count, f0, t.fallback_calls.load());
        offset += count;
    }
    // Prefix output was still control; tail output lives in the fused buffer.
    // Copy prefix control output into the fused buffer to compare the full
    // concatenated output bit-for-bit with the all-control reference.
    ck(cudaMemcpyAsync(c.out_f, c.out_c, static_cast<std::size_t>(prefix) * c.d_inner * sizeof(float),
                       cudaMemcpyDeviceToDevice, stream),
       "copy recovery prefix output");
    compare_bits("recovery output", c.out_c, c.out_f,
                 static_cast<std::size_t>(total) * c.d_inner * sizeof(float), stream);
    compare_bits("recovery history", c.hist_c, c.hist_f, c.h_hist0.size() * sizeof(float), stream);
    compare_bits("recovery state", c.state_c, c.state_f, c.h_state0.size() * sizeof(float), stream);

    set_env(gdn::kEnvName, nullptr);
    (void)cudaStreamDestroy(stream);
    std::printf("[PASS] cross-window recovery calls=1024+1024+17+1+15+33 bitwise output/history/state\n");
}

void test_ineligible_fallback() {
    const auto& t = gdn::g_telemetry;
    Case c(16, 48, 7u, false, false, false);
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");
    set_env(gdn::kEnvName, "1");
    const std::uint64_t f0 = t.fused_launches.load();
    const bool ok = poly::q4_gdn_prompt_fused(c.proj, c.qkv_stride, c.proj + c.conv_dim, c.qkv_stride,
                                              c.ab + c.v_heads, c.ab, c.ab_stride, c.conv, c.hist_c, c.dt, c.a,
                                              c.state_c, c.gamma, c.out_c, c.gate_tmp, c.beta_tmp, c.work,
                                              c.work_bytes, /*s_dim=*/64, 48, 16, 16, 1.0e-6f, true, stream);
    if (ok) fail("ineligible shape unexpectedly launched");
    if (t.fused_launches.load() != f0) fail("ineligible shape changed fused telemetry");
    set_env(gdn::kEnvName, nullptr);
    (void)cudaStreamDestroy(stream);
    std::printf("[PASS] invalid shape falls back without fused launch\n");
}

struct Timing {
    double control_ms = 0.0;
    double fused_ms = 0.0;
};

Timing time_case(int rows, int heads) {
    Case c(rows, heads, 0xABC123u + static_cast<std::uint32_t>(rows), false, false, false);
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    ck(cudaEventCreate(&e0), "event create");
    ck(cudaEventCreate(&e1), "event create");
    if (rows < c.max_call_rows) c.max_call_rows = rows;

    auto measure_one = [&](bool fused) {
        const size_t bytes = poly::q4_gdn_prompt_work_bytes(rows, c.v_heads);
        const size_t old_work = c.work_bytes;
        c.work_bytes = bytes;
        c.reset(fused, stream);
        ck(cudaEventRecord(e0, stream), "event record");
        if (!c.invoke(fused, 0, rows, stream)) fail("timed call returned false");
        ck(cudaEventRecord(e1, stream), "event record");
        ck(cudaEventSynchronize(e1), "event sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        c.work_bytes = old_work;
        return static_cast<double>(ms);
    };

    const auto medians = moe_turbo::checks::gdn_pair([&](bool candidate) {
        set_env(gdn::kEnvName, candidate ? "1" : nullptr);
        return measure_one(candidate);
    });
    set_env(gdn::kEnvName, nullptr);
    (void)cudaEventDestroy(e0);
    (void)cudaEventDestroy(e1);
    (void)cudaStreamDestroy(stream);
    Timing out{medians[0], medians[1]};
    std::printf("[PERF] rows=%d v_heads=%d control=%.3f ms fused=%.3f ms speedup=%.3fx\n", rows, heads, out.control_ms,
                out.fused_ms, out.control_ms / out.fused_ms);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--require-speedup") {
            opt.require_speedup = true;
        } else if (arg == "--bench-rows" && i + 1 < argc) {
            opt.bench_rows = std::atoi(argv[++i]);
            if (opt.bench_rows <= 0) {
                std::fprintf(stderr, "invalid --bench-rows\n");
                return 2;
            }
        } else {
            std::fprintf(stderr, "usage: %s [--require-speedup] [--bench-rows N]\n", argv[0]);
            return 2;
        }
    }

    try {
        int device = 0, major = 0, shared = 0;
        ck(cudaGetDevice(&device), "GDN device");
        ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "GDN SM");
        ck(cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device), "GDN shared");
        if (major < 8 || shared < static_cast<int>(gdn::kFusedChunkSmemBytes)) {
            std::printf("GDN prefill requires SM80+ and %zu bytes shared memory\n",
                        static_cast<std::size_t>(gdn::kFusedChunkSmemBytes));
            return 77;
        }
        poly::q4_gdn_prompt_override(1);
        set_env(gdn::kEnvName, nullptr);

        // Odd rows, chunk boundaries, 1 / 1024 / tail-like boundaries, both
        // supported value-head counts, plus extreme gate values.
        for (int rows : {1, 3, 15, 16, 17, 31, 33, 63, 65, 255, 1023, 1024, 1025, 2047, 2049})
            run_single(rows, 48, 0x1000u + static_cast<std::uint32_t>(rows), rows == 17);
        for (int rows : {1, 17, 1023, 1024, 1025})
            run_single(rows, 32, 0x2000u + static_cast<std::uint32_t>(rows), rows == 17);

        // All-zero and zero-input-with-preexisting-state/history cases.
        run_zero(1, 48, true, 0x3001u);
        run_zero(33, 32, true, 0x3002u);
        run_zero(17, 48, false, 0x3003u);
        run_zero(1024, 48, false, 0x3004u);

        run_window_recovery();
        test_ineligible_fallback();

        // The installed 35B-A3B checkpoint uses 32 value heads.
        const Timing base = time_case(1024, 32);
        (void)time_case(1023, 32);
        (void)time_case(1024, 48);
        if (opt.bench_rows > 0) (void)time_case(opt.bench_rows, 32);
        if (opt.require_speedup && !(base.fused_ms < base.control_ms))
            fail("fused path is not faster than control at rows=1024");

        poly::q4_gdn_prompt_override(-1);
        set_env(gdn::kEnvName, nullptr);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::puts("GDN prefill device A/B checks passed");
    return 0;
}
