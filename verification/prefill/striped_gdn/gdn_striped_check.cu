// Device A/B verification for the second-generation striped GDN prompt path
// (MOE_TURBO_GDN_STRIPED=1) on the real Qwen4 CUDA q4_gdn_prompt_fused entry.
//
// Control: MOE_TURBO_GDN_STRIPED unset/0 (and legacy prestripe switch unset).
// Candidate: MOE_TURBO_GDN_STRIPED=1, legacy switch unset.
// Compares FP32 output, complete FP32 GDN state and conv history byte-for-byte
// and asserts the new 3-launch branch (with expected DV stripe) actually ran.
//
// Focus: HV=32 rows=1023/1024, plus odd/boundary/tail, zero, cross-window
// recovery (maintaining separate control/candidate/recovery output buffers),
// conflict/ineligible fallback, and timing for HV=32 and HV=48.
//
// Usage: gdn_striped_check [--require-speedup] [--bench-rows N]
//
// Build in the existing device check project (do not edit its CMake from the
// candidate): add a target using the same includes/libs as tiles_check_cuda,
// with gdn_striped_check.cu. See ../striped_gdn/README.md.

#include "../../../inference/prefill/striped_gdn/policy.hpp"
#include "qwen4_kernels.hpp"
#include "../gdn_timing.hpp"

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
#include <vector>

namespace sg = moe_turbo::prefill::striped_gdn;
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

void compare_dev_bits(const char* label, const void* a, const void* b, std::size_t bytes, cudaStream_t stream) {
    ck(cudaStreamSynchronize(stream), "sync compare");
    std::vector<std::uint8_t> ha(bytes), hb(bytes);
    if (bytes) {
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

void compare_dev_host_bits(const char* label, const void* dev, const void* host, std::size_t bytes,
                           cudaStream_t stream) {
    ck(cudaStreamSynchronize(stream), "sync compare-host");
    std::vector<std::uint8_t> hd(bytes);
    if (bytes) ck(cudaMemcpy(hd.data(), dev, bytes, cudaMemcpyDeviceToHost), "download dev");
    if (std::memcmp(hd.data(), host, bytes) != 0) fail(std::string(label) + " bit mismatch vs host snapshot");
}

void require_finite(const char* label, const void* ptr, std::size_t floats, cudaStream_t stream) {
    ck(cudaStreamSynchronize(stream), "sync finite");
    std::vector<float> h(floats);
    if (floats) ck(cudaMemcpy(h.data(), ptr, floats * sizeof(float), cudaMemcpyDeviceToHost), "download finite");
    for (std::size_t i = 0; i < floats; ++i)
        if (!std::isfinite(h[i])) fail(std::string(label) + " contains non-finite value");
}

int device_sms(int dev) {
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
        cudaGetLastError();
        fail("cannot query SM count");
    }
    return sms;
}

struct Options {
    bool require_speedup = false;
    int bench_rows = 0;
};

struct Case {
    int total_rows = 0;
    int v_heads = 48;
    int s_dim = 128;
    int k_heads = 16;
    int conv_dim = 0;
    int d_inner = 0;
    int qkv_stride = 0;
    int ab_stride = 0;
    int conv_channels = 0;
    int sms = 0;
    std::size_t work_bytes = 0;
    bool sigmoid_gate = true;

    std::vector<float> h_proj, h_ab, h_conv, h_dt, h_a, h_gamma, h_state0, h_hist0;

    float *proj = nullptr, *ab = nullptr, *conv = nullptr, *dt = nullptr, *a = nullptr, *gamma = nullptr;
    float *state0 = nullptr, *hist0 = nullptr;
    float *state_c = nullptr, *hist_c = nullptr, *state_f = nullptr, *hist_f = nullptr;
    float *out_c = nullptr, *out_f = nullptr, *out_recovery = nullptr;
    float *gate_tmp = nullptr, *beta_tmp = nullptr;
    void* work = nullptr;

    Case(int rows, int v, std::uint32_t seed, bool zero_all, bool zero_inputs_with_state, bool extreme_gate = false,
         bool sig = true)
        : total_rows(rows), v_heads(v), sigmoid_gate(sig) {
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
                    h_ab[base + h] = zero_inputs ? 0.0f : n(rng);
                    h_ab[base + v_heads + h] = zero_inputs ? 0.0f : 0.6f * n(rng);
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
        out_recovery = dalloc<float>(static_cast<std::size_t>(rows) * d_inner, "out_recovery");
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
                         out_recovery, gate_tmp, beta_tmp})
            if (p) (void) cudaFree(p);
        if (work) (void) cudaFree(work);
    }

    void reset(bool candidate, cudaStream_t stream) {
        float* s = candidate ? state_f : state_c;
        float* h = candidate ? hist_f : hist_c;
        ck(cudaMemcpyAsync(s, state0, h_state0.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream), "reset state");
        ck(cudaMemcpyAsync(h, hist0, h_hist0.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream), "reset hist");
    }

    bool invoke(bool candidate, int offset, int count, float* out, cudaStream_t stream, std::size_t call_work_bytes) {
        const float* qkv = proj + static_cast<std::size_t>(offset) * qkv_stride;
        const float* z = qkv + conv_dim;
        const float* beta = ab + static_cast<std::size_t>(offset) * ab_stride;
        const float* alpha = beta + v_heads;
        float* s = candidate ? state_f : state_c;
        float* h = candidate ? hist_f : hist_c;
        return poly::q4_gdn_prompt_fused(qkv, qkv_stride, z, qkv_stride, alpha, beta, ab_stride, conv, h, dt, a, s,
                                         gamma, out + static_cast<std::size_t>(offset) * d_inner, gate_tmp, beta_tmp,
                                         work, call_work_bytes, s_dim, v_heads, k_heads, count, 1.0e-6f, sigmoid_gate,
                                         stream);
    }

    std::size_t work_for_calls(int count) const { return poly::q4_gdn_prompt_work_bytes(count, v_heads); }
};

void assert_new_branch(const Case& c, bool candidate, int count, std::uint64_t f0, std::uint64_t fb0) {
    const auto& t = sg::g_telemetry;
    if (!candidate) {
        if (t.fused_launches.load() != f0) fail("control/legacy path entered new striped branch");
        return;
    }
    if (t.fused_launches.load() != f0 + 1) fail("striped telemetry did not advance by one launch");
    if (t.fallback_calls.load() != fb0) fail("striped candidate unexpectedly recorded a fallback");
    if (t.last_rows.load() != static_cast<std::uint64_t>(count)) fail("striped telemetry rows mismatch");
    if (t.last_v_heads.load() != static_cast<std::uint32_t>(c.v_heads)) fail("striped telemetry heads mismatch");
    if (t.last_launches.load() != static_cast<std::uint32_t>(sg::kStripedLaunches)) fail("striped launches != 3");
    if (t.last_chunks.load() != static_cast<std::uint64_t>((count + 15) / 16)) fail("striped chunks mismatch");
    const int expected_dv = sg::stripe_width_for(c.v_heads, c.sms);
    if (t.last_dv.load() != static_cast<std::uint32_t>(expected_dv))
        fail("striped telemetry DV mismatch with expected pick_stripe");
}

void set_control_env() {
    set_env(sg::kEnvName, nullptr);
    set_env(sg::kLegacyEnvName, nullptr);
}

void set_candidate_env() {
    set_env(sg::kLegacyEnvName, nullptr);
    set_env(sg::kEnvName, "1");
}

void run_single(int rows, int v_heads, std::uint32_t seed, bool extreme_gate = false, bool sig = true) {
    Case c(rows, v_heads, seed, false, false, extreme_gate, sig);
    c.sms = device_sms(0);
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");
    const auto& t = sg::g_telemetry;
    const std::size_t wb = c.work_for_calls(rows);

    set_control_env();
    c.reset(false, stream);
    const std::uint64_t f0 = t.fused_launches.load();
    const std::uint64_t fb0 = t.fallback_calls.load();
    if (!c.invoke(false, 0, rows, c.out_c, stream, wb)) fail("control q4_gdn_prompt_fused returned false");
    ck(cudaStreamSynchronize(stream), "control sync");
    assert_new_branch(c, false, rows, f0, fb0);

    set_candidate_env();
    c.reset(true, stream);
    const std::uint64_t f1 = t.fused_launches.load();
    const std::uint64_t fb1 = t.fallback_calls.load();
    if (!c.invoke(true, 0, rows, c.out_f, stream, wb)) fail("candidate q4_gdn_prompt_fused returned false");
    ck(cudaStreamSynchronize(stream), "candidate sync");
    assert_new_branch(c, true, rows, f1, fb1);

    compare_dev_bits("output", c.out_c, c.out_f, static_cast<std::size_t>(rows) * c.d_inner * sizeof(float), stream);
    compare_dev_bits("history", c.hist_c, c.hist_f, c.h_hist0.size() * sizeof(float), stream);
    compare_dev_bits("state", c.state_c, c.state_f, c.h_state0.size() * sizeof(float), stream);
    require_finite("candidate output", c.out_f, static_cast<std::size_t>(rows) * c.d_inner, stream);
    require_finite("candidate state", c.state_f, c.h_state0.size(), stream);
    set_control_env();
    (void)cudaStreamDestroy(stream);
    std::printf("[PASS] rows=%d v_heads=%d sig=%d dv=%u bitwise output/history/state; 3-launch striped branch\n", rows,
                v_heads, static_cast<int>(sig), t.last_dv.load());
}

void run_zero(int rows, int v_heads, bool zero_state, std::uint32_t seed) {
    Case c(rows, v_heads, seed, zero_state, !zero_state, false, true);
    c.sms = device_sms(0);
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");
    const auto& t = sg::g_telemetry;
    const std::size_t wb = c.work_for_calls(rows);

    set_control_env();
    c.reset(false, stream);
    if (!c.invoke(false, 0, rows, c.out_c, stream, wb)) fail("zero control returned false");
    ck(cudaStreamSynchronize(stream), "zero control sync");

    set_candidate_env();
    c.reset(true, stream);
    const std::uint64_t f0 = t.fused_launches.load();
    const std::uint64_t fb0 = t.fallback_calls.load();
    if (!c.invoke(true, 0, rows, c.out_f, stream, wb)) fail("zero candidate returned false");
    ck(cudaStreamSynchronize(stream), "zero candidate sync");
    assert_new_branch(c, true, rows, f0, fb0);

    compare_dev_bits("zero output", c.out_c, c.out_f, static_cast<std::size_t>(rows) * c.d_inner * sizeof(float), stream);
    compare_dev_bits("zero history", c.hist_c, c.hist_f, c.h_hist0.size() * sizeof(float), stream);
    compare_dev_bits("zero state", c.state_c, c.state_f, c.h_state0.size() * sizeof(float), stream);
    require_finite("zero candidate output", c.out_f, static_cast<std::size_t>(rows) * c.d_inner, stream);
    if (zero_state) {
        std::vector<float> h;
        h.resize(static_cast<std::size_t>(rows) * c.d_inner);
        ck(cudaMemcpy(h.data(), c.out_f, h.size() * sizeof(float), cudaMemcpyDeviceToHost), "zero download");
        for (float x : h)
            if (x != 0.0f) fail("all-zero fixture produced a non-zero output");
    }
    set_control_env();
    (void)cudaStreamDestroy(stream);
    std::printf("[PASS] %s rows=%d v_heads=%d bitwise output/history/state\n",
                zero_state ? "all-zero" : "zero-input/nonzero-state", rows, v_heads);
}

void run_window_recovery() {
    // Keep control, all-candidate and recovery outputs in separate buffers so
    // the control reference is never overwritten by the recovery prefix.
    const std::vector<int> calls = {1024, 1023, 17, 1, 15, 33};
    int total = 0;
    for (int x : calls) total += x;
    Case c(total, 32, 0xC0FFEEu, false, false, false, true);
    c.sms = device_sms(0);
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");
    const auto& t = sg::g_telemetry;

    auto invoke_seq = [&](bool candidate, int offset, int count, float* out) {
        const std::size_t wb = c.work_for_calls(count);
        if (!c.invoke(candidate, offset, count, out, stream, wb)) fail("sequence call returned false");
    };

    // 1. Complete control reference (baseline 5-launch path).
    set_control_env();
    c.reset(false, stream);
    int offset = 0;
    for (int count : calls) {
        const std::uint64_t f0 = t.fused_launches.load();
        invoke_seq(false, offset, count, c.out_c);
        assert_new_branch(c, false, count, f0, t.fallback_calls.load());
        offset += count;
    }
    ck(cudaStreamSynchronize(stream), "sequence control sync");
    std::vector<float> ref_state, ref_hist;
    ref_state.resize(c.h_state0.size());
    ref_hist.resize(c.h_hist0.size());
    ck(cudaMemcpy(ref_state.data(), c.state_c, ref_state.size() * sizeof(float), cudaMemcpyDeviceToHost), "ref state");
    ck(cudaMemcpy(ref_hist.data(), c.hist_c, ref_hist.size() * sizeof(float), cudaMemcpyDeviceToHost), "ref hist");

    // 2. Complete candidate run compared byte-for-byte against control.
    set_candidate_env();
    c.reset(true, stream);
    offset = 0;
    for (int count : calls) {
        const std::uint64_t f0 = t.fused_launches.load();
        const std::uint64_t fb0 = t.fallback_calls.load();
        invoke_seq(true, offset, count, c.out_f);
        ck(cudaStreamSynchronize(stream), "sequence candidate call sync");
        assert_new_branch(c, true, count, f0, fb0);
        offset += count;
    }
    compare_dev_bits("window output", c.out_c, c.out_f, static_cast<std::size_t>(total) * c.d_inner * sizeof(float),
                     stream);
    compare_dev_bits("window history", c.hist_c, c.hist_f, c.h_hist0.size() * sizeof(float), stream);
    compare_dev_bits("window state", c.state_c, c.state_f, c.h_state0.size() * sizeof(float), stream);

    // 3. Cross-window recovery: control prefix snapshot -> candidate tail.
    set_control_env();
    c.reset(false, stream);
    int prefix = 0;
    for (std::size_t i = 0; i < 2; ++i) {
        const int count = calls[i];
        invoke_seq(false, prefix, count, c.out_recovery);
        prefix += count;
    }
    ck(cudaStreamSynchronize(stream), "recovery prefix sync");
    std::vector<float> snap_state, snap_hist;
    snap_state.resize(c.h_state0.size());
    snap_hist.resize(c.h_hist0.size());
    ck(cudaMemcpy(snap_state.data(), c.state_c, snap_state.size() * sizeof(float), cudaMemcpyDeviceToHost), "snap state");
    ck(cudaMemcpy(snap_hist.data(), c.hist_c, snap_hist.size() * sizeof(float), cudaMemcpyDeviceToHost), "snap hist");
    ck(cudaMemcpy(c.state_f, snap_state.data(), snap_state.size() * sizeof(float), cudaMemcpyHostToDevice),
       "restore state");
    ck(cudaMemcpy(c.hist_f, snap_hist.data(), snap_hist.size() * sizeof(float), cudaMemcpyHostToDevice), "restore hist");

    set_candidate_env();
    offset = prefix;
    for (std::size_t i = 2; i < calls.size(); ++i) {
        const int count = calls[i];
        const std::uint64_t f0 = t.fused_launches.load();
        const std::uint64_t fb0 = t.fallback_calls.load();
        invoke_seq(true, offset, count, c.out_recovery);
        ck(cudaStreamSynchronize(stream), "recovery tail call sync");
        assert_new_branch(c, true, count, f0, fb0);
        offset += count;
    }
    // The control buffer's tail rows are still the step-1 full control reference
    // (step 3 wrote the prefix into out_recovery, not into out_c).
    compare_dev_bits("recovery tail output",
                     c.out_c + static_cast<std::size_t>(prefix) * c.d_inner,
                     c.out_recovery + static_cast<std::size_t>(prefix) * c.d_inner,
                     static_cast<std::size_t>(total - prefix) * c.d_inner * sizeof(float), stream);
    compare_dev_host_bits("recovery state", c.state_f, ref_state.data(), ref_state.size() * sizeof(float), stream);
    compare_dev_host_bits("recovery history", c.hist_f, ref_hist.data(), ref_hist.size() * sizeof(float), stream);

    set_control_env();
    (void)cudaStreamDestroy(stream);
    std::printf("[PASS] cross-window recovery calls=1024+1023+17+1+15+33 bitwise tail/state/history\n");
}

void test_conflict_and_ineligible() {
    Case c(17, 32, 99u, false, false, false, true);
    c.sms = device_sms(0);
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");
    const auto& t = sg::g_telemetry;
    const std::size_t wb = c.work_for_calls(17);

    // Both switches on: new path must stay off and record legacy-conflict;
    // legacy candidate may run, but it must be the only branch.
    set_env(sg::kEnvName, "1");
    set_env(sg::kLegacyEnvName, "1");
    c.reset(false, stream);
    const std::uint64_t f0 = t.fused_launches.load();
    const std::uint64_t fb0 = t.fallback_calls.load();
    if (!c.invoke(false, 0, 17, c.out_c, stream, wb)) fail("legacy conflict call returned false");
    ck(cudaStreamSynchronize(stream), "conflict sync");
    if (t.fused_launches.load() != f0) fail("conflict launched new striped branch");
    if (t.fallback_calls.load() != fb0 + 1) fail("conflict fallback counter did not advance");
    if (t.last_fallback.load() != static_cast<std::uint32_t>(sg::Fallback::LegacyConflict))
        fail("conflict did not record LegacyConflict");

    // Invalid shape still rejected before any new branch.
    const std::uint64_t f1 = t.fused_launches.load();
    const bool ok = poly::q4_gdn_prompt_fused(c.proj, c.qkv_stride, c.proj + c.conv_dim, c.qkv_stride,
                                              c.ab + c.v_heads, c.ab, c.ab_stride, c.conv, c.hist_c, c.dt, c.a,
                                              c.state_c, c.gamma, c.out_c, c.gate_tmp, c.beta_tmp, c.work, wb, 64,
                                              c.v_heads, c.k_heads, 17, 1.0e-6f, true, stream);
    if (ok) fail("invalid shape unexpectedly launched");
    if (t.fused_launches.load() != f1) fail("invalid shape changed new telemetry");

    set_control_env();
    (void)cudaStreamDestroy(stream);
    std::printf("[PASS] legacy-conflict fallback (new branch off) and invalid-shape rejection\n");
}

struct Timing {
    double control_ms = 0.0;
    double candidate_ms = 0.0;
};

Timing time_case(int rows, int v_heads) {
    Case c(rows, v_heads, 0xABC123u + static_cast<std::uint32_t>(rows + v_heads), false, false, false, true);
    c.sms = device_sms(0);
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    ck(cudaEventCreate(&e0), "event create");
    ck(cudaEventCreate(&e1), "event create");
    const std::size_t wb = c.work_for_calls(rows);

    auto measure_one = [&](bool candidate) {
        c.reset(candidate, stream);
        ck(cudaEventRecord(e0, stream), "event record");
        if (!c.invoke(candidate, 0, rows, candidate ? c.out_f : c.out_c, stream, wb))
            fail("timed call returned false");
        ck(cudaEventRecord(e1, stream), "event record");
        ck(cudaEventSynchronize(e1), "event sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        return static_cast<double>(ms);
    };

    const auto medians = moe_turbo::checks::gdn_pair([&](bool candidate) {
        if (candidate) set_candidate_env(); else set_control_env();
        return measure_one(candidate);
    });
    set_control_env();
    (void)cudaEventDestroy(e0);
    (void)cudaEventDestroy(e1);
    (void)cudaStreamDestroy(stream);
    Timing out{medians[0], medians[1]};
    std::printf("[PERF] rows=%d v_heads=%d dv_expected=%d control=%.3f ms candidate=%.3f ms speedup=%.3fx\n", rows,
                v_heads, sg::stripe_width_for(v_heads, c.sms), out.control_ms, out.candidate_ms,
                out.control_ms / out.candidate_ms);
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
        poly::q4_gdn_prompt_override(1);
        set_control_env();

        // Priority target: HV=32, rows 1023/1024, odd and chunk boundaries.
        for (int rows : {1, 3, 15, 16, 17, 31, 33, 63, 65, 255, 1023, 1024, 1025, 2047, 2049})
            run_single(rows, 32, 0x1000u + static_cast<std::uint32_t>(rows), rows == 17, true);
        // Non-default SiLU gate template instantiation for HV=32.
        run_single(17, 32, 0x1800u, false, false);
        // HV=48 coverage including priority boundaries.
        for (int rows : {1, 17, 1023, 1024})
            run_single(rows, 48, 0x2000u + static_cast<std::uint32_t>(rows), rows == 17, true);

        // All-zero and zero-input/nonzero-state.
        run_zero(1, 32, true, 0x3001u);
        run_zero(33, 32, true, 0x3002u);
        run_zero(17, 32, false, 0x3003u);
        run_zero(1024, 32, false, 0x3004u);

        run_window_recovery();
        test_conflict_and_ineligible();

        const Timing t1023 = time_case(1023, 32);
        const Timing t1024 = time_case(1024, 32);
        const Timing t48 = time_case(1024, 48);
        if (opt.bench_rows > 0) {
            (void)time_case(opt.bench_rows, 32);
            (void)time_case(opt.bench_rows, 48);
        }
        if (opt.require_speedup) {
            if (!(t1023.candidate_ms <= t1023.control_ms) || !(t1024.candidate_ms <= t1024.control_ms) ||
                !(t48.candidate_ms <= t48.control_ms))
                fail("striped candidate is not faster at all default timing points");
        }

        poly::q4_gdn_prompt_override(-1);
        set_control_env();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::puts("GDN striped prefill device A/B checks passed");
    return 0;
}
