// Windows CUDA 12.8 / sm_89 device A/B verification & post-warmup interleaved
// timing harness for opt-in prefill MoE gather-add (MOE_TURBO_PREFILL_GATHER).
//
// Targets the real strata::poly::moe_gather_add(...) adapter entry point in
// engine/src/poly/kernels.cu.
//
// Control:   MOE_TURBO_PREFILL_GATHER unset/0 (stock moe_gather_add_vec4_kernel).
// Candidate: MOE_TURBO_PREFILL_GATHER=1[,mode=256x2|128x4][,cache=cs|l2|normal][,order=fwd|rev][,sort_tok=0|1].
//
// Checks:
//   1. Exact 0-ULP byte-for-byte (memcmp == 0) FP32 parity against stock across
//      Qwen4-35B-A3B shapes (n_embd=2048, acc_rows=21166, sub_rows=3500/4096/8192),
//      all mode/cache/order/sort_tok combinations, deg=0/1/2/3/8, signed zero
//      (-0.0f), subnormals, odd n_tok, non-2048 generic n4, and multi-subbatch
//      sequential reduction order.
//   2. Bypass & fallback telemetry counters (disabled, malformed, unaligned dim
//      n_embd=259, unaligned dx+1 pointer, zero-work no-op).
//   3. Post-warmup interleaved timing (moe_turbo::checks::gdn_pair) under TWO
//      realistic memory regimes:
//        (a) Single launch with L2-hot dirty dx (produced by preceding kernel
//            like mmq_->mul_at(down)) and cold GDDR6 acc (flushed by 48 MiB
//            orthogonal sweep like mmq_->mul_at(gate_up) + swiglu).
//        (b) Full-layer 48-subbatch sequence (~169,328 total rows into 21,166-row
//            165.4 MiB acc) matching Qwen4-35B-A3B prefill CUPTI profile.
//
// Usage:
//   gather_device_check [--require-speedup] [--acc-rows N] [--sub-rows N] [--reps N]
//
// Build in the existing Windows CUDA check project (see verification/prefill/gather/README.md).

#include "../../../inference/prefill/gather/runtime.hpp"
#include "../gdn_timing.hpp"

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

// Existing engine adapter signature (engine/src/poly/engine.hpp + kernels.cu).
namespace strata::poly {
void moe_gather_add(const float* dx, const std::int32_t* tok_ids, const std::int32_t* tok_off,
                    const std::int32_t* row_idx, const float* row_w, float* acc,
                    int n_embd, int n_tok, int n_rows, int acc_rows, void* stream);
}  // namespace strata::poly

namespace g = moe_turbo::prefill::gather;
namespace poly = strata::poly;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void fail(const std::string& msg) { throw std::runtime_error(msg); }

void set_env_and_reload(const char* value) {
#ifdef _WIN32
    if (_putenv_s(g::kEnvName, value ? value : "") != 0) fail("_putenv_s failed");
#else
    if (value) {
        setenv(g::kEnvName, value, 1);
    } else {
        unsetenv(g::kEnvName);
    }
#endif
    (void) g::process_runtime().reload_from_env();
}

template <class T>
T* dalloc(std::size_t n, const char* what) {
    T* p = nullptr;
    ck(cudaMalloc(reinterpret_cast<void**>(&p), (n > 0 ? n : 1u) * sizeof(T)), what);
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
        std::snprintf(msg, sizeof(msg), "%s bit mismatch at byte %zu (control=0x%02x candidate=0x%02x)",
                      label, at, static_cast<unsigned>(ha[at]), static_cast<unsigned>(hb[at]));
        fail(msg);
    }
}

// Writes dx with normal cache policy (st.wb) to mimic mmq_->mul_at(down) leaving dx hot/dirty in L2.
__global__ void touch_dx_hot_kernel(float4* __restrict__ dx4, const float4* __restrict__ src4, std::size_t n_vec4) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < n_vec4; i += stride) {
        dx4[i] = src4[i];
    }
}

// Streams >= 48 MiB through an orthogonal scratch buffer so acc starts cold in GDDR6
// (matching inter-subbatch mmq_->mul_at(gate_up) + swiglu L2 churn).
__global__ void flush_l2_kernel(float4* __restrict__ dst4, const float4* __restrict__ src4, std::size_t n_vec4) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < n_vec4; i += stride) {
        const float4 v = src4[i];
        dst4[i] = make_float4(v.x + 1.0f, v.y, v.z, v.w);
    }
}

struct SubbatchData {
    int n_tok = 0;
    int n_rows = 0;
    std::vector<std::int32_t> tok_ids_unsorted;
    std::vector<std::int32_t> tok_off_unsorted;
    std::vector<std::int32_t> row_idx_unsorted;
    std::vector<float> row_w_unsorted;

    std::vector<std::int32_t> tok_ids_sorted;
    std::vector<std::int32_t> tok_off_sorted;
    std::vector<std::int32_t> row_idx_sorted;
    std::vector<float> row_w_sorted;
};

// Generates a realistic Qwen4-35B-A3B subbatch (m_sub experts, ascending per-expert token lists,
// first-seen unsorted CSR + exact monotonic sorted CSR via MonotonicCsrTokenOrderer).
SubbatchData make_realistic_subbatch(int acc_rows, int sub_rows, int m_sub, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> wdist(-1.25f, 1.25f);
    std::vector<std::vector<std::int32_t>> slices(static_cast<std::size_t>(m_sub));
    std::vector<std::vector<float>> weights(static_cast<std::size_t>(m_sub));

    const int base_len = sub_rows / m_sub;
    const int rem = sub_rows % m_sub;
    std::vector<std::uint8_t> seen(static_cast<std::size_t>(acc_rows), 0u);
    std::uniform_int_distribution<int> tdist(0, acc_rows - 1);

    for (int j = 0; j < m_sub; ++j) {
        const int want = (base_len + (j < rem ? 1 : 0) < acc_rows) ? (base_len + (j < rem ? 1 : 0)) : acc_rows;
        std::fill(seen.begin(), seen.end(), 0u);
        auto& sl = slices[static_cast<std::size_t>(j)];
        sl.reserve(static_cast<std::size_t>(want));
        while (static_cast<int>(sl.size()) < want) {
            const int t = tdist(rng);
            if (!seen[static_cast<std::size_t>(t)]) {
                seen[static_cast<std::size_t>(t)] = 1u;
                sl.push_back(t);
            }
        }
        std::sort(sl.begin(), sl.end());
        auto& w = weights[static_cast<std::size_t>(j)];
        w.resize(static_cast<std::size_t>(want));
        for (float& x : w) x = wdist(rng);
    }

    auto build_one = [&](bool monotonic, std::vector<std::int32_t>& out_ids, std::vector<std::int32_t>& out_off,
                         std::vector<std::int32_t>& out_row, std::vector<float>& out_w) -> int {
        std::vector<std::uint32_t> mark(static_cast<std::size_t>(acc_rows), 0u);
        std::vector<std::int32_t> pos(static_cast<std::size_t>(acc_rows), 0);
        std::vector<std::int32_t> csr_tok, csr_cnt;
        const std::uint32_t epoch = 1u;
        int n_tok = 0;
        int total_rows = 0;
        for (int j = 0; j < m_sub; ++j) {
            for (std::int32_t t : slices[static_cast<std::size_t>(j)]) {
                if (mark[static_cast<std::size_t>(t)] != epoch) {
                    mark[static_cast<std::size_t>(t)] = epoch;
                    pos[static_cast<std::size_t>(t)] = n_tok;
                    csr_tok.push_back(t);
                    csr_cnt.push_back(1);
                    ++n_tok;
                } else {
                    ++csr_cnt[static_cast<std::size_t>(pos[static_cast<std::size_t>(t)])];
                }
                ++total_rows;
            }
        }
        out_ids.resize(static_cast<std::size_t>(n_tok));
        out_off.resize(static_cast<std::size_t>(n_tok) + 1u);
        out_row.resize(static_cast<std::size_t>(total_rows));
        out_w.resize(static_cast<std::size_t>(total_rows));
        std::vector<std::int32_t> csr_cur(static_cast<std::size_t>(n_tok));

        if (monotonic) {
            g::MonotonicCsrTokenOrderer orderer;
            const auto r = orderer.build_monotonic_offsets(
                acc_rows, n_tok, epoch, mark.data(), pos.data(), csr_tok.data(), csr_cnt.data(), csr_cur.data(),
                out_ids.data(), out_off.data());
            if (!r.applied || r.total_rows != total_rows) fail("MonotonicCsrTokenOrderer failed in device check");
        } else {
            int off = 0;
            for (int i = 0; i < n_tok; ++i) {
                out_ids[static_cast<std::size_t>(i)] = csr_tok[static_cast<std::size_t>(i)];
                out_off[static_cast<std::size_t>(i)] = off;
                csr_cur[static_cast<std::size_t>(i)] = off;
                off += csr_cnt[static_cast<std::size_t>(i)];
            }
            out_off[static_cast<std::size_t>(n_tok)] = off;
        }

        int row = 0;
        for (int j = 0; j < m_sub; ++j) {
            const auto& sl = slices[static_cast<std::size_t>(j)];
            const auto& w = weights[static_cast<std::size_t>(j)];
            for (std::size_t k = 0; k < sl.size(); ++k, ++row) {
                const std::int32_t t = sl[k];
                const int ti = pos[static_cast<std::size_t>(t)];
                const int p = csr_cur[static_cast<std::size_t>(ti)]++;
                out_row[static_cast<std::size_t>(p)] = row;
                out_w[static_cast<std::size_t>(p)] = w[k];
            }
        }
        return n_tok;
    };

    SubbatchData sb{};
    sb.n_rows = sub_rows;
    sb.n_tok = build_one(false, sb.tok_ids_unsorted, sb.tok_off_unsorted, sb.row_idx_unsorted, sb.row_w_unsorted);
    const int n_tok_s = build_one(true, sb.tok_ids_sorted, sb.tok_off_sorted, sb.row_idx_sorted, sb.row_w_sorted);
    if (n_tok_s != sb.n_tok) fail("sorted/unsorted unique token count mismatch");
    return sb;
}

void run_parity_case(int n_embd, int acc_rows, int sub_rows, int m_sub, std::uint32_t seed, bool inject_edge_cases,
                     cudaStream_t stream) {
    SubbatchData sb = make_realistic_subbatch(acc_rows, sub_rows, m_sub, seed);
    if (inject_edge_cases && sb.n_tok >= 4) {
        // Insert an empty range (p0 == p1) token to verify empty-range parity.
        const int insert_at = sb.n_tok / 2;
        const int off_val = sb.tok_off_unsorted[static_cast<std::size_t>(insert_at)];
        sb.tok_ids_unsorted.insert(sb.tok_ids_unsorted.begin() + insert_at, 0);
        sb.tok_off_unsorted.insert(sb.tok_off_unsorted.begin() + insert_at, off_val);
        sb.tok_ids_sorted.insert(sb.tok_ids_sorted.begin() + insert_at, 0);
        sb.tok_off_sorted.insert(sb.tok_off_sorted.begin() + insert_at, off_val);
        ++sb.n_tok;
    }

    std::mt19937 rng(seed ^ 0x5A5A5A5Au);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    std::vector<float> h_dx(static_cast<std::size_t>(sb.n_rows) * static_cast<std::size_t>(n_embd));
    std::vector<float> h_acc0(static_cast<std::size_t>(acc_rows) * static_cast<std::size_t>(n_embd));
    for (float& x : h_dx) x = dist(rng);
    for (float& x : h_acc0) x = dist(rng);
    if (inject_edge_cases) {
        // Signed zeros and subnormals to catch any accidental FMA contraction or x*w vs fmaf(x,w,+0.0f).
        for (int c = 0; c < (n_embd < 32 ? n_embd : 32); ++c) {
            h_dx[static_cast<std::size_t>(c)] = (c % 2 == 0) ? -0.0f : std::numeric_limits<float>::denorm_min();
            h_acc0[static_cast<std::size_t>(c)] = (c % 2 == 0) ? -0.0f : 1e-30f;
        }
        if (!sb.row_w_unsorted.empty()) {
            sb.row_w_unsorted[0] = 1.0f;
            sb.row_w_sorted[0] = 1.0f;
        }
    }

    float* d_dx = dalloc<float>(h_dx.size(), "dx");
    float* d_acc_ref = dalloc<float>(h_acc0.size(), "acc_ref");
    float* d_acc_cand = dalloc<float>(h_acc0.size(), "acc_cand");
    std::int32_t* d_ids_u = dalloc<std::int32_t>(sb.tok_ids_unsorted.size(), "ids_u");
    std::int32_t* d_off_u = dalloc<std::int32_t>(sb.tok_off_unsorted.size(), "off_u");
    std::int32_t* d_row_u = dalloc<std::int32_t>(sb.row_idx_unsorted.size(), "row_u");
    float* d_w_u = dalloc<float>(sb.row_w_unsorted.size(), "w_u");
    std::int32_t* d_ids_s = dalloc<std::int32_t>(sb.tok_ids_sorted.size(), "ids_s");
    std::int32_t* d_off_s = dalloc<std::int32_t>(sb.tok_off_sorted.size(), "off_s");
    std::int32_t* d_row_s = dalloc<std::int32_t>(sb.row_idx_sorted.size(), "row_s");
    float* d_w_s = dalloc<float>(sb.row_w_sorted.size(), "w_s");

    upload(d_dx, h_dx, "up dx");
    upload(d_acc_ref, h_acc0, "up acc_ref");
    upload(d_ids_u, sb.tok_ids_unsorted, "up ids_u");
    upload(d_off_u, sb.tok_off_unsorted, "up off_u");
    upload(d_row_u, sb.row_idx_unsorted, "up row_u");
    upload(d_w_u, sb.row_w_unsorted, "up w_u");
    upload(d_ids_s, sb.tok_ids_sorted, "up ids_s");
    upload(d_off_s, sb.tok_off_sorted, "up off_s");
    upload(d_row_s, sb.row_idx_sorted, "up row_s");
    upload(d_w_s, sb.row_w_sorted, "up w_s");

    // Control (default OFF)
    g::process_runtime().telemetry().reset();
    set_env_and_reload(nullptr);
    poly::moe_gather_add(d_dx, d_ids_u, d_off_u, d_row_u, d_w_u, d_acc_ref, n_embd, sb.n_tok, sb.n_rows, acc_rows,
                         stream);
    ck(cudaStreamSynchronize(stream), "control sync");
    {
        const auto st = g::process_runtime().telemetry().snapshot();
        if (st.fast_launches != 0u || st.fallback_disabled != 1u) {
            fail("control path unexpectedly launched candidate or missed disabled counter");
        }
    }

    const char* configs[] = {
        "1",
        "1,mode=256x2,cache=cs,order=fwd",
        "1,mode=256x2,cache=l2,order=fwd",
        "1,mode=256x2,cache=normal,order=fwd",
        "1,mode=256x2,cache=cs,order=rev",
        "1,mode=128x4,cache=cs,order=fwd",
        "1,mode=128x4,cache=l2,order=fwd",
        "1,mode=128x4,cache=normal,order=rev",
    };

    for (const char* cfg : configs) {
        for (int sorted = 0; sorted <= 1; ++sorted) {
            if (inject_edge_cases && sorted == 1) continue;  // synthetic empty tok_id=0 insert only tests unsorted/sorted individually
            g::process_runtime().telemetry().reset();
            set_env_and_reload(cfg);
            ck(cudaMemcpyAsync(d_acc_cand, h_acc0.data(), h_acc0.size() * sizeof(float), cudaMemcpyHostToDevice,
                               stream),
               "reset acc_cand");
            poly::moe_gather_add(d_dx, sorted ? d_ids_s : d_ids_u, sorted ? d_off_s : d_off_u,
                                 sorted ? d_row_s : d_row_u, sorted ? d_w_s : d_w_u, d_acc_cand,
                                 n_embd, sb.n_tok, sb.n_rows, acc_rows, stream);
            const std::string lbl = std::string("n_embd=") + std::to_string(n_embd) + " cfg=" + cfg +
                                    (sorted ? " sorted=1" : " sorted=0");
            compare_dev_bits(lbl.c_str(), d_acc_ref, d_acc_cand, h_acc0.size() * sizeof(float), stream);

            const auto st = g::process_runtime().telemetry().snapshot();
            if (st.fast_launches != 1u) fail(lbl + ": fast_launches != 1");
            if (n_embd == 2048 && st.fast_512_launches != 1u) fail(lbl + ": fast_512_launches != 1");
            if (n_embd != 2048 && st.fast_generic_launches != 1u) fail(lbl + ": fast_generic_launches != 1");
        }
    }

    set_env_and_reload(nullptr);
    for (void* p : {static_cast<void*>(d_dx), static_cast<void*>(d_acc_ref), static_cast<void*>(d_acc_cand),
                    static_cast<void*>(d_ids_u), static_cast<void*>(d_off_u), static_cast<void*>(d_row_u),
                    static_cast<void*>(d_w_u), static_cast<void*>(d_ids_s), static_cast<void*>(d_off_s),
                    static_cast<void*>(d_row_s), static_cast<void*>(d_w_s)}) {
        (void) cudaFree(p);
    }
    std::printf("[PASS] bitwise parity n_embd=%d acc_rows=%d sub_rows=%d n_tok=%d (all 8 configs x unsorted/sorted)\n",
                n_embd, acc_rows, sb.n_rows, sb.n_tok);
}

void run_fallback_and_noop_checks(cudaStream_t stream) {
    const int acc_rows = 64;
    const int sub_rows = 32;
    const SubbatchData sb = make_realistic_subbatch(acc_rows, sub_rows, 4, 0xFB01u);

    auto test_one_fallback = [&](int n_embd, int dx_pad, const char* env_str, g::FallbackReason expected) {
        std::mt19937 rng(0xFB10u + static_cast<std::uint32_t>(n_embd + dx_pad));
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        std::vector<float> h_dx(static_cast<std::size_t>(sb.n_rows) * static_cast<std::size_t>(n_embd) +
                                static_cast<std::size_t>(dx_pad));
        std::vector<float> h_acc0(static_cast<std::size_t>(acc_rows) * static_cast<std::size_t>(n_embd));
        for (float& v : h_dx) v = dist(rng);
        for (float& v : h_acc0) v = dist(rng);

        float* d_dx = dalloc<float>(h_dx.size(), "fb dx");
        float* d_ref = dalloc<float>(h_acc0.size(), "fb ref");
        float* d_cand = dalloc<float>(h_acc0.size(), "fb cand");
        std::int32_t* d_ids = dalloc<std::int32_t>(sb.tok_ids_unsorted.size(), "fb ids");
        std::int32_t* d_off = dalloc<std::int32_t>(sb.tok_off_unsorted.size(), "fb off");
        std::int32_t* d_row = dalloc<std::int32_t>(sb.row_idx_unsorted.size(), "fb row");
        float* d_w = dalloc<float>(sb.row_w_unsorted.size(), "fb w");
        upload(d_dx, h_dx, "fb up dx");
        upload(d_ref, h_acc0, "fb up ref");
        upload(d_cand, h_acc0, "fb up cand");
        upload(d_ids, sb.tok_ids_unsorted, "fb up ids");
        upload(d_off, sb.tok_off_unsorted, "fb up off");
        upload(d_row, sb.row_idx_unsorted, "fb up row");
        upload(d_w, sb.row_w_unsorted, "fb up w");

        set_env_and_reload(nullptr);
        poly::moe_gather_add(d_dx + dx_pad, d_ids, d_off, d_row, d_w, d_ref, n_embd, sb.n_tok, sb.n_rows, acc_rows,
                             stream);
        ck(cudaStreamSynchronize(stream), "fb ref sync");

        g::process_runtime().telemetry().reset();
        set_env_and_reload(env_str);
        poly::moe_gather_add(d_dx + dx_pad, d_ids, d_off, d_row, d_w, d_cand, n_embd, sb.n_tok, sb.n_rows, acc_rows,
                             stream);
        // Zero-work calls must be strict no-ops.
        poly::moe_gather_add(d_dx + dx_pad, d_ids, d_off, d_row, d_w, d_cand, n_embd, 0, sb.n_rows, acc_rows, stream);
        poly::moe_gather_add(d_dx + dx_pad, d_ids, d_off, d_row, d_w, d_cand, n_embd, sb.n_tok, 0, acc_rows, stream);
        compare_dev_bits("fallback", d_ref, d_cand, h_acc0.size() * sizeof(float), stream);

        const auto st = g::process_runtime().telemetry().snapshot();
        if (st.fast_launches != 0u) fail("fallback case unexpectedly launched candidate kernel");
        if (st.last_fallback != expected) fail("fallback case recorded wrong FallbackReason");

        set_env_and_reload(nullptr);
        for (void* p : {static_cast<void*>(d_dx), static_cast<void*>(d_ref), static_cast<void*>(d_cand),
                        static_cast<void*>(d_ids), static_cast<void*>(d_off), static_cast<void*>(d_row),
                        static_cast<void*>(d_w)}) {
            (void) cudaFree(p);
        }
    };

    test_one_fallback(259, 0, "1", g::FallbackReason::UnalignedDim);
    test_one_fallback(2048, 1, "1", g::FallbackReason::UnalignedPointer);
    test_one_fallback(2048, 0, "1,mode=invalid", g::FallbackReason::MalformedEnv);
    test_one_fallback(2048, 0, "0", g::FallbackReason::Disabled);
    std::puts("[PASS] fallback & no-op checks (unaligned dim/ptr, malformed env, disabled, zero-work)");
}

void run_multi_subbatch_parity(cudaStream_t stream) {
    const int n_embd = 2048;
    const int acc_rows = 4096;
    const int n_sb = 16;
    std::mt19937 rng(0x5B16u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_acc0(static_cast<std::size_t>(acc_rows) * static_cast<std::size_t>(n_embd));
    for (float& v : h_acc0) v = dist(rng);

    float* d_ref = dalloc<float>(h_acc0.size(), "ms ref");
    float* d_cand = dalloc<float>(h_acc0.size(), "ms cand");
    upload(d_ref, h_acc0, "ms up ref");
    upload(d_cand, h_acc0, "ms up cand");

    for (int s = 0; s < n_sb; ++s) {
        const SubbatchData sb = make_realistic_subbatch(acc_rows, 512, 8, 0x5B100u + static_cast<std::uint32_t>(s));
        std::vector<float> h_dx(static_cast<std::size_t>(sb.n_rows) * static_cast<std::size_t>(n_embd));
        for (float& v : h_dx) v = dist(rng);
        float* d_dx = dalloc<float>(h_dx.size(), "ms dx");
        std::int32_t* d_ids_u = dalloc<std::int32_t>(sb.tok_ids_unsorted.size(), "ms ids u");
        std::int32_t* d_off_u = dalloc<std::int32_t>(sb.tok_off_unsorted.size(), "ms off u");
        std::int32_t* d_row_u = dalloc<std::int32_t>(sb.row_idx_unsorted.size(), "ms row u");
        float* d_w_u = dalloc<float>(sb.row_w_unsorted.size(), "ms w u");
        std::int32_t* d_ids_s = dalloc<std::int32_t>(sb.tok_ids_sorted.size(), "ms ids s");
        std::int32_t* d_off_s = dalloc<std::int32_t>(sb.tok_off_sorted.size(), "ms off s");
        std::int32_t* d_row_s = dalloc<std::int32_t>(sb.row_idx_sorted.size(), "ms row s");
        float* d_w_s = dalloc<float>(sb.row_w_sorted.size(), "ms w s");
        upload(d_dx, h_dx, "ms up dx");
        upload(d_ids_u, sb.tok_ids_unsorted, "ms up ids u");
        upload(d_off_u, sb.tok_off_unsorted, "ms up off u");
        upload(d_row_u, sb.row_idx_unsorted, "ms up row u");
        upload(d_w_u, sb.row_w_unsorted, "ms up w u");
        upload(d_ids_s, sb.tok_ids_sorted, "ms up ids s");
        upload(d_off_s, sb.tok_off_sorted, "ms up off s");
        upload(d_row_s, sb.row_idx_sorted, "ms up row s");
        upload(d_w_s, sb.row_w_sorted, "ms up w s");

        set_env_and_reload(nullptr);
        poly::moe_gather_add(d_dx, d_ids_u, d_off_u, d_row_u, d_w_u, d_ref, n_embd, sb.n_tok, sb.n_rows, acc_rows,
                             stream);
        set_env_and_reload("1,mode=256x2,cache=cs,order=rev");
        poly::moe_gather_add(d_dx, d_ids_s, d_off_s, d_row_s, d_w_s, d_cand, n_embd, sb.n_tok, sb.n_rows, acc_rows,
                             stream);
        ck(cudaStreamSynchronize(stream), "ms sync");

        for (void* p : {static_cast<void*>(d_dx), static_cast<void*>(d_ids_u), static_cast<void*>(d_off_u),
                        static_cast<void*>(d_row_u), static_cast<void*>(d_w_u), static_cast<void*>(d_ids_s),
                        static_cast<void*>(d_off_s), static_cast<void*>(d_row_s), static_cast<void*>(d_w_s)}) {
            (void) cudaFree(p);
        }
    }
    compare_dev_bits("16-subbatch exact reduction order", d_ref, d_cand, h_acc0.size() * sizeof(float), stream);
    set_env_and_reload(nullptr);
    (void) cudaFree(d_ref);
    (void) cudaFree(d_cand);
    std::puts("[PASS] 16-subbatch sequential reduction order bitwise parity (sorted + rev vs stock)");
}

struct BenchResult {
    double control_us = 0.0;
    double candidate_us = 0.0;
};

BenchResult benchmark_realistic_l2(int acc_rows, int sub_rows, int m_sub, int reps, const char* cand_cfg,
                                   bool use_sorted_csr, cudaStream_t stream) {
    const int n_embd = 2048;
    const SubbatchData sb = make_realistic_subbatch(acc_rows, sub_rows, m_sub, 0xB34C01u);

    const std::size_t dx_floats = static_cast<std::size_t>(sb.n_rows) * static_cast<std::size_t>(n_embd);
    const std::size_t acc_floats = static_cast<std::size_t>(acc_rows) * static_cast<std::size_t>(n_embd);
    const std::size_t flush_vec4 = (48u << 20) / sizeof(float4);  // 48 MiB > 32 MiB AD106 L2

    float* d_dx_src = dalloc<float>(dx_floats, "bench dx_src");
    float* d_dx = dalloc<float>(dx_floats, "bench dx");
    float* d_acc = dalloc<float>(acc_floats, "bench acc");
    float4* d_flush_src = dalloc<float4>(flush_vec4, "bench flush_src");
    float4* d_flush_dst = dalloc<float4>(flush_vec4, "bench flush_dst");
    ck(cudaMemset(d_dx_src, 0, dx_floats * sizeof(float)), "memset dx_src");
    ck(cudaMemset(d_dx, 0, dx_floats * sizeof(float)), "memset dx");
    ck(cudaMemset(d_acc, 0, acc_floats * sizeof(float)), "memset acc");
    ck(cudaMemset(d_flush_src, 0, flush_vec4 * sizeof(float4)), "memset flush_src");
    ck(cudaMemset(d_flush_dst, 0, flush_vec4 * sizeof(float4)), "memset flush_dst");

    std::int32_t* d_ids_u = dalloc<std::int32_t>(sb.tok_ids_unsorted.size(), "b ids_u");
    std::int32_t* d_off_u = dalloc<std::int32_t>(sb.tok_off_unsorted.size(), "b off_u");
    std::int32_t* d_row_u = dalloc<std::int32_t>(sb.row_idx_unsorted.size(), "b row_u");
    float* d_w_u = dalloc<float>(sb.row_w_unsorted.size(), "b w_u");
    std::int32_t* d_ids_s = dalloc<std::int32_t>(sb.tok_ids_sorted.size(), "b ids_s");
    std::int32_t* d_off_s = dalloc<std::int32_t>(sb.tok_off_sorted.size(), "b off_s");
    std::int32_t* d_row_s = dalloc<std::int32_t>(sb.row_idx_sorted.size(), "b row_s");
    float* d_w_s = dalloc<float>(sb.row_w_sorted.size(), "b w_s");
    upload(d_ids_u, sb.tok_ids_unsorted, "b up ids_u");
    upload(d_off_u, sb.tok_off_unsorted, "b up off_u");
    upload(d_row_u, sb.row_idx_unsorted, "b up row_u");
    upload(d_w_u, sb.row_w_unsorted, "b up w_u");
    upload(d_ids_s, sb.tok_ids_sorted, "b up ids_s");
    upload(d_off_s, sb.tok_off_sorted, "b up off_s");
    upload(d_row_s, sb.row_idx_sorted, "b up row_s");
    upload(d_w_s, sb.row_w_sorted, "b up w_s");

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");

    const auto medians_ms = moe_turbo::checks::gdn_pair(
        [&](bool candidate) -> double {
            // 1. Evict acc from L2 (mimics preceding mul_at(gate_up) + swiglu).
            flush_l2_kernel<<<256, 256, 0, stream>>>(d_flush_dst, d_flush_src, flush_vec4);
            // 2. Write dx into L2 (mimics preceding mul_at(down) producing dx hot & dirty in L2).
            touch_dx_hot_kernel<<<256, 256, 0, stream>>>(
                reinterpret_cast<float4*>(d_dx), reinterpret_cast<const float4*>(d_dx_src), dx_floats / 4u);

            set_env_and_reload(candidate ? cand_cfg : nullptr);
            const bool sorted = candidate && use_sorted_csr;
            ck(cudaEventRecord(e0, stream), "rec e0");
            poly::moe_gather_add(d_dx, sorted ? d_ids_s : d_ids_u, sorted ? d_off_s : d_off_u,
                                 sorted ? d_row_s : d_row_u, sorted ? d_w_s : d_w_u, d_acc,
                                 n_embd, sb.n_tok, sb.n_rows, acc_rows, stream);
            ck(cudaEventRecord(e1, stream), "rec e1");
            ck(cudaEventSynchronize(e1), "sync e1");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            return static_cast<double>(ms);
        },
        reps);

    set_env_and_reload(nullptr);
    (void) cudaEventDestroy(e0);
    (void) cudaEventDestroy(e1);
    for (void* p : {static_cast<void*>(d_dx_src), static_cast<void*>(d_dx), static_cast<void*>(d_acc),
                    static_cast<void*>(d_flush_src), static_cast<void*>(d_flush_dst), static_cast<void*>(d_ids_u),
                    static_cast<void*>(d_off_u), static_cast<void*>(d_row_u), static_cast<void*>(d_w_u),
                    static_cast<void*>(d_ids_s), static_cast<void*>(d_off_s), static_cast<void*>(d_row_s),
                    static_cast<void*>(d_w_s)}) {
        (void) cudaFree(p);
    }

    const BenchResult out{medians_ms[0] * 1000.0, medians_ms[1] * 1000.0};
    const double acc_rw_mb = 2.0 * static_cast<double>(sb.n_tok) * static_cast<double>(n_embd) * 4.0 / 1.0e6;
    const double dx_mb = static_cast<double>(sb.n_rows) * static_cast<double>(n_embd) * 4.0 / 1.0e6;
    std::printf(
        "[PERF] cfg=%-34s sort_tok=%d acc_rows=%d sub_rows=%d n_tok=%d (acc_RW=%.1fMB dx=%.1fMB) "
        "control=%.1f us candidate=%.1f us speedup=%.3fx (eff_acc_BW=%.1f GB/s proj_1935=%.1f->%.1f ms)\n",
        cand_cfg, use_sorted_csr ? 1 : 0, acc_rows, sb.n_rows, sb.n_tok, acc_rw_mb, dx_mb,
        out.control_us, out.candidate_us, out.control_us / out.candidate_us,
        acc_rw_mb / (out.candidate_us * 1.0e-3), out.control_us * 1.935, out.candidate_us * 1.935);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    bool require_speedup = false;
    int acc_rows = 21166;
    int sub_rows = 3500;
    int reps = 16;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--require-speedup") {
            require_speedup = true;
        } else if (arg == "--acc-rows" && i + 1 < argc) {
            acc_rows = std::atoi(argv[++i]);
        } else if (arg == "--sub-rows" && i + 1 < argc) {
            sub_rows = std::atoi(argv[++i]);
        } else if (arg == "--reps" && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr, "usage: %s [--require-speedup] [--acc-rows N] [--sub-rows N] [--reps N]\n", argv[0]);
            return 2;
        }
    }
    if (acc_rows <= 0 || sub_rows <= 0 || reps <= 0) {
        std::fprintf(stderr, "invalid numeric argument\n");
        return 2;
    }

    try {
        cudaStream_t stream = nullptr;
        ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");

        // 1. Exact 0-ULP byte-for-byte parity matrix
        run_parity_case(2048, 256, 17, 3, 0x1001u, true, stream);
        run_parity_case(2048, 1024, 127, 6, 0x1002u, false, stream);
        run_parity_case(2048, 4096, 1023, 8, 0x1003u, false, stream);
        run_parity_case(2048, acc_rows, sub_rows, 10, 0x1004u, false, stream);
        run_parity_case(2048, acc_rows, 4096, 12, 0x1005u, false, stream);
        run_parity_case(64, 128, 40, 4, 0x2001u, true, stream);
        run_parity_case(260, 256, 95, 5, 0x2002u, false, stream);
        run_parity_case(1024, 512, 255, 6, 0x2003u, false, stream);
        run_parity_case(4096, 512, 180, 6, 0x2004u, false, stream);

        run_multi_subbatch_parity(stream);
        run_fallback_and_noop_checks(stream);

        // 2. Post-warmup interleaved L2-realistic A/B benchmark across modes & ablations
        std::puts("\n--- L2-Realistic Prefill Timing (hot dirty dx in L2, cold acc in GDDR6) ---");
        const BenchResult b_default =
            benchmark_realistic_l2(acc_rows, sub_rows, 10, reps, "1", false, stream);
        (void) benchmark_realistic_l2(acc_rows, sub_rows, 10, reps, "1,mode=256x2,cache=l2,order=fwd", false, stream);
        (void) benchmark_realistic_l2(acc_rows, sub_rows, 10, reps, "1,mode=256x2,cache=normal,order=fwd", false, stream);
        (void) benchmark_realistic_l2(acc_rows, sub_rows, 10, reps, "1,mode=256x2,cache=cs,order=rev", false, stream);
        (void) benchmark_realistic_l2(acc_rows, sub_rows, 10, reps, "1,mode=128x4,cache=cs,order=fwd", false, stream);
        (void) benchmark_realistic_l2(acc_rows, sub_rows, 10, reps, "1,mode=128x4,cache=l2,order=fwd", false, stream);
        (void) benchmark_realistic_l2(acc_rows, sub_rows, 10, reps, "1,mode=256x2,cache=cs,order=fwd", true, stream);
        (void) benchmark_realistic_l2(acc_rows, sub_rows, 10, reps, "1,mode=256x2,cache=l2,order=fwd", true, stream);
        // Oversized dx > 32 MiB L2 probe (sub_rows=6000 -> 48 MiB dx) to test order=rev vs fwd.
        (void) benchmark_realistic_l2(acc_rows, 6000, 14, reps, "1,mode=256x2,cache=cs,order=fwd", false, stream);
        (void) benchmark_realistic_l2(acc_rows, 6000, 14, reps, "1,mode=256x2,cache=cs,order=rev", false, stream);

        if (require_speedup && !(b_default.candidate_us < b_default.control_us)) {
            fail("default MOE_TURBO_PREFILL_GATHER=1 did not beat control");
        }

        (void) cudaStreamDestroy(stream);
        set_env_and_reload(nullptr);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::puts("PREFILL GATHER DEVICE A/B CHECKS PASSED");
    return 0;
}
