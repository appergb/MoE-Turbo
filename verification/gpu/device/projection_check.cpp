#include "fixture.hpp"
#include "prefill_q8_gemm.hpp"
#include "moe_turbo_q8_projection_policy.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <memory>

namespace {
using namespace moe::check;
namespace q8 = strata::poly::prefill_q8;

struct Matrix {
    static constexpr int margin = 32;
    int rows;
    float scale;
    Device<uint8_t> weights;
    Device<float> result;
    Device<float> reference;

    Matrix(int k, int m, int cols, float out_scale, std::mt19937& rng)
        : rows(m),
          scale(out_scale),
          weights(q8::q8_planes_bytes(m, k)),
          result(static_cast<size_t>(m) * cols + 2 * margin),
          reference(static_cast<size_t>(m) * cols) {
        const size_t codes = static_cast<size_t>(k) * m;
        std::vector<uint8_t> bytes(weights.capacity);
        for (size_t i = 0; i < codes; ++i) bytes[i] = static_cast<uint8_t>(rng());
        for (size_t i = codes; i < weights.capacity; i += 2) {
            const uint16_t s = static_cast<uint16_t>(0x1800u + (rng() % 6144u));
            std::memcpy(bytes.data() + i, &s, sizeof(s));
        }
        weights.put(bytes.data(), bytes.size());
    }

    q8::DecodeMat mat(bool baseline, int col) const {
        return {weights.ptr,
                baseline ? reference.ptr + static_cast<size_t>(rows) * col : result.ptr + margin,
                rows, scale};
    }

    void poison(const Stream& stream) const {
        check(cudaMemsetAsync(result.ptr, 0x5a, result.capacity * sizeof(float), stream.value));
    }

    void compare(const char* tag, int k, int cols) const {
        const size_t n = static_cast<size_t>(cols) * rows;
        const auto oracle = reference.get(n);
        const auto actual = result.get(result.capacity);
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(oracle[i]) ||
                std::memcmp(&oracle[i], &actual[i + margin], sizeof(float)) != 0) {
                std::fprintf(stderr, "%s k=%d rows=%d cols=%d index=%zu got=%g expected=%g\n",
                             tag, k, rows, cols, i, actual[i + margin], oracle[i]);
                throw std::runtime_error("Q8 projection mismatch");
            }
        }
        const auto* raw = reinterpret_cast<const uint8_t*>(actual.data());
        for (size_t i = 0; i < actual.size() * sizeof(float); ++i) {
            if ((i < margin * sizeof(float) || i >= (n + margin) * sizeof(float)) && raw[i] != 0x5a) {
                throw std::runtime_error("Q8 projection output overrun");
            }
        }
    }
};

void run_case(const char* label, int k, std::initializer_list<int> row_list,
              std::initializer_list<float> scale_list, std::initializer_list<int> col_list,
              bool check_graph, bool bench) {
    constexpr int max_cols = 8;
    std::vector<int> rows(row_list);
    std::vector<float> scales(scale_list);
    if (rows.empty() || rows.size() > static_cast<size_t>(q8::kMaxDecodeMats) || rows.size() != scales.size()) {
        throw std::invalid_argument("bad projection test case");
    }

    int total_rows = 0;
    for (int m : rows) total_rows += m;
    std::mt19937 rng(static_cast<unsigned>(73129 + k + total_rows));
    Stream stream;
    Inputs x(k, max_cols, rng, stream);

    std::vector<std::unique_ptr<Matrix>> mats;
    mats.reserve(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        mats.push_back(std::make_unique<Matrix>(k, rows[i], max_cols, scales[i], rng));
    }

    q8::warm_mmvq();
    auto launch = [&](int start, int n, bool baseline) {
        q8::DecodeMat dm[q8::kMaxDecodeMats]{};
        for (size_t i = 0; i < mats.size(); ++i) dm[i] = mats[i]->mat(baseline, start);
        q8::mmvq_multi(dm, static_cast<int>(mats.size()),
                       x.quantized.ptr + static_cast<size_t>(start) * x.stride,
                       k, n, stream.value);
    };

    for (int c = 0; c < max_cols; ++c) launch(c, 1, true);
    stream.sync();

    cudaEvent_t ev_start{}, ev_stop{};
    if (bench) {
        check(cudaEventCreate(&ev_start));
        check(cudaEventCreate(&ev_stop));
    }

    const double weight_bytes = static_cast<double>(total_rows) * static_cast<double>(k >> 5) * 34.0;
    for (int n : col_list) {
        for (const auto& item : mats) item->poison(stream);
        launch(0, n, false);
        stream.sync();
        for (const auto& item : mats) item->compare(label, k, n);

        if (check_graph) {
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
            launch(0, n, false);
            check(cudaStreamEndCapture(stream.value, &graph));
            check(cudaGraphInstantiate(&exec, graph, 0));

            for (const auto& item : mats) item->poison(stream);
            check(cudaGraphLaunch(exec, stream.value));
            stream.sync();
            for (const auto& item : mats) item->compare("graph", k, n);

            if (bench) {
                constexpr int repeats = 64;
                std::array<float, 5> elapsed{};
                for (float& ms : elapsed) {
                    check(cudaEventRecord(ev_start, stream.value));
                    for (int rep = 0; rep < repeats; ++rep) {
                        check(cudaGraphLaunch(exec, stream.value));
                    }
                    check(cudaEventRecord(ev_stop, stream.value));
                    check(cudaEventSynchronize(ev_stop));
                    check(cudaEventElapsedTime(&ms, ev_start, ev_stop));
                }
                std::sort(elapsed.begin(), elapsed.end());
                const double med_us = static_cast<double>(elapsed[2]) * 1000.0 / repeats;
                const double gbs = (weight_bytes / (med_us * 1e-6)) / 1e9;
                std::printf("proj %-10s k=%4d rows=%5d mats=%zu cols=%d graph_median_us=%7.3f bw_gbs=%6.2f\n",
                            label, k, total_rows, mats.size(), n, med_us, gbs);
            }

            check(cudaGraphExecDestroy(exec));
            check(cudaGraphDestroy(graph));
        }
    }

    if (bench) {
        check(cudaEventDestroy(ev_start));
        check(cudaEventDestroy(ev_stop));
    }
}

}  // namespace

int main() try {
    // Non-multiple tails, minimum K=256 (steps=2), 5-matrix fused, non-unit/negative/zero scales.
    run_case("tail_k256", 256, {1, 7, 15, 16, 17}, {1.f, 0.87f, -0.711f, 0.0f, 1.375f},
             {1, 2, 3, 4, 5, 6, 7, 8}, true, false);
    run_case("tail_k512", 512, {31, 32, 33, 129, 257}, {1.f, -0.5f, 0.25f, 1.f, -1.125f},
             {4, 5, 6, 7, 8}, true, false);

    // Qwen4-35B-A3B production projection shapes (benchmarked via CUDA Graph replay).
    run_case("sh_down", 512, {2048}, {1.f}, {4, 5, 6, 7, 8}, true, true);
    run_case("gdn_in", 2048, {12288, 64}, {1.f, 1.f}, {4, 5, 6, 7, 8}, true, true);
    run_case("qsa_in", 2048, {8192, 512, 512, 512, 128}, {1.f, 1.f, 1.f, 1.f, 1.f},
             {4, 5, 6, 7, 8}, true, true);
    run_case("attn_wo", 4096, {2048}, {1.f}, {4, 5, 6, 7, 8}, true, true);
    if (moe_turbo::projection::enabled() !=
        moe_turbo::projection::launched.load(std::memory_order_relaxed))
        throw std::runtime_error("Projection dispatch did not match the requested kernel");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
