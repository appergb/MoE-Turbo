#include "fixture.hpp"
#include "prefill_q8_gemm.hpp"

#include <array>
#include <cmath>
#include <cstring>

namespace {
using namespace moe::check;
namespace q8 = strata::poly::prefill_q8;

struct Matrix {
    static constexpr int margin = 32;
    int rows;
    Device<uint8_t> weights;
    Device<float> result;
    Device<float> reference;
    Matrix(int k, int m, int cols, std::mt19937& rng)
        : rows(m), weights(q8::q8_planes_bytes(m,k)),
          result(m * cols + 2 * margin), reference(m * cols) {
        const size_t codes = static_cast<size_t>(k) * m;
        std::vector<uint8_t> bytes(weights.capacity);
        for (size_t i = 0; i < codes; ++i) bytes[i] = static_cast<uint8_t>(rng());
        for (size_t i = codes; i < weights.capacity; i += 2) {
            const uint16_t scale = 0x1800 + (rng() % 6144);
            std::memcpy(bytes.data()+i, &scale, 2);
        }
        weights.put(bytes.data(), bytes.size());
    }

    q8::DecodeMat mat(bool baseline, int col, float scale) {
        return {weights.ptr, baseline ? reference.ptr + rows * col : result.ptr + margin, rows, scale};
    }

    void compare(int cols) {
        const int n = cols * rows;
        const auto oracle = reference.get(n);
        const auto actual = result.get(result.capacity);
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(oracle[i]) || std::memcmp(&oracle[i], &actual[i+margin], sizeof(float))) {
                std::fprintf(stderr, "mmvq rows=%d cols=%d index=%d got=%g expected=%g\n", rows, cols, i,
                             actual[i+margin], oracle[i]);
                throw std::runtime_error("Q8 column mismatch");
            }
        }
        const auto* raw = reinterpret_cast<const uint8_t*>(actual.data());
        for (size_t i = 0; i < actual.size() * sizeof(float); ++i) {
            if ((i < margin * sizeof(float) || i >= (n + margin) * sizeof(float)) && raw[i] != 0x5a)
                throw std::runtime_error("Q8 output overrun");
        }
    }
};

void run(int k, int m0, int m1, int m2) {
    constexpr int columns = 16;
    std::mt19937 rng(36218+k);
    Stream stream;
    Inputs x(k, columns, rng, stream);
    Matrix a(k,m0,columns,rng), b(k,m1,columns,rng), c(k,m2,columns,rng);
    q8::warm_mmvq();
    auto launch = [&](int start, int n, bool baseline) {
        const q8::DecodeMat mats[] = {a.mat(baseline, start, 1.f), b.mat(baseline, start, 0.87f),
                                      c.mat(baseline, start, -0.711f)};
        q8::mmvq_multi(mats, 3, x.quantized.ptr + start*x.stride, k, n, stream.value);
    };
    for (int i = 0; i < columns; ++i) launch(i,1,true);
    stream.sync();
    cudaEvent_t start{}, stop{};
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int n : {1,2,3,4,5,6,7,8,9,15,16}) {
        for (auto* item : {&a,&b,&c}) {
            auto& dst = item->result;
            check(cudaMemsetAsync(dst.ptr, 0x5a, dst.capacity * sizeof(float), stream.value));
        }
        launch(0,n,false);
        stream.sync();
        for (auto* item : {&a,&b,&c}) item->compare(n);
        constexpr int repeats = 64;
        std::array<float,5> elapsed{};
        for (float& ms : elapsed) {
            check(cudaEventRecord(start,stream.value));
            for (int rep = 0; rep < repeats; ++rep) launch(0,n,false);
            check(cudaEventRecord(stop,stream.value));
            check(cudaEventSynchronize(stop));
            check(cudaEventElapsedTime(&ms,start,stop));
        }
        std::sort(elapsed.begin(),elapsed.end());
        std::printf("mmvq k=%d rows=%d columns=%d checks=%d median_us=%.3f\n",
                    k,m0+m1+m2,n,(m0+m1+m2)*n,elapsed[2]*1000/repeats);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
}
}

int main() try {
    run(512,129,303,257);
    run(2048,6144,2048,512);
    run(4096,2048,2048,2048);
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
