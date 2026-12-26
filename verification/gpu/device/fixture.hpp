#pragma once

#include <cuda_runtime_api.h>
#include "strata/kernels/native_mmvq.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace moe::check {

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    void sync() const { check(cudaStreamSynchronize(value)); }
};

template<class T>
struct Device {
    T* ptr = nullptr;
    const size_t capacity;

    explicit Device(size_t n) : capacity(n) {
        check(cudaMalloc(reinterpret_cast<void**>(&ptr), sizeof(T) * n));
    }
    ~Device() { cudaFree(ptr); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const T* data, size_t n) const {
        if (n > capacity) throw std::out_of_range("device input");
        check(cudaMemcpy(ptr, data, n * sizeof(T), cudaMemcpyHostToDevice));
        // Pageable transfers can return after host staging. A nonblocking
        // capture stream has no implicit dependency on the default stream.
        check(cudaStreamSynchronize(nullptr));
    }
    std::vector<T> get(size_t n) const {
        if (n > capacity) throw std::out_of_range("device output");
        std::vector<T> v(n);
        check(cudaMemcpy(v.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

inline auto random_values(size_t n, std::mt19937& engine) {
    std::vector<float> out(n);
    std::uniform_real_distribution<float> sample(-1.f, 1.f);
    for (float& x : out) x = sample(engine);
    return out;
}

struct Inputs {
    const size_t stride;
    Device<float> values;
    Device<uint8_t> quantized;
    Inputs(int k, int cols, std::mt19937& rng, const Stream& stream)
        : stride(strata::kernels::native_q8_1_bytes(k, 1)), values(k * cols), quantized(stride * cols) {
        auto x = random_values(values.capacity, rng);
        values.put(x.data(), x.size());
        for (int c = 0; c < cols; c += 8) {
            strata::kernels::native_quantize_q8_1(values.ptr + c*k, quantized.ptr + c*stride,
                                                  k, std::min(8, cols - c), stream.value);
        }
        stream.sync();
    }
};

} // namespace moe::check
