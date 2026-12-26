#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace moe_turbo::kv {

class MappedLayer {
public:
    MappedLayer() = default;
    MappedLayer(const MappedLayer&) = delete;
    MappedLayer& operator=(const MappedLayer&) = delete;
    ~MappedLayer() { release(); }

    bool allocate(std::size_t bytes) {
        if (host_ || !bytes) throw std::logic_error("Invalid KV layer allocation");
        auto rc = cudaHostAlloc(reinterpret_cast<void**>(&host_), bytes,
                                cudaHostAllocMapped | cudaHostAllocPortable);
        if (rc == cudaSuccess)
            rc = cudaHostGetDevicePointer(reinterpret_cast<void**>(&device_), host_, 0);
        if (rc == cudaSuccess) return true;
        release();
        if (rc != cudaErrorMemoryAllocation) throw std::runtime_error(cudaGetErrorString(rc));
        (void) cudaGetLastError();
        return false;
    }

    void release() noexcept {
        if (host_) (void) cudaFreeHost(host_);
        host_ = device_ = nullptr;
    }

    std::uint8_t* host() const noexcept { return host_; }
    const std::uint8_t* device() const noexcept { return device_; }

private:
    std::uint8_t* host_ = nullptr;
    std::uint8_t* device_ = nullptr;
};

} // namespace moe_turbo::kv
