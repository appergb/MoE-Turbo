#pragma once

#include <cstdint>
#include <functional>

namespace moe::kv {

struct StagedRows {
    const uint8_t* packed = nullptr;
    const int32_t* blocks = nullptr;
    int prefix_blocks = 0;

#if defined(__CUDACC__)
    __host__ __device__
#endif
    int position(int miss, int block) const noexcept {
        if (!packed || block < 0 || miss < 0) return -1;
        if (prefix_blocks > 0) return block < prefix_blocks ? block : -1;
        return blocks && blocks[miss] == block ? miss : -1;
    }
};

struct MissResolver {
    using Read = StagedRows (*)(void*, int, int, const int32_t*, const int32_t*, int, const int32_t*, void*,
                                const std::function<void()>*);
    Read read = nullptr;
    void* state = nullptr;
    int layer = -1;
    int next = -1;
    int next_rows = 0;
    int hint_cap = 32;
    bool wide_hints = false;
    StagedRows prefix{};
    const std::function<void()>* projection = nullptr;

    // Synchronous, non-owning, single substep. If no host misses can be
    // resolved here, submit immediately so the consumer still sees Q/K/V.
    void attach_projection(const std::function<void()>* work) {
        if (!work) return;
        if (read) projection = work;
        else (*work)();
    }
};

}  // namespace moe::kv
