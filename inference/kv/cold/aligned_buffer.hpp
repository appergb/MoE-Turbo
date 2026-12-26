#pragma once

#include <cstddef>
#include <cstdint>

namespace moe_turbo::kv {

// Owns a page-aligned byte buffer whose size is a nonzero multiple of
// kPageBytes (4096). Move-only: ownership can be handed to a ColdFile request
// and comes back in its terminal completion. A buffer must not be touched,
// reused or freed while a request owns it; cancellation does not return it
// early (the terminal completion does).
class AlignedBuffer {
public:
    AlignedBuffer() noexcept = default;

    // Throws std::invalid_argument for zero or non-4096-multiple sizes,
    // std::bad_alloc when the OS allocation fails.
    explicit AlignedBuffer(std::size_t bytes);

    ~AlignedBuffer();

    AlignedBuffer(AlignedBuffer&& other) noexcept;
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept;
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    std::uint8_t* data() noexcept { return data_; }
    const std::uint8_t* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    explicit operator bool() const noexcept { return data_ != nullptr; }

    void reset() noexcept;

private:
    std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
};

}  // namespace moe_turbo::kv
