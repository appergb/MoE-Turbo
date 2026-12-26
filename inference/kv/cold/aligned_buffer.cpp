#include "inference/kv/cold/aligned_buffer.hpp"

#include "inference/kv/cold/page_layout.hpp"

#include <new>
#include <stdexcept>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cstdlib>
#endif

namespace moe_turbo::kv {

AlignedBuffer::AlignedBuffer(std::size_t bytes) {
    if (bytes == 0 || !is_page_multiple(static_cast<std::uint64_t>(bytes)))
        throw std::invalid_argument("AlignedBuffer: size must be a nonzero multiple of 4096 bytes");
#if defined(_WIN32)
    // VirtualAlloc returns 64 KiB-aligned memory and zero-filled pages.
    void* p = ::VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!p) throw std::bad_alloc();
    data_ = static_cast<std::uint8_t*>(p);
#else
    void* p = nullptr;
    if (::posix_memalign(&p, kPageBytes, bytes) != 0 || !p) throw std::bad_alloc();
    data_ = static_cast<std::uint8_t*>(p);
#endif
    size_ = bytes;
}

AlignedBuffer::~AlignedBuffer() { reset(); }

void AlignedBuffer::reset() noexcept {
#if defined(_WIN32)
    if (data_) ::VirtualFree(data_, 0, MEM_RELEASE);
#else
    std::free(data_);
#endif
    data_ = nullptr;
    size_ = 0;
}

AlignedBuffer::AlignedBuffer(AlignedBuffer&& other) noexcept
    : data_(other.data_), size_(other.size_) {
    other.data_ = nullptr;
    other.size_ = 0;
}

AlignedBuffer& AlignedBuffer::operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = other.data_;
        size_ = other.size_;
        other.data_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

}  // namespace moe_turbo::kv
