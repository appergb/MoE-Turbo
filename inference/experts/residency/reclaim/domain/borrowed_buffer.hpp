#pragma once

#include <cstddef>

namespace moe_turbo::residency::reclaim {

// A prompt buffer may grow into a separately owned allocation. Only the exact
// published view is borrowed. Rebinding must never discard an owned replacement.
class BorrowedBuffer {
public:
    template<class T>
    void bind(T*& ptr, std::size_t& capacity, void* base, std::size_t offset, std::size_t bytes) noexcept {
        if (ptr && ptr != view_) {
            view_ = nullptr;
            return;
        }
        view_ = base && bytes ? static_cast<unsigned char*>(base) + offset : nullptr;
        ptr = static_cast<T*>(view_);
        capacity = view_ ? bytes : 0;
    }

    bool contains(const void* ptr) const noexcept { return ptr && ptr == view_; }

private:
    void* view_ = nullptr;
};

}  // namespace moe_turbo::residency::reclaim
