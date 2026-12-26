#pragma once

#include <cstddef>

namespace moe_turbo::prefill::aggregate {

// Fixed placement cannot trade a resident expert for another prefill page.
// The physical pool and resizable caches have their own reclamation logic.
constexpr bool decline_frozen_loan(bool frozen, bool pooled, std::size_t available,
                                    std::size_t additional, std::size_t margin) noexcept {
    if (!frozen || pooled || additional == 0) return false;
    return additional > available || margin > available - additional;
}

} // namespace moe_turbo::prefill::aggregate
