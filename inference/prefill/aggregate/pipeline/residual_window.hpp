#pragma once

#include <cstddef>
#include <cstdlib>

namespace moe_turbo::prefill::aggregate {

inline bool residual_spill_requested() noexcept {
    static const bool active = [] {
        const auto* v = std::getenv("MOE_TURBO_RESIDUAL_SPILL");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return active;
}

// This policy changes storage only. The logical window, pack descriptors,
// expert staging capacity and the reduction boundaries all stay unchanged.
constexpr bool spill_allowed(bool fixed_cache, bool pooled, int windows, int packs,
                             int rows, int capacity, std::size_t row_bytes,
                             std::size_t available, std::size_t host_floor) noexcept {
    if (!fixed_cache || pooled || windows != 1 || packs < 3 || rows <= 0 || rows > capacity ||
        row_bytes == 0 || available <= host_floor) {
        return false;
    }
    return static_cast<std::size_t>(rows) <= (available - host_floor) / row_bytes;
}

// The first two slots belong to the model workspace. A slot in the reduced
// layout doubles as scratch, so the number of spilled packs is evicted + 1.
constexpr int compact_slots(int packs, std::size_t bytes_per_pack,
                            std::size_t shortfall) noexcept {
    if (packs < 3 || !bytes_per_pack || !shortfall) return 0;
    const auto evicted = 1 + (shortfall - 1) / bytes_per_pack;
    if (evicted > static_cast<std::size_t>(packs - 2)) return 0;
    return packs - static_cast<int>(evicted);
}

class ResidualWindow {
public:
    // Slots before the scratch slot stay resident. The caller orders both
    // copies on the same stream as the producer and consumer of the residual.
    void use_slots(int slots) noexcept { scratch_ = slots - 1; }
    int slots() const noexcept { return scratch_ + 1; }
    bool active() const noexcept { return scratch_ >= 1; }

    template<class Store, class Fetch>
    int visit(int pack, bool first_write, Store store, Fetch fetch) {
        if (!active() || pack < scratch_) return pack;
        if (current_ == pack) return scratch_;
        if (current_ >= 0) {
            const auto bytes = store(current_, scratch_);
            written_ += bytes;
        }
        if (!first_write) {
            const auto bytes = fetch(pack, scratch_);
            restored_ += bytes;
        }
        current_ = pack;
        return scratch_;
    }

    std::size_t written() const noexcept { return written_; }
    std::size_t restored() const noexcept { return restored_; }

private:
    int scratch_ = -1;
    int current_ = -1;
    std::size_t written_ = 0;
    std::size_t restored_ = 0;
};

}  // namespace moe_turbo::prefill::aggregate
