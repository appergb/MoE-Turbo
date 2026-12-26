#pragma once

#include "../domain/ports.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace moe_turbo::speculation::vocabulary {

/// Concrete O(1) ITokenClassifier backed by a resolved per-token class vector.
/// Out-of-range or uninitialized lookups always fail closed to TokenClass::Unknown.
class TableTokenClassifier final : public ITokenClassifier {
public:
    TableTokenClassifier() = default;

    explicit TableTokenClassifier(std::vector<std::uint8_t> table) noexcept
        : table_(std::move(table)) {}

    void reset(std::vector<std::uint8_t> table) noexcept {
        table_ = std::move(table);
    }

    void clear() noexcept { table_.clear(); }

    TokenClass classify(std::int32_t token_id) const noexcept override {
        if (token_id < 0 || static_cast<std::size_t>(token_id) >= table_.size()) {
            return TokenClass::Unknown;
        }
        const std::uint8_t raw = table_[static_cast<std::size_t>(token_id)];
        if (raw > static_cast<std::uint8_t>(TokenClass::Unknown)) {
            return TokenClass::Unknown;
        }
        return static_cast<TokenClass>(raw);
    }

    std::int32_t vocab_size() const noexcept override {
        return static_cast<std::int32_t>(table_.size());
    }

    const std::uint8_t* raw_table() const noexcept override {
        return table_.empty() ? nullptr : table_.data();
    }

    bool valid() const noexcept override { return !table_.empty(); }

private:
    std::vector<std::uint8_t> table_;
};

}  // namespace moe_turbo::speculation::vocabulary
