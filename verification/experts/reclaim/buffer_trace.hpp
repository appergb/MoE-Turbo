#pragma once

#include "inference/experts/residency/reclaim/domain/ports.hpp"

namespace moe_turbo::residency::reclaim {

class BufferTraceSink final : public TraceSink {
public:
    void write_line(const std::string& line) noexcept override {
        try {
            buf_ += line;
            if (line.empty() || line.back() != '\n') buf_.push_back('\n');
        } catch (...) {
        }
    }

    const std::string& str() const noexcept { return buf_; }
    void clear() noexcept { buf_.clear(); }

private:
    std::string buf_;
};

}  // namespace moe_turbo::residency::reclaim
