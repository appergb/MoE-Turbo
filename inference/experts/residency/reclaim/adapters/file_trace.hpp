#pragma once

#include "../domain/ports.hpp"

#include <cstdio>

namespace moe_turbo::residency::reclaim {

class FileTraceSink final : public TraceSink {
public:
    explicit FileTraceSink(std::FILE* out = stderr) noexcept : out_(out) {}

    void write_line(const std::string& line) noexcept override {
        if (out_ == nullptr) return;
        std::fwrite(line.data(), 1, line.size(), out_);
        if (line.empty() || line.back() != '\n') std::fputc('\n', out_);
        std::fflush(out_);
    }

private:
    std::FILE* out_ = nullptr;
};

}  // namespace moe_turbo::residency::reclaim
