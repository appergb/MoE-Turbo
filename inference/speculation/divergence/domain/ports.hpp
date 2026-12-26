#pragma once

#include <optional>
#include <string>

namespace moe_turbo::speculation::divergence {

class IConfigSource {
public:
    virtual ~IConfigSource() = default;
    virtual std::optional<std::string> get(const char* name) const = 0;
};

class IRoundSink {
public:
    virtual ~IRoundSink() = default;
    virtual bool write_line(const std::string& line) = 0;
};

}  // namespace moe_turbo::speculation::divergence
