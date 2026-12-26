#pragma once

#include "domain/ports.hpp"

#include <string>

namespace moe_turbo::real_weights {

// Concrete zero-dependency JSON manifest reader implementing IManifestSource.
// Enforces structural schema, contiguous row ordering required by cpu_experts(),
// duplicate-free experts per row, exact multiplicity accounting, and SHA-256 digesting.
class JsonManifestReader final : public IManifestSource {
public:
    Manifest load(const std::string& path, const ModelContract& expected) const override;
    static Manifest parse_json_bytes(const std::string& raw_bytes, const ModelContract& expected);
};

}  // namespace moe_turbo::real_weights
