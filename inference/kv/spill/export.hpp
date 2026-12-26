#pragma once

#include "inference/kv/spill/archive.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace moe_turbo::kv {

// Snapshot order is K then V, each immediately followed by its scale
// plane for Q8. A checkpoint must not re-pin the entire spilled prefix.
template<class WarmPlane>
size_t export_rows(Archive& archive, int layer, int64_t first, int64_t n, uint8_t* out, WarmPlane warm) {
    if (first < 0 || n < 0 || n > 1048576 || first > 1048576 - n || (n && !out))
        throw std::out_of_range("Invalid KV snapshot bounds");
    const auto& layout = archive.layout();
    const size_t codes = static_cast<size_t>(n) * (layout.plane_bytes[0] / 4);
    const size_t scales = static_cast<size_t>(n) * (layout.plane_bytes[2] / 4);
    if (!n) return 0;
    Planes targets{out, out + codes + scales, out + codes, out + 2 * codes + scales};
    if (layout.precision == Precision::fp16) targets = {out, out + codes, nullptr, nullptr};
    for (int64_t row = first; row < first + n;) {
        const int chunk = static_cast<int>(row / Archive::rows);
        const int offset = static_cast<int>(row % Archive::rows);
        const int take = static_cast<int>(std::min<int64_t>(first + n - row, Archive::rows - offset));
        if (archive.contains(layer, chunk)) {
            archive.read_rows(layer, chunk, offset, take, targets);
        } else {
            for (int p = 0; p < layout.planes; ++p) {
                const auto* plane = warm(p, chunk);
                if (!plane) throw std::logic_error("Missing KV checkpoint plane");
                const int stride = layout.plane_bytes[p] / 4;
                std::memcpy(targets[p], plane + offset * stride, take * stride);
            }
        }
        for (int p = 0; p < layout.planes; ++p) targets[p] += take * (layout.plane_bytes[p] / 4);
        row += take;
    }
    return 2 * (codes + scales);
}

}  // namespace moe_turbo::kv
