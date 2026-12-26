#include "inference/kv/spill/archive.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace {
using namespace moe_turbo::kv;
using Bytes = std::vector<std::uint8_t>;

struct Chunk {
    BlockLayout layout;
    std::array<Bytes, 4> planes;

    Chunk(Precision kind, std::uint32_t seed) : layout(kind) {
        for (int plane = 0; plane < layout.planes; ++plane) {
            auto& data = planes[plane];
            data.resize(layout.plane_bytes[plane] * Archive::blocks);
            for (auto& b : data) {
                seed = seed * 1664525u + 1013904223u;
                b = static_cast<std::uint8_t>(seed >> 24);
            }
        }
    }

    Planes view() {
        return {planes[0].data(), planes[1].data(), planes[2].data(), planes[3].data()};
    }

    void verify(const std::uint8_t* data, int block) const {
        for (int plane = 0; plane < layout.planes; ++plane) {
            const auto bytes = static_cast<std::size_t>(layout.plane_bytes[plane]);
            if (std::memcmp(planes[plane].data() + bytes * block, data, bytes))
                throw std::runtime_error("cold anticipation delivered stale or reordered bytes");
            data += bytes;
        }
    }
};

void run(Precision kind, int gap) {
    auto cfg = anticipation::AnticipationConfig::default_enabled(4, 2);
    cfg.max_gap_blocks = gap;
    cfg.max_exact_hints = 256;
    cfg.temporal_interlayer = gap != 0;
    cfg.max_speculative_hints = gap ? 48 : 0;
    const auto path = std::filesystem::path("archive-anticipation-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin");
    Archive archive(path, 2, 2, 77, 16, 2, kind, cfg);
    if (!archive.anticipation_active() || archive.anticipation_hint_cap() != 256)
        throw std::runtime_error("archive did not use the requested scheduler");
    Chunk first(kind, 17), replacement(kind, 42);
    const auto stride = static_cast<std::size_t>(first.layout.block_bytes);
    archive.seal(0, 0, first.view());
    archive.seal(1, 0, replacement.view());
    std::vector<int32_t> ahead;
    for (int i = 0; i < 128; ++i) {
        ahead.push_back(3*i);
        ahead.push_back(3*i+1);
    }
    const std::array<int32_t, 4> initial = {900, 903, 904, 905};
    Bytes staging((ahead.size() + 8) * stride, 77);
    archive.gather_anticipated(0, initial.data(), static_cast<int>(initial.size()),
                               staging.data(), {0, ahead.data(), 256, 12}, -1);
    for (std::size_t i = 0; i < initial.size(); ++i) first.verify(staging.data() + i*stride, initial[i]);
    auto stats = archive.stats();
    if (!stats.hints || (!gap && stats.hints > 12))
        throw std::runtime_error("caller hint budget was ignored");

    archive.anticipate_exact(0, ahead.data(), static_cast<int>(ahead.size()));
    std::reverse(ahead.begin(), ahead.end());
    ahead.push_back(ahead.front());
    ahead.push_back(708);
    ahead.push_back(708);
    ahead.push_back(Archive::blocks);
    std::fill(staging.begin(), staging.end(), 77);
    archive.gather_anticipated(0, ahead.data(), static_cast<int>(ahead.size()), staging.data(), {}, 1);
    for (std::size_t i = 0; i+1 < ahead.size(); ++i) first.verify(staging.data() + stride*i, ahead[i]);
    if (staging[stride*(ahead.size()-1)] != 77)
        throw std::runtime_error("unsealed row should be read from the host mirror");
    stats = archive.stats();
    if (stats.hints <= 32 || !stats.used || stats.ready > stats.used || stats.used > stats.hints ||
        stats.requested != initial.size() + ahead.size()-1 || stats.used + stats.reused > stats.requested)
        throw std::runtime_error("cold demand or predictor accounting inconsistent");

    if (stats.shared < 1 || stats.shared > 2 ||
        stats.reads + stats.joined + stats.shared !=
            stats.requested - stats.reused - stats.used + stats.hints ||
        stats.bytes_read < (stats.reads + stats.joined) * stride)
        throw std::runtime_error("shared destinations inflated the physical block count");

    // Whole-layer reads share the file handle with speculative reads. A barrier
    // must retire all pending requests before the first whole-layer completion.
    archive.anticipate_exact(1, ahead.data(), 160);
    Bytes prefix(first.layout.chunk_bytes);
    archive.read_prefix(0, 1, prefix.data(), prefix.size());
    for (int b = 0; b < Archive::blocks; ++b) first.verify(prefix.data() + b*stride, b);
    archive.published_warm(0, 0);
    archive.seal(0, 0, replacement.view());
    archive.on_vram_epoch_bump();
    archive.gather(0, ahead.data(), 120, staging.data());
    for (int i = 0; i < 120; ++i) replacement.verify(staging.data() + stride*i, ahead[i]);
    archive.anticipate_exact(1, ahead.data(), 128);
    archive.reset();
    archive.seal(0, 0, first.view());
    archive.gather(0, ahead.data(), 120, staging.data());
    for (int i = 0; i < 120; ++i) first.verify(staging.data() + stride*i, ahead[i]);
    try {
        archive.gather(0, nullptr, -1, nullptr);
        throw std::runtime_error("invalid request was accepted");
    } catch (const std::invalid_argument&) {}
    archive.log_anticipation_stats();
}
}  // namespace

int main() try {
    for (auto format : {Precision::fp16, Precision::q8})
        for (int gap : {0, 2}) run(format, gap);
    std::puts("KV archive anticipation integration passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
