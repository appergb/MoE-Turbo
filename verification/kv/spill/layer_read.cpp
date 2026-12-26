#include "inference/kv/spill/prefill.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using namespace moe_turbo::kv;

void check(bool result, const char* message) {
    if (!result) throw std::runtime_error(message);
}

struct Mapping {
    std::unique_ptr<uint8_t[]> memory;
    static inline int permitted = 0;
    bool allocate(size_t bytes) {
        if (permitted == 0) return false;
        --permitted;
        memory.reset(new uint8_t[bytes]);
        return true;
    }
    uint8_t* host() { return memory.get(); }
    const uint8_t* device() { return host(); }
    void release() { memory.reset(); }
};

void run(Precision precision) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::current_path() / ("kv-window-" + std::to_string(stamp) + ".bin");
    Archive file(path, 3, 3, 71, 8, 1, precision);
    const auto& layout = file.layout();
    const auto bytes = 2 * static_cast<size_t>(layout.chunk_bytes);
    std::array<std::vector<uint8_t>, 4> planes;
    Planes input{};
    for (int p = 0; p < layout.planes; ++p) {
        planes[p].resize(Archive::blocks * layout.plane_bytes[p]);
        input[p] = planes[p].data();
    }
    auto seal = [&](int layer, int c, int generation) {
        for (int p = 0; p < layout.planes; ++p) {
            for (size_t i = 0; i < planes[p].size(); ++i)
                planes[p][i] = static_cast<uint8_t>(generation + layer * 47 + c * 11 + p + i + (i >> 10));
        }
        file.seal(layer, c, input);
    };
    for (int layer = 0; layer < 3; ++layer) for (int c = 0; c < 2; ++c) seal(layer, c, 0);
    auto verify = [&](moe::kv::StagedRows slice, int layer, int generation = 0) {
        check(slice.packed && !slice.blocks && slice.prefix_blocks == 4096, "missing mapped view");
        for (int i = 0; i < slice.prefix_blocks; ++i) {
            const int block = (i * 971 + 7) % 4096;
            const int b = block % Archive::blocks;
            const int c = block / Archive::blocks;
            check(slice.position(i, block) == block, "GPU miss order changed the lookup");
            const auto* found = slice.packed + static_cast<size_t>(block) * layout.block_bytes;
            for (int p = 0; p < layout.planes; ++p) {
                for (int offset : {0, 13, layout.plane_bytes[p] - 1}) {
                    const int pos = b * layout.plane_bytes[p] + offset;
                    const int expected = (c == 0 ? generation : 0) + layer * 47 + c * 11 + p + pos + (pos >> 10);
                    check(found[offset] == static_cast<uint8_t>(expected), "wrong layer, plane, chunk or generation");
                }
                found += layout.plane_bytes[p];
            }
        }
        check(slice.position(0, 4096) < 0 && slice.position(3, -1) < 0, "unsealed block accessible");
    };
    int fences = 0;
    auto fence = [&] { ++fences; };
    LayerReader<Mapping> reader(2 * bytes);
    Mapping::permitted = 2;
    check(!reader.read(file, 0, 1, 2, 1, fence).packed, "decode triggered bulk IO");
    const auto a = reader.read(file, 0, 1, 2, 1024, fence);
    verify(a, 0);
    check(reader.read(file, 0, 1, 2, 1024, fence).packed == a.packed, "substep re-read the layer");
    const auto b = reader.read(file, 1, 2, 2, 1024, fence);
    check(a.packed != b.packed && fences == 1, "in-flight GPU memory was overwritten");
    verify(b, 1);
    const auto c = reader.read(file, 0, 2, 2, 1024, fence);
    verify(c, 0);
    reader.invalidate();
    const auto& stats = reader.stats();
    check(stats.requests == 3 && stats.issued == 3 && stats.ready + stats.joined == 1 &&
          stats.wasted == 2 && stats.peak == 2 * bytes, "incorrect early-hit accounting");
    check(file.stats().layer_bytes == 5 * bytes && file.stats().layer_reads == 10 &&
          file.stats().layer_pipelined == 5,
          "scan byte accounting differs from actual reads");
    file.published_warm(0, 0);
    bool gap_failed = false;
    try { (void) reader.read(file, 0, -1, 2, 1024, fence); }
    catch (const std::logic_error&) { gap_failed = true; }
    check(gap_failed, "partial sealed layout was published");
    seal(0, 0, 99);
    verify(reader.read(file, 0, -1, 2, 1024, fence), 0, 99);
    reader.release(fence);

    Mapping::permitted = 1;
    LayerReader<Mapping> single(bytes);
    verify(single.read(file, 1, 2, 2, 1024, fence), 1);
    verify(single.read(file, 2, 1, 2, 1024, fence), 2);
    check(!single.stats().issued && single.stats().peak == bytes, "single buffer mode");
    const auto shorter = single.read(file, 2, -1, 1, 1024, fence);
    check(shorter.packed && shorter.prefix_blocks == Archive::blocks &&
          shorter.position(0, Archive::blocks) == -1,
          "shrinking a sealed prefix discarded a usable mapping or exposed its stale tail");
    verify(single.read(file, 2, -1, 2, 1024, fence), 2);
    check(single.stats().requests == 4 && !single.stats().fallback,
          "a view size change must refresh the current layer without repinning");
    int next = 2;
    check(!single.small_view(&file, 2, 2, next).packed && next == 2,
          "retention was not explicitly enabled");
    single.release(fence);

    Mapping::permitted = 2;
    static_assert(layer_capacity(2304, 1152, 1168, 0) == 1728);
    static_assert(layer_capacity(2304, 1152, 1168, 1536) == 1536);
    static_assert(layer_capacity(2304, 1536, 1552, 1536) >= 1552);
    LayerReader<Mapping> retained(2 * bytes, bytes);
    verify(retained.read(file, 0, 1, 2, 1024, fence), 0, 99);
    check(!retained.small_view(&file, 0, 2, next).packed, "pending layer became a decode view");
    const auto last = retained.read(file, 1, -1, 2, 1024, fence);
    verify(last, 1);
    retained.invalidate(); // ordinary demand on the next step ends prefill substeps
    const auto before_decode = file.stats();
    const int before_fences = fences;
    next = 1;
    check(!retained.small_view(&file, 0, 2, next).packed && next == -1,
          "a different layer was used or a redundant cross-layer hint was allowed");
    check(!retained.small_view(nullptr, 1, 2, next).packed &&
          !retained.small_view(&file, 1, 1, next).packed,
          "a partial or noncontiguous prefix was published");
    const auto again = retained.small_view(&file, 1, 2, next);
    check(again.packed == last.packed && fences == before_fences &&
          file.stats().layer_reads == before_decode.layer_reads &&
          file.stats().reads == before_decode.reads, "retention copied, fenced or reread a layer");
    verify(again, 1);
    check(retained.stats().reused_views == 1 && retained.stats().prefix_peak == bytes &&
          retained.stats().mapped_peak == 2 * bytes, "retention accounting");
    file.published_warm(1, 0);
    seal(1, 0, 55);
    check(!retained.small_view(&file, 1, 2, next).packed, "same-size reseal exposed stale bytes");
    verify(retained.read(file, 1, -1, 2, 1024, fence), 1, 55);
    file.published_warm(1, 0);
    seal(1, 0, 77);
    verify(retained.read(file, 1, -1, 2, 1024, fence), 1, 77);
    bool failed = false;
    try {
        (void) retained.read(file, 2, -1, 2, 1024, [] { throw std::runtime_error("fence"); });
    } catch (const std::runtime_error&) {
        failed = true;
    }
    check(failed && !retained.small_view(&file, 1, 2, next).packed, "failed fence left a view");
    verify(retained.read(file, 2, -1, 2, 1024, fence), 2);
    retained.release(fence);
    check(!retained.small_view(&file, 2, 2, next).packed, "released pointer exposed");
    LayerReader<Mapping> denied(bytes);
    check(!denied.read(file, 0, 1, 2, 1024, fence).packed && denied.stats().fallback == 1,
          "pinning pressure did not fall back");
    LayerReader<Mapping> tight(bytes - 1);
    check(!tight.read(file, 0, 1, 2, 1024, fence).packed && !tight.stats().requests,
          "budget overrun");
    std::vector<uint8_t> raw(layout.block_bytes * 2);
    const int32_t ids[] = {4000, 2};
    file.gather(0, ids, 2, raw.data());
    moe::kv::StagedRows demand{raw.data(), ids};
    check(demand.position(1, 2) == 1 && demand.position(0, 2) < 0 &&
          demand.packed[layout.block_bytes] == 99 + 2 * layout.plane_bytes[0] / 1024,
          "demand repair did not preserve the original order or generation");
    seal(0, 2, 47);
    std::vector<uint8_t> wide(3u * layout.chunk_bytes);
    const auto before = file.stats().layer_pipelined;
    file.read_prefix(0, 3, wide.data(), wide.size());
    check(file.stats().layer_pipelined == before + 2, "third chunk did not recycle the first buffer");
    const int32_t order[] = {6143, 4096, 100, 2049, 4095, 0};
    raw.resize(6 * layout.block_bytes);
    file.gather(0, order, 6, raw.data());
    for (int i = 0; i < 6; ++i) {
        check(!std::memcmp(raw.data() + i * layout.block_bytes,
                           wide.data() + order[i] * layout.block_bytes, layout.block_bytes),
              "pipelined layer bytes differ from verified demand reads");
    }

    // A small-batch demand still goes through the host miss list. The mapped
    // pages may hold overflow only after the pending scan and GPU both finish.
    Mapping::permitted = 2;
    LayerReader<Mapping> pages(2 * bytes);
    (void) pages.read(file, 0, 1, 2, 1024, fence);
    failed = false;
    try {
        pages.begin_decode(&file, 1, [] { throw std::runtime_error("fence"); });
    } catch (const std::runtime_error&) {
        failed = true;
    }
    check(failed && !pages.overflow() && pages.stats().wasted == 1, "borrowed an unfenced layer");
    pages.begin_decode(&file, 1, fence);
    auto* overflow = pages.overflow();
    check(overflow && overflow->stats().peak == 2 * bytes, "missing existing layer capacity");
    const auto initial = fences;
    pages.begin_decode(&file, 8, fence);
    check(initial == fences && overflow->stats().leases == 1, "per-call fence or invalidation");

    std::array<int32_t, 512> selected{};
    for (int i = 0; i < 512; ++i) selected[i] = (i * 971 + 21) % Archive::blocks;
    raw.resize(selected.size() * layout.block_bytes);
    file.gather(0, selected.data(), 512, raw.data(), {}, overflow);
    const auto reference = raw;
    const auto disk = file.stats().bytes_read;
    std::fill(raw.begin(), raw.end(), 0);
    file.gather(0, selected.data(), 512, raw.data(), {}, overflow);
    check(raw == reference && file.stats().bytes_read == disk && overflow->stats().hits > 0,
          "second pass changed order, bytes or reread verified overflow rows");
    const auto prior = overflow->stats().suppressed;
    file.predict(0, selected.data(), 512, 16, overflow);
    check(overflow->stats().suppressed > prior && file.stats().bytes_read == disk,
          "queued a redundant hint for an overflow row");

    int pos = 0;
    while (pos < 512 && !overflow->find(selected[pos], false)) ++pos;
    check(pos != 512, "no overflow row to check");
    auto* damaged = const_cast<uint8_t*>(overflow->find(selected[pos], false));
    damaged[0] ^= 1;
    const auto verified = overflow->stats().hits;
    failed = false;
    try {
        file.gather(0, &selected[pos], 1, raw.data(), {}, overflow);
    } catch (const std::runtime_error&) {
        failed = true;
    }
    check(failed && overflow->stats().hits == verified, "served or credited a damaged overflow row");
    file.published_warm(0, 0);
    seal(0, 0, 61);
    file.gather(0, &selected[pos], 1, raw.data(), {}, overflow);
    check(file.stats().bytes_read > disk && overflow->stats().hits == verified,
          "stale revision bypassed disk");
    pages.begin_decode(&file, 8, fence);
    check(overflow->stats().leases == 2 && !overflow->find(selected[pos], false), "stale tags survived");
    verify(pages.read(file, 0, -1, 2, 1024, fence), 0, 61);
    check(!pages.overflow() && !overflow->active(), "lease survived prefill");
    pages.begin_decode(&file, 128, fence);
    check(!pages.overflow(), "large batch borrowed a layer");
    pages.begin_decode(&file, 1, fence);
    pages.release(fence);
    check(!pages.overflow() && !overflow->active(), "released storage remained accessible");
    denied.begin_decode(&file, 8, fence);
    check(!denied.overflow(), "pin failure borrowed missing storage");
}
} // namespace

int main() {
    run(Precision::q8);
    run(Precision::fp16);
    std::puts("FP16 and Q8 layer reads, misprediction repair, publication and bounded fallback passed");
}
