#include "../../gpu/device/fixture.hpp"
#include "hk_chunked_mirror.hpp"
#include "qwen4_kernels.hpp"
#include "moe_turbo_kv_launch.hpp"

#include <set>

namespace {
using namespace moe::check;
using namespace strata::poly;
constexpr int ways = 32;
constexpr int sets = 8;
constexpr int cap = 8192;
constexpr int rows = 5;
constexpr int32_t guard = -77351;
using I32 = int32_t;

// Exercise the same entry point used by attn_run_stream, including the 256-thread
// wave boundary. Check membership, not the order of simultaneous arrivals.
void run() {
    Stream stream;
    Device<I32> ids(rows * cap), counts(rows), result(1028);
    Device<uint64_t> ent(sets * ways);
    Device<uint32_t> epoch(1);
    Device<uint8_t*> chunks(4);
    const uint32_t ep = 17;
    epoch.put(&ep, 1);
    std::vector<uint64_t> table(sets * ways);
    table[hk_shared_set(1, ep, sets) * ways + ways - 1] = hk_pack_shared_tag(ep, 1);
    table[hk_shared_set(2, ep, sets) * ways] = hk_pack_shared_tag(ep - 1, 2);
    ent.put(table.data(), table.size());
    std::vector<uint8_t*> host{nullptr, reinterpret_cast<uint8_t*>(ids.ptr), nullptr, nullptr};
    chunks.put(host.data(), host.size());
    Q4HkSharedLayer layer{};
    layer.n_planes = 1;
    layer.ent = ent.ptr;
    layer.plane[0].host_chunks = chunks.ptr;
    std::vector<I32> input(rows * cap, -1);
    std::vector<I32> live(rows);
    auto add = [&](int row, int block) {
        for (int j = 0; j < 4; ++j) input[row * cap + live[row]++] = block * 4 + j;
    };
    for (int b : {1, 2, 3, 2, 2048, 4096, 6144, -1}) add(0, b);
    for (int b = 0; b < 503; ++b) add(1, 32 + (b % 90));
    for (int b = 0; b < 2048; ++b) add(2, 200 + (b % 1300));
    for (int b = 0; b < 1600; ++b) add(3, 4096);
    ids.put(input.data(), input.size());
    counts.put(live.data(), live.size());
    const std::vector<I32> stamp(result.capacity, guard);
    for (int round = 0; round < 8; ++round) {
        for (int active : {1, 2, rows}) {
            for (int budget : {1, 3, 32, 93, 255, 256, 257, 768, 1024, 1025}) {
                result.put(stamp.data(), stamp.size());
                moe_hk_probe_cold_hints(ids.ptr, counts.ptr, cap, active, 6144LL * 4, ways * sets,
                                        epoch.ptr, layer, budget, result.ptr + 1, stream.value);
                stream.sync();
                const auto out = result.get(result.capacity);
                const int num = std::min({active == 1 ? 3 : active == 2 ? 93 : 1393, budget, 1024});
                if (out.front() != guard || out[1] != num ||
                    !std::all_of(out.begin() + 2 + num, out.end(), [](I32 v) { return v == guard; }))
                    throw std::runtime_error("pre-probe hint count or scratch guard mismatch");
                std::set<I32> written;
                for (int i = 0; i < num; ++i) {
                    const auto b = out[2 + i];
                    const bool expected = i < 3 ? b == 2 || b == 3 || b == 4096 :
                                          i < 93 ? b >= 32 && b < 122 : b >= 200 && b < 1500;
                    if (!expected || !written.insert(b).second)
                        throw std::runtime_error("wrong block identity, wave order or duplicate");
                }
            }
        }
    }
    if (ids.get(ids.capacity) != input || counts.get(rows) != live || ent.get(ent.capacity) != table ||
        epoch.get(1)[0] != ep || chunks.get(chunks.capacity) != host)
        throw std::runtime_error("pre-probe mutated native selection or cache");
}
}  // namespace

int main() try {
    run();
    std::puts("Cold hints: 240 CUDA probes passed, native selection and directory unchanged");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Cold hints: %s\n", e.what());
    return 1;
}
