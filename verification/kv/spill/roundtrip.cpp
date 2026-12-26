#include "inference/kv/spill/archive.hpp"
#include "inference/kv/spill/export.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <vector>

using moe_turbo::kv::Archive;
using moe_turbo::kv::Planes;
using moe_turbo::kv::Precision;
constexpr moe_turbo::kv::BlockLayout q8{Precision::q8};
constexpr moe_turbo::kv::BlockLayout fp16{Precision::fp16};

struct Chunk {
    std::array<std::vector<uint8_t>, 4> planes;

    explicit Chunk(uint32_t seed) {
        std::mt19937 rng(seed);
        for (int p = 0; p < 4; ++p) {
            planes[p].resize(Archive::blocks * q8.plane_bytes[p]);
            for (auto& byte : planes[p]) byte = static_cast<uint8_t>(rng());
        }
    }

    Planes view() {
        return {planes[0].data(), planes[1].data(), planes[2].data(), planes[3].data()};
    }

    void check(const uint8_t* bytes, int block) const {
        for (int p = 0; p < 4; ++p) {
            const size_t length = q8.plane_bytes[p];
            if (std::memcmp(bytes, planes[p].data() + block * length, length))
                throw std::runtime_error("Unpacked bytes differ");
            bytes += length;
        }
    }
};

int main() {
    const auto path = std::filesystem::path("kv-roundtrip-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin");
    {
        Archive store(path, 2, 3, 77);
        Chunk first(17), second(49);
        store.seal(0, 0, first.view());
        store.seal(1, 0, second.view());
        if (store.contains(0, 1) || !store.contains(1, 0)) return 1;
        std::vector<int32_t> ids;
        for (int i = 0; i < Archive::blocks; ++i) ids.push_back((i * 971 + 7) % Archive::blocks);
        ids.push_back(Archive::blocks);
        std::vector<uint8_t> staging(ids.size() * q8.block_bytes, 103);
        store.predict(0, ids.data(), static_cast<int>(ids.size()), 16);
        store.gather(0, ids.data(), static_cast<int>(ids.size()), staging.data());
        for (int i = 0; i < Archive::blocks; ++i)
            first.check(staging.data() + i * q8.block_bytes, ids[i]);
        if (staging.back() != 103 || store.stats().used != 16) return 2;
        store.predict(1, ids.data(), 12, 12);
        store.gather(1, ids.data() + 6, 30, staging.data());
        for (int i = 0; i < 30; ++i)
            second.check(staging.data() + i * q8.block_bytes, ids[6 + i]);
        if (store.stats().used != 22) return 3;
        store.predict(1, ids.data() + 47, 30, 30);
        Chunk restore(33);
        store.restore(1, 0, restore.view());
        if (store.contains(1, 0) || restore.planes != second.planes) return 4;
        store.seal(1, 0, first.view());
        store.gather(1, ids.data(), 50, staging.data());
        for (int i = 0; i < 50; ++i)
            first.check(staging.data() + i * q8.block_bytes, ids[i]);
        store.predict(0, ids.data(), 20, 20);
        store.reset();
        if (store.contains(0, 0) || store.contains(1, 0)) return 5;
        store.seal(0, 0, second.view());
        store.gather(0, ids.data(), 20, staging.data());
        for (int i = 0; i < 20; ++i)
            second.check(staging.data() + i * q8.block_bytes, ids[i]);
        const auto summary = store.stats();
        if (summary.ready > summary.used || summary.used > summary.hints) return 7;
        std::printf("direct=%d writes=%llu restored=%llu demand=%llu hints=%llu used=%llu\n",
            static_cast<int>(store.direct()), static_cast<unsigned long long>(summary.written),
            static_cast<unsigned long long>(summary.restored), static_cast<unsigned long long>(summary.requested),
            static_cast<unsigned long long>(summary.hints), static_cast<unsigned long long>(summary.used));
    }
    for (const int span : {2, 8, 16, 32}) {
        Archive store(path, 2, 3, 94, span);
        Chunk first(71), second(73), output(0);
        std::vector<int> layers{0,1};
        auto source = [&](int layer){ return layer ? second.view() : first.view(); };
        try {
            store.evict(layers,0,source,[]{throw std::runtime_error("injected upload error");});
            return 8;
        } catch (const std::runtime_error&) {}
        if (store.contains(0,0) || store.contains(1,0)) return 9;
        store.evict(layers,0,source,[]{});
        std::vector<int32_t> ids;
        for (int i = 0; i < Archive::blocks; ++i) ids.push_back((i * 971 + 7) % Archive::blocks);
        std::vector<uint8_t> gathered(ids.size() * q8.block_bytes);
        store.gather(1, ids.data(), static_cast<int>(ids.size()), gathered.data());
        for (int i = 0; i < Archive::blocks; ++i)
            second.check(gathered.data() + i * q8.block_bytes, ids[i]);
        if (store.stats().reads != Archive::blocks / span ||
            store.stats().joined != Archive::blocks - store.stats().reads) return 10;
        if (span >= 16 && store.stats().bytes_read != q8.chunk_bytes) return 11;
        store.predict(0, ids.data(), 32, 32);
        store.gather(0, ids.data(), static_cast<int>(ids.size()), gathered.data());
        for (int i = 0; i < Archive::blocks; ++i)
            first.check(gathered.data() + i * q8.block_bytes, ids[i]);
        store.read_chunk(1, 0, output.view());
        if (!store.contains(1, 0) || output.planes != second.planes) return 12;
        store.published_warm(1,0);
        if (store.contains(1, 0)) return 13;
    }
    {
        // One physical extent, independently consumed in a shuffled order.
        Archive store(path, 2, 2, 105, 32, 1);
        Chunk first(48), second(93), output(4);
        store.seal(0, 0, first.view());
        store.seal(1, 0, second.view());
        std::array<int32_t, 34> ids{3, 3};
        for (int i = 0; i < 32; ++i) ids[i + 2] = (i * 7) % 32;
        std::vector<uint8_t> staging(64 * q8.block_bytes);
        store.predict(0, ids.data(), 34, 32);
        if (store.stats().hints != 32 || store.stats().hint_reads != 1 ||
            store.stats().bytes_read != 34 * 4096) return 14;
        store.gather(0, ids.data()+2, 9, staging.data());
        for (int i = 0; i < 9; ++i) first.check(staging.data() + i * q8.block_bytes, ids[i+2]);
        store.gather(1, ids.data()+2, 9, staging.data());
        for (int i = 0; i < 9; ++i) second.check(staging.data() + i * q8.block_bytes, ids[i+2]);
        const auto reads = store.stats().reads;
        store.gather(0, ids.data()+2, 32, staging.data());
        for (int i = 0; i < 32; ++i) first.check(staging.data() + i * q8.block_bytes, ids[i+2]);
        if (store.stats().reads != reads || store.stats().used != 32 ||
            store.stats().reused != 9 || store.stats().ready < 23) return 15;
        store.predict(0, ids.data(), 34, 32);
        if (store.stats().hints != 32) return 16;
        store.restore(0, 0, output.view());
        store.seal(0, 0, second.view());
        store.gather(0, ids.data()+2, 32, staging.data());
        for (int i = 0; i < 32; ++i) second.check(staging.data() + i * q8.block_bytes, ids[i+2]);
        if (store.stats().reads != reads + 1) return 17;
        store.reset();
        store.seal(0, 0, first.view());
        store.gather(0, ids.data()+2, 32, staging.data());
        for (int i = 0; i < 32; ++i) first.check(staging.data() + i * q8.block_bytes, ids[i+2]);
    }
    {
        Archive store(path, 1, 3, 111, 16, 4);
        Chunk c0(11), c1(12), c2(13);
        const std::array<Planes,3> input{c0.view(), c1.view(), c2.view()};
        store.seal(0,0,input[0]);
        store.seal(0,1,input[1]);
        auto warm = [&](int plane, int chunk) {
            if (chunk != 2) throw std::logic_error("Tried to pin sealed rows");
            return input[2][plane];
        };
        for (int first : {0, 1, 2, 3, 8187, 8191, 8192, 16381, 16384}) {
            for (int n : {1, 3, 4, 7, 127, 8192}) {
                const size_t bytes = static_cast<size_t>(n) * q8.block_bytes / 4;
                std::vector<uint8_t> out(bytes + 2, 51);
                auto written = moe_turbo::kv::export_rows(store, 0, first, n, out.data()+1, warm);
                if (written != bytes || out.front()!=51 || out.back()!=51) return 23;
                const uint8_t* at = out.data()+1;
                for (int plane : {0,2,1,3}) {
                    const int stride = q8.plane_bytes[plane] / 4;
                    for (int i = first; i < first + n; ++i) {
                        const auto* src = input[i / Archive::rows][plane] + (i % Archive::rows) * stride;
                        if (std::memcmp(at,src,stride)) return 24;
                        at += stride;
                    }
                }
            }
        }
        if (store.stats().restored || !store.contains(0,0) || !store.contains(0,1)) return 25;
    }
    {
        static_assert(fp16.block_bytes == 8192 && fp16.chunk_bytes == (16 << 20));
        static_assert(q8.block_bytes == 4352 && q8.chunk_bytes == 17 * (1 << 19));
        Archive store(path, 2, 3, 202, 32, 8, Precision::fp16);
        const int size = fp16.plane_bytes[0] * Archive::blocks;
        std::vector<uint8_t> k(size), v(size), other(size);
        std::mt19937 rng(783);
        for (int i = 0; i < size; ++i) {
            k[i] = static_cast<uint8_t>(rng());
            v[i] = static_cast<uint8_t>(rng());
        }
        try {
            store.seal(0,0,{k.data(),nullptr,nullptr,nullptr});
            return 26;
        } catch (const std::invalid_argument&) {}
        store.seal(0,0,{k.data(),v.data(),nullptr,nullptr});
        store.seal(0,1,{v.data(),k.data(),nullptr,nullptr});
        int32_t hints[32]{};
        for (int i = 0; i < 32; ++i) hints[i] = 2032 + i;
        store.predict(0, hints, 32, 32);
        std::vector<uint8_t> result(32 * fp16.block_bytes, 0);
        store.gather(0,hints,32,result.data());
        if (store.stats().hint_reads != 1 || store.stats().used != 32 ||
            store.stats().bytes_read != result.size()) return 27;
        for (int i = 0; i < 32; ++i) {
            const auto* data = result.data() + fp16.block_bytes * i;
            const int offset = hints[i] % Archive::blocks * fp16.plane_bytes[0];
            if (std::memcmp(data, (i < 16 ? k : v).data() + offset, 4096)) return 28;
            if (std::memcmp(data+4096, (i < 16 ? v : k).data() + offset, 4096)) return 29;
        }
        const int bytes = 13 * 1024;
        if (moe_turbo::kv::export_rows(store,0,8187,13, result.data(),
                [](int,int) -> uint8_t* { throw std::logic_error("Unexpected warm row"); }) != 2 * bytes)
            return 30;
        if (std::memcmp(result.data(),k.data()+size-5120,5120) ||
            std::memcmp(result.data()+5120,v.data(),8192) ||
            std::memcmp(result.data()+bytes,v.data()+size-5120,5120) ||
            std::memcmp(result.data()+bytes+5120,k.data(),8192)) return 31;
        store.restore(0,0,{other.data(), k.data(), nullptr, nullptr});
        if (other == v || k != v || store.contains(0,0)) return 32;
        store.restore(0,1,{k.data(), v.data(), nullptr, nullptr});
        if (v != other) return 33;
    }
    {
        Archive store(path, 2, 1, 98, 1);
        Chunk a(123), b(456);
        store.seal(0, 0, a.view());
        store.seal(1, 0, b.view());
        // Fill the entire outstanding I/O queue. Lookahead cannot take a
        // demand slot, double-read the current block, or change scatter order.
        std::array<int32_t, 137> ids{};
        for (int i = 0; i < 137; ++i) ids[i] = i * 3;
        std::array<int32_t, 32> next{};
        for (int i = 0; i < 32; ++i) next[i] = 301 + 3*i;
        next[0] = ids[86];
        next[1] = next[2];
        std::vector<uint8_t> out(ids.size() * q8.block_bytes);
        store.gather(0, ids.data(), 137, out.data(), {0, next.data(), 32, 32});
        for (int i = 0; i < 137; ++i) a.check(out.data()+i*q8.block_bytes, ids[i]);
        auto stats = store.stats();
        if (stats.hints != 30 || stats.overlapped != 30 || stats.used || stats.reads != 167) return 34;
        store.gather(0, next.data()+2, 30, out.data(), {1, next.data()+2, 30, 30});
        for (int i = 0; i < 30; ++i) a.check(out.data()+i*q8.block_bytes, next[i+2]);
        store.gather(1, next.data()+2, 30, out.data());
        for (int i = 0; i < 30; ++i) b.check(out.data()+i*q8.block_bytes, next[i+2]);
        stats = store.stats();
        if (stats.used != 60 || stats.hints != 60 || stats.ready > stats.used || stats.reads != 197) {
            std::fprintf(stderr, "Alternating layers: used=%llu hints=%llu ready=%llu reads=%llu\n",
                static_cast<unsigned long long>(stats.used), static_cast<unsigned long long>(stats.hints),
                static_cast<unsigned long long>(stats.ready), static_cast<unsigned long long>(stats.reads));
            return 35;
        }
    }
    {
        Archive store(path, 2, 1, 102, 1);
        Chunk layers[] = {Chunk(139), Chunk(337)};
        for (int layer = 0; layer < 2; ++layer) store.seal(layer, 0, layers[layer].view());
        std::array<int32_t, 32> batch{};
        for (int i = 0; i < 32; ++i) batch[i] = i * 23;
        std::vector<uint8_t> out(batch.size() * q8.block_bytes);
        // Start a full wave, then immediately join every read as real demand.
        // The next wave must fit even if none of this one has completed yet.
        store.predict(0, batch.data(), 32, 32);
        constexpr int repeats = 80;
        for (int round = 0; round < repeats; ++round) {
            const int layer = round & 1;
            const bool more = round + 1 < repeats;
            store.gather(layer, batch.data(), 32, out.data(),
                         {1 - layer, batch.data(), 32, more ? 32 : 0});
            for (int i = 0; i < 32; ++i)
                layers[layer].check(out.data() + i * q8.block_bytes, batch[i]);
            const auto s = store.stats();
            const uint64_t wanted = 32ull * (round + 1);
            if (s.hints != wanted + (more ? 32 : 0) || s.used != wanted || s.ready > s.used ||
                s.hint_reads != s.hints || s.reads != s.hints || s.requested != wanted) {
                std::fprintf(stderr, "Wave %d: requested=%llu used=%llu ready=%llu hints=%llu reads=%llu\n",
                    round, static_cast<unsigned long long>(s.requested), static_cast<unsigned long long>(s.used),
                    static_cast<unsigned long long>(s.ready), static_cast<unsigned long long>(s.hints),
                    static_cast<unsigned long long>(s.reads));
                return 36;
            }
        }
    }
    {
        moe_turbo::kv::ReuseWindow window(200,32);
        if (window.capacity() != 4) return 18;
        uint8_t data[32] = {4};
        for (int i = 0; i < 4; ++i) window.insert(i, data);
        if (window.find(0)[0] != 4 || !window.find(1, false)) return 19;
        window.insert(4, data);
        if (window.find(1) || !window.find(0)) return 20;
        window.invalidate(2, 2);
        if (window.find(2) || window.find(3) || !window.find(4)) return 21;
        window.reset();
        if (window.find(0) || window.find(4)) return 22;
    }
    return std::filesystem::exists(path) ? 6 : 0;
}
