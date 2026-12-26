#include "hk_chunked_mirror.hpp"
#include <iostream>

using namespace strata::poly;
int main() {
    HkChunkedMirror mirror;
    HkChunkOps ops;
    int allocations = 0, fail_at = -1, uploads = 0;
    ops.alloc_chunk = [&](size_t size) {
        auto* data = new uint8_t[size]();
        ++allocations;
        return HkChunkHandle{data, data};
    };
    ops.free_chunk = [&](HkChunkHandle h){delete[] h.host; --allocations;};
    ops.alloc_table = [](size_t n){return new uint8_t*[n]();};
    ops.free_table = [](uint8_t** p){delete[] p;};
    ops.upload_table = [&](uint8_t** dst, uint8_t* const* src, size_t n){
        if (++uploads == fail_at) throw std::runtime_error("simulated device publication failure");
        std::copy_n(src, n, dst);
    };
    mirror.init(1, 2, {2,2,1,1}, 8192, std::move(ops));
    mirror.ensure_rows(0, 8192);
    const auto initial = mirror.live_bytes();
    auto check = [&] {
        for (int slot = 0; slot < 2; ++slot) for (int p = 0; p < 4; ++p) {
            if (mirror.host_chunk(0,slot,p,0) != mirror.device_chunk_table(0,slot,p)[0])
                throw std::runtime_error("Inconsistent host and device chunk tables");
        }
    };
    for (int fail = 1; fail <= 8; ++fail) {
        fail_at = uploads + fail;
        try {
            mirror.evict_kv_planes(0, {0,1}, 0);
            return 1;
        } catch (const std::runtime_error&) {}
        check();
        if (mirror.live_bytes()!=initial || allocations!=8) return 2;
    }
    mirror.evict_kv_planes(0,{0,1},0);
    check();
    if (mirror.live_bytes() || allocations) return 3;
    auto fill = [](auto* k, auto*, auto*, auto*){k[0]=17;};
    fail_at = uploads + 3;
    try {
        mirror.restore_kv_planes(0,0,0,fill);
        return 4;
    } catch (const std::runtime_error&) {}
    check();
    if (allocations || mirror.live_bytes()) return 5;
    for (int slot=0;slot<2;++slot) mirror.restore_kv_planes(0,slot,0,fill);
    check();
    if (mirror.live_bytes()!=initial || allocations!=8 || mirror.host_chunk(0,1,0,0)[0]!=17) return 6;
    mirror.clear();
    HkChunkOps two;
    two.alloc_chunk = [&](size_t n) {
        ++allocations;
        auto* data = new uint8_t[n]();
        return HkChunkHandle{data,data};
    };
    two.free_chunk = [&](HkChunkHandle h){delete[] h.host; --allocations;};
    two.alloc_table = [](size_t n){return new uint8_t*[n]();};
    two.free_table = [](uint8_t** p){delete[] p;};
    two.upload_table = [](uint8_t** dst, uint8_t* const* src, size_t n){std::copy_n(src, n, dst);};
    mirror.init(1, 2, {1024,1024}, 8192, std::move(two));
    mirror.ensure_rows(0,8192);
    if (mirror.live_bytes() != 32u << 20 || allocations != 4) return 8;
    mirror.evict_kv_planes(0,{0,1},0);
    if (allocations != 0 || mirror.live_bytes() != 0) return 9;
    mirror.restore_kv_planes(0,0,0,[](auto* k, auto* v, auto* sk, auto* sv) {
        if (sk || sv) throw std::logic_error("Unexpected FP16 scale plane");
        k[0] = 8;
        v[0] = 9;
    });
    if (mirror.host_chunk(0,0,1,0)[0] != 9 || !mirror.device_chunk_table(0,0,0)[0] ||
        mirror.live_bytes() != 16u << 20 || allocations != 2) return 10;
    mirror.clear();
    std::cout << "Verified grouped eviction, failed upload, restoration and live allocation accounting\n";
    return allocations ? 7 : 0;
}
