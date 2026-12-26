// Included by the host-KV CUDA translation unit, beside the ordinary miss path.
__device__ __forceinline__ int moe_claim_hint(uint64_t* set, uint32_t want, uint32_t clock, bool forecast) {
    const int lane = threadIdx.x & 31;
    for (int attempt = 0; attempt < kWays; ++attempt) {
        auto* word = reinterpret_cast<unsigned long long*>(set + lane);
        const unsigned long long entry = atomicCAS(word, 0ull, 0ull);
        if (__any_sync(0xffffffffu, ent_tag(entry) == want)) return -1;
        const uint32_t age = ent_age(entry);
        unsigned long long key = moe::kv::may_replace(age, clock, forecast)
            ? (static_cast<unsigned long long>(age) << 5) | static_cast<unsigned>(lane) : ~0ull;
        for (int d = 16; d; d >>= 1) {
            const auto other = __shfl_down_sync(0xffffffffu, key, d);
            key = other < key ? other : key;
        }
        key = __shfl_sync(0xffffffffu, key, 0);
        if (key == ~0ull) return -1;
        const int victim = static_cast<int>(key & 31);
        int won = 0;
        if (victim == lane)
            won = atomicCAS(word, entry, moe::kv::stamp(clock - 1u, want)) == entry;
        if (__shfl_sync(0xffffffffu, won, victim)) return victim;
    }
    return -1;
}

__global__ void moe_hk_ahead_kernel(const int32_t* ids, int cap, const int32_t* count, int rows,
                                     long long position, const long long* at, int n_call, int slack, int ring,
                                     int cache_base, int sets, const uint32_t* epoch, Q4HkSharedLayer layer,
                                     const int32_t* counters, moe::kv::Ahead ahead) {
    const int job = static_cast<int>(blockIdx.x), jobs = static_cast<int>(gridDim.x);
    const int row = moe::kv::hint_row(job, jobs, rows);
    const int live = count[row];
    if (live <= 0 || live > cap) return;
    const int j = moe::kv::hint_column(job, jobs, live);
    if (job >= rows && j == moe::kv::hint_column(job - rows, jobs, live)) return;
    const int cell = ids[static_cast<size_t>(row) * cap + j];
    const long long pos = at ? *at : position;
    if (!moe::kv::immutable_block(cell, pos, pos + n_call - ring + slack)) return;
    const int block = cell >> 2;
    if (static_cast<uint32_t>(block) >= kHkBlkMask) return;
    const size_t src = static_cast<size_t>(block) * 4;
    const size_t chunk = src >> kHkChunkShift;
    const size_t offset = src & kHkChunkMask;
    for (int p = 0; p < layer.n_planes; ++p)
        if (!layer.plane[p].host_chunks[chunk]) return;

    __shared__ int slot;
    if (threadIdx.x < 32) {
        const uint32_t ep = *epoch;
        const uint32_t tag = hk_pack_shared_tag(ep, static_cast<uint32_t>(block));
        const int base = hk_shared_set(static_cast<uint32_t>(block), ep, sets) * kWays;
        const uint32_t clock = hk_clock(counters);
        const int way = moe_claim_hint(layer.ent + base, tag, clock, ahead.forecast);
        if (threadIdx.x == 0) {
            slot = way < 0 ? -1 : base + way;
            if (slot >= 0) {
                ahead.stamps[slot] = moe::kv::stamp(clock, tag);
                atomicAdd(ahead.totals + (ahead.forecast ? 1 : 0), 1ull);
            }
        }
    }
    __syncthreads();
    if (slot < 0) return;
    const size_t dst = static_cast<size_t>(cache_base) + static_cast<size_t>(slot) * 4;
    for (int p = 0; p < layer.n_planes; ++p) {
        const auto& plane = layer.plane[p];
        const size_t stride = static_cast<size_t>(plane.row_bytes);
        copy_vec16(plane.dev + dst * stride, plane.host_chunks[chunk] + offset * stride,
                   4 * stride, threadIdx.x, blockDim.x);
    }
}

// The next prefill piece already has exact QSA IDs. Ignore hot directory hits
// and the current piece's outstanding claims; both will be in VRAM on demand.
__global__ void moe_hk_disk_hints(const int32_t* ids, const int32_t* counts, int cap,
                                  int rows, int sets, const uint32_t* epoch,
                                  Q4HkSharedLayer layer, const int32_t* mark, int32_t* out) {
    __shared__ int n;
    __shared__ int candidate[32];
    if (!threadIdx.x) n = 0;
    __syncthreads();
    const int stride = (cap + 3) / 4;
    const uint32_t ep = *epoch;
    for (int i = threadIdx.x; i < stride * rows; i += blockDim.x) {
        const int row = i % rows, j = i / rows * 4;
        if (j >= counts[row]) continue;
        const int cell = ids[static_cast<size_t>(row) * cap + j];
        if (cell < 0 || layer.plane[0].host_chunks[cell >> kHkChunkShift]) continue;
        const int block = cell >> 2;
        if (mark[block]) continue;
        const auto tag = hk_pack_shared_tag(ep, static_cast<uint32_t>(block));
        const auto* base = layer.ent + hk_shared_set(static_cast<uint32_t>(block), ep, sets) * kWays;
        bool hit = false;
        for (int w = 0; w < kWays; ++w) if (ent_tag(base[w]) == tag) { hit = true; break; }
        if (!hit) {
            const int pos = atomicAdd(&n, 1);
            if (pos < 32) candidate[pos] = block;
        }
    }
    __syncthreads();
    if (!threadIdx.x) out[0] = n < 32 ? n : 32;
    if (threadIdx.x < 32 && static_cast<int>(threadIdx.x) < n) out[1 + threadIdx.x] = candidate[threadIdx.x];
}

#include "inference/kv/anticipation/device_hints.cuh"
