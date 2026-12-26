#pragma once

// Device-side CUDA helper included by the host-KV translation unit beside
// `moe_hk_disk_hints`. Strictly read-only on `layer.ent` and `mark` — never
// modifies sparse selection, block count, VRAM directory state, or arithmetic.
//
// Improvements over legacy 32-block `moe_hk_disk_hints`:
// 1. Scans multiple upcoming rows in ascending substep order (nearest substep first).
// 2. Deduplicates block IDs in shared memory (open-addressed hash table, 2048 slots)
//    so duplicate selections across adjacent rows never waste hint slots.
// 3. Respects `ring_lo` (skips cells already resident in the VRAM ring), skips warm
//    host chunks, skips current substep's `mark[block]` (when provided), and skips
//    VRAM directory `layer.ent` hits.
// 4. Emits up to `max_hints` (capped by scratch headroom and <= 1024) unique cold
//    block IDs into `out[1 .. out[0]]` with `out[0]` holding the exact emitted count.

#if defined(__CUDACC__)

__global__ void moe_hk_disk_hints_wide(const int32_t* __restrict__ ids,
                                       const int32_t* __restrict__ counts,
                                       int cap,
                                       int rows,
                                       long long ring_lo,
                                       int sets,
                                       const uint32_t* __restrict__ epoch,
                                       Q4HkSharedLayer layer,
                                       const int32_t* __restrict__ mark,
                                       int max_hints,
                                       int32_t* __restrict__ out) {
    constexpr int kHashSlots = 2048;  // 8 KiB shared memory; load factor <= 0.5 for <= 1024 hints
    constexpr int kHashMask = kHashSlots - 1;
    __shared__ int32_t seen[kHashSlots];
    __shared__ int emitted;

    for (int s = static_cast<int>(threadIdx.x); s < kHashSlots; s += static_cast<int>(blockDim.x)) {
        seen[s] = -1;
    }
    if (threadIdx.x == 0) emitted = 0;
    __syncthreads();

    const int limit = max_hints > 1024 ? 1024 : max_hints;
    if (limit <= 0 || rows <= 0 || cap <= 0) {
        if (threadIdx.x == 0) out[0] = 0;
        return;
    }

    const int stride = (cap + 3) / 4;
    const uint32_t ep = *epoch;

    // Visit rows in ascending order so nearest future substeps claim hint slots first.
    for (int row = 0; row < rows; ++row) {
        // All warps must agree before any can add to the next wave.
        if (__syncthreads_or(threadIdx.x == 0 && emitted >= limit)) break;
        const int live = counts[row];
        const int row_blocks = live > cap ? stride : ((live + 3) / 4);
        const int32_t* row_ids = ids + static_cast<size_t>(row) * static_cast<size_t>(cap);

        for (int b_idx = static_cast<int>(threadIdx.x); b_idx < row_blocks;
             b_idx += static_cast<int>(blockDim.x)) {
            if (b_idx >= static_cast<int>(blockDim.x) && atomicAdd(&emitted, 0) >= limit) break;
            const int j = b_idx * 4;
            if (j >= live) continue;
            const int cell = row_ids[j];
            if (cell < 0 || static_cast<long long>(cell) >= ring_lo) continue;
            if (layer.plane[0].host_chunks[cell >> kHkChunkShift] != nullptr) continue;

            const int block = cell >> 2;
            if (static_cast<uint32_t>(block) >= kHkBlkMask) continue;
            if (mark != nullptr && mark[block] != 0) continue;

            const uint32_t tag = hk_pack_shared_tag(ep, static_cast<uint32_t>(block));
            const uint64_t* base =
                layer.ent + static_cast<size_t>(hk_shared_set(static_cast<uint32_t>(block), ep, sets)) * kWays;
            bool vram_hit = false;
            for (int w = 0; w < kWays; ++w) {
                if (ent_tag(base[w]) == tag) {
                    vram_hit = true;
                    break;
                }
            }
            if (vram_hit) continue;

            // Lock-free shared-memory deduplication across all threads & rows.
            uint32_t h = (static_cast<uint32_t>(block) * 2654435761u) & static_cast<uint32_t>(kHashMask);
            bool unique = false;
            for (int probe = 0; probe < 32; ++probe) {
                const int slot = static_cast<int>((h + static_cast<uint32_t>(probe)) &
                                                  static_cast<uint32_t>(kHashMask));
                const int32_t prev = atomicCAS(&seen[slot], -1, block);
                if (prev == -1) {
                    unique = true;
                    break;
                }
                if (prev == block) {
                    unique = false;
                    break;
                }
            }
            if (!unique) continue;

            const int pos = atomicAdd(&emitted, 1);
            if (pos < limit) {
                out[1 + pos] = block;
            }
        }
        __syncthreads();
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        const int final_count = emitted;
        out[0] = final_count < limit ? final_count : limit;
    }
}

#endif  // defined(__CUDACC__)
