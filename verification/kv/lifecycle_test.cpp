#include "inference/kv/spill/lifecycle.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using moe_turbo::kv::Archive;
using moe_turbo::kv::BlockLayout;
using moe_turbo::kv::ConstPlanes;
using moe_turbo::kv::Planes;
using moe_turbo::kv::Precision;
using moe_turbo::kv::TierLifecycle;
using strata::poly::HkChunkHandle;
using strata::poly::HkChunkOps;
using strata::poly::HkChunkedMirror;
using strata::poly::HkMirrorOutOfMemory;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

// Deterministic per-(seed, layer, plane, row) byte pattern so any corruption,
// cross-sequence bleed, cross-layer bleed, or stale cache hit is detected immediately.
void fill_row_pattern(uint8_t* dst, size_t row_bytes, uint32_t tag, int layer, int plane, int64_t row) {
    uint64_t h = (static_cast<uint64_t>(tag) * 0x9E3779B97F4A7C15ull) ^
                 (static_cast<uint64_t>(layer + 1) * 0xBF58476D1CE4E5B9ull) ^
                 (static_cast<uint64_t>(plane + 1) * 0x94D049BB133111EBull) ^
                 (static_cast<uint64_t>(row) * 0xD6E8FEB86659FD93ull);
    for (size_t i = 0; i < row_bytes; i += 8) {
        h ^= h >> 12;
        h ^= h << 25;
        h ^= h >> 27;
        const uint64_t v = h * 0x2545F4914F6CDD1Dull;
        const size_t take = std::min<size_t>(8, row_bytes - i);
        std::memcpy(dst + i, &v, take);
    }
}

bool check_row_pattern(const uint8_t* src, size_t row_bytes, uint32_t tag, int layer, int plane, int64_t row) {
    std::array<uint8_t, 1024> expected{};
    fill_row_pattern(expected.data(), row_bytes, tag, layer, plane, row);
    return std::memcmp(src, expected.data(), row_bytes) == 0;
}

bool check_packed_block(const uint8_t* packed, const BlockLayout& layout, uint32_t tag, int layer, int32_t blk) {
    const int64_t row0 = static_cast<int64_t>(blk) * 4;
    size_t offset = 0;
    for (int p = 0; p < layout.planes; ++p) {
        const size_t rb = static_cast<size_t>(layout.plane_bytes[static_cast<size_t>(p)] / 4);
        for (int r = 0; r < 4; ++r) {
            if (!check_row_pattern(packed + offset + static_cast<size_t>(r) * rb, rb, tag, layer, p, row0 + r))
                return false;
        }
        offset += static_cast<size_t>(layout.plane_bytes[static_cast<size_t>(p)]);
    }
    return true;
}

struct MockHostEnv {
    int live_allocs = 0;
    int live_tables = 0;
    size_t live_alloc_bytes = 0;
    size_t peak_alloc_bytes = 0;
    int alloc_calls = 0;
    int upload_calls = 0;
    int fail_alloc_at = -1;
    int fail_upload_at = -1;
    std::vector<std::pair<uint8_t*, size_t>> sizes;

    HkChunkOps make_ops() {
        HkChunkOps ops;
        ops.alloc_chunk = [this](size_t bytes) -> HkChunkHandle {
            if (++alloc_calls == fail_alloc_at) return {nullptr, nullptr};
            auto* p = new uint8_t[bytes]();
            ++live_allocs;
            live_alloc_bytes += bytes;
            peak_alloc_bytes = std::max(peak_alloc_bytes, live_alloc_bytes);
            sizes.emplace_back(p, bytes);
            return {p, p};
        };
        ops.free_chunk = [this](HkChunkHandle h) {
            if (!h.host) return;
            auto it = std::find_if(sizes.begin(), sizes.end(), [&](const auto& kv) { return kv.first == h.host; });
            if (it == sizes.end()) throw std::logic_error("Double or unknown free_chunk");
            live_alloc_bytes -= it->second;
            sizes.erase(it);
            delete[] h.host;
            --live_allocs;
        };
        ops.alloc_table = [this](size_t n) -> uint8_t** {
            ++live_tables;
            return new uint8_t*[n]();
        };
        ops.free_table = [this](uint8_t** p) {
            delete[] p;
            --live_tables;
        };
        ops.upload_table = [this](uint8_t** dst, uint8_t* const* src, size_t n) {
            if (++upload_calls == fail_upload_at)
                throw std::runtime_error("simulated device chunk table upload failure");
            std::copy_n(src, n, dst);
        };
        ops.sync_tables = [] {};
        return ops;
    }

    void reset_peak() { peak_alloc_bytes = live_alloc_bytes; }
};

void verify_mirror_consistency(const HkChunkedMirror& mirror, const TierLifecycle& tier) {
    const int seq = tier.seq();
    const int alloc = mirror.allocated_chunks(seq);
    int sealed_seen = 0;
    for (int slot = 0; slot < mirror.n_slots(); ++slot) {
        const bool managed =
            std::find(tier.layers().begin(), tier.layers().end(), slot) != tier.layers().end();
        for (int p = 0; p < mirror.n_planes(); ++p) {
            uint8_t* const* dev = mirror.device_chunk_table(seq, slot, p);
            for (int c = 0; c < mirror.max_chunks(); ++c) {
                uint8_t* host = mirror.host_chunk(seq, slot, p, c);
                require(host == dev[c], "host_chunk and device_chunk_table diverged");
                if (c >= alloc) {
                    require(host == nullptr, "chunk >= allocated_chunks must be null");
                } else if (managed && tier.is_sealed(c)) {
                    require(host == nullptr, "sealed chunk must be null in mirror");
                } else if (managed) {
                    require(host != nullptr, "warm managed chunk must be non-null in mirror");
                } else {
                    require(host != nullptr, "unmanaged chunk < allocated_chunks must be non-null");
                }
            }
        }
    }
    for (int c = 0; c < mirror.max_chunks(); ++c) {
        if (tier.is_sealed(c)) {
            require(c < alloc, "sealed chunk index must be < allocated_chunks");
            ++sealed_seen;
            require(tier.archive() != nullptr, "sealed chunk requires live archive");
            for (int layer : tier.layers())
                require(tier.archive()->contains(layer, c), "archive missing sealed layer chunk");
        } else if (tier.archive()) {
            for (int layer : tier.layers())
                require(!tier.archive()->contains(layer, c), "archive has unsealed layer chunk");
        }
    }
    require(sealed_seen == tier.sealed_chunks(), "sealed_chunks counter mismatch");
}

void write_warm_rows(HkChunkedMirror& mirror, int seq, const std::vector<int>& slots,
                     int64_t first, int64_t count, uint32_t tag) {
    for (int slot : slots) {
        for (int p = 0; p < mirror.n_planes(); ++p) {
            const size_t rb = mirror.plane_row_bytes(p);
            for (int64_t r = first; r < first + count; ++r) {
                const int c = static_cast<int>(r / Archive::rows);
                const int off = static_cast<int>(r % Archive::rows);
                uint8_t* base = mirror.host_chunk(seq, slot, p, c);
                require(base != nullptr, "write_warm_rows: null warm chunk");
                fill_row_pattern(base + static_cast<size_t>(off) * rb, rb, tag, slot, p, r);
            }
        }
    }
}

void verify_rows_via_export_and_gather(HkChunkedMirror& mirror, TierLifecycle& tier, int layer,
                                       int64_t first, int64_t count, uint32_t tag) {
    if (count <= 0) return;
    const auto& layout = tier.layout();
    const size_t crow = static_cast<size_t>(layout.plane_bytes[0] / 4);
    const size_t srow = static_cast<size_t>(layout.plane_bytes[2] / 4);
    const size_t total = static_cast<size_t>(count) * static_cast<size_t>(layout.block_bytes / 4);
    std::vector<uint8_t> snap(total, 0xA5);
    const size_t cold_bytes = tier.save_cold(layer, first, count, snap.data());
    if (cold_bytes == 0) {
        uint8_t* dst = snap.data();
        if (layout.precision == Precision::q8) {
            mirror.copy_from_host_chunks(tier.seq(), layer, 0, first, count, dst); dst += static_cast<size_t>(count) * crow;
            mirror.copy_from_host_chunks(tier.seq(), layer, 2, first, count, dst); dst += static_cast<size_t>(count) * srow;
            mirror.copy_from_host_chunks(tier.seq(), layer, 1, first, count, dst); dst += static_cast<size_t>(count) * crow;
            mirror.copy_from_host_chunks(tier.seq(), layer, 3, first, count, dst);
        } else {
            mirror.copy_from_host_chunks(tier.seq(), layer, 0, first, count, dst); dst += static_cast<size_t>(count) * crow;
            mirror.copy_from_host_chunks(tier.seq(), layer, 1, first, count, dst);
        }
    } else {
        require(cold_bytes == total, "save_cold returned unexpected byte count");
    }
    const uint8_t* at = snap.data();
    if (layout.precision == Precision::q8) {
        const std::array<int, 4> order{0, 2, 1, 3};
        for (int p : order) {
            const size_t rb = static_cast<size_t>(layout.plane_bytes[static_cast<size_t>(p)] / 4);
            for (int64_t r = first; r < first + count; ++r) {
                require(check_row_pattern(at, rb, tag, layer, p, r), "snapshot byte mismatch (Q8)");
                at += rb;
            }
        }
    } else {
        for (int p = 0; p < 2; ++p) {
            const size_t rb = static_cast<size_t>(layout.plane_bytes[static_cast<size_t>(p)] / 4);
            for (int64_t r = first; r < first + count; ++r) {
                require(check_row_pattern(at, rb, tag, layer, p, r), "snapshot byte mismatch (FP16)");
                at += rb;
            }
        }
    }

    // Also verify sampled sealed blocks through gather_miss (exact attention miss path).
    std::vector<int32_t> sealed_blks;
    const int64_t b0 = (first + 3) / 4;
    const int64_t b1 = (first + count) / 4;
    for (int64_t b = b0; b < b1; b += std::max<int64_t>(1, (b1 - b0) / 16)) {
        const int c = static_cast<int>((b * 4) / Archive::rows);
        if (tier.is_sealed(c)) sealed_blks.push_back(static_cast<int32_t>(b));
    }
    if (!sealed_blks.empty()) {
        std::vector<int32_t> ids = sealed_blks;
        std::vector<uint8_t> out(ids.size() * static_cast<size_t>(layout.block_bytes), 0xCC);
        tier.gather_miss(layer, -1, ids.data(), static_cast<int>(ids.size()), nullptr, false, out.data());
        for (size_t i = 0; i < sealed_blks.size(); ++i) {
            require(ids[i] == sealed_blks[i], "sealed block unexpectedly masked out");
            require(check_packed_block(out.data() + i * static_cast<size_t>(layout.block_bytes),
                                       layout, tag, layer, sealed_blks[i]),
                    "gather_miss packed block mismatch");
        }
    }
}

void verify_ring_restore_exact(HkChunkedMirror& mirror, TierLifecycle& tier, int layer,
                               int64_t r_lo, int64_t r_hi, int ring, uint32_t tag) {
    const auto& layout = tier.layout();
    std::array<std::vector<uint8_t>, 4> gpu_ring;
    for (int p = 0; p < layout.planes; ++p) {
        const size_t rb = static_cast<size_t>(layout.plane_bytes[static_cast<size_t>(p)] / 4);
        gpu_ring[static_cast<size_t>(p)].assign(static_cast<size_t>(ring) * rb, 0xEE);
    }
    const int sealed_before = tier.sealed_chunks();
    const size_t live_before = mirror.live_bytes();

    const bool handled = tier.restore_ring(layer, r_lo, r_hi, ring,
        [&](int64_t, int p0, int m, const Planes& src) {
            for (int p = 0; p < layout.planes; ++p) {
                const size_t rb = static_cast<size_t>(layout.plane_bytes[static_cast<size_t>(p)] / 4);
                std::memcpy(gpu_ring[static_cast<size_t>(p)].data() + static_cast<size_t>(p0) * rb,
                            src[static_cast<size_t>(p)], static_cast<size_t>(m) * rb);
            }
        });
    if (!handled) {
        for (int64_t r = r_lo; r < r_hi;) {
            const int p0 = static_cast<int>(r % ring);
            const int c = static_cast<int>(r / Archive::rows);
            const int off = static_cast<int>(r % Archive::rows);
            const int m = static_cast<int>(std::min<int64_t>({r_hi - r, ring - p0, Archive::rows - off}));
            for (int p = 0; p < layout.planes; ++p) {
                const size_t rb = static_cast<size_t>(layout.plane_bytes[static_cast<size_t>(p)] / 4);
                std::memcpy(gpu_ring[static_cast<size_t>(p)].data() + static_cast<size_t>(p0) * rb,
                            mirror.host_chunk(tier.seq(), layer, p, c) + static_cast<size_t>(off) * rb,
                            static_cast<size_t>(m) * rb);
            }
            r += m;
        }
    }
    require(tier.sealed_chunks() == sealed_before, "restore_ring must not unseal chunks");
    require(mirror.live_bytes() == live_before, "restore_ring must not allocate pinned RAM");

    for (int64_t r = r_lo; r < r_hi; ++r) {
        const int slot = static_cast<int>(r % ring);
        for (int p = 0; p < layout.planes; ++p) {
            const size_t rb = static_cast<size_t>(layout.plane_bytes[static_cast<size_t>(p)] / 4);
            require(check_row_pattern(gpu_ring[static_cast<size_t>(p)].data() + static_cast<size_t>(slot) * rb,
                                      rb, tag, layer, p, r),
                    "restore_ring row byte mismatch");
        }
    }
}

std::filesystem::path unique_scratch_file(const std::filesystem::path& dir, const char* name) {
    static uint64_t counter = 0;
    const auto stamp = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    return dir / (std::string(name) + "-" + std::to_string(stamp) + "-" + std::to_string(++counter) + ".bin");
}

// Test 1: Full 1,048,576-position (128 chunks) bounded-RAM growth, copy_from,
// repeated prefix rollbacks (partial + exact boundary), ring restore without unseal,
// stale hint/reuse invalidation, and speculative keep_tail_slack.
void test_full_1m_context_and_repeated_rollbacks(const std::filesystem::path& dir) {
    constexpr int64_t kMaxCtx = 1048576;
    constexpr int kRing = 4096;
    constexpr int kKeep = 2;
    const BlockLayout q8{Precision::q8};
    const size_t chunk_bytes = static_cast<size_t>(q8.chunk_bytes);

    MockHostEnv env;
    const auto f0 = unique_scratch_file(dir, "full1m-s0");
    const auto f1 = unique_scratch_file(dir, "full1m-s1");
    {
        HkChunkedMirror mirror;
        mirror.init(2, 1, {512, 512, 32, 32}, kMaxCtx, env.make_ops());
        // Budget for exactly 2 chunks (1 layer -> 17 MiB -> keep_ = 2).
        const int budget_mib = static_cast<int>((static_cast<size_t>(kKeep) * chunk_bytes + (1u << 20) - 1) >> 20);
        TierLifecycle t0(mirror, 0, {0}, budget_mib, kRing, 16, f0);
        TierLifecycle t1(mirror, 1, {0}, budget_mib, kRing, 16, f1);
        require(t0.keep_chunks() == kKeep, "expected keep_ == 2 for 1M Q8 test");

        // Grow all the way to 1,048,576 positions in 8192-row read windows.
        for (int c = 0; c < 128; ++c) {
            const int64_t pos = static_cast<int64_t>(c) * Archive::rows;
            const int64_t end = pos + Archive::rows;
            t0.cover(pos, end, [] {});
            write_warm_rows(mirror, 0, {0}, pos, Archive::rows, 1001u);
            t0.trim(end, end, [] {});
        }
        require(mirror.allocated_chunks(0) == 128, "expected 128 chunks at 1M");
        require(t0.sealed_chunks() == 126, "expected 126 sealed chunks at 1M with keep=2");
        require(mirror.live_bytes() == static_cast<size_t>(kKeep) * chunk_bytes, "expected 2 warm chunks at 1M");
        require(t0.peak_live() <= static_cast<size_t>(kKeep + 1) * chunk_bytes,
                "peak live RAM exceeded bounded warm window during 1M prefill");
        verify_mirror_consistency(mirror, t0);

        // Full 1M copy_from (seq 0 -> seq 1): peak across BOTH sequences must stay <= 2*keep chunks!
        env.reset_peak();
        t1.copy_from(t0, kMaxCtx, [] {});
        require(t0.sealed_chunks() == 126, "copy_from must not unseal source at 1M");
        require(t1.sealed_chunks() == 126, "destination must keep 126 chunks sealed at 1M");
        require(mirror.allocated_chunks(1) == 128, "destination allocated_chunks must be 128");
        require(mirror.live_bytes() == static_cast<size_t>(2 * kKeep) * chunk_bytes,
                "live RAM across both 1M sequences must equal 2*keep chunks");
        require(t1.peak_live() <= static_cast<size_t>(2 * kKeep) * chunk_bytes,
                "1M copy_from peak exceeded 2*keep chunks");
        verify_mirror_consistency(mirror, t0);
        verify_mirror_consistency(mirror, t1);
        verify_rows_via_export_and_gather(mirror, t1, 0, 0, 128, 1001u);
        verify_rows_via_export_and_gather(mirror, t1, 0, 500000, 1024, 1001u);
        verify_rows_via_export_and_gather(mirror, t1, 0, kMaxCtx - 1024, 1024, 1001u);

        // Repeated 1M -> partial prefix rollback (1,048,576 -> 16,500, inside chunk 2).
        const size_t seq1_live = static_cast<size_t>(kKeep) * chunk_bytes;
        t0.rewind(16500, [] {});
        require(mirror.allocated_chunks(0) == 3, "rewind to 16500 must trim allocated_chunks to 3");
        require(t0.sealed_chunks() == 2, "chunks 0..1 must remain sealed after rewind to 16500");
        require(!t0.is_sealed(2), "straddling chunk 2 must be warm after rewind to 16500");
        require(mirror.live_bytes() == seq1_live + chunk_bytes,
                "seq 0 must hold only 1 warm chunk after rewind to 16500");
        verify_mirror_consistency(mirror, t0);
        verify_ring_restore_exact(mirror, t0, 0, 16500 - kRing, 16500, kRing, 1001u);
        require(t0.is_sealed(1), "ring restore must not unseal chunk 1");
        verify_rows_via_export_and_gather(mirror, t0, 0, 8000, 8500, 1001u);

        // Prime ReuseWindow + Archive::ready_ hints on chunk 1, then rewind to exact boundary 8192
        // (dropping chunk 1 WITHOUT reading it), overwrite chunk 1 with NEW tag 2002, and re-seal!
        std::array<int32_t, 8> hint_ids{2048, 2049, 2050, 2051, 2052, 2053, 2054, 2055};
        std::array<int32_t, 33> exact_hints{};
        exact_hints[0] = 4;
        for (int i = 0; i < 4; ++i) exact_hints[1 + i] = hint_ids[4 + i];
        std::vector<uint8_t> gathered(4 * static_cast<size_t>(q8.block_bytes));
        std::array<int32_t, 4> q_ids{2048, 2049, 2050, 2051};
        t0.gather_miss(0, -1, q_ids.data(), 4, exact_hints.data(), true, gathered.data());
        for (int i = 0; i < 4; ++i)
            require(check_packed_block(gathered.data() + i * q8.block_bytes, q8, 1001u, 0, q_ids[i]),
                    "initial gather_miss mismatch on chunk 1");

        // Rewind to exact chunk boundary 8192 -> chunk 1 dropped without full read, chunk 0 stays sealed!
        t0.rewind(8192, [] {});
        require(mirror.allocated_chunks(0) == 1, "rewind to 8192 must trim to 1 chunk");
        require(t0.sealed_chunks() == 1 && t0.is_sealed(0), "chunk 0 must remain sealed");
        require(mirror.live_bytes() == seq1_live, "seq 0 must hold 0 pinned RAM after boundary rewind");
        verify_mirror_consistency(mirror, t0);
        verify_ring_restore_exact(mirror, t0, 0, 8192 - kRing, 8192, kRing, 1001u);

        // Grow forward from 8192 -> 40960 with NEW tag 2002, forcing chunk 1 to be re-sealed!
        for (int c = 1; c < 5; ++c) {
            const int64_t pos = static_cast<int64_t>(c) * Archive::rows;
            const int64_t end = pos + Archive::rows;
            t0.cover(pos, end, [] {});
            write_warm_rows(mirror, 0, {0}, pos, Archive::rows, 2002u);
            t0.trim(end, end, [] {});
        }
        require(t0.is_sealed(0) && t0.is_sealed(1) && t0.is_sealed(2), "chunks 0..2 must be sealed");
        // Query the exact same blocks (2048..2055) that were previously in ReuseWindow & ready_ hints!
        std::array<int32_t, 8> probe = hint_ids;
        std::vector<uint8_t> gathered8(8 * static_cast<size_t>(q8.block_bytes));
        t0.gather_miss(0, -1, probe.data(), 8, nullptr, false, gathered8.data());
        for (int i = 0; i < 8; ++i) {
            require(probe[i] == hint_ids[i], "re-sealed chunk 1 block unexpectedly masked");
            require(check_packed_block(gathered8.data() + i * q8.block_bytes, q8, 2002u, 0, hint_ids[i]),
                    "stale ReuseWindow or ready_ hint leaked old chunk 1 bytes!");
        }
        // Chunk 0 still holds original 1001u bytes; seq 1 still holds full 1M 1001u bytes!
        verify_rows_via_export_and_gather(mirror, t0, 0, 0, 8192, 1001u);
        verify_rows_via_export_and_gather(mirror, t0, 0, 8192, 32768, 2002u);
        verify_rows_via_export_and_gather(mirror, t1, 0, 8192, 16384, 1001u);

        // Speculative reject (keep_tail_slack=true) across 1 chunk boundary should not churn release_excess.
        t0.cover(40960, 40968, [] {});
        const int alloc_before_spec = mirror.allocated_chunks(0);
        t0.rewind(40960, [] {}, /*keep_tail_slack=*/true);
        require(mirror.allocated_chunks(0) == alloc_before_spec,
                "speculative keep_tail_slack should avoid single-chunk thrash");
        t0.rewind(40960, [] {}, /*keep_tail_slack=*/false);
        require(mirror.allocated_chunks(0) == 5, "hard rewind must reclaim exact chunk boundary");

        // Re-copy seq 1 (1M) back onto already-populated seq 0: peak remains strictly bounded!
        t0.copy_from(t1, kMaxCtx, [] {});
        require(mirror.allocated_chunks(0) == 128 && t0.sealed_chunks() == 126,
                "reverse 1M copy_from failed to restore 128-chunk tiered layout");
        require(mirror.live_bytes() == static_cast<size_t>(2 * kKeep) * chunk_bytes,
                "reverse 1M copy_from leaked warm chunks");
        verify_rows_via_export_and_gather(mirror, t0, 0, 8192, 16384, 1001u);
        verify_rows_via_export_and_gather(mirror, t0, 0, kMaxCtx - 2048, 2048, 1001u);
    }
    require(env.live_allocs == 0 && env.live_tables == 0 && env.live_alloc_bytes == 0,
            "leaked host allocations after 1M test");
    require(!std::filesystem::exists(f0) && !std::filesystem::exists(f1),
            "scratch archive files not reclaimed on close");
    std::cout << "[PASS] Test 1: 1,048,576-position bounded growth, copy_from, rollbacks, hint/reuse invalidation\n";
}

// Test 2: Multi-layer + unmanaged slot + multi-sequence index & data isolation (Q8 & FP16).
void test_multi_layer_isolation_and_copy(const std::filesystem::path& dir, Precision prec) {
    constexpr int64_t kMaxCtx = 16 * Archive::rows;
    constexpr int kRing = 4096;
    const BlockLayout layout{prec};
    const std::vector<size_t> rb = prec == Precision::fp16
        ? std::vector<size_t>{1024, 1024}
        : std::vector<size_t>{512, 512, 32, 32};

    MockHostEnv env;
    const auto f0 = unique_scratch_file(dir, prec == Precision::fp16 ? "iso-fp16-s0" : "iso-q8-s0");
    const auto f1 = unique_scratch_file(dir, prec == Precision::fp16 ? "iso-fp16-s1" : "iso-q8-s1");
    {
        HkChunkedMirror mirror;
        // 3 slots: slots {0, 2} managed by HostTier, slot {1} unmanaged (e.g., MTP draft layer).
        mirror.init(2, 3, rb, kMaxCtx, env.make_ops());
        const size_t group_bytes = 2 * static_cast<size_t>(layout.chunk_bytes);
        const int budget_mib = static_cast<int>((2 * group_bytes + (1u << 20) - 1) >> 20);
        TierLifecycle t0(mirror, 0, {0, 2}, budget_mib, kRing, 8, f0);
        TierLifecycle t1(mirror, 1, {0, 2}, budget_mib, kRing, 8, f1);
        require(t0.keep_chunks() == 2, "expected keep_ == 2");

        // Grow seq 0 to 10 chunks + 500 rows (82,420 rows).
        constexpr int64_t kRows = 10 * Archive::rows + 500;
        for (int64_t pos = 0; pos < kRows; pos += Archive::rows) {
            const int64_t end = std::min(kRows, pos + Archive::rows);
            t0.cover(pos, end, [] {});
            write_warm_rows(mirror, 0, {0, 1, 2}, pos, end - pos, 3003u);
            t0.trim(end, end, [] {});
        }
        verify_mirror_consistency(mirror, t0);
        require(t0.sealed_chunks() == 9, "expected 9 sealed chunks on seq 0");

        // Copy seq 0 -> seq 1 (managed slots tiered, unmanaged slot 1 copied warm).
        t1.copy_from(t0, kRows, [] {});
        for (int p = 0; p < mirror.n_planes(); ++p)
            mirror.copy_between_mirrors(0, 1, 1, p, 0, kRows);
        verify_mirror_consistency(mirror, t0);
        verify_mirror_consistency(mirror, t1);
        require(t1.sealed_chunks() == 9, "expected 9 sealed chunks on seq 1 after copy");

        // Diverge seq 0 at row 16,500 and seq 1 at row 50,000 with distinct patterns.
        t0.rewind(16500, [] {});
        t0.cover(16500, 36000, [] {});
        write_warm_rows(mirror, 0, {0, 1, 2}, 16500, 36000 - 16500, 4004u);
        t0.trim(36000, 36000, [] {});

        t1.rewind(50000, [] {});
        t1.cover(50000, 75000, [] {});
        write_warm_rows(mirror, 1, {0, 1, 2}, 50000, 75000 - 50000, 5005u);
        t1.trim(75000, 75000, [] {});

        verify_mirror_consistency(mirror, t0);
        verify_mirror_consistency(mirror, t1);

        for (int layer : {0, 2}) {
            verify_rows_via_export_and_gather(mirror, t0, layer, 0, 16500, 3003u);
            verify_rows_via_export_and_gather(mirror, t0, layer, 16500, 36000 - 16500, 4004u);
            verify_rows_via_export_and_gather(mirror, t1, layer, 0, 50000, 3003u);
            verify_rows_via_export_and_gather(mirror, t1, layer, 50000, 75000 - 50000, 5005u);
            verify_ring_restore_exact(mirror, t0, layer, 36000 - kRing, 36000, kRing, 4004u);
            verify_ring_restore_exact(mirror, t1, layer, 75000 - kRing, 75000, kRing, 5005u);
        }
        // Verify unmanaged slot 1 isolation across both sequences!
        for (int p = 0; p < mirror.n_planes(); ++p) {
            const size_t prow = mirror.plane_row_bytes(p);
            std::vector<uint8_t> buf(prow);
            mirror.copy_from_host_chunks(0, 1, p, 20000, 1, buf.data());
            require(check_row_pattern(buf.data(), prow, 4004u, 1, p, 20000), "unmanaged slot seq 0 mismatch");
            mirror.copy_from_host_chunks(1, 1, p, 20000, 1, buf.data());
            require(check_row_pattern(buf.data(), prow, 3003u, 1, p, 20000), "unmanaged slot seq 1 bled from seq 0");
            mirror.copy_from_host_chunks(1, 1, p, 60000, 1, buf.data());
            require(check_row_pattern(buf.data(), prow, 5005u, 1, p, 60000), "unmanaged slot seq 1 suffix mismatch");
        }

        // Copy empty (rows=0) must cleanly reset destination without affecting source.
        t0.copy_from(t1, 0, [] {});
        require(mirror.allocated_chunks(0) == 0 && t0.sealed_chunks() == 0, "copy_from(0) did not reset dest");
        verify_mirror_consistency(mirror, t0);
        verify_mirror_consistency(mirror, t1);
        verify_rows_via_export_and_gather(mirror, t1, 2, 0, 50000, 3003u);
    }
    require(env.live_allocs == 0 && env.live_tables == 0 && env.live_alloc_bytes == 0,
            "leaked allocations in isolation test");
    require(!std::filesystem::exists(f0) && !std::filesystem::exists(f1), "scratch files not cleaned");
    std::cout << "[PASS] Test 2 (" << (prec == Precision::fp16 ? "FP16" : "Q8")
              << "): multi-layer + unmanaged slot isolation and bounded copy_from\n";
}

// Test 3: Bounded-RAM load_rows (one-shot, 1024-row incremental slices with pos==0,
// prefix extension preserving sealed prefix, and sealed interior overwrite).
void test_bounded_load_rows(const std::filesystem::path& dir, Precision prec) {
    constexpr int64_t kMaxCtx = 16 * Archive::rows;
    constexpr int kRing = 4096;
    const BlockLayout layout{prec};
    const std::vector<size_t> rb = prec == Precision::fp16
        ? std::vector<size_t>{1024, 1024}
        : std::vector<size_t>{512, 512, 32, 32};
    const std::vector<int> layers{0, 1};
    const size_t group_bytes = layers.size() * static_cast<size_t>(layout.chunk_bytes);

    // Prepare flat source data for 12 chunks + 500 rows (98,804 rows).
    constexpr int64_t kTotalRows = 12 * Archive::rows + 500;
    auto build_source = [&](int64_t rows, int64_t row_base, uint32_t tag) {
        std::vector<std::array<std::vector<uint8_t>, 4>> data(layers.size());
        for (size_t li = 0; li < layers.size(); ++li) {
            for (int p = 0; p < layout.planes; ++p) {
                const size_t prow = rb[static_cast<size_t>(p)];
                data[li][static_cast<size_t>(p)].resize(static_cast<size_t>(rows) * prow);
                for (int64_t r = 0; r < rows; ++r) {
                    fill_row_pattern(data[li][static_cast<size_t>(p)].data() + static_cast<size_t>(r) * prow,
                                     prow, tag, layers[li], p, row_base + r);
                }
            }
        }
        return data;
    };
    auto plane_views = [&](const std::vector<std::array<std::vector<uint8_t>, 4>>& data, int64_t row_off) {
        std::vector<ConstPlanes> views(layers.size());
        for (size_t li = 0; li < layers.size(); ++li) {
            for (int p = 0; p < layout.planes; ++p) {
                views[li][static_cast<size_t>(p)] =
                    data[li][static_cast<size_t>(p)].data() + static_cast<size_t>(row_off) * rb[static_cast<size_t>(p)];
            }
        }
        return views;
    };

    const auto src_a = build_source(kTotalRows, 0, 6006u);
    const auto f0 = unique_scratch_file(dir, prec == Precision::fp16 ? "load-fp16" : "load-q8");
    MockHostEnv env;
    {
        HkChunkedMirror mirror;
        mirror.init(1, 2, rb, kMaxCtx, env.make_ops());
        const int budget_mib = static_cast<int>((2 * group_bytes + (1u << 20) - 1) >> 20);
        TierLifecycle tier(mirror, 0, layers, budget_mib, kRing, 8, f0);
        require(tier.keep_chunks() == 2, "expected keep_ == 2");

        // 3A: One-shot 13-chunk load_rows -> peak pinned RAM <= 2 chunk groups (never 13!).
        tier.load_rows(0, kTotalRows, layers, plane_views(src_a, 0), [] {});
        require(mirror.allocated_chunks(0) == 13, "one-shot load_rows allocated_chunks mismatch");
        require(tier.sealed_chunks() == 11, "one-shot load_rows must seal 11 chunks directly");
        require(tier.peak_live() <= 2 * group_bytes, "one-shot load_rows exceeded keep_ pinned budget");
        verify_mirror_consistency(mirror, tier);
        for (int layer : layers) {
            verify_rows_via_export_and_gather(mirror, tier, layer, 0, kTotalRows, 6006u);
            verify_ring_restore_exact(mirror, tier, layer, kTotalRows - kRing, kTotalRows, kRing, 6006u);
        }

        // 3B: Incremental non-aligned 1024-row slices after reset (pos_ == 0 throughout!).
        tier.reset([] {});
        env.reset_peak();
        const size_t peak_start = tier.peak_live();
        (void) peak_start;
        for (int64_t first = 0; first < kTotalRows; first += 1024) {
            const int64_t take = std::min<int64_t>(1024, kTotalRows - first);
            tier.load_rows(first, take, layers, plane_views(src_a, first), [] {});
            require(mirror.live_bytes() <= 3 * group_bytes,
                    "incremental load_rows exceeded bounded warm window");
        }
        require(mirror.allocated_chunks(0) == 13 && tier.sealed_chunks() == 11,
                "incremental load_rows final layout mismatch");
        verify_mirror_consistency(mirror, tier);
        for (int layer : layers)
            verify_rows_via_export_and_gather(mirror, tier, layer, 0, kTotalRows, 6006u);

        // 3C: Partial prefix extension (rewind to 45,000 then load [45,000, 98,804) with tag 7007).
        // Chunks 0..4 must remain untouched and sealed throughout!
        tier.rewind(45000, [] {});
        require(tier.sealed_chunks() == 5, "rewind to 45000 must keep chunks 0..4 sealed");
        const uint64_t restored_before = tier.archive()->stats().restored;
        const auto src_b = build_source(kTotalRows - 45000, 45000, 7007u);
        tier.load_rows(45000, kTotalRows - 45000, layers, plane_views(src_b, 0), [] {});
        require(tier.archive()->stats().restored == restored_before,
                "prefix extension must never unseal chunks 0..4");
        require(mirror.live_bytes() <= 2 * group_bytes,
                "prefix extension exceeded keep_ budget");
        verify_mirror_consistency(mirror, tier);
        for (int layer : layers) {
            verify_rows_via_export_and_gather(mirror, tier, layer, 0, 45000, 6006u);
            verify_rows_via_export_and_gather(mirror, tier, layer, 45000, kTotalRows - 45000, 7007u);
        }

        // 3D: Interior overwrite straddling sealed chunks [20000, 35000) + full sealed chunk 1 [8192, 16384).
        const auto src_mid = build_source(15000, 20000, 8008u);
        tier.load_rows(20000, 15000, layers, plane_views(src_mid, 0), [] {});
        verify_mirror_consistency(mirror, tier);
        require(tier.is_sealed(0) && tier.is_sealed(1) && tier.is_sealed(5) && tier.is_sealed(10),
                "unrelated sealed chunks must stay sealed during interior overwrite");
        for (int layer : layers) {
            verify_rows_via_export_and_gather(mirror, tier, layer, 16384, 20000 - 16384, 6006u);
            verify_rows_via_export_and_gather(mirror, tier, layer, 20000, 15000, 8008u);
            verify_rows_via_export_and_gather(mirror, tier, layer, 35000, 45000 - 35000, 6006u);
        }

        const auto src_c1 = build_source(Archive::rows, Archive::rows, 9009u);
        tier.load_rows(Archive::rows, Archive::rows, layers, plane_views(src_c1, 0), [] {});
        verify_mirror_consistency(mirror, tier);
        for (int layer : layers)
            verify_rows_via_export_and_gather(mirror, tier, layer, Archive::rows, Archive::rows, 9009u);
    }
    require(env.live_allocs == 0 && env.live_tables == 0 && env.live_alloc_bytes == 0,
            "leaked allocations in load_rows test");
    require(!std::filesystem::exists(f0), "scratch file not reclaimed");
    std::cout << "[PASS] Test 3 (" << (prec == Precision::fp16 ? "FP16" : "Q8")
              << "): one-shot, incremental, extension, and interior load_rows\n";
}

// Test 4: Failure remediation — OOM, device table upload failures, fence failures,
// and clean post-failure recovery with zero leaks or half-sealed split states.
void test_failure_remediation(const std::filesystem::path& dir) {
    constexpr int64_t kMaxCtx = 16 * Archive::rows;
    constexpr int kRing = 4096;
    const BlockLayout q8{Precision::q8};
    const std::vector<size_t> rb{512, 512, 32, 32};
    const std::vector<int> layers{0, 1};
    const size_t group_bytes = layers.size() * static_cast<size_t>(q8.chunk_bytes);

    MockHostEnv env;
    const auto f0 = unique_scratch_file(dir, "fail-s0");
    const auto f1 = unique_scratch_file(dir, "fail-s1");
    {
        HkChunkedMirror mirror;
        mirror.init(2, 2, rb, kMaxCtx, env.make_ops());
        const int budget_mib = static_cast<int>((2 * group_bytes + (1u << 20) - 1) >> 20);
        TierLifecycle t0(mirror, 0, layers, budget_mib, kRing, 8, f0);
        TierLifecycle t1(mirror, 1, layers, budget_mib, kRing, 8, f1);

        // Populate seq 0 with 10 chunks (8 sealed, 2 warm).
        for (int c = 0; c < 10; ++c) {
            const int64_t pos = static_cast<int64_t>(c) * Archive::rows;
            t0.cover(pos, pos + Archive::rows, [] {});
            write_warm_rows(mirror, 0, layers, pos, Archive::rows, 1111u);
            t0.trim(pos + Archive::rows, pos + Archive::rows, [] {});
        }
        verify_mirror_consistency(mirror, t0);
        require(t0.sealed_chunks() == 8, "expected 8 sealed chunks");

        // 4A: Fence failure leaves state untouched.
        bool caught = false;
        try {
            t0.rewind(20000, [] { throw std::runtime_error("simulated stream fence error"); });
        } catch (const std::runtime_error&) {
            caught = true;
        }
        require(caught && t0.sealed_chunks() == 8 && mirror.allocated_chunks(0) == 10,
                "fence error mutated state");
        verify_mirror_consistency(mirror, t0);

        // 4B: Upload failure during release_excess inside rewind -> rollback leaves everything intact!
        env.fail_upload_at = env.upload_calls + 3;
        caught = false;
        try {
            t0.rewind(20000, [] {});
        } catch (const std::runtime_error&) {
            caught = true;
        }
        env.fail_upload_at = -1;
        require(caught && t0.sealed_chunks() == 8 && mirror.allocated_chunks(0) == 10,
                "failed release_excess inside rewind mutated tier state");
        verify_mirror_consistency(mirror, t0);

        // 4C: OOM during copy_from warm allocation -> seq 0 intact, seq 1 cleanly reset, retry succeeds!
        env.fail_alloc_at = env.alloc_calls + 5;
        caught = false;
        try {
            t1.copy_from(t0, 10 * Archive::rows, [] {});
        } catch (const HkMirrorOutOfMemory&) {
            caught = true;
        }
        env.fail_alloc_at = -1;
        require(caught, "expected HkMirrorOutOfMemory on copy_from");
        require(mirror.allocated_chunks(1) == 0 && t1.sealed_chunks() == 0,
                "failed copy_from did not cleanly reset destination");
        verify_mirror_consistency(mirror, t0);
        verify_mirror_consistency(mirror, t1);
        verify_rows_via_export_and_gather(mirror, t0, 0, 0, 10 * Archive::rows, 1111u);

        // 4D: Upload failure during copy_from -> same clean rollback, then retry succeeds!
        env.fail_upload_at = env.upload_calls + 2;
        caught = false;
        try {
            t1.copy_from(t0, 10 * Archive::rows, [] {});
        } catch (const std::runtime_error&) {
            caught = true;
        }
        env.fail_upload_at = -1;
        require(caught && mirror.allocated_chunks(1) == 0 && t1.sealed_chunks() == 0,
                "upload failure in copy_from left dirty destination");
        verify_mirror_consistency(mirror, t0);
        verify_mirror_consistency(mirror, t1);

        // Retry copy_from -> must succeed cleanly and match byte-for-byte!
        t1.copy_from(t0, 10 * Archive::rows, [] {});
        require(mirror.allocated_chunks(1) == 10 && t1.sealed_chunks() == 8, "copy_from retry failed");
        verify_mirror_consistency(mirror, t1);
        for (int layer : layers)
            verify_rows_via_export_and_gather(mirror, t1, layer, 0, 10 * Archive::rows, 1111u);

        // 4E: Zero-spike pool reuse check + OOM mid-layer during partial-chunk restore in rewind!
        // Step 1: With 1 warm chunk on seq 1, releasing chunk 8 feeds free_pool_ with all 8 planes
        // needed to restore chunk 2 -> ZERO new OS alloc_chunk calls!
        t1.rewind(9 * Archive::rows, [] {});  // seq 1: 8 sealed + 1 warm (chunk 8)
        t0.cover(10 * Archive::rows, 11 * Archive::rows, [] {});
        write_warm_rows(mirror, 0, layers, 10 * Archive::rows, Archive::rows, 1111u);
        require(mirror.pooled_chunks() == 0, "expected free_pool_ drained before pool-reuse rewind");
        const int allocs_before_pool_rewind = env.alloc_calls;
        t1.rewind(7 * Archive::rows + 123, [] {});
        require(env.alloc_calls == allocs_before_pool_rewind,
                "rewind from warm chunk must reuse released pool chunks with zero extra OS allocations");
        require(mirror.allocated_chunks(1) == 8 && t1.sealed_chunks() == 7 && !t1.is_sealed(7),
                "pool-reuse rewind state mismatch");
        verify_mirror_consistency(mirror, t1);

        // Step 2: Rewind seq 1 to exact boundary (0 warm chunks), drain free_pool_, then inject
        // mid-chunk OOM (after layer 0's 4 planes succeed, fail on layer 1's plane 0) -> ZERO split state!
        t1.rewind(7 * Archive::rows, [] {});  // drops chunk 7 into free_pool_
        t0.cover(11 * Archive::rows, 12 * Archive::rows, [] {});
        write_warm_rows(mirror, 0, layers, 11 * Archive::rows, Archive::rows, 1111u);
        require(mirror.pooled_chunks() == 0, "expected free_pool_ drained before OOM rewind");
        env.fail_alloc_at = env.alloc_calls + 5;
        caught = false;
        try {
            t1.rewind(20000, [] {});
        } catch (const HkMirrorOutOfMemory&) {
            caught = true;
        }
        env.fail_alloc_at = -1;
        require(caught, "expected OOM during rewind partial-chunk restore");
        // Dead chunks 3..6 dropped, chunk 2 remains cleanly sealed across BOTH layers (zero split state!).
        require(mirror.allocated_chunks(1) == 3 && t1.sealed_chunks() == 3 && t1.is_sealed(2),
                "rewind OOM left split or inconsistent chunk 2 state");
        verify_mirror_consistency(mirror, t1);

        // Retry rewind(20000) -> succeeds cleanly!
        t1.rewind(20000, [] {});
        require(mirror.allocated_chunks(1) == 3 && t1.sealed_chunks() == 2 && !t1.is_sealed(2),
                "rewind retry failed after OOM recovery");
        verify_mirror_consistency(mirror, t1);
        for (int layer : layers)
            verify_rows_via_export_and_gather(mirror, t1, layer, 0, 20000, 1111u);

        // 4F: Upload failure during restore_kv_chunk inside rewind(10000) -> chunk 1 stays sealed cleanly!
        // release_excess releases chunk 2 (1 upload per plane = 8 uploads), then restore_kv_chunk uploads 8 more.
        env.fail_upload_at = env.upload_calls + 10;
        caught = false;
        try {
            t1.rewind(10000, [] {});
        } catch (const std::runtime_error&) {
            caught = true;
        }
        env.fail_upload_at = -1;
        require(caught && mirror.allocated_chunks(1) == 2 && t1.sealed_chunks() == 2 && t1.is_sealed(1),
                "upload failure during restore_kv_chunk left inconsistent state");
        verify_mirror_consistency(mirror, t1);
        t1.rewind(10000, [] {});
        require(mirror.allocated_chunks(1) == 2 && t1.sealed_chunks() == 1 && !t1.is_sealed(1),
                "rewind retry after upload failure failed");
        verify_mirror_consistency(mirror, t1);
        for (int layer : layers)
            verify_rows_via_export_and_gather(mirror, t1, layer, 0, 10000, 1111u);

        // 4G: OOM & upload failure during load_rows and cover -> existing prefix preserved, retry succeeds!
        std::vector<std::array<std::vector<uint8_t>, 4>> ext(layers.size());
        std::vector<ConstPlanes> ext_views(layers.size());
        for (size_t li = 0; li < layers.size(); ++li) {
            for (int p = 0; p < 4; ++p) {
                ext[li][static_cast<size_t>(p)].resize(static_cast<size_t>(Archive::rows) * rb[static_cast<size_t>(p)],
                                                       static_cast<uint8_t>(42 + li * 4 + p));
                ext_views[li][static_cast<size_t>(p)] = ext[li][static_cast<size_t>(p)].data();
            }
        }
        // Drain pool first via t0, then fail alloc on load_rows chunk 2.
        t0.cover(12 * Archive::rows, 13 * Archive::rows, [] {});
        write_warm_rows(mirror, 0, layers, 12 * Archive::rows, Archive::rows, 1111u);
        require(mirror.pooled_chunks() == 0, "expected free_pool_ drained before load_rows OOM");
        env.fail_alloc_at = env.alloc_calls + 2;
        caught = false;
        try {
            t1.load_rows(2 * Archive::rows, Archive::rows, layers, ext_views, [] {});
        } catch (const HkMirrorOutOfMemory&) {
            caught = true;
        }
        env.fail_alloc_at = -1;
        require(caught && mirror.allocated_chunks(1) == 2 && t1.sealed_chunks() == 1,
                "load_rows OOM corrupted existing prefix state");
        verify_mirror_consistency(mirror, t1);
        for (int layer : layers)
            verify_rows_via_export_and_gather(mirror, t1, layer, 0, 10000, 1111u);

        // Upload failure during cover -> rollback preserves state, retry succeeds!
        env.fail_upload_at = env.upload_calls + 2;
        caught = false;
        try {
            t1.cover(2 * Archive::rows, 3 * Archive::rows, [] {});
        } catch (const std::runtime_error&) {
            caught = true;
        }
        env.fail_upload_at = -1;
        require(caught && mirror.allocated_chunks(1) == 2 && t1.sealed_chunks() == 1,
                "cover upload failure corrupted state");
        verify_mirror_consistency(mirror, t1);
        t1.load_rows(2 * Archive::rows, Archive::rows, layers, ext_views, [] {});
        require(mirror.allocated_chunks(1) == 3, "load_rows retry failed after OOM/upload error");
        verify_mirror_consistency(mirror, t1);

        // 4H: Upload failure during reset() -> rollback leaves tier intact; retry resets cleanly!
        env.fail_upload_at = env.upload_calls + 2;
        caught = false;
        try {
            t0.reset([] {});
        } catch (const std::runtime_error&) {
            caught = true;
        }
        env.fail_upload_at = -1;
        require(caught && t0.sealed_chunks() > 0 && mirror.allocated_chunks(0) == 13,
                "failed reset mutated tier state");
        verify_mirror_consistency(mirror, t0);
        t0.reset([] {});
        require(t0.sealed_chunks() == 0 && mirror.allocated_chunks(0) == 0, "reset retry failed");
        verify_mirror_consistency(mirror, t0);
    }
    require(env.live_allocs == 0 && env.live_tables == 0 && env.live_alloc_bytes == 0,
            "leaked allocations after failure remediation test");
    require(!std::filesystem::exists(f0) && !std::filesystem::exists(f1), "scratch files not cleaned");
    std::cout << "[PASS] Test 4: failure remediation (OOM, upload error, fence error, clean retries)\n";
}

}  // namespace

int main() {
    // Exercise ReuseWindow alongside Archive throughout all lifecycle tests.
    // Note: POSIX setenv for cross-platform reuse window coverage.
#if defined(_WIN32)
    _putenv_s("MOE_TURBO_KV_REUSE_MIB", "8");
    _putenv_s("MOE_TURBO_KV_IO_SPAN", "16");
#else
    setenv("MOE_TURBO_KV_REUSE_MIB", "8", 1);
    setenv("MOE_TURBO_KV_IO_SPAN", "16", 1);
#endif
    const auto stamp = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto dir = std::filesystem::current_path() / ("moe-turbo-kv-lifecycle-" + std::to_string(stamp));
    std::filesystem::create_directories(dir);
    try {
        test_full_1m_context_and_repeated_rollbacks(dir);
        test_multi_layer_isolation_and_copy(dir, Precision::q8);
        test_multi_layer_isolation_and_copy(dir, Precision::fp16);
        test_bounded_load_rows(dir, Precision::q8);
        test_bounded_load_rows(dir, Precision::fp16);
        test_failure_remediation(dir);
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        throw;
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::cout << "All KV lifecycle tests passed.\n";
    return 0;
}
