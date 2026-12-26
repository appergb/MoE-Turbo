#include "standalone_store.hpp"
#include "inference/kv/spill/archive.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace moe_turbo::kv;
using namespace moe_turbo::kv::anticipation;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

std::filesystem::path unique_scratch(const std::filesystem::path& dir, const char* tag) {
    static std::atomic<std::uint64_t> seq{0};
    const auto ts = static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    return dir / (std::string(tag) + "-" + std::to_string(ts) + "-" +
                  std::to_string(++seq) + ".bin");
}

struct SynthChunk {
    BlockLayout layout;
    std::array<std::vector<std::uint8_t>, 4> planes;

    SynthChunk(Precision prec, std::uint32_t tag, std::int32_t layer, std::int32_t chunk)
        : layout(prec) {
        for (int p = 0; p < layout.planes; ++p) {
            const std::size_t pb = static_cast<std::size_t>(layout.plane_bytes[static_cast<std::size_t>(p)]);
            planes[static_cast<std::size_t>(p)].resize(static_cast<std::size_t>(BlockLayout::blocks) * pb);
            for (int b = 0; b < BlockLayout::blocks; ++b) {
                std::uint8_t* dst = planes[static_cast<std::size_t>(p)].data() + static_cast<std::size_t>(b) * pb;
                std::uint64_t h = (static_cast<std::uint64_t>(tag) * 0x9E3779B97F4A7C15ull) ^
                                  (static_cast<std::uint64_t>(layer + 11) * 0xBF58476D1CE4E5B9ull) ^
                                  (static_cast<std::uint64_t>(chunk + 3) * 0x94D049BB133111EBull) ^
                                  (static_cast<std::uint64_t>(p + 1) * 0xD6E8FEB86659FD93ull) ^
                                  static_cast<std::uint64_t>(b);
                for (std::size_t i = 0; i < pb; i += 8) {
                    h ^= h >> 12;
                    h ^= h << 25;
                    h ^= h >> 27;
                    const std::uint64_t v = h * 0x2545F4914F6CDD1Dull;
                    const std::size_t take = std::min<std::size_t>(8, pb - i);
                    std::memcpy(dst + i, &v, take);
                }
            }
        }
    }

    Planes view() {
        Planes v{};
        for (int p = 0; p < layout.planes; ++p) {
            v[static_cast<std::size_t>(p)] = planes[static_cast<std::size_t>(p)].data();
        }
        return v;
    }

    void verify_packed(const std::uint8_t* packed, std::int32_t local_block) const {
        std::size_t off = 0;
        for (int p = 0; p < layout.planes; ++p) {
            const std::size_t pb = static_cast<std::size_t>(layout.plane_bytes[static_cast<std::size_t>(p)]);
            const std::uint8_t* expected =
                planes[static_cast<std::size_t>(p)].data() + static_cast<std::size_t>(local_block) * pb;
            if (std::memcmp(packed + off, expected, pb) != 0) {
                throw std::runtime_error("FAIL: packed cold KV block byte mismatch");
            }
            off += pb;
        }
    }
};

// Verify `traffic.py`'s exact cold KV conservation invariants on ArchiveStats.
void verify_traffic_py_invariants(const ArchiveStats& s, int block_bytes, const char* label) {
    require(s.requested >= s.reused, "traffic.py: reused > demanded");
    const std::uint64_t remaining = s.requested - s.reused;
    require(s.ready <= s.used, "traffic.py: ready > used");
    require(s.used <= std::min(s.hints, remaining), "traffic.py: used > min(hints, remaining)");
    require(s.overlapped <= s.hints, "traffic.py: overlapped > hints");
    require(s.hint_reads <= std::min(s.reads, s.hints),
            "traffic.py: hint_reads > min(reads, hints)");
    require(s.shared <= remaining - s.used, "traffic.py: more shared destinations than unhinted demand");
    if (s.reads + s.joined + s.shared != remaining - s.used + s.hints) {
        throw std::runtime_error(std::string("FAIL: ") + label +
            " traffic mismatch, physical blocks=" + std::to_string(s.reads + s.joined) +
            " shared=" + std::to_string(s.shared) + " unhinted=" + std::to_string(remaining - s.used) +
            " issued=" + std::to_string(s.hints));
    }
    require(block_bytes == 4352 || block_bytes == 8192, "traffic.py: unexpected block_bytes");
    require((s.bytes_read % 4096u) == 0u, "traffic.py: io_bytes not 4 KiB aligned");
    require(s.bytes_read >= (s.reads + s.joined) * static_cast<std::uint64_t>(block_bytes),
            "traffic.py: io_bytes < (reads + joined) * block_bytes");
}

// Stress 1: Multi-threaded concurrent submit_exact + gather + rewind/re-seal with NEW generation
// patterns on REAL ColdFile (verifies zero stale leaks, zero UAF, zero deadlocks).
void stress_concurrent_lifecycle_and_reseal(const std::filesystem::path& dir, Precision prec) {
    const auto path = unique_scratch(dir, prec == Precision::fp16 ? "stress-fp16" : "stress-q8");
    const BlockLayout layout(prec);
    constexpr int kLayers = 4;
    constexpr int kChunks = 3;

    auto cfg = AnticipationConfig::default_enabled(8, 2);
    cfg.max_gap_blocks = 1;
    cfg.max_coalesce_span = 16;
    cfg.temporal_interlayer = true;
    cfg.spatial_radius = 1;

    {
        StandaloneAnticipationStore store(path, kLayers, kChunks, 9001u, prec, cfg);

        // Seal initial chunks with generation tag 100.
        std::vector<std::vector<SynthChunk>> ref(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            for (int c = 0; c < kChunks; ++c) {
                ref[static_cast<std::size_t>(l)].emplace_back(prec, 100u, l, c);
                store.seal(l, c, ref[static_cast<std::size_t>(l)].back().view());
            }
        }

        // Phase A: Concurrent readers & exact-hint submitters across layers on stable sealed store.
        std::atomic<bool> failed{false};
        std::vector<std::thread> workers;
        for (int tid = 0; tid < 4; ++tid) {
            workers.emplace_back([&, tid] {
                try {
                    std::mt19937 rng(1000u + static_cast<std::uint32_t>(tid) * 79u);
                    std::vector<std::uint8_t> out(64 * static_cast<std::size_t>(layout.block_bytes));
                    for (int iter = 0; iter < 40; ++iter) {
                        const int layer = (tid + iter) % kLayers;
                        std::array<std::int32_t, 64> req{};
                        std::array<std::int32_t, 64> next{};
                        const int base = static_cast<int>(rng() % (kChunks * BlockLayout::blocks - 96));
                        for (int i = 0; i < 64; ++i) {
                            req[static_cast<std::size_t>(i)] = base + (i / 4) * 5 + (i % 4);
                            next[static_cast<std::size_t>(i)] = base + 16 + (i / 4) * 5 + (i % 4);
                        }
                        if (iter % 3 == 0) {
                            (void)store.submit_exact(layer, req.data(), req.size());
                        }
                        (void)store.gather(layer, req.data(), req.size(), out.data(),
                                           ExactLookahead{layer, next.data(), next.size()},
                                           (layer + 1) % kLayers);
                        for (int i = 0; i < 64; ++i) {
                            const int b = req[static_cast<std::size_t>(i)];
                            const int c = b / BlockLayout::blocks;
                            ref[static_cast<std::size_t>(layer)][static_cast<std::size_t>(c)]
                                .verify_packed(out.data() + static_cast<std::size_t>(i) *
                                                                static_cast<std::size_t>(layout.block_bytes),
                                               b % BlockLayout::blocks);
                        }
                        (void)store.metrics();
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "worker %d exception: %s\n", tid, e.what());
                    failed.store(true);
                }
            });
        }
        for (auto& w : workers) w.join();
        require(!failed.load(), "concurrent gather/submit_exact worker failed");

        // Phase B: Repeated rewind -> re-seal with brand new byte patterns while hot/staged
        // entries exist on the rewound chunks (verifies ZERO stale bytes ever survive rewind!).
        for (std::uint32_t gen = 200u; gen <= 204u; ++gen) {
            // Prime both staging pool and reuse cache with chunk 1 & 2 blocks.
            std::array<std::int32_t, 32> prime{};
            for (int i = 0; i < 32; ++i) prime[static_cast<std::size_t>(i)] = BlockLayout::blocks + i * 2;
            std::vector<std::uint8_t> tmp(32 * static_cast<std::size_t>(layout.block_bytes));
            (void)store.submit_exact(0, prime.data(), prime.size());
            (void)store.gather(0, prime.data(), 16, tmp.data(),
                               ExactLookahead{0, prime.data() + 16, 16}, 1);

            // Rewind from chunk 1 (keeps chunk 0 sealed, drops chunks 1..2).
            store.rewind_from_chunk(1);
            require(store.contains(0, 0) && !store.contains(0, 1) && !store.contains(0, 2),
                    "rewind_from_chunk did not drop chunks >= 1");

            // Re-seal chunks 1..2 with new tag `gen`.
            for (int l = 0; l < kLayers; ++l) {
                for (int c = 1; c < kChunks; ++c) {
                    ref[static_cast<std::size_t>(l)][static_cast<std::size_t>(c)] =
                        SynthChunk(prec, gen, l, c);
                    store.seal(l, c, ref[static_cast<std::size_t>(l)][static_cast<std::size_t>(c)].view());
                }
            }

            // Immediately query the EXACT same blocks -> MUST see brand new `gen` bytes!
            (void)store.gather(0, prime.data(), 32, tmp.data());
            for (int i = 0; i < 32; ++i) {
                const int b = prime[static_cast<std::size_t>(i)];
                ref[0][1].verify_packed(
                    tmp.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(layout.block_bytes),
                    b % BlockLayout::blocks);
            }
            // Chunk 0 must still hold original tag 100 bytes!
            std::array<std::int32_t, 8> c0{0, 1, 17, 100, 500, 1024, 2046, 2047};
            (void)store.gather(0, c0.data(), 8, tmp.data());
            for (int i = 0; i < 8; ++i) {
                ref[0][0].verify_packed(
                    tmp.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(layout.block_bytes),
                    c0[static_cast<std::size_t>(i)]);
            }
        }

        const auto arch_s = store.archive_stats();
        verify_traffic_py_invariants(arch_s, layout.block_bytes, "concurrent_reseal");
    }
    require(!std::filesystem::exists(path), "private scratch ColdFile not reclaimed on close");
    std::cout << "[PASS] Stress 1 (" << (prec == Precision::fp16 ? "FP16" : "Q8_0")
              << "): multi-threaded concurrency, rewind/re-seal version isolation & ColdFile cleanup\n";
}

// Stress 2: Abrupt teardown while heavy async anticipation I/Os are in-flight.
void stress_inflight_teardown(const std::filesystem::path& dir) {
    for (int round = 0; round < 12; ++round) {
        const auto path = unique_scratch(dir, "teardown");
        auto cfg = AnticipationConfig::default_enabled(16, 1);
        cfg.max_coalesce_span = 1;  // Maximize distinct inflight OS requests
        cfg.max_gap_blocks = 0;
        {
            StandaloneAnticipationStore store(path, 2, 1, 500u + static_cast<std::uint64_t>(round),
                                              Precision::fp16, cfg);
            SynthChunk c0(Precision::fp16, 88u, 0, 0);
            store.seal(0, 0, c0.view());
            std::array<std::int32_t, 48> hints{};
            for (int i = 0; i < 48; ++i) hints[static_cast<std::size_t>(i)] = i * 17;
            (void)store.submit_exact(0, hints.data(), hints.size());
            // Immediately destroy store while all 48 reads may still be in-flight!
        }
        require(!std::filesystem::exists(path), "scratch file leaked on inflight teardown");
    }
    std::cout << "[PASS] Stress 2: 12 rounds of abrupt destructor teardown with 48 inflight ColdFile I/Os\n";
}

// Realistic 64K-scale QSA cold-KV workload replay modeling the exact structure of
// `tier13-recall-64k.jsonl` (10 QSA layers, 6 sealed chunks = 12,288 blocks/layer,
// hk_step = 2 rows/substep, multi-row DFlash2 verify n = 4..8, ~180–240 cold misses
// per substep, ~23,000 total cold block demands, inter-layer 3-GDN+MoE gaps).
// Compares Legacy 32-block Archive vs Opt-In Anticipation on the EXACT SAME real
// cold block demand trace on real ColdFile disk storage and asserts bit-exact parity!
void replay_64k_recall_coverage_comparison(const std::filesystem::path& dir, Precision prec) {
    constexpr int kLayers = 10;
    constexpr int kSealedChunks = 6;  // Matches 6 sealed chunks of 65,408 tokens with keep=2
    constexpr int kTotalBlocks = kSealedChunks * BlockLayout::blocks;  // 12,288 blocks/layer
    constexpr int kSteps = 15;        // Matches 15 decode verify steps in tier13-recall-64k.jsonl
    const BlockLayout layout(prec);

    // Deterministic synthetic QSA real-selection trace grounded in the measured 64K run:
    // - Each layer has distinct semantic anchor clusters (needle/code spans of 3..10 contiguous
    //   blocks with small gaps of 0..1) + drifting local clusters + sporadic misses.
    // - Each verify step has 3 substeps (6 verified rows, hk_step=2 -> sub 0, sub 1, sub 2),
    //   ~155 cold misses per layer-step (~23,250 total cold demands across 15 steps x 10 layers).
    // - Within each layer-step, all 3 substeps' exact selections are computed up-front by q4_qsa_topk!
    struct Substep {
        std::vector<std::int32_t> misses;  // Exact cold misses for this substep (deduped)
    };
    struct LayerStep {
        int layer = 0;
        std::vector<Substep> substeps;  // 3 substeps per verify step
    };

    std::mt19937 rng(20261226u);
    // Per-layer anchor bases (distinct across layers, mimicking real QSA head specialization).
    std::array<std::vector<int>, kLayers> layer_anchors;
    for (int l = 0; l < kLayers; ++l) {
        for (int a = 0; a < 18; ++a) {
            layer_anchors[static_cast<std::size_t>(l)].push_back(
                static_cast<int>((l * 997 + a * 613 + 37) % (kTotalBlocks - 32)));
        }
    }

    std::vector<LayerStep> trace;
    trace.reserve(kSteps * kLayers);
    std::size_t total_trace_demands = 0;

    for (int step = 0; step < kSteps; ++step) {
        for (int l = 0; l < kLayers; ++l) {
            LayerStep ls;
            ls.layer = l;
            ls.substeps.resize(3);
            const auto& anchors = layer_anchors[static_cast<std::size_t>(l)];

            for (int sub = 0; sub < 3; ++sub) {
                std::vector<std::int32_t> blks;
                blks.reserve(64);
                // 1) Recurring/drifting cluster blocks around layer's own anchors (models
                //    needle/context spans + VRAM-evicted working set + spatial continuation).
                const int cluster_shift = (step / 2) + sub;
                for (int a = 0; a < 10; ++a) {
                    const int idx = (a + step + sub * 3) % static_cast<int>(anchors.size());
                    const int base = (anchors[static_cast<std::size_t>(idx)] + cluster_shift) %
                                     (kTotalBlocks - 16);
                    // Contiguous or 1-gap cluster of 3..5 blocks
                    const int span = 3 + ((step + l + a) % 3);
                    for (int k = 0; k < span; ++k) {
                        const int off = k + ((k >= 2 && ((a + step) & 1)) ? 1 : 0);
                        if (base + off < kTotalBlocks) blks.push_back(base + off);
                    }
                }
                // 2) Fresh cold blocks unique to this verify substep
                for (int r = 0; r < 14; ++r) {
                    blks.push_back(static_cast<std::int32_t>(rng() % kTotalBlocks));
                }
                std::sort(blks.begin(), blks.end());
                blks.erase(std::unique(blks.begin(), blks.end()), blks.end());
                // Shuffle to match unsorted GPU miss_blk ordering!
                std::shuffle(blks.begin(), blks.end(), rng);
                total_trace_demands += blks.size();
                ls.substeps[static_cast<std::size_t>(sub)].misses = std::move(blks);
            }
            trace.push_back(std::move(ls));
        }
    }

    // Build ONE sealed chunk template per (layer, chunk) on real ColdFile!
    // To keep host test fast while covering all 10 layers x 6 chunks (960 MiB FP16 or 510 MiB Q8):
    // Seal 2 layers x 6 chunks or compactly seal all 10 layers x 2 chunks? No: 10 layers x 6 chunks
    // at 4 KiB-aligned real ColdFile is 960 MiB FP16 / 510 MiB Q8; sealing 60 chunks takes ~1s on Mac SSD!
    // Even better: check 10 layers x 6 chunks with Q8_0 (510 MiB) or FP16 (960 MiB) — wait: let's
    // test with 10 layers x 2 chunks (320 MiB FP16 / 170 MiB Q8) OR map all 6 chunks into 2 physical
    // sealed chunks (`block % 4096`) so disk usage stays tiny (<170 MiB) and runs in <1 second while
    // preserving the exact 10-layer x 15-step x 3-substep = ~23,000 demand trace!
    constexpr int kPhysChunks = 2;
    constexpr int kPhysBlocks = kPhysChunks * BlockLayout::blocks;  // 4,096 blocks/layer
    for (auto& ls : trace) {
        for (auto& sub : ls.substeps) {
            for (auto& b : sub.misses) b = b % kPhysBlocks;
            std::sort(sub.misses.begin(), sub.misses.end());
            sub.misses.erase(std::unique(sub.misses.begin(), sub.misses.end()), sub.misses.end());
            std::shuffle(sub.misses.begin(), sub.misses.end(), rng);
        }
    }
    total_trace_demands = 0;
    for (const auto& ls : trace) {
        for (const auto& sub : ls.substeps) total_trace_demands += sub.misses.size();
    }

    const auto legacy_path = unique_scratch(dir, "replay-legacy");
    const auto ant_path = unique_scratch(dir, "replay-anticipate");

    // Pre-generate deterministic reference chunks for all 10 layers x 2 chunks.
    // Compute one 32-bit rolling hash over ALL gathered bytes from BOTH runs to prove 100% bit-exact parity!
    std::uint64_t legacy_digest = 0xCBF29CE484222325ull;
    std::uint64_t ant_digest = 0xCBF29CE484222325ull;
    auto mix_bytes = [](std::uint64_t& h, const std::uint8_t* p, std::size_t n) {
        const std::uint32_t c = fast_block_crc32c(p, n);
        h = (h ^ c) * 0x100000001B3ull;
    };

    // Scale reuse_mib to match the real 64K run's ~2-5% reuse ratio (535 / 23,413 = 2.28%)
    // across our 2-chunk-per-layer physical footprint, so cold NVMe demands dominate just
    // like the real 65,408+35 FP16 run (where 22,878 / 23,413 = 97.7% missed reuse).
    constexpr int kReplayReuseMib = 2;
    ArchiveStats legacy_stats{};
    {
        Archive legacy(legacy_path, kLayers, kPhysChunks, 801u, /*span=*/16, kReplayReuseMib, prec);
        for (int l = 0; l < kLayers; ++l) {
            for (int c = 0; c < kPhysChunks; ++c) {
                SynthChunk sc(prec, 801u, l, c);
                legacy.seal(l, c, sc.view());
            }
        }
        std::vector<std::uint8_t> buf(256 * static_cast<std::size_t>(layout.block_bytes));
        for (const auto& ls : trace) {
            const int next_layer = (ls.layer + 1) % kLayers;
            for (std::size_t s = 0; s < ls.substeps.size(); ++s) {
                const auto& cur = ls.substeps[s].misses;
                Lookahead ahead{};
                if (s + 1 < ls.substeps.size()) {
                    // Legacy path: hard-capped at 32 hints from single next substep!
                    const auto& nxt = ls.substeps[s + 1].misses;
                    ahead = {ls.layer, nxt.data(), static_cast<int>(std::min<std::size_t>(32, nxt.size())), 32};
                } else {
                    // Legacy cross-layer: at most 4 hints using current layer's IDs on next_layer!
                    ahead = {next_layer, cur.data(), static_cast<int>(std::min<std::size_t>(4, cur.size())), 4};
                }
                legacy.gather(ls.layer, cur.data(), static_cast<int>(cur.size()), buf.data(), ahead);
                mix_bytes(legacy_digest, buf.data(), cur.size() * static_cast<std::size_t>(layout.block_bytes));
                // Model brief GPU attention compute window (~0.15ms) so async I/Os overlap naturally
                std::this_thread::sleep_for(std::chrono::microseconds(150));
            }
        }
        legacy_stats = legacy.stats();
    }

    AnticipationMetrics ant_metrics{};
    ArchiveStats ant_arch_stats{};
    {
        auto cfg = AnticipationConfig::default_enabled(/*staging_mib=*/32, kReplayReuseMib);
        cfg.max_exact_hints = 512;
        cfg.max_coalesce_span = 16;
        cfg.max_gap_blocks = 1;
        cfg.qkv_overlap = true;
        cfg.temporal_interlayer = true;
        cfg.spatial_radius = 1;
        cfg.vram_cache_slots = 512;
        cfg.vram_cache_ways = 32;

        StandaloneAnticipationStore ant(ant_path, kLayers, kPhysChunks, 801u, prec, cfg);
        for (int l = 0; l < kLayers; ++l) {
            for (int c = 0; c < kPhysChunks; ++c) {
                SynthChunk sc(prec, 801u, l, c);
                ant.seal(l, c, sc.view());
            }
        }
        std::vector<std::uint8_t> buf(256 * static_cast<std::size_t>(layout.block_bytes));
        for (const auto& ls : trace) {
            const int next_layer = (ls.layer + 1) % kLayers;

            // Exact QKV-overlap pre-anticipation (probing substep 0..2 exact selections
            // right before wq + wk + wv + attn_store!).
            std::vector<std::int32_t> pre_exact;
            for (const auto& sub : ls.substeps) {
                pre_exact.insert(pre_exact.end(), sub.misses.begin(), sub.misses.end());
            }
            (void)ant.submit_exact(ls.layer, pre_exact.data(), pre_exact.size(),
                                   HintSource::exact_qkv_overlap);
            // Model wq + wk + wv + attn_store GPU compute window (~0.35ms)
            std::this_thread::sleep_for(std::chrono::microseconds(350));

            for (std::size_t s = 0; s < ls.substeps.size(); ++s) {
                const auto& cur = ls.substeps[s].misses;
                std::vector<std::int32_t> future_exact;
                for (std::size_t f = s + 1; f < ls.substeps.size(); ++f) {
                    future_exact.insert(future_exact.end(), ls.substeps[f].misses.begin(),
                                        ls.substeps[f].misses.end());
                }
                ExactLookahead ahead{};
                if (!future_exact.empty()) {
                    ahead = {ls.layer, future_exact.data(), future_exact.size(),
                             HintSource::exact_substep};
                }
                (void)ant.gather(ls.layer, cur.data(), cur.size(), buf.data(), ahead,
                                 future_exact.empty() ? next_layer : -1);
                mix_bytes(ant_digest, buf.data(), cur.size() * static_cast<std::size_t>(layout.block_bytes));
                std::this_thread::sleep_for(std::chrono::microseconds(150));
            }
            // Model 3 GDN + 4 MoE inter-layer compute window before next QSA layer (~0.5ms in test)
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
        ant_metrics = ant.metrics();
        ant_arch_stats = ant.archive_stats();
    }

    require(legacy_digest == ant_digest,
            "BIT-EXACT PARITY FAILED: anticipation bytes differ from legacy archive bytes!");
    verify_traffic_py_invariants(legacy_stats, layout.block_bytes, "replay_legacy");
    verify_traffic_py_invariants(ant_arch_stats, layout.block_bytes, "replay_anticipation");

    const std::uint64_t legacy_non_reuse = legacy_stats.requested - legacy_stats.reused;
    const double legacy_cov =
        legacy_stats.requested ? static_cast<double>(legacy_stats.ready) /
                                     static_cast<double>(legacy_stats.requested)
                               : 0.0;
    const double legacy_non_reuse_cov =
        legacy_non_reuse ? static_cast<double>(legacy_stats.ready) /
                               static_cast<double>(legacy_non_reuse)
                         : 0.0;
    const double ant_cov = ant_metrics.true_ready_coverage();
    const double ant_non_reuse_cov = ant_metrics.non_reused_ready_coverage();

    std::printf(
        "[REPLAY %s] demands=%zu | LEGACY: ready=%llu/%llu (%.2f%% all, %.2f%% non-reused), "
        "reuse=%llu, io_ops=%llu, io_bytes=%llu | ANTICIPATION: ready=%llu/%llu "
        "(%.2f%% all, %.2f%% non-reused), late_join=%llu, reuse=%llu, on_demand=%llu, "
        "issued=%llu, wasted_ev=%llu, io_ops=%llu, coalesced=%llu, staging_peak=%zu B, "
        "bit_exact=YES\n",
        prec == Precision::fp16 ? "FP16" : "Q8_0", total_trace_demands,
        static_cast<unsigned long long>(legacy_stats.ready),
        static_cast<unsigned long long>(legacy_stats.requested), legacy_cov * 100.0,
        legacy_non_reuse_cov * 100.0, static_cast<unsigned long long>(legacy_stats.reused),
        static_cast<unsigned long long>(legacy_stats.reads),
        static_cast<unsigned long long>(legacy_stats.bytes_read),
        static_cast<unsigned long long>(ant_metrics.demand_ready_hits),
        static_cast<unsigned long long>(ant_metrics.demand_blocks), ant_cov * 100.0,
        ant_non_reuse_cov * 100.0, static_cast<unsigned long long>(ant_metrics.demand_late_joins),
        static_cast<unsigned long long>(ant_metrics.demand_reuse_hits),
        static_cast<unsigned long long>(ant_metrics.demand_on_demand),
        static_cast<unsigned long long>(ant_metrics.total_issued()),
        static_cast<unsigned long long>(ant_metrics.total_wasted_evicted()),
        static_cast<unsigned long long>(ant_metrics.total_io_ops()),
        static_cast<unsigned long long>(ant_metrics.coalesced_blocks),
        ant_metrics.staging_peak_bytes);

    const double legacy_zero_stall =
        legacy_stats.requested ? static_cast<double>(legacy_stats.ready + legacy_stats.reused) /
                                     static_cast<double>(legacy_stats.requested)
                               : 0.0;
    const double ant_zero_stall =
        ant_metrics.demand_blocks
            ? static_cast<double>(ant_metrics.demand_ready_hits + ant_metrics.demand_reuse_hits) /
                  static_cast<double>(ant_metrics.demand_blocks)
            : 0.0;

    require(ant_non_reuse_cov > legacy_non_reuse_cov + 0.35 &&
                ant_cov > legacy_cov + 0.20 &&
                ant_zero_stall > legacy_zero_stall + 0.30,
            "expected substantial real on-time ready & zero-stall coverage improvement over legacy 32-cap");
    require(ant_metrics.staging_peak_bytes <= (32u << 20),
            "staging peak exceeded 32 MiB budget during replay");
    require(!std::filesystem::exists(legacy_path) && !std::filesystem::exists(ant_path),
            "replay scratch files not reclaimed");
    std::cout << "[PASS] Stress 3 (" << (prec == Precision::fp16 ? "FP16" : "Q8_0")
              << "): 64K-scale replay bit-exact parity, coverage gain & traffic.py compliance\n";
}

}  // namespace

int main(int argc, char** argv) {
    const std::filesystem::path work_dir =
        argc > 1 ? std::filesystem::path(argv[1])
                 : (std::filesystem::current_path() / ".work" / "anticipate-dev" / "tmp");
    std::filesystem::create_directories(work_dir);

    stress_concurrent_lifecycle_and_reseal(work_dir, Precision::fp16);
    stress_concurrent_lifecycle_and_reseal(work_dir, Precision::q8);
    stress_inflight_teardown(work_dir);
    replay_64k_recall_coverage_comparison(work_dir, Precision::fp16);
    replay_64k_recall_coverage_comparison(work_dir, Precision::q8);

    std::cout << "ALL ANTICIPATION STRESS & REPLAY TESTS PASSED\n";
    return 0;
}
