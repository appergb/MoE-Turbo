#include "inference/kv/anticipation/coalescer.hpp"
#include "inference/kv/anticipation/cold_file_adapter.hpp"
#include "inference/kv/anticipation/config.hpp"
#include "inference/kv/anticipation/metrics.hpp"
#include "inference/kv/anticipation/ports.hpp"
#include "inference/kv/anticipation/predictor.hpp"
#include "inference/kv/anticipation/scheduler.hpp"
#include "inference/kv/anticipation/staging_pool.hpp"
#include "inference/kv/spill/dispatch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace moe_turbo::kv;
using namespace moe_turbo::kv::anticipation;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

// Deterministic byte generator per (generation_tag, layer, block) so any stale,
// misordered, or corrupted byte is caught instantly.
void fill_block(std::uint8_t* dst, std::size_t bytes, std::uint32_t tag, std::int32_t layer,
                std::int32_t block) {
    std::uint64_t h = (static_cast<std::uint64_t>(tag) * 0x9E3779B97F4A7C15ull) ^
                      (static_cast<std::uint64_t>(layer + 17) * 0xBF58476D1CE4E5B9ull) ^
                      (static_cast<std::uint64_t>(block + 1) * 0x94D049BB133111EBull);
    for (std::size_t i = 0; i < bytes; i += 8) {
        h ^= h >> 12;
        h ^= h << 25;
        h ^= h >> 27;
        const std::uint64_t v = h * 0x2545F4914F6CDD1Dull;
        const std::size_t take = std::min<std::size_t>(8, bytes - i);
        std::memcpy(dst + i, &v, take);
    }
}

bool verify_block_bytes(const std::uint8_t* src, std::size_t bytes, std::uint32_t tag,
                        std::int32_t layer, std::int32_t block) {
    std::vector<std::uint8_t> expected(bytes);
    fill_block(expected.data(), bytes, tag, layer, block);
    return std::memcmp(src, expected.data(), bytes) == 0;
}

// Controllable deterministic async storage mock implementing BlockStoragePort,
// ChunkStatePort, and ChecksumPort for exact timing, race, and fault injection tests.
class MockStorageEnv final : public BlockStoragePort,
                             public ChunkStatePort,
                             public ChecksumPort {
public:
    MockStorageEnv(std::int32_t layers, std::int32_t chunks, std::int32_t blocks_per_chunk,
                   std::size_t block_bytes, std::size_t max_inflight = 64,
                   std::uint64_t generation = 77)
        : layers_(layers),
          chunks_(chunks),
          bpc_(blocks_per_chunk),
          block_bytes_(block_bytes),
          chunk_bytes_(static_cast<std::uint64_t>(blocks_per_chunk) * block_bytes),
          max_inflight_(max_inflight),
          generation_(generation),
          sealed_(static_cast<std::size_t>(layers) * static_cast<std::size_t>(chunks), 0u),
          versions_(static_cast<std::size_t>(layers) * static_cast<std::size_t>(chunks), 1u),
          checksums_(sealed_.size() * static_cast<std::size_t>(blocks_per_chunk), 0u),
          backing_(static_cast<std::size_t>(sealed_.size() * chunk_bytes_), 0u) {}

    void seal_chunk(std::int32_t layer, std::int32_t chunk, std::uint32_t tag) {
        const std::size_t ix = flat(layer, chunk);
        const std::uint64_t base = static_cast<std::uint64_t>(ix) * chunk_bytes_;
        for (std::int32_t b = 0; b < bpc_; ++b) {
            const std::int32_t global_blk = chunk * bpc_ + b;
            std::uint8_t* dst = backing_.data() + base + static_cast<std::size_t>(b) * block_bytes_;
            fill_block(dst, block_bytes_, tag, layer, global_blk);
            checksums_[ix * static_cast<std::size_t>(bpc_) + static_cast<std::size_t>(b)] =
                fast_block_crc32c(dst, block_bytes_);
        }
        sealed_[ix] = 1u;
        ++versions_[ix];
    }

    void unseal_chunk(std::int32_t layer, std::int32_t chunk) {
        const std::size_t ix = flat(layer, chunk);
        sealed_[ix] = 0u;
        ++versions_[ix];
    }

    // Modes:
    // - auto_complete = true: requests become ready immediately (pollable right away)
    // - auto_complete = false: requests stay queued in `pending_` until `complete_next()`
    //   or `wait()` drives them, letting tests verify exact ready_hit vs late_join vs cancel!
    bool auto_complete = true;
    std::function<void()> before_poll;
    std::function<void()> before_wait;

    // Fault injection hooks (applied once per matching request):
    IoStatus next_status = IoStatus::ok;
    bool inject_wrong_generation = false;
    bool inject_corrupt_byte = false;
    bool reverse_completion_order = false;
    std::size_t cancel_calls = 0;

    void complete_one_pending() {
        std::lock_guard<std::mutex> lock(mu_);
        if (pending_.empty()) return;
        PendingOp op = reverse_completion_order ? std::move(pending_.back())
                                                : std::move(pending_.front());
        if (reverse_completion_order) pending_.pop_back();
        else pending_.pop_front();
        completed_.push_back(finish_op_locked(std::move(op)));
    }

    void complete_all_pending() {
        std::lock_guard<std::mutex> lock(mu_);
        while (!pending_.empty()) {
            PendingOp op = reverse_completion_order ? std::move(pending_.back())
                                                    : std::move(pending_.front());
            if (reverse_completion_order) pending_.pop_back();
            else pending_.pop_front();
            completed_.push_back(finish_op_locked(std::move(op)));
        }
    }

    std::size_t pending_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return pending_.size();
    }

    // BlockStoragePort
    IoSubmission try_read(std::uint64_t offset, AlignedBuffer buffer) override {
        std::lock_guard<std::mutex> lock(mu_);
        if (closed_) return {0, IoStatus::closed, std::move(buffer)};
        if (pending_.size() + completed_.size() >= max_inflight_) {
            return {0, IoStatus::busy, std::move(buffer)};
        }
        require((offset % kPageBytes) == 0 && (buffer.size() % kPageBytes) == 0 &&
                    offset + buffer.size() <= backing_.size(),
                "MockStorageEnv: misaligned or out-of-range read");
        const IoRequestId id = ++next_id_;
        PendingOp op{id, offset, buffer.size(), std::move(buffer), false};
        if (auto_complete) {
            completed_.push_back(finish_op_locked(std::move(op)));
        } else {
            pending_.push_back(std::move(op));
        }
        return {id, IoStatus::ok, AlignedBuffer{}};
    }

    std::size_t ready_count() const noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        return completed_.size();
    }

    bool poll(IoCompletion& out) override {
        if (before_poll) before_poll();
        std::lock_guard<std::mutex> lock(mu_);
        if (completed_.empty()) return false;
        out = std::move(completed_.front());
        completed_.pop_front();
        return true;
    }

    bool wait(IoCompletion& out) override {
        if (before_wait) before_wait();
        std::lock_guard<std::mutex> lock(mu_);
        if (completed_.empty() && !pending_.empty()) {
            PendingOp op = reverse_completion_order ? std::move(pending_.back())
                                                    : std::move(pending_.front());
            if (reverse_completion_order) pending_.pop_back();
            else pending_.pop_front();
            completed_.push_back(finish_op_locked(std::move(op)));
        }
        if (completed_.empty()) return false;
        out = std::move(completed_.front());
        completed_.pop_front();
        return true;
    }

    bool cancel(IoRequestId id) override {
        std::lock_guard<std::mutex> lock(mu_);
        ++cancel_calls;
        for (auto& op : pending_) {
            if (op.id == id) {
                op.cancelled = true;
                return true;
            }
        }
        return false;
    }

    std::size_t cancel_all() override {
        std::lock_guard<std::mutex> lock(mu_);
        std::size_t n = 0;
        for (auto& op : pending_) {
            if (!op.cancelled) {
                op.cancelled = true;
                ++n;
            }
        }
        return n;
    }

    std::uint64_t generation() const noexcept override { return generation_; }
    std::uint64_t capacity_bytes() const noexcept override { return backing_.size(); }
    std::size_t max_inflight() const noexcept override { return max_inflight_; }
    bool unbuffered() const noexcept override { return true; }

    // ChunkStatePort
    bool is_sealed(std::int32_t layer, std::int32_t chunk) const noexcept override {
        if (layer < 0 || layer >= layers_ || chunk < 0 || chunk >= chunks_) return false;
        return sealed_[flat(layer, chunk)] != 0u;
    }

    std::uint64_t chunk_version(std::int32_t layer, std::int32_t chunk) const noexcept override {
        if (layer < 0 || layer >= layers_ || chunk < 0 || chunk >= chunks_) return 0;
        return versions_[flat(layer, chunk)];
    }

    std::uint64_t chunk_offset_bytes(std::int32_t layer,
                                     std::int32_t chunk) const noexcept override {
        return static_cast<std::uint64_t>(flat(layer, chunk)) * chunk_bytes_;
    }

    std::int32_t layer_count() const noexcept override { return layers_; }
    std::int32_t chunk_count() const noexcept override { return chunks_; }
    std::int32_t blocks_per_chunk() const noexcept override { return bpc_; }
    std::size_t block_bytes() const noexcept override { return block_bytes_; }

    // ChecksumPort
    bool reject_cached = false;
    bool verify(BlockKey key, const std::uint8_t* data, std::size_t bytes) const override {
        if (reject_cached || !data || bytes != block_bytes_ || key.layer < 0 || key.layer >= layers_ ||
            key.block < 0) {
            return false;
        }
        const std::int32_t c = key.block / bpc_;
        if (c < 0 || c >= chunks_) return false;
        const std::size_t idx =
            flat(key.layer, c) * static_cast<std::size_t>(bpc_) +
            static_cast<std::size_t>(key.block % bpc_);
        return fast_block_crc32c(data, bytes) == checksums_[idx];
    }

private:
    struct PendingOp {
        IoRequestId id = 0;
        std::uint64_t offset = 0;
        std::size_t bytes = 0;
        AlignedBuffer buffer;
        bool cancelled = false;
    };

    IoCompletion finish_op_locked(PendingOp op) {
        IoCompletion c;
        c.id = op.id;
        c.offset = op.offset;
        c.bytes = op.bytes;
        c.generation = inject_wrong_generation ? (generation_ + 1u) : generation_;
        inject_wrong_generation = false;

        if (op.cancelled) {
            c.status = IoStatus::cancelled;
            c.bytes_transferred = 0;
            c.buffer = std::move(op.buffer);
            return c;
        }
        if (next_status != IoStatus::ok) {
            c.status = next_status;
            next_status = IoStatus::ok;
            c.bytes_transferred = c.status == IoStatus::short_read ? op.bytes / 2 : 0;
            c.buffer = std::move(op.buffer);
            return c;
        }
        std::memcpy(op.buffer.data(), backing_.data() + op.offset, op.bytes);
        if (inject_corrupt_byte) {
            op.buffer.data()[0] ^= 0xFFu;
            inject_corrupt_byte = false;
        }
        c.status = IoStatus::ok;
        c.bytes_transferred = op.bytes;
        c.buffer = std::move(op.buffer);
        return c;
    }

    std::size_t flat(std::int32_t layer, std::int32_t chunk) const noexcept {
        return static_cast<std::size_t>(layer) * static_cast<std::size_t>(chunks_) +
               static_cast<std::size_t>(chunk);
    }

    std::int32_t layers_ = 0;
    std::int32_t chunks_ = 0;
    std::int32_t bpc_ = 0;
    std::size_t block_bytes_ = 0;
    std::uint64_t chunk_bytes_ = 0;
    std::size_t max_inflight_ = 64;
    std::uint64_t generation_ = 1;
    bool closed_ = false;
    IoRequestId next_id_ = 0;

    mutable std::mutex mu_;
    std::vector<std::uint8_t> sealed_;
    std::vector<std::uint64_t> versions_;
    std::vector<std::uint32_t> checksums_;
    std::vector<std::uint8_t> backing_;
    std::deque<PendingOp> pending_;
    std::deque<IoCompletion> completed_;
};

void assert_conservation(const AnticipationScheduler& sched, const char* where) {
    const auto m = sched.metrics();
    const auto [live_ready, live_inflight] = sched.live_anticipated_blocks();
    if (!m.conservation_ok(live_ready, live_inflight)) {
        std::fprintf(stderr,
                     "Conservation failed at %s: demanded=%llu reuse=%llu ready=%llu late=%llu "
                     "on_demand=%llu issued=%llu wasted_ev=%llu wasted_inv=%llu cancel=%llu "
                     "live_ready=%llu live_inflight=%llu\n",
                     where, static_cast<unsigned long long>(m.demand_blocks),
                     static_cast<unsigned long long>(m.demand_reuse_hits),
                     static_cast<unsigned long long>(m.demand_ready_hits),
                     static_cast<unsigned long long>(m.demand_late_joins),
                     static_cast<unsigned long long>(m.demand_on_demand),
                     static_cast<unsigned long long>(m.total_issued()),
                     static_cast<unsigned long long>(m.total_wasted_evicted()),
                     static_cast<unsigned long long>(m.total_wasted_invalidated()),
                     static_cast<unsigned long long>(m.total_cancelled()),
                     static_cast<unsigned long long>(live_ready),
                     static_cast<unsigned long long>(live_inflight));
        throw std::runtime_error(std::string("FAIL: conservation violated at ") + where);
    }
}

// Test 1: Default-OFF guarantee & strict parameter parsing/validation.
void test_default_off_and_config_parsing() {
    const AnticipationConfig def{};
    require(!def.enabled && !def.active() && def.staging_budget_bytes == 0,
            "default AnticipationConfig must be OFF");
    def.validate();

    // Override env vars alone MUST NOT enable anticipation while master switch is unset/0.
    std::map<std::string, std::string> env{
        {"MOE_TURBO_KV_ANTICIPATE_MIB", "64"},
        {"MOE_TURBO_KV_ANTICIPATE_EXACT", "512"},
        {"MOE_TURBO_KV_ANTICIPATE_QKV", "1"},
    };
    auto lookup = [&](const char* k) -> const char* {
        auto it = env.find(k);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    require(!parse_config(lookup).active(), "overrides alone must not activate anticipation");

    env["MOE_TURBO_KV_ANTICIPATE"] = "0";
    require(!parse_config(lookup).active(), "explicit 0 must stay disabled");

    env["MOE_TURBO_KV_ANTICIPATE"] = "invalid";
    require(!parse_config(lookup).active(), "invalid master token must stay disabled");

    env["MOE_TURBO_KV_ANTICIPATE"] = "1";
    const auto on = parse_config(lookup, /*reuse_mib=*/48);
    require(!on.overlap_demand, "a second opt-in is needed to move QKV after the probe");
    require(!on.recycle_ready, "ready page recycling must default to off");
    env["MOE_TURBO_KV_ANTICIPATE_RECYCLE"] = "1";
    require(parse_config(lookup).recycle_ready, "ready page recycling flag ignored");
    env["MOE_TURBO_KV_ANTICIPATE_RECYCLE"] = "invalid";
    require(!parse_config(lookup).recycle_ready, "invalid recycling flag accepted");
    env["MOE_TURBO_KV_ANTICIPATE_CLAIM"] = "1";
    require(parse_config(lookup).overlap_demand, "early demand flag ignored");
    env["MOE_TURBO_KV_ANTICIPATE_QKV"] = "0";
    require(!parse_config(lookup).overlap_demand, "claims need QKV scheduling enabled");
    for (const auto reserved : {4, 8, 16}) {
        env["MOE_TURBO_KV_ANTICIPATE_RESERVE_IO"] = std::to_string(reserved);
        require(parse_config(lookup).demand_reserve_io == static_cast<std::size_t>(reserved),
                "wrong number of reserved demand slots");
    }
    require(on.active() && on.staging_budget_bytes == (64u << 20) && on.max_exact_hints == 512 &&
                on.qkv_overlap && on.reuse_budget_bytes == (48u << 20),
            "explicit opt-in failed to parse overrides");

    // Disabled scheduler issues ZERO speculative reads even when hints are passed.
    MockStorageEnv store(2, 2, 2048, 8192);
    store.seal_chunk(0, 0, 101u);
    AnticipationScheduler sched(AnticipationConfig::disabled(), store, store, store);
    std::array<std::int32_t, 8> hints{10, 11, 12, 13, 14, 15, 16, 17};
    require(sched.submit_exact(0, hints.data(), hints.size()) == 0,
            "disabled scheduler must not submit exact hints");
    std::array<std::int32_t, 4> req{5, 2, 99, 1};
    std::vector<std::uint8_t> out(req.size() * 8192, 0xCC);
    const auto g = sched.gather(0, req.data(), req.size(), out.data(),
                                ExactLookahead{0, hints.data(), hints.size()}, 1);
    require(g.demanded == 4 && g.on_demand == 4 && g.ready_hits == 0 && g.late_joins == 0,
            "disabled gather should perform pure demand reads");
    const auto m = sched.metrics();
    require(m.total_issued() == 0 && m.anticipation_io_ops == 0 && m.staging_peak_bytes == 0 &&
                m.gap_bridge_io_bytes == 0,
            "disabled scheduler had nonzero anticipation activity");
    for (std::size_t i = 0; i < req.size(); ++i) {
        require(verify_block_bytes(out.data() + i * 8192, 8192, 101u, 0, req[i]),
                "disabled gather returned wrong bytes");
    }
    assert_conservation(sched, "test_default_off");
    std::cout << "[PASS] Test 1: Default-OFF guarantee & strict config validation\n";
}

// Test 2: Exactness, misprediction repair, scatter order, Q8_0 (4352B) & FP16 (8192B), no-skip.
void test_exactness_and_misprediction_repair(std::size_t block_bytes, const char* label) {
    MockStorageEnv store(3, 3, 2048, block_bytes);
    store.seal_chunk(0, 0, 201u);
    store.seal_chunk(0, 1, 202u);
    // Leave (0, 2) unsealed to verify unsealed blocks are skipped cleanly without touching output.
    store.seal_chunk(1, 0, 203u);

    auto cfg = AnticipationConfig::default_enabled(4, 1);
    cfg.max_gap_blocks = 2;
    cfg.max_coalesce_span = 16;
    AnticipationScheduler sched(cfg, store, store, store);

    // Deliberately submit 100% WRONG predictions (blocks 1000..1031).
    std::vector<std::int32_t> wrong_hints;
    for (int i = 0; i < 32; ++i) wrong_hints.push_back(1000 + i);
    require(sched.submit_exact(0, wrong_hints.data(), wrong_hints.size()) == 32,
            "expected 32 submitted hints");

    // Demand completely disjoint shuffled blocks spanning chunks 0, 1, an unsealed chunk 2,
    // plus duplicates and a negative sentinel, with bounded gaps to exercise coalescing.
    const std::vector<std::int32_t> req = {
        2055, 2050, 12, 4096 + 5, 10, 2052, -1, 14, 12, 2051, 0, 2047, 2048, 2049,
    };
    std::vector<std::uint8_t> out(req.size() * block_bytes, 0xA5);
    const auto summary = sched.gather(0, req.data(), req.size(), out.data());
    // 14 entries minus 1 unsealed (4096+5) minus 1 negative (-1) = 12 sealed demands!
    require(summary.demanded == 12, "wrong sealed demand count");
    require(summary.ready_hits == 0, "100% wrong hints must produce ZERO ready hits");

    for (std::size_t i = 0; i < req.size(); ++i) {
        const std::int32_t b = req[i];
        const std::uint8_t* slot = out.data() + i * block_bytes;
        if (b < 0 || b >= 4096) {
            // Must be untouched sentinel 0xA5.
            for (std::size_t k = 0; k < block_bytes; ++k) {
                require(slot[k] == 0xA5u, "unsealed/negative slot was overwritten");
            }
        } else {
            const std::uint32_t expected_tag = b < 2048 ? 201u : 202u;
            require(verify_block_bytes(slot, block_bytes, expected_tag, 0, b),
                    "misprediction repair failed or scatter order corrupted");
        }
    }

    // Wrong hints must NEVER have been placed into the hot reuse cache!
    for (std::int32_t wh : wrong_hints) {
        require(!sched.reuse_contains(BlockKey{0, wh}, store.chunk_version(0, 0)),
                "unconsumed hint leaked into hot reuse cache");
    }

    // Verify gap-bridge opportunistic blocks (e.g., block 11 and 13 between 10, 12, 14) work
    // cleanly if demanded next and return exact verified bytes!
    std::array<std::int32_t, 2> gap_req{11, 13};
    std::vector<std::uint8_t> gap_out(2 * block_bytes, 0x5A);
    const auto gap_sum = sched.gather(0, gap_req.data(), gap_req.size(), gap_out.data());
    require(gap_sum.ready_hits == 2, "expected gap-bridge opportunistic ready hits for 11 and 13");
    require(verify_block_bytes(gap_out.data(), block_bytes, 201u, 0, 11), "gap block 11 mismatch");
    require(verify_block_bytes(gap_out.data() + block_bytes, block_bytes, 201u, 0, 13),
            "gap block 13 mismatch");

    assert_conservation(sched, label);
    std::cout << "[PASS] Test 2 (" << label
              << "): exactness, 100% misprediction repair, scatter order, gap-bridge integrity\n";
}

// Test 3: Strict separation of issued vs ready_hit vs late_join vs wasted_evicted (issued != hit).
void test_ready_vs_late_join_and_conservation() {
    MockStorageEnv store(2, 2, 2048, 8192);
    store.seal_chunk(0, 0, 301u);
    store.auto_complete = false;  // Manual completion control!

    auto cfg = AnticipationConfig::default_enabled(4, 0);
    cfg.max_gap_blocks = 0;
    cfg.max_coalesce_span = 1;  // 1 block per I/O to control individual timings cleanly
    cfg.temporal_interlayer = false;
    cfg.spatial_radius = 0;
    AnticipationScheduler sched(cfg, store, store, store);

    // Issue 6 exact hints: {10, 11} will complete BEFORE gather -> ready_hit;
    // {12, 13} stay IN-FLIGHT when gather enters -> late_join (NOT ready_hit!);
    // {14, 15} complete and stay unused until reset -> wasted_invalidated.
    std::array<std::int32_t, 6> hints{10, 11, 12, 13, 14, 15};
    require(sched.submit_exact(0, hints.data(), hints.size(), HintSource::exact_qkv_overlap) == 6,
            "expected 6 submitted hints");
    require(sched.metrics().total_issued() == 6 && sched.metrics().total_ready_hits() == 0 &&
                sched.metrics().total_late_joins() == 0,
            "issued hints must NOT be counted as hits before demand");

    // Complete ONLY the first 2 pending I/Os (blocks 10 and 11) BEFORE gather enters!
    store.complete_one_pending();
    store.complete_one_pending();
    require(store.pending_count() == 4, "expected 4 still in-flight");

    // Gather {10, 11, 12, 13, 20}:
    // 10,11 -> ready_hit (2)
    // 12,13 -> late_join (2)
    // 20    -> on_demand (1)
    std::array<std::int32_t, 5> req{10, 11, 12, 13, 20};
    std::vector<std::uint8_t> out(5 * 8192);
    const auto s = sched.gather(0, req.data(), req.size(), out.data());
    require(s.demanded == 5 && s.ready_hits == 2 && s.late_joins == 2 && s.on_demand == 1,
            "misclassified ready_hit vs late_join vs on_demand");
    for (std::size_t i = 0; i < req.size(); ++i) {
        require(verify_block_bytes(out.data() + i * 8192, 8192, 301u, 0, req[i]),
                "wrong bytes in ready/late_join test");
    }
    const auto m1 = sched.metrics();
    require(m1.source(HintSource::exact_qkv_overlap).issued == 6 &&
                m1.source(HintSource::exact_qkv_overlap).ready_hit == 2 &&
                m1.source(HintSource::exact_qkv_overlap).late_join == 2,
            "per-source ready vs late_join mismatch");
    assert_conservation(sched, "ready_vs_late_before_reset");

    // Complete 14, 15 and reset -> must classify as wasted_invalidated (2) with 0 live.
    store.complete_all_pending();
    sched.reset();
    const auto m2 = sched.metrics();
    require(m2.source(HintSource::exact_qkv_overlap).wasted_invalidated == 2,
            "unused hints not counted as wasted_invalidated on reset");
    const auto [lr, li] = sched.live_anticipated_blocks();
    require(lr == 0 && li == 0, "live anticipated blocks must be 0 after reset");
    assert_conservation(sched, "ready_vs_late_after_reset");
    std::cout << "[PASS] Test 3: Strict issued vs ready_hit vs late_join vs wasted conservation\n";
}

// Test 4: Strict byte budget, demand I/O reservation, and priority eviction (exact > spec).
void test_budget_and_io_reservation_and_priority() {
    MockStorageEnv store(2, 2, 2048, 8192, /*max_inflight=*/16);
    store.seal_chunk(0, 0, 401u);
    store.auto_complete = false;

    auto cfg = AnticipationConfig::default_enabled(1, 0);
    cfg.staging_budget_bytes = 64u * 1024u;  // Exactly 8 FP16 blocks (64 KiB)
    cfg.max_inflight_io = 16;
    cfg.demand_reserve_io = 6;  // Anticipation ceiling = 10 I/Os!
    cfg.max_coalesce_span = 1;
    cfg.max_gap_blocks = 0;
    cfg.temporal_interlayer = false;
    cfg.spatial_radius = 0;
    AnticipationScheduler sched(cfg, store, store, store);

    // Submit 20 exact hints while I/Os stay in-flight -> bounded by staging_budget (8 blocks = 64 KiB)
    // AND by anticipation ceiling (10 I/Os).
    std::vector<std::int32_t> batch1;
    for (int i = 0; i < 20; ++i) batch1.push_back(i * 4);
    const std::size_t sub1 = sched.submit_exact(0, batch1.data(), batch1.size());
    require(sub1 == 8, "staging budget 64 KiB must cap submission at exactly 8 blocks");
    require(store.pending_count() == 8 && store.pending_count() <= 10,
            "inflight anticipation violated ceiling");
    require(sched.metrics().staging_peak_bytes <= cfg.staging_budget_bytes,
            "staging peak exceeded strict budget");

    // While all 8 anticipation I/Os are STILL in-flight, demand 6 blocks (using reserved demand slots!).
    // With auto_complete = false, submit_demand_extent_locked MUST be able to submit ALL 6 immediately
    // without waiting on anticipation, because 6 demand slots were reserved!
    std::array<std::int32_t, 6> dem{500, 504, 508, 512, 516, 520};
    std::vector<std::uint8_t> out(6 * 8192);
    const auto g = sched.gather(0, dem.data(), dem.size(), out.data());
    require(g.demanded == 6 && g.on_demand == 6, "demand must succeed using reserved I/O slots");
    require(sched.metrics().staging_peak_bytes <= cfg.staging_budget_bytes,
            "staging peak exceeded budget during demand");
    for (std::size_t i = 0; i < dem.size(); ++i) {
        require(verify_block_bytes(out.data() + i * 8192, 8192, 401u, 0, dem[i]),
                "reserved-slot demand corrupted");
    }

    // Now test I/O ceiling directly with larger byte budget (256 KiB = 32 blocks) but ceiling = 10 I/Os.
    cfg.staging_budget_bytes = 256u * 1024u;
    AnticipationScheduler sched2(cfg, store, store, store);
    std::vector<std::int32_t> batch2;
    for (int i = 0; i < 25; ++i) batch2.push_back(100 + i * 4);
    const std::size_t sub2 = sched2.submit_exact(0, batch2.data(), batch2.size());
    require(sub2 == 10, "anticipation I/O ceiling must reserve 6 slots out of 16");
    require(sched2.metrics().source(HintSource::exact_qkv_overlap).suppressed_budget == 15,
            "remaining 15 hints should report suppressed_budget");

    store.complete_all_pending();
    sched.close();
    sched2.close();
    assert_conservation(sched, "budget_test_1");
    assert_conservation(sched2, "budget_test_2");
    std::cout << "[PASS] Test 4: Strict byte ceiling (<=64 KiB) & demand I/O reservation (6/16)\n";
}

void test_projection_submission_order() {
    int count = 0;
    const std::function<void()> project = [&] { ++count; };
    moe::kv::MissResolver resident;
    resident.attach_projection(&project);
    require(count == 1 && !resident.projection, "warm fallback deferred work without a reader");

    moe::kv::MissResolver cold;
    cold.read = [](void*, int, int, const int32_t*, const int32_t*, int, const int32_t*, void*,
                   const std::function<void()>* work) {
        if (work) (*work)();
        return moe::kv::StagedRows{};
    };
    cold.attach_projection(&project);
    require(count == 1 && cold.projection == &project, "QKV issued before the miss list");
    (void)cold.read(nullptr, 0, 1, nullptr, nullptr, 0, nullptr, nullptr, cold.projection);
    require(count == 2, "a zero-miss wave must still submit its QKV");
}

void test_unused_protected_capacity_is_borrowable() {
    constexpr std::size_t bytes = 8192;
    HotProtectedReuseCache cache(1u << 20, bytes, 20);
    std::array<std::uint8_t, bytes> page{};
    const auto cap = static_cast<int>(cache.capacity());
    require(cap > 8 && cache.probation_capacity() < cache.capacity() / 2, "invalid cache geometry");
    cache.insert_demanded({0, 0}, 0, 3, page.data());
    require(cache.find({0, 0}, 3).promoted, "hot block did not promote");
    for (int b = 1; b < cap; ++b) {
        page.front() = static_cast<std::uint8_t>(b);
        const bool evicted = cache.insert_demanded({0, b}, 0, 3, page.data());
        require(!evicted, "evicted a probationary block while a host slot was free");
    }
    require(cache.size() == cache.capacity(), "stranded free slots behind protected quota");
    for (int b = 0; b < cap; ++b) {
        const auto hit = cache.find({0, b}, 3);
        require(hit.data && hit.data[0] == static_cast<std::uint8_t>(b), "lost a promoted block");
    }
    require(cache.size() == cache.capacity() && cache.protected_size() == cache.protected_capacity(),
            "protected promotion changed the number of occupied slots");
    for (int b = cap; b < cap * 2; ++b) cache.insert_demanded({0, b}, 0, 3, page.data());
    require(cache.contains({0, cap - 1}, 3) && !cache.contains({0, 0}, 3), "wrong victim after promotion");
    cache.invalidate_chunk(0, 0);
    require(cache.size() == 0 && !cache.find({0, cap - 1}, 3).data, "rewind left a live entry");
}

// Test 5: Hot-page protection — cold scan + speculative hints NEVER evict Protected hot pages.
void test_hot_page_protection() {
    MockStorageEnv store(2, 2, 2048, 8192);
    store.seal_chunk(0, 0, 501u);

    auto cfg = AnticipationConfig::default_enabled(2, /*reuse_mib=*/1);
    // 1 MiB reuse cache with 8192B blocks -> ~127 slots (~25 probation, ~102 protected).
    cfg.hot_probation_percent = 20;
    cfg.max_gap_blocks = 0;
    cfg.temporal_interlayer = false;
    cfg.spatial_radius = 0;
    AnticipationScheduler sched(cfg, store, store, store);

    // Establish 64 HOT blocks by demanding them twice so they promote to Protected!
    std::vector<std::int32_t> hot(64);
    for (int i = 0; i < 64; ++i) hot[static_cast<std::size_t>(i)] = i * 2;
    std::vector<std::uint8_t> out(64 * 8192);

    // First demand -> Probation
    (void)sched.gather(0, hot.data(), hot.size(), out.data());
    // Second demand -> Promote to Protected!
    const auto g2 = sched.gather(0, hot.data(), hot.size(), out.data());
    require(g2.reuse_hits == 64 && sched.reuse_protected_size() == 64,
            "64 hot blocks failed to promote into Protected segment");

    // Now blast 600 one-shot cold scan blocks AND 256 speculative anticipated blocks!
    std::vector<std::int32_t> spec(256);
    for (int i = 0; i < 256; ++i) spec[static_cast<std::size_t>(i)] = 1500 + i;
    (void)sched.submit_exact(0, spec.data(), spec.size());

    std::vector<std::uint8_t> scan_out(32 * 8192);
    for (int base = 200; base < 800; base += 32) {
        std::array<std::int32_t, 32> scan{};
        for (int k = 0; k < 32; ++k) scan[static_cast<std::size_t>(k)] = base + k;
        (void)sched.gather(0, scan.data(), scan.size(), scan_out.data());
    }

    // Verify ALL 64 hot pages survived the 600-block cold scan + 256 speculative hints!
    for (std::int32_t b : hot) {
        require(sched.reuse_contains(BlockKey{0, b}, store.chunk_version(0, 0)),
                "hot Protected page was evicted by cold scan or anticipation!");
    }
    const auto io_before = sched.metrics().total_io_ops();
    const auto g3 = sched.gather(0, hot.data(), hot.size(), out.data());
    require(g3.reuse_hits == 64 && sched.metrics().total_io_ops() == io_before,
            "hot Protected pages caused unexpected NVMe I/O");
    require(sched.metrics().hot_protected_evictions_prevented > 0,
            "expected hot_protected_evictions_prevented counter > 0");
    assert_conservation(sched, "hot_page_protection");
    std::cout << "[PASS] Test 5: Hot-page protection (64/64 hot pages survived 600-block scan + "
                 "256 speculative hints, shielded="
              << sched.metrics().hot_protected_evictions_prevented << ")\n";
}

// Test 6: Adaptive Precision Gate — throttles on random workload, recovers on structured workload.
void test_precision_gate_throttle_and_recovery() {
    MockStorageEnv store(2, 2, 2048, 8192);
    store.seal_chunk(0, 0, 601u);
    store.seal_chunk(1, 0, 602u);

    auto cfg = AnticipationConfig::default_enabled(1, 0);
    cfg.staging_budget_bytes = 256u * 1024u;  // 32 blocks so unused hints evict quickly
    cfg.temporal_interlayer = true;
    cfg.spatial_radius = 2;
    cfg.max_speculative_hints = 16;
    cfg.vram_cache_slots = 64;  // Small shadow VRAM (2 sets x 32 ways) for fast eviction exercise
    cfg.vram_cache_ways = 32;
    cfg.min_precision_bp = 2500;
    cfg.target_precision_bp = 5000;
    cfg.warmup_retirements = 16;
    cfg.cooldown_waves = 4;
    cfg.probe_blocks = 4;
    AnticipationScheduler sched(cfg, store, store, store);

    // Phase 1: Completely unpredictable random accesses on layer 1 -> speculative hints miss
    // and evict -> PrecisionGate MUST engage circuit breaker (`gate_throttles > 0`)!
    std::mt19937 rng(42);
    std::vector<std::uint8_t> out(16 * 8192);
    for (int step = 0; step < 50; ++step) {
        std::array<std::int32_t, 8> l0{}, l1{};
        for (int k = 0; k < 8; ++k) {
            l0[static_cast<std::size_t>(k)] = static_cast<std::int32_t>((rng() % 1800) + 10);
            l1[static_cast<std::size_t>(k)] = static_cast<std::int32_t>((rng() % 1800) + 10);
        }
        (void)sched.gather(0, l0.data(), l0.size(), out.data(), {}, /*next_qsa_layer=*/1);
        (void)sched.gather(1, l1.data(), l1.size(), out.data(), {}, /*next_qsa_layer=*/0);
    }
    const auto m_rand = sched.metrics();
    require(m_rand.gate_throttles > 0, "precision gate failed to throttle on unpredictable stream");
    require(m_rand.gate_probes > 0, "precision gate failed to emit periodic recovery probe");

    // Phase 2: Switch layer 1 to a highly predictable sequential spatial-cluster walk
    // (step s reads blocks [base .. base+3], step s+1 reads [base+4 .. base+5]) -> gate recovers!
    const auto spat_hits_before = sched.metrics().source(HintSource::spatial_neighbor).ready_hit;
    for (int step = 0; step < 60; ++step) {
        const std::int32_t base = (step * 2) % 1600;
        std::array<std::int32_t, 4> l0{base, base + 1, base + 2, base + 3};
        std::array<std::int32_t, 4> l1{base, base + 1, base + 2, base + 3};
        (void)sched.gather(0, l0.data(), l0.size(), out.data(), {}, /*next_qsa_layer=*/1);
        (void)sched.gather(1, l1.data(), l1.size(), out.data(), {}, /*next_qsa_layer=*/0);
    }
    const auto m_after = sched.metrics();
    require(m_after.source(HintSource::spatial_neighbor).ready_hit > spat_hits_before,
            "spatial predictor failed to recover and hit after switching to structured workload");
    assert_conservation(sched, "precision_gate");
    std::cout << "[PASS] Test 6: PrecisionGate circuit-breaker (throttles=" << m_rand.gate_throttles
              << ", probes=" << m_rand.gate_probes << ") & structured-workload recovery (spatial_hits="
              << (m_after.source(HintSource::spatial_neighbor).ready_hit - spat_hits_before)
              << ")\n";
}

// Test 7: Fault injection — short_read, io_error, wrong generation, CRC corruption,
// and speculative cancellation AFTER demand late-join (automatic lossless repair!).
void test_fault_injection_and_cancel_join_repair() {
    MockStorageEnv store(2, 2, 2048, 8192);
    store.seal_chunk(0, 0, 701u);

    auto cfg = AnticipationConfig::default_enabled(2, 0);
    cfg.max_coalesce_span = 4;
    cfg.max_gap_blocks = 0;
    cfg.temporal_interlayer = false;
    cfg.spatial_radius = 0;
    AnticipationScheduler sched(cfg, store, store, store);

    // 7A: Speculative short_read, io_error, wrong generation, and corrupt byte must NOT
    // poison staging or fail subsequent real demands.
    store.next_status = IoStatus::short_read;
    std::int32_t b1 = 10;
    (void)sched.submit_exact(0, &b1, 1);

    store.next_status = IoStatus::io_error;
    std::int32_t b2 = 20;
    (void)sched.submit_exact(0, &b2, 1);

    store.inject_wrong_generation = true;
    std::int32_t b3 = 30;
    (void)sched.submit_exact(0, &b3, 1);

    std::array<std::int32_t, 3> req{10, 20, 30};
    std::vector<std::uint8_t> out(3 * 8192);
    const auto g = sched.gather(0, req.data(), req.size(), out.data());
    require(g.ready_hits == 0 && g.on_demand == 3,
            "failed speculative reads must not produce ready hits");
    for (std::size_t i = 0; i < req.size(); ++i) {
        require(verify_block_bytes(out.data() + i * 8192, 8192, 701u, 0, req[i]),
                "real demand failed after speculative faults");
    }

    // 7B: Speculative cancellation race AFTER a demand joins the in-flight speculative I/O!
    // Must automatically re-issue as a real demand read and return exact bytes!
    store.auto_complete = false;
    std::array<std::int32_t, 2> h_race{50, 51};
    require(sched.submit_exact(0, h_race.data(), h_race.size()) == 2, "submit race hints");
    // Simulate OS cancelling the in-flight request while a real demand joins it!
    store.cancel_all();
    std::vector<std::uint8_t> race_out(2 * 8192);
    const auto g_race = sched.gather(0, h_race.data(), h_race.size(), race_out.data());
    (void)g_race;
    require(verify_block_bytes(race_out.data(), 8192, 701u, 0, 50) &&
                verify_block_bytes(race_out.data() + 8192, 8192, 701u, 0, 51),
            "demand joined to cancelled speculative read was not repaired!");
    assert_conservation(sched, "fault_cancel_join_repair");

    // 7C: Corrupt byte on a REAL demand read MUST throw checksum error cleanly (no silent corruption).
    store.auto_complete = true;
    store.inject_corrupt_byte = true;
    std::int32_t b_bad = 90;
    std::vector<std::uint8_t> bad_out(8192);
    bool threw = false;
    try {
        (void)sched.gather(0, &b_bad, 1, bad_out.data());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw && sched.metrics().checksum_failures == 1,
            "corrupted demand block did not fail CRC32C check");
    assert_conservation(sched, "fault_corrupt_demand");
    std::cout << "[PASS] Test 7: Fault injection (short_read/io_error/gen/CRC) & cancel-join "
                 "auto-repair\n";
}

void test_corrupt_ready_page(std::size_t bytes, bool recycle) {
    MockStorageEnv store(1, 1, 128, bytes);
    store.seal_chunk(0, 0, 43);
    auto cfg = AnticipationConfig::default_enabled(1, 1);
    cfg.recycle_ready = recycle;
    cfg.max_gap_blocks = 0;
    AnticipationScheduler sched(cfg, store, store, store);
    const std::int32_t block = 0;
    std::vector<std::uint8_t> out(bytes, 0xc1);
    store.inject_corrupt_byte = true;
    require(sched.submit_exact(0, &block, 1) == 1, "submit corrupt hint");
    bool rejected = false;
    try {
        (void)sched.gather(0, &block, 1, out.data());
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    const auto failed = sched.metrics();
    require(rejected && failed.checksum_failures == 1 && !failed.ready_recycled,
            "invalid page escaped checksum or was recycled");
    require(std::all_of(out.begin(), out.end(), [](std::uint8_t b) { return b == 0xc1; }),
            "invalid bytes escaped staging");
    require(failed.staging_live_bytes == 0 && failed.total_wasted_invalidated() == 1,
            "failed validation left an unaccounted staged page");
    assert_conservation(sched, "corrupt_ready");
    const auto retry = sched.gather(0, &block, 1, out.data());
    require(retry.on_demand == 1 && verify_block_bytes(out.data(), bytes, 43, 0, 0),
            "retry did not perform a fresh checked read");
    assert_conservation(sched, "retry_corrupt_ready");

    store.reject_cached = true;
    rejected = false;
    try {
        (void)sched.gather(0, &block, 1, out.data());
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    store.reject_cached = false;
    require(rejected && sched.metrics().checksum_failures == 2, "corrupt reuse not rejected");
    const auto reread = sched.gather(0, &block, 1, out.data());
    require(reread.on_demand == 1 && verify_block_bytes(out.data(), bytes, 43, 0, 0),
            "corrupt cached block kept for reuse");
    assert_conservation(sched, "retry_corrupt_reuse");

    // The first two misses are only queued when the last cache lookup fails.
    // Neither the on-demand read nor its duplicate was ever submitted.
    const std::int32_t sequence[] = {32, 32, 16};
    store.inject_corrupt_byte = true;
    require(sched.submit_exact(0, sequence + 2, 1) == 1, "submit invalid tail");
    const auto before = sched.metrics();
    out.resize(3 * bytes);
    rejected = false;
    try {
        (void)sched.gather(0, sequence, 3, out.data());
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    const auto after = sched.metrics();
    require(rejected && after.demand_blocks == before.demand_blocks &&
                after.demand_io_ops == before.demand_io_ops &&
                after.shared_demands == before.shared_demands,
            "unsubmitted misses were counted after a cache error");
    const auto again = sched.gather(0, sequence, 3, out.data());
    const auto totals = sched.metrics();
    require(again.on_demand == 3 && totals.shared_demands == before.shared_demands + 1 &&
                totals.total_io_ops() + totals.coalesced_blocks + totals.shared_demands ==
                    totals.demand_on_demand + totals.total_issued(),
            "demand and issued reads diverged after retry");
    for (int i = 0; i < 3; ++i)
        require(verify_block_bytes(out.data() + i * bytes, bytes, 43, 0, sequence[i]),
                "corrupt mixed retry");
    assert_conservation(sched, "retry_mixed_corruption");
}

void test_ready_page_recycling(std::size_t bytes) {
    MockStorageEnv store(1, 1, 128, bytes);
    store.seal_chunk(0, 0, 37);
    auto cfg = AnticipationConfig::default_enabled(1, 1);
    cfg.recycle_ready = true;
    cfg.max_gap_blocks = 0;
    AnticipationScheduler sched(cfg, store, store, store);
    const std::int32_t blocks[] = {0, 1, 16, 17, 32, 33};
    std::vector<std::uint8_t> out(5 * bytes);
    const auto submit_pair = [&](int start) {
        require(sched.submit_exact(0, blocks + start, 2) == 2, "missing exact hints");
    };
    submit_pair(0);
    sched.gather(0, blocks + 1, 1, out.data());
    require(verify_block_bytes(out.data(), bytes, 37, 0, 1), "first block wrong");
    submit_pair(2);
    require(!sched.metrics().ready_recycled && sched.metrics().pool_allocs == 2,
            "a shared buffer was returned before the last block");
    sched.gather(0, blocks, 1, out.data());
    require(verify_block_bytes(out.data(), bytes, 37, 0, 0), "last block overwritten");
    submit_pair(4);
    require(sched.metrics().pool_hits == 1, "same-size buffer was not reused");

    const std::int32_t demand[] = {33, 17, 32, 16, 1};
    const auto g = sched.gather(0, demand, 5, out.data());
    require(g.ready_hits == 4 && g.reuse_hits == 1, "wrong ready or hot count");
    for (int i = 0; i < 5; ++i)
        require(verify_block_bytes(out.data() + i * bytes, bytes, 37, 0, demand[i]),
                "reuse changed destination order or cached bytes");
    const auto m = sched.metrics();
    const std::size_t pair_bytes = ((2 * bytes + 4095) / 4096) * 4096;
    require(m.ready_recycled == 3 && m.pool_hits == 1 && m.pool_allocs == 2 &&
                m.pool_peak_bytes == 2 * pair_bytes && m.staging_live_bytes == 0,
            "one recycle per extent, at the aligned size");
    assert_conservation(sched, "ready pages");

    sched.reset();
    store.seal_chunk(0, 0, 38);
    submit_pair(0);
    sched.gather(0, blocks, 2, out.data());
    require(verify_block_bytes(out.data(), bytes, 38, 0, 0) &&
                verify_block_bytes(out.data() + bytes, bytes, 38, 0, 1),
            "recycled page exposed stale bytes after reset");
    assert_conservation(sched, "recycled reset");
}

void test_readiness_snapshot_and_recycled_slots() {
    MockStorageEnv store(1, 1, 128, 8192, 8);
    store.seal_chunk(0, 0, 62);
    auto cfg = AnticipationConfig::default_enabled(2, 0);
    cfg.demand_reserve_io = 2;
    cfg.max_coalesce_span = 1;
    cfg.max_gap_blocks = 0;
    AnticipationScheduler sched(cfg, store, store, store);
    store.auto_complete = false;
    const std::int32_t ids[] = {2, 4};
    require(sched.submit_exact(0, ids, 2) == 2, "two outstanding requests");
    store.complete_one_pending();
    bool advanced = false;
    store.before_poll = [&] {
        if (!advanced) {
            advanced = true;
            store.complete_one_pending();
        }
    };
    std::array<std::uint8_t, 16384> bytes{};
    const auto summary = sched.gather(0, ids, 2, bytes.data());
    require(advanced && summary.ready_hits == 1 && summary.late_joins == 1,
            "a completion arriving during demand processing was called ready");
    store.before_poll = {};
    store.auto_complete = true;
    std::array<std::int32_t, 48> wave{};
    for (std::size_t i = 0; i < wave.size(); ++i) wave[i] = static_cast<std::int32_t>(i) + 16;
    require(sched.submit_exact(0, wave.data(), wave.size()) == wave.size(),
            "immediate completions should be recycled without blocking");
    const auto metrics = sched.metrics();
    require(metrics.inflight_io_peak <= 6, "read-ahead used the demand reservation");
    assert_conservation(sched, "recycle");
}

void test_one_owner_for_a_blocking_completion() {
    MockStorageEnv store(1, 1, 64, 8192, 8);
    store.auto_complete = false;
    store.seal_chunk(0, 0, 47);
    auto cfg = AnticipationConfig::default_enabled(1, 0);
    cfg.demand_reserve_io = 1;
    std::promise<void> entered, resume;
    auto first_wait = entered.get_future();
    auto permission = resume.get_future();
    std::atomic<bool> waiting{false}, stolen{false};
    std::atomic<int> calls{0};
    store.before_wait = [&] {
        if (calls.fetch_add(1) == 0) {
            waiting.store(true);
            entered.set_value();
            permission.wait();
            waiting.store(false);
        }
    };
    store.before_poll = [&] {
        if (waiting.load()) stolen.store(true);
    };
    AnticipationScheduler sched(cfg, store, store, store);
    const std::int32_t demand = 13, hint = 35;
    std::array<std::uint8_t, 8192> result{};
    auto worker = std::async(std::launch::async, [&] {
        (void)sched.gather(0, &demand, 1, result.data());
    });
    const bool blocked = first_wait.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    try {
        if (blocked) {
            store.complete_one_pending();
            (void)sched.submit_exact(0, &hint, 1);
        }
    } catch (...) {
        resume.set_value();
        throw;
    }
    resume.set_value();
    worker.get();
    sched.cancel_speculative(true);
    require(blocked && !stolen.load(), "another poller stole a reserved completion");
    require(verify_block_bytes(result.data(), result.size(), 47, 0, demand),
            "blocking reader did not receive its payload");
    assert_conservation(sched, "blocking-owner");
}

void test_single_slot_immediate_completions() {
    MockStorageEnv store(1, 1, 64, 8192, 1);
    store.seal_chunk(0, 0, 999);
    for (bool immediate : {true, false}) {
        store.auto_complete = immediate;
        auto cfg = AnticipationConfig::default_enabled(1, 0);
        cfg.max_coalesce_span = 1;
        cfg.max_gap_blocks = 0;
        AnticipationScheduler sched(cfg, store, store, store);
        const std::array<std::int32_t, 5> blocks{53, 2, 9, 8, 63};
        std::vector<std::uint8_t> bytes(blocks.size()*8192);
        (void)sched.gather(0, blocks.data(), blocks.size(), bytes.data());
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            require(verify_block_bytes(bytes.data()+i*8192, 8192, 999, 0, blocks[i]),
                    "single-slot completion delivered the wrong bytes");
        }
        require(sched.metrics().demand_io_ops == blocks.size(), "single-slot reads missing");
        assert_conservation(sched, "single-slot");
    }
}

}  // namespace

int main() {
    for (const auto bytes : {4352u, 8192u}) {
        test_corrupt_ready_page(bytes, false);
        test_corrupt_ready_page(bytes, true);
    }
    test_projection_submission_order();
    test_unused_protected_capacity_is_borrowable();
    test_ready_page_recycling(4352);
    test_ready_page_recycling(8192);
    test_readiness_snapshot_and_recycled_slots();
    test_one_owner_for_a_blocking_completion();
    test_single_slot_immediate_completions();
    test_default_off_and_config_parsing();
    test_exactness_and_misprediction_repair(8192, "FP16");
    test_exactness_and_misprediction_repair(4352, "Q8_0");
    test_ready_vs_late_join_and_conservation();
    test_budget_and_io_reservation_and_priority();
    test_hot_page_protection();
    test_precision_gate_throttle_and_recovery();
    test_fault_injection_and_cancel_join_repair();
    std::cout << "ALL ANTICIPATION CONTRACT TESTS PASSED\n";
    return 0;
}
