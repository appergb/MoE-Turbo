// Offline C++17/20 contract & invariant verification for inference/experts/compute/active_rows.
// Runs without CUDA hardware, exercising:
//   1. Env allowlist parser (strict default OFF + fail-closed unknown tokens).
//   2. Pure host eligibility gate (all BypassReason paths + persistent CTA scaling).
//   3. Q4_K / Q5_K / Q6_K bit-unpacking codec vs scalar GGML block formulas.
//   4. Heavy-first 2-tier active compaction plan oracle (invalid/cold/hot/tail edge cases).
//   5. Persistent work-stealing and static-strided schedule completeness under adversarial races.
//   6. Composition root DI, multi-threaded lock-free telemetry, and one-line stderr rendering.

#include "inference/experts/compute/active_rows/adapters/env_config.hpp"
#include "inference/experts/compute/active_rows/adapters/telemetry.hpp"
#include "inference/experts/compute/active_rows/domain/codec.hpp"
#include "inference/experts/compute/active_rows/domain/ports.hpp"
#include "inference/experts/compute/active_rows/domain/types.hpp"
#include "inference/experts/compute/active_rows/policy/gate.hpp"
#include "inference/experts/compute/active_rows/reference/cpu_reference.hpp"
#include "inference/experts/compute/active_rows/runtime.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace ar = moe_turbo::experts::compute::active_rows;
namespace codec = moe_turbo::experts::compute::active_rows::codec;
namespace ref = moe_turbo::experts::compute::active_rows::reference;

#define AR_CHECK(cond)                                                                                \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            throw std::runtime_error(std::string("CHECK FAILED at line ") + std::to_string(__LINE__) + \
                                     ": " #cond);                                                     \
        }                                                                                             \
    } while (0)

ar::DispatchInput valid_input(int n_tok = 8, int gu_type = ar::kTypeQ4K, int d_type = ar::kTypeQ6K) {
    ar::DispatchInput in{};
    in.sm_ok = true;
    in.sm_count = 36;  // RTX 4070 Laptop
    in.gu_type = gu_type;
    in.d_type = d_type;
    in.n_tok = n_tok;
    in.n_used = 8;
    in.n_embd = 2048;
    in.n_ff = 512;
    in.up_off = 512u * (2048u / 256u) * (gu_type == ar::kTypeQ4K ? 144u : (gu_type == ar::kTypeQ5K ? 176u : 210u));
    in.down_off = 2u * in.up_off;
    in.xq_addr = 0x10000u;
    in.hq_addr = 0x20000u;
    in.out_addr = 0x30000u;
    in.grp_addr = 0x40000u;
    in.grp_bytes = 6144u;
    in.has_table = true;
    in.has_ids = true;
    in.has_cpu_placeholder = true;
    return in;
}

void test_env_parser() {
    AR_CHECK(ar::parse_mode(nullptr) == ar::Mode::Off);
    AR_CHECK(ar::parse_mode("") == ar::Mode::Off);
    AR_CHECK(ar::parse_mode("0") == ar::Mode::Off);
    AR_CHECK(ar::parse_mode("off") == ar::Mode::Off);
    AR_CHECK(ar::parse_mode("1") == ar::Mode::Compact);
    AR_CHECK(ar::parse_mode("compact") == ar::Mode::Compact);
    AR_CHECK(ar::parse_mode("static") == ar::Mode::Static);
    AR_CHECK(ar::parse_mode("compact_wide") == ar::Mode::CompactWide);
    // Strict allowlist: unknown tokens must fail closed to Mode::Off.
    AR_CHECK(ar::parse_mode("2") == ar::Mode::Off);
    AR_CHECK(ar::parse_mode("true") == ar::Mode::Off);
    AR_CHECK(ar::parse_mode("COMPACT") == ar::Mode::Off);
    AR_CHECK(ar::parse_mode("compact,trace=1") == ar::Mode::Off);
    AR_CHECK(ar::parse_mode("1 ") == ar::Mode::Off);

    AR_CHECK(!ar::parse_trace(nullptr));
    AR_CHECK(!ar::parse_trace(""));
    AR_CHECK(!ar::parse_trace("0"));
    AR_CHECK(!ar::parse_trace("true"));
    AR_CHECK(!ar::parse_trace("10"));
    AR_CHECK(ar::parse_trace("1"));

    ar::PolicyConfig def{};
    AR_CHECK(!def.enabled());
    AR_CHECK(!def.trace);
    AR_CHECK(std::strcmp(ar::mode_name(ar::Mode::Off), "off") == 0);
    AR_CHECK(std::strcmp(ar::mode_name(ar::Mode::Compact), "compact") == 0);
    AR_CHECK(std::strcmp(ar::mode_name(ar::Mode::Static), "static") == 0);
    AR_CHECK(std::strcmp(ar::mode_name(ar::Mode::CompactWide), "compact_wide") == 0);
}

void test_eligibility_gate() {
    ar::PolicyConfig cfg_on{ar::Mode::Compact, false};
    ar::PolicyConfig cfg_off{ar::Mode::Off, false};
    ar::LaunchPlan lp{};

    // Disabled
    AR_CHECK(ar::evaluate_dispatch(cfg_off, valid_input(), lp) == ar::BypassReason::Disabled);
    AR_CHECK(!lp.valid());

    // Arch unsupported
    {
        auto in = valid_input();
        in.sm_ok = false;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in, lp) == ar::BypassReason::ArchUnsupported);
    }

    // Format unsupported
    for (int bad : {0, 8, 10, 11, 15, 18, 21}) {
        auto in1 = valid_input();
        in1.gu_type = bad;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in1, lp) == ar::BypassReason::FormatUnsupported);
        auto in2 = valid_input();
        in2.d_type = bad;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in2, lp) == ar::BypassReason::FormatUnsupported);
    }

    // Rows / slots out of range
    {
        auto in0 = valid_input(0);
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in0, lp) == ar::BypassReason::RowsOrSlotsOutOfRange);
        auto in_big = valid_input(17);  // 17 * 8 = 136 > 128
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in_big, lp) == ar::BypassReason::RowsOrSlotsOutOfRange);
        auto in_u0 = valid_input(4);
        in_u0.n_used = 0;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in_u0, lp) == ar::BypassReason::RowsOrSlotsOutOfRange);
    }

    // Geometry unsupported
    for (int bad_dim : {0, 256, 768, 4608}) {
        auto in1 = valid_input();
        in1.n_embd = bad_dim;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in1, lp) == ar::BypassReason::GeometryUnsupported);
        auto in2 = valid_input();
        in2.n_ff = bad_dim;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in2, lp) == ar::BypassReason::GeometryUnsupported);
    }

    // Offset unaligned
    {
        auto in1 = valid_input(8, ar::kTypeQ4K, ar::kTypeQ6K);
        in1.up_off += 8u;  // Q4_K needs 16B alignment
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in1, lp) == ar::BypassReason::OffsetUnaligned);
        auto in2 = valid_input(8, ar::kTypeQ4K, ar::kTypeQ6K);
        in2.down_off += 2u;  // Q6_K needs 4B alignment
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in2, lp) == ar::BypassReason::OffsetUnaligned);
        auto in3 = valid_input(8, ar::kTypeQ4K, ar::kTypeQ5K);
        in3.down_off += 4u;  // Q5_K needs 16B alignment
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in3, lp) == ar::BypassReason::OffsetUnaligned);
    }

    // Buffer / pointer invalid
    {
        auto in = valid_input();
        in.has_table = false;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in, lp) == ar::BypassReason::BufferOrPointerInvalid);
        in = valid_input();
        in.has_ids = false;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in, lp) == ar::BypassReason::BufferOrPointerInvalid);
        in = valid_input();
        in.xq_addr = 0x10008u;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in, lp) == ar::BypassReason::BufferOrPointerInvalid);
        in = valid_input();
        in.hq_addr = 0x20004u;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in, lp) == ar::BypassReason::BufferOrPointerInvalid);
        in = valid_input();
        in.out_addr = 0u;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in, lp) == ar::BypassReason::BufferOrPointerInvalid);
    }

    // Group buffer missing or undersized or unaligned
    {
        auto in = valid_input();
        in.grp_addr = 0u;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in, lp) == ar::BypassReason::GroupBufferMissing);
        in = valid_input();
        in.grp_addr = 0x40008u;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in, lp) == ar::BypassReason::GroupBufferMissing);
        in = valid_input();
        in.grp_bytes = sizeof(ar::ActiveRowsPlan) - 1u;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in, lp) == ar::BypassReason::GroupBufferMissing);
    }

    // Single-row without CPU placeholder must bypass cleanly
    {
        auto in = valid_input(1);
        in.has_cpu_placeholder = false;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in, lp) == ar::BypassReason::SingleRowNoPlaceholder);
        // Single-row WITH CPU placeholder MUST hit!
        in.has_cpu_placeholder = true;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in, lp) == ar::BypassReason::None);
        AR_CHECK(lp.rr == 8);
        AR_CHECK(lp.gu_grid_ctas == 128);  // min(8*16=128, 36*4=144)
        AR_CHECK(lp.dn_grid_ctas == 144);  // min(8*32=256, 36*4=144)
        AR_CHECK(lp.plan_threads == 64);
        AR_CHECK(lp.down_single_step);
        AR_CHECK(lp.work_steal);
    }

    // RTX 4070 Laptop (36 SMs) CTA compression checks across rows=1..16
    for (int rows : {2, 3, 4, 8, 12, 16}) {
        auto in = valid_input(rows);
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in, lp) == ar::BypassReason::None);
        AR_CHECK(lp.rr == rows * 8);
        AR_CHECK(lp.baseline_gu_ctas == rows * 8 * 16);
        AR_CHECK(lp.baseline_dn_ctas == rows * 8 * 32);
        AR_CHECK(lp.gu_grid_ctas == std::min(rows * 8 * 16, 144));
        AR_CHECK(lp.dn_grid_ctas == std::min(rows * 8 * 32, 144));
        AR_CHECK(lp.plan_threads == (rows <= 8 ? 64 : 128));
    }

    // Static & CompactWide mode properties
    {
        ar::PolicyConfig cfg_static{ar::Mode::Static, true};
        AR_CHECK(ar::evaluate_dispatch(cfg_static, valid_input(8), lp) == ar::BypassReason::None);
        AR_CHECK(!lp.work_steal);
        AR_CHECK(lp.trace);
        AR_CHECK(lp.gu_grid_ctas == 144);
        AR_CHECK(lp.dn_grid_ctas == 144);

        ar::PolicyConfig cfg_wide{ar::Mode::CompactWide, false};
        AR_CHECK(ar::evaluate_dispatch(cfg_wide, valid_input(8), lp) == ar::BypassReason::None);
        AR_CHECK(lp.work_steal);
        AR_CHECK(lp.gu_grid_ctas == 216);  // 36 * 6
        AR_CHECK(lp.dn_grid_ctas == 216);
    }

    // MultiStep (n_ff = 1024) and SM scaling (16, 128, 170 SMs)
    {
        auto in = valid_input(8);
        in.n_ff = 1024;
        in.up_off = 1024u * 8u * 144u;
        in.down_off = 2u * in.up_off;
        AR_CHECK(ar::evaluate_dispatch(cfg_on, in, lp) == ar::BypassReason::None);
        AR_CHECK(!lp.down_single_step);
        AR_CHECK(lp.gu_tiles_x == 32);
        AR_CHECK(lp.dn_tiles_x == 32);
    }
    AR_CHECK(ar::select_persistent_ctas(2048, 16, 4) == 64);
    AR_CHECK(ar::select_persistent_ctas(2048, 36, 4) == 144);
    AR_CHECK(ar::select_persistent_ctas(2048, 128, 4) == 512);
    AR_CHECK(ar::select_persistent_ctas(2048, 170, 4) == 680);
    AR_CHECK(ar::select_persistent_ctas(2048, 300, 4) == ar::kMaxPersistentCtas);
    AR_CHECK(ar::select_persistent_ctas(16, 36, 4) == 16);
}

void test_codec_bit_exactness() {
    std::mt19937 rng(0xA1B2C3D4u);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    // 1. Q4_K / Q5_K packed scale+min decode vs scalar GGML formula
    for (int trial = 0; trial < 5000; ++trial) {
        std::uint8_t blk_hdr[16];
        for (auto& b : blk_hdr) b = static_cast<std::uint8_t>(byte_dist(rng));
        std::uint32_t h1 = 0, h2 = 0, h3 = 0;
        std::memcpy(&h1, blk_hdr + 4, 4);
        std::memcpy(&h2, blk_hdr + 8, 4);
        std::memcpy(&h3, blk_hdr + 12, 4);

        for (int lane = 0; lane < 32; ++lane) {
            const int g4 = codec::q45_g4(lane);
            const int bq8_offset = codec::q45_bq8_offset(lane);
            const auto sm = codec::unpack_q45_scales_from_hdr(h1, h2, h3, g4);
            std::uint8_t sc0 = 0, sc1 = 0, m0 = 0, m1 = 0;
            ref::scalar_k_scale_min(blk_hdr + 4, bq8_offset, sc0, sc1, m0, m1);
            AR_CHECK(codec::scm_sc0(sm.scm) == static_cast<int>(sc0));
            AR_CHECK(codec::scm_sc1(sm.scm) == static_cast<int>(sc1));
            AR_CHECK(codec::scm_m0(sm.scm) == static_cast<int>(m0));
            AR_CHECK(codec::scm_m1(sm.scm) == static_cast<int>(m1));
        }
    }

    // 2. Q4_K and Q5_K quant unpack vs byte-by-byte reference
    std::uniform_int_distribution<std::uint32_t> u32_dist(0u, 0xFFFFFFFFu);
    for (int trial = 0; trial < 5000; ++trial) {
        const std::uint32_t v0 = u32_dist(rng);
        const std::uint32_t v1 = u32_dist(rng);
        const std::uint32_t qh0 = u32_dist(rng);
        const std::uint32_t qh1 = u32_dist(rng);

        const auto q4 = codec::unpack_q4_quants(v0, v1);
        for (int b = 0; b < 4; ++b) {
            const std::uint8_t x0 = static_cast<std::uint8_t>((v0 >> (8 * b)) & 0xFFu);
            const std::uint8_t x1 = static_cast<std::uint8_t>((v1 >> (8 * b)) & 0xFFu);
            AR_CHECK(((q4.q00 >> (8 * b)) & 0xFF) == (x0 & 0x0F));
            AR_CHECK(((q4.q10 >> (8 * b)) & 0xFF) == (x1 & 0x0F));
            AR_CHECK(((q4.q01 >> (8 * b)) & 0xFF) == ((x0 >> 4) & 0x0F));
            AR_CHECK(((q4.q11 >> (8 * b)) & 0xFF) == ((x1 >> 4) & 0x0F));
        }

        for (int bq8_offset : {0, 2, 4, 6}) {
            const auto q5 = codec::unpack_q5_quants(v0, v1, qh0, qh1, bq8_offset);
            for (int b = 0; b < 4; ++b) {
                const std::uint8_t x0 = static_cast<std::uint8_t>((v0 >> (8 * b)) & 0xFFu);
                const std::uint8_t x1 = static_cast<std::uint8_t>((v1 >> (8 * b)) & 0xFFu);
                const std::uint8_t h0 = static_cast<std::uint8_t>((qh0 >> (8 * b)) & 0xFFu);
                const std::uint8_t h1 = static_cast<std::uint8_t>((qh1 >> (8 * b)) & 0xFFu);
                const int e00 = (x0 & 0x0F) | (((h0 >> bq8_offset) & 1) << 4);
                const int e10 = (x1 & 0x0F) | (((h1 >> bq8_offset) & 1) << 4);
                const int e01 = ((x0 >> 4) & 0x0F) | (((h0 >> (bq8_offset + 1)) & 1) << 4);
                const int e11 = ((x1 >> 4) & 0x0F) | (((h1 >> (bq8_offset + 1)) & 1) << 4);
                AR_CHECK(((q5.q00 >> (8 * b)) & 0xFF) == e00);
                AR_CHECK(((q5.q10 >> (8 * b)) & 0xFF) == e10);
                AR_CHECK(((q5.q01 >> (8 * b)) & 0xFF) == e01);
                AR_CHECK(((q5.q11 >> (8 * b)) & 0xFF) == e11);
            }
        }
    }

    // 3. Q6_K lane formulas and 16-bit funnel shift
    for (int lane = 0; lane < 32; ++lane) {
        const int ip = lane / 16;
        const int il = lane % 16;
        const int is = 8 * ip + il / 4;
        const int iq = (il / 8) * 2;
        AR_CHECK(codec::q6_qh_word_index(lane) == 8 * ip + (il % 8));
        AR_CHECK(codec::q6_vh_shift(lane) == iq);
        AR_CHECK(codec::q6_scale_offset(lane) == is);
        AR_CHECK(codec::q6_bq8_offset(lane) == 4 * ip + (il / 8));
    }
    for (int i = 0; i < 4096; ++i) {
        const std::uint32_t lo = u32_dist(rng);
        const std::uint32_t hi = u32_dist(rng);
        const std::uint32_t expected = (lo >> 16) | (hi << 16);
        AR_CHECK(codec::shift_right_16(lo, hi) == expected);
    }

    // 4. Alignment helpers
    AR_CHECK(codec::blob_fast_aligned(0x1000u, ar::kTypeQ4K));
    AR_CHECK(!codec::blob_fast_aligned(0x1004u, ar::kTypeQ4K));
    AR_CHECK(!codec::blob_fast_aligned(0x1002u, ar::kTypeQ4K));
    AR_CHECK(!codec::blob_fast_aligned(0x1001u, ar::kTypeQ4K));
    AR_CHECK(codec::blob_fast_aligned(0x1004u, ar::kTypeQ6K));
    AR_CHECK(!codec::blob_fast_aligned(0x1002u, ar::kTypeQ6K));
    AR_CHECK(codec::blob_half_aligned(0x1002u));
    AR_CHECK(!codec::blob_half_aligned(0x1001u));
}

void assert_plan_invariants(const ar::ActiveRowsPlan& plan, const std::vector<int32_t>& ids,
                            const std::vector<const void*>& table, const void* cpu_ph, int n_used) {
    const int rr = static_cast<int>(ids.size());
    AR_CHECK(plan.gu_cursor == 0u);
    AR_CHECK(plan.dn_cursor == 0u);
    AR_CHECK(plan.total_slots == rr);
    AR_CHECK(plan.n_hot_entries + plan.n_cold_slots == rr);
    AR_CHECK(plan.hot_start[0] == 0u);
    AR_CHECK(plan.hot_start[plan.n_hot_groups] == static_cast<std::uint16_t>(plan.n_hot_entries));
    AR_CHECK(plan.n_invalid_slots <= plan.n_cold_slots);

    // Verify 2-tier heavy-first ordering: once cn == 1 appears, no cn >= 2 may follow.
    bool seen_single = false;
    std::set<int32_t> seen_experts;
    std::vector<int> slot_visits(static_cast<std::size_t>(rr), 0);
    for (int g = 0; g < plan.n_hot_groups; ++g) {
        const int e0 = static_cast<int>(plan.hot_start[g]);
        const int e1 = static_cast<int>(plan.hot_start[g + 1]);
        const int cn = e1 - e0;
        AR_CHECK(cn >= 1);
        if (cn == 1) {
            seen_single = true;
        } else {
            AR_CHECK(!seen_single);
        }
        const int32_t exp_id = plan.hot_expert[g];
        AR_CHECK(exp_id >= 0 && exp_id < static_cast<int>(table.size()));
        AR_CHECK(table[static_cast<std::size_t>(exp_id)] != nullptr);
        AR_CHECK(table[static_cast<std::size_t>(exp_id)] != cpu_ph);
        AR_CHECK(seen_experts.insert(exp_id).second);
        for (int pos = e0; pos < e1; ++pos) {
            const int slot = static_cast<int>(plan.hot_slot[pos]);
            const int tok = static_cast<int>(plan.hot_tok[pos]);
            AR_CHECK(slot >= 0 && slot < rr);
            AR_CHECK(tok == slot / n_used);
            AR_CHECK(ids[static_cast<std::size_t>(slot)] == exp_id);
            slot_visits[static_cast<std::size_t>(slot)]++;
        }
    }

    int counted_invalid = 0;
    for (int c = 0; c < plan.n_cold_slots; ++c) {
        const int slot = static_cast<int>(plan.cold_slot[c]);
        AR_CHECK(slot >= 0 && slot < rr);
        if (c > 0) AR_CHECK(plan.cold_slot[c] > plan.cold_slot[c - 1]);
        const int32_t e = ids[static_cast<std::size_t>(slot)];
        const bool is_inv = (e < 0 || e >= static_cast<int>(table.size()) ||
                             table[static_cast<std::size_t>(e)] == nullptr);
        if (is_inv) {
            ++counted_invalid;
        } else {
            AR_CHECK(table[static_cast<std::size_t>(e)] == cpu_ph);
        }
        slot_visits[static_cast<std::size_t>(slot)]++;
    }
    AR_CHECK(counted_invalid == plan.n_invalid_slots);

    for (int s = 0; s < rr; ++s) {
        AR_CHECK(slot_visits[static_cast<std::size_t>(s)] == 1);
    }
}

void test_plan_compaction_oracle() {
    int dummy_hot = 1;
    int dummy_ph = 2;
    const void* hot_p = &dummy_hot;
    const void* ph_p = &dummy_ph;

    // 1. All-cold
    {
        std::vector<const void*> tbl(256, ph_p);
        std::vector<int32_t> ids(24, 5);
        auto p = ref::build_plan_reference(ids.data(), tbl.data(), 256, ph_p, 24, 8);
        assert_plan_invariants(p, ids, tbl, ph_p, 8);
        AR_CHECK(p.n_hot_groups == 0 && p.n_hot_entries == 0 && p.n_cold_slots == 24 && p.n_invalid_slots == 0);
    }

    // 2. All-hot with mixed heavy (cn=3, cn=2) and single (cn=1) in interleaved order
    {
        std::vector<const void*> tbl(256, hot_p);
        // slot 0: e=10 (cn=1), slot 1: e=20 (cn=2), slot 2: e=30 (cn=1),
        // slot 3: e=40 (cn=3), slot 4: e=20, slot 5: e=40, slot 6: e=50 (cn=1), slot 7: e=40
        std::vector<int32_t> ids = {10, 20, 30, 40, 20, 40, 50, 40};
        auto p = ref::build_plan_reference(ids.data(), tbl.data(), 256, ph_p, 8, 8);
        assert_plan_invariants(p, ids, tbl, ph_p, 8);
        AR_CHECK(p.n_hot_groups == 5);
        // Heavy tier first: 20 (first seen at 1), 40 (first seen at 3); then singles: 10, 30, 50
        AR_CHECK(p.hot_expert[0] == 20 && (p.hot_start[1] - p.hot_start[0]) == 2);
        AR_CHECK(p.hot_expert[1] == 40 && (p.hot_start[2] - p.hot_start[1]) == 3);
        AR_CHECK(p.hot_expert[2] == 10 && (p.hot_start[3] - p.hot_start[2]) == 1);
        AR_CHECK(p.hot_expert[3] == 30 && (p.hot_start[4] - p.hot_start[3]) == 1);
        AR_CHECK(p.hot_expert[4] == 50 && (p.hot_start[5] - p.hot_start[4]) == 1);
    }

    // 3. Invalid experts (e < 0, e >= n_expert, table[e] == nullptr) + placeholder + single hot
    {
        std::vector<const void*> tbl(256, ph_p);
        tbl[7] = nullptr;
        tbl[42] = hot_p;
        std::vector<int32_t> ids = {-1, 7, 100, 42, 300, 7, 100, -5};
        auto p = ref::build_plan_reference(ids.data(), tbl.data(), 256, ph_p, 8, 8);
        assert_plan_invariants(p, ids, tbl, ph_p, 8);
        AR_CHECK(p.n_hot_groups == 1 && p.n_hot_entries == 1 && p.hot_expert[0] == 42);
        AR_CHECK(p.n_cold_slots == 7 && p.n_invalid_slots == 5);
    }

    // 4. 2,000 randomized DFlash2 & wide decode trials (rows=1..16, hit rates 30%/72.8%/95%)
    std::mt19937 rng(0x51A7E015u);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<int> row_dist(1, 16);
    std::uniform_int_distribution<int> exp_dist(0, 255);
    const double hit_rates[3] = {0.30, 0.728, 0.95};
    for (int trial = 0; trial < 2000; ++trial) {
        const int rows = row_dist(rng);
        const int rr = rows * 8;
        const double hr = hit_rates[trial % 3];
        std::vector<const void*> tbl(256, ph_p);
        for (int e = 0; e < 256; ++e) {
            const double r = u01(rng);
            if (r < hr) tbl[static_cast<std::size_t>(e)] = hot_p;
            else if (r > 0.985) tbl[static_cast<std::size_t>(e)] = nullptr;
        }
        std::vector<int32_t> ids(static_cast<std::size_t>(rr));
        for (int i = 0; i < rr; ++i) {
            if (u01(rng) < 0.01) ids[static_cast<std::size_t>(i)] = -1;
            else if (u01(rng) < 0.35) ids[static_cast<std::size_t>(i)] = i % 16;  // realistic hot-expert reuse
            else ids[static_cast<std::size_t>(i)] = exp_dist(rng);
        }
        auto p = ref::build_plan_reference(ids.data(), tbl.data(), 256, ph_p, rr, 8);
        assert_plan_invariants(p, ids, tbl, ph_p, 8);
    }
}

void test_persistent_schedule_completeness() {
    std::mt19937 rng(0x7A5C5C4Eu);
    for (int grid : {1, 16, 32, 144, 216}) {
        std::vector<int> fwd(static_cast<std::size_t>(grid));
        std::iota(fwd.begin(), fwd.end(), 0);
        std::vector<int> rev = fwd;
        std::reverse(rev.begin(), rev.end());

        for (int total : {0, 1, 7, 32, 144, 145, 512, 1024, 2048}) {
            // Static strided
            auto vs = ref::simulate_persistent_schedule(total, grid, false, fwd);
            AR_CHECK(static_cast<int>(vs.size()) == total);
            for (int v : vs) AR_CHECK(v == 1);

            // Dynamic work-stealing: forward, reverse, and random CTA completion orders
            for (const auto& ord : {fwd, rev}) {
                auto vw = ref::simulate_persistent_schedule(total, grid, true, ord);
                AR_CHECK(static_cast<int>(vw.size()) == total);
                for (int v : vw) AR_CHECK(v == 1);
            }
            for (int rep = 0; rep < 5; ++rep) {
                auto shuf = fwd;
                std::shuffle(shuf.begin(), shuf.end(), rng);
                auto vw = ref::simulate_persistent_schedule(total, grid, true, shuf);
                AR_CHECK(static_cast<int>(vw.size()) == total);
                for (int v : vw) AR_CHECK(v == 1);
            }
        }
    }
}

class StubConfigSource final : public ar::ConfigSource {
public:
    explicit StubConfigSource(ar::PolicyConfig cfg) noexcept : cfg_(cfg) {}
    ar::PolicyConfig load() const noexcept override { return cfg_; }

private:
    ar::PolicyConfig cfg_;
};

void test_runtime_di_and_concurrency() {
    // Dependency-injected runtime (completely isolated from process environment)
    StubConfigSource src(ar::PolicyConfig{ar::Mode::Compact, true});
    ar::AtomicTelemetryAdapter sink{};
    ar::ActiveRowsRuntime rt(src, sink);

    AR_CHECK(rt.env_enabled());
    AR_CHECK(rt.active());
    AR_CHECK(rt.trace_enabled());

    // Multi-threaded hit & fallback stress (TSan-checked)
    constexpr int kThreads = 8;
    constexpr int kIters = 1000;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            ar::LaunchPlan lp{};
            auto in_ok = valid_input(1 + (t % 8));
            auto in_bad = valid_input(1);
            in_bad.has_cpu_placeholder = false;
            for (int i = 0; i < kIters; ++i) {
                AR_CHECK(rt.plan_dispatch(in_ok, lp) == ar::BypassReason::None);
                AR_CHECK(rt.plan_dispatch(in_bad, lp) == ar::BypassReason::SingleRowNoPlaceholder);
            }
        });
    }
    for (auto& w : workers) w.join();

    auto snap = rt.snapshot();
    AR_CHECK(snap.hits == static_cast<std::uint64_t>(kThreads * kIters));
    AR_CHECK(snap.hits_single_step == snap.hits);
    AR_CHECK(snap.hits_multi_step == 0u);
    AR_CHECK(snap.fallbacks == static_cast<std::uint64_t>(kThreads * kIters));
    AR_CHECK(snap.fallbacks_by_reason[ar::bypass_index(ar::BypassReason::SingleRowNoPlaceholder)] ==
             static_cast<std::uint64_t>(kThreads * kIters));
    AR_CHECK(snap.launched_gu_ctas < snap.baseline_gu_ctas);
    AR_CHECK(snap.launched_dn_ctas < snap.baseline_dn_ctas);

    // Override to Mode::Off -> zero additional telemetry mutations
    rt.set_mode_override(static_cast<int>(ar::Mode::Off));
    AR_CHECK(!rt.active());
    ar::LaunchPlan lp{};
    AR_CHECK(rt.plan_dispatch(valid_input(8), lp) == ar::BypassReason::Disabled);
    auto snap2 = rt.snapshot();
    AR_CHECK(snap2.hits == snap.hits && snap2.fallbacks == snap.fallbacks);

    // Telemetry rendering formatting check
    snap2.device_counters_ok = true;
    snap2.device.plan_execs = 40;
    snap2.device.hot_groups_sum = 620;
    snap2.device.hot_entries_sum = 1860;
    snap2.device.cold_slots_sum = 700;
    snap2.device.invalid_slots_sum = 0;
    snap2.device.gu_active_tiles = 9920;
    snap2.device.dn_active_tiles = 19840;
    char line[1024];
    ar::render_telemetry_line(line, sizeof(line), ar::PolicyConfig{ar::Mode::Compact, true}, snap2);
    const std::string rendered(line);
    AR_CHECK(rendered.find("moe-turbo: active_rows mode=compact trace=1") != std::string::npos);
    AR_CHECK(rendered.find("dev_execs=40") != std::string::npos);
    AR_CHECK(rendered.find("single_row_no_placeholder:") != std::string::npos);
    AR_CHECK(rendered.back() == '\n');

    rt.reset_telemetry();
    auto snap3 = rt.snapshot();
    AR_CHECK(snap3.hits == 0u && snap3.fallbacks == 0u);
}

}  // namespace

int main() try {
    test_env_parser();
    test_eligibility_gate();
    test_codec_bit_exactness();
    test_plan_compaction_oracle();
    test_persistent_schedule_completeness();
    test_runtime_di_and_concurrency();
    std::puts("active_rows offline_contract_test: PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "active_rows offline_contract_test FAIL: %s\n", e.what());
    return 1;
}
