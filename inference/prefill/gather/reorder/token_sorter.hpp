#pragma once

// Zero-allocation monotonic ascending token-ID CSR offset builder for opt-in
// sort_tok=1 mode.
//
// In stock engine.cpp, tok_ids[] is populated in first-seen expert order,
// causing moe_gather_add to sweep the 165 MiB acc buffer m_sub times across
// sparse token strides. Reordering tok_ids[] strictly ascending while leaving
// Pass 2's (j = 0..m_sub-1, k = 0..sl.len-1) scatter order untouched:
//   - produces 100% bit-for-bit identical per-token [p0, p1) (row_idx, row_w)
//     sequences (0-ULP exact);
//   - turns acc into a single monotonic ascending address stream;
//   - allocates zero heap memory and leaves caller arrays untouched if any
//     precondition fails.

#include "../domain/ports.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace moe_turbo::prefill::gather {

class MonotonicCsrTokenOrderer final : public ICsrTokenOrderer {
public:
    CsrSortResult build_monotonic_offsets(int win_tokens, int sub_n_tok, std::uint32_t epoch,
                                          const std::uint32_t* tok_mark, std::int32_t* tok_pos,
                                          std::int32_t* csr_tok, const std::int32_t* csr_cnt,
                                          std::int32_t* csr_cur, std::int32_t* h_tok_ids,
                                          std::int32_t* h_tok_off) const noexcept override {
        CsrSortResult res{};
        if (win_tokens <= 0 || sub_n_tok <= 0 || !tok_mark || !tok_pos || !csr_tok || !csr_cnt || !csr_cur ||
            !h_tok_ids || !h_tok_off) {
            return res;
        }

        // Branch 1: Dense linear scan over tok_mark[0..win_tokens).
        // O(win_tokens) sequential L2 scan; commits tok_pos only after confirming
        // all sub_n_tok marks match so failed invariants never corrupt caller state.
        const std::int64_t dense_limit =
            static_cast<std::int64_t>(sub_n_tok) * static_cast<std::int64_t>(kDenseScanFactor);
        if (static_cast<std::int64_t>(win_tokens) <= dense_limit) {
            int new_i = 0;
            int csr_off = 0;
            bool ok = true;
            for (int t = 0; t < win_tokens; ++t) {
                if (tok_mark[static_cast<std::size_t>(t)] != epoch) continue;
                if (new_i >= sub_n_tok) {
                    ok = false;
                    break;
                }
                const std::int32_t old_i = tok_pos[static_cast<std::size_t>(t)];
                if (old_i < 0 || old_i >= sub_n_tok) {
                    ok = false;
                    break;
                }
                const std::int32_t cnt = csr_cnt[static_cast<std::size_t>(old_i)];
                h_tok_ids[static_cast<std::size_t>(new_i)] = static_cast<std::int32_t>(t);
                h_tok_off[static_cast<std::size_t>(new_i)] = csr_off;
                csr_cur[static_cast<std::size_t>(new_i)] = csr_off;
                csr_off += cnt;
                ++new_i;
            }
            if (ok && new_i == sub_n_tok) {
                for (int i = 0; i < sub_n_tok; ++i) {
                    tok_pos[static_cast<std::size_t>(h_tok_ids[static_cast<std::size_t>(i)])] = i;
                }
                h_tok_off[static_cast<std::size_t>(sub_n_tok)] = csr_off;
                res.applied = true;
                res.method = CsrSortMethod::kDenseLinearScan;
                res.total_rows = csr_off;
                return res;
            }
            return res;
        }

        // Validate csr_tok bounds before mutating anything so failed invariants leave caller state intact.
        bool radix_ok = (sub_n_tok >= kRadixMinUnique && win_tokens <= kRadixMaxTokens);
        std::uint32_t c0[256] = {};
        std::uint32_t c1[256] = {};
        for (int i = 0; i < sub_n_tok; ++i) {
            const std::int32_t t = csr_tok[static_cast<std::size_t>(i)];
            if (t < 0 || t >= win_tokens) return res;
            const std::int32_t old_i = tok_pos[static_cast<std::size_t>(t)];
            if (old_i < 0 || old_i >= sub_n_tok) return res;
            if (radix_ok) {
                const std::uint32_t u = static_cast<std::uint32_t>(t);
                ++c0[u & 0xFFu];
                ++c1[(u >> 8u) & 0xFFu];
            }
        }

        // Branch 2: Sparse 2-pass 8-bit LSD radix sort purely in cached CPU RAM
        // (csr_tok <-> csr_cur ping-pong), followed by sequential write-only emit
        // to pinned h_tok_ids / h_tok_off.
        if (radix_ok) {
            std::uint32_t s0 = 0;
            std::uint32_t s1 = 0;
            for (int b = 0; b < 256; ++b) {
                const std::uint32_t n0 = c0[b];
                const std::uint32_t n1 = c1[b];
                c0[b] = s0;
                c1[b] = s1;
                s0 += n0;
                s1 += n1;
            }
            for (int i = 0; i < sub_n_tok; ++i) {
                const std::int32_t t = csr_tok[static_cast<std::size_t>(i)];
                const std::uint32_t idx = c0[static_cast<std::uint32_t>(t) & 0xFFu]++;
                csr_cur[idx] = t;
            }
            for (int i = 0; i < sub_n_tok; ++i) {
                const std::int32_t t = csr_cur[static_cast<std::size_t>(i)];
                const std::uint32_t idx = c1[(static_cast<std::uint32_t>(t) >> 8u) & 0xFFu]++;
                csr_tok[idx] = t;
            }
            res.method = CsrSortMethod::kRadix2Pass8Bit;
        } else {
            // Branch 3: Tiny sub_n_tok or win_tokens > 65536 fallback using std::sort in CPU RAM.
            std::sort(csr_tok, csr_tok + sub_n_tok);
            res.method = CsrSortMethod::kStdSort;
        }

        int csr_off = 0;
        for (int i = 0; i < sub_n_tok; ++i) {
            const std::int32_t t = csr_tok[static_cast<std::size_t>(i)];
            const std::int32_t old_i = tok_pos[static_cast<std::size_t>(t)];
            const std::int32_t cnt = csr_cnt[static_cast<std::size_t>(old_i)];
            tok_pos[static_cast<std::size_t>(t)] = i;
            h_tok_ids[static_cast<std::size_t>(i)] = t;
            h_tok_off[static_cast<std::size_t>(i)] = csr_off;
            csr_cur[static_cast<std::size_t>(i)] = csr_off;
            csr_off += cnt;
        }
        h_tok_off[static_cast<std::size_t>(sub_n_tok)] = csr_off;
        res.applied = true;
        res.total_rows = csr_off;
        return res;
    }
};

}  // namespace moe_turbo::prefill::gather
