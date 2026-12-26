#pragma once

// Host-only implementation for the opt-in post-prefill expert residency
// bootstrap ordering candidate. No CUDA/GPU/threads/allocations on hot paths
// beyond the per-request fixed cell buffer when explicitly enabled.
//
// The runtime collects only real router expert IDs observed during the current
// prompt's prefill pass (reset on every request). At loan-return construction
// it reorders the existing selected LoanEntry values in-place; it never
// changes which experts were selected, their slot pointers, batch size,
// batch count, upload bytes, epoch publication schedule, routing or output.
//
// All methods are intended to be called on the engine's main thread from the
// single request/read/end_read hooks (no internal locking). Disabled configs
// are never constructed by Engine, so disabled hot paths pay no state cost.

#include "policy.hpp"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace moe_turbo::residency::bootstrap {

struct Cell {
    std::uint32_t count = 0;
    std::uint32_t epoch = 0;
};

inline constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
inline constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

inline std::uint64_t digest_entry(std::uint64_t h, int layer, int expert) noexcept {
    h ^= static_cast<std::uint32_t>(layer);
    h *= kFnvPrime;
    h ^= static_cast<std::uint32_t>(expert);
    h *= kFnvPrime;
    return h;
}

struct Telemetry {
    std::uint64_t requests = 0;             ///< begin_prompt calls (count)
    std::uint64_t prompt_rows = 0;          ///< sum of per-layer prompt rows observed (rows)
    std::uint64_t picks = 0;                ///< sum of selected expert IDs observed (picks)
    std::uint64_t plans = 0;                ///< order/observe plans computed (count)
    std::uint64_t planned_entries = 0;      ///< loan entries planned (experts)
    std::uint64_t planned_moved = 0;        ///< planned entries changing position (entries)
    std::uint64_t planned_first_batch = 0;  ///< planned changes in first 64 positions (entries)
    std::uint64_t applied = 0;              ///< permutations actually applied (count)
    std::uint64_t applied_entries = 0;      ///< entries reordered (experts)
    std::uint64_t applied_moved = 0;        ///< entries changing position (entries)
    std::uint64_t applied_first_batch = 0;  ///< changes in first 64 positions (entries)
    std::uint64_t noop_plans = 0;           ///< plans with moved==0 (count)
    std::uint64_t observe_plans = 0;        ///< plans computed without mutation (count)
    std::uint64_t fallback_calls = 0;       ///< enabled-but-bypassed hook calls (count)
    std::uint64_t fallback_reason[static_cast<std::size_t>(Bypass::Count)]{};
    std::uint64_t last_distinct = 0;        ///< distinct observed experts in last plan (experts)
    std::uint64_t last_rows = 0;            ///< prompt rows in last plan (rows)
    std::uint64_t last_picks = 0;           ///< picks in last plan (picks)
    std::uint64_t last_before_fnv = kFnvOffset;
    std::uint64_t last_after_fnv = kFnvOffset;
};

class BootstrapRuntime {
public:
    BootstrapRuntime() noexcept : BootstrapRuntime(active_config()) {}
    explicit BootstrapRuntime(const Config& cfg) noexcept : cfg_(cfg) {}

    const Config& config() const noexcept { return cfg_; }
    const Telemetry& telemetry() const noexcept { return t_; }
    bool active() const noexcept { return cfg_.enabled(); }
    bool prompt_open() const noexcept { return prompt_open_; }
    bool consumed() const noexcept { return consumed_; }
    std::size_t state_bytes() const noexcept { return cells_.size() * kCellBytes; }
    int layers() const noexcept { return layers_; }
    int experts() const noexcept { return experts_; }

    /// Start a new request's prompt observation window. Clears all previous
    /// request state first so no expert IDs/frequencies cross requests.
    void begin_prompt(int layers, int experts) {
        if (!cfg_.enabled()) return;
        ++t_.requests;
        prompt_open_ = true;
        consumed_ = false;
        layers_ = layers;
        experts_ = experts;
        shape_bad_ = layers < 1 || layers > kMaxLayers || experts < 1 || experts > kMaxExperts;
        picks_ = 0;
        rows_ = 0;
        if (shape_bad_) {
            cells_.clear();
            rows_seen_.clear();
            return;
        }
        const std::size_t n = static_cast<std::size_t>(layers_) * static_cast<std::size_t>(experts_);
        if (cells_.size() != n) cells_.assign(n, Cell{});
        else std::fill(cells_.begin(), cells_.end(), Cell{});
        if (rows_seen_.size() != static_cast<std::size_t>(layers_)) rows_seen_.assign(static_cast<std::size_t>(layers_), 0u);
        else std::fill(rows_seen_.begin(), rows_seen_.end(), 0u);
    }

    /// Close the prompt without applying (reset, exception, or no loan path).
    /// Clears all observation state; never affects previous telemetry counts.
    void abort_prompt() noexcept {
        if (!cfg_.enabled()) return;
        record_prompt_totals();
        clear_prompt_state();
        prompt_open_ = false;
        consumed_ = true;
    }

    /// End-read completion hook. Counts a fallback only when a prompt with
    /// eligible observations ended without any loan ordering decision.
    void end_prompt() noexcept {
        if (!cfg_.enabled()) return;
        if (prompt_open_ && !consumed_) {
            if (shape_bad_) note_fallback(Bypass::ShapeUnsupported);
            else if (picks_ == 0u || rows_ == 0u) note_fallback(Bypass::NoPromptData);
            else if (rows_ < cfg_.min_rows) note_fallback(Bypass::RowsBelowMin);
            else note_fallback(Bypass::NoLoanPath);
        }
        record_prompt_totals();
        clear_prompt_state();
        prompt_open_ = false;
        consumed_ = true;
    }

    /// Request reset hook (same as abort_prompt for the collected snapshot).
    void reset_request() noexcept { abort_prompt(); }

    /// Record one prefill layer batch. `ids` is row-major [rows][n_used] of
    /// real router selected expert IDs. Rows are appended in prompt order for
    /// this layer across chunked calls; rows_seen_[layer] supplies the row
    /// coordinate for deterministic integer decay.
    void observe_layer(int layer, int rows, const std::int32_t* ids, int n_used) noexcept {
        if (!cfg_.enabled() || !prompt_open_ || consumed_ || shape_bad_) return;
        if (layer < 0 || layer >= layers_ || rows <= 0 || ids == nullptr || n_used <= 0 ||
            n_used > experts_)
            return;
        Cell* const slice = cells_.data() + static_cast<std::size_t>(layer) * static_cast<std::size_t>(experts_);
        std::uint32_t base = rows_seen_[static_cast<std::size_t>(layer)];
        const std::uint32_t half = cfg_.half_rows;
        for (int t = 0; t < rows; ++t) {
            const std::uint32_t row_abs = base + static_cast<std::uint32_t>(t);
            const std::uint32_t epoch = row_abs / half;
            const std::int32_t* const row = ids + static_cast<std::size_t>(t) * static_cast<std::size_t>(n_used);
            for (int k = 0; k < n_used; ++k) {
                const int id = row[k];
                if (id < 0 || id >= experts_) continue;
                Cell& c = slice[id];
                if (c.epoch != epoch) {
                    const std::uint32_t shift = epoch > c.epoch ? (epoch - c.epoch) : 0u;
                    c.count = shift >= 32u ? 0u : (c.count >> shift);
                    c.epoch = epoch;
                }
                if (c.count != UINT32_MAX) ++c.count;
                ++picks_;
            }
        }
        const std::uint32_t next = base + static_cast<std::uint32_t>(rows);
        rows_seen_[static_cast<std::size_t>(layer)] = next;
        if (next > rows_) rows_ = next;
    }

    /// Decayed frequency score at the current prompt end for (layer, expert).
    std::uint32_t score(int layer, int expert) const noexcept {
        if (!cfg_.enabled() || shape_bad_ || layer < 0 || layer >= layers_ || expert < 0 || expert >= experts_)
            return 0u;
        const std::uint32_t rows = rows_seen_[static_cast<std::size_t>(layer)];
        if (rows == 0u) return 0u;
        const std::uint32_t now_epoch = (rows - 1u) / cfg_.half_rows;
        const Cell& c = cells_[static_cast<std::size_t>(layer) * static_cast<std::size_t>(experts_) +
                              static_cast<std::size_t>(expert)];
        if (c.count == 0u) return 0u;
        if (now_epoch > c.epoch) {
            const std::uint32_t shift = now_epoch - c.epoch;
            if (shift >= 32u) return 0u;
            return c.count >> shift;
        }
        return c.count;
    }

    /// Reorder the already-selected loan-return entries in place using only
    /// the current prompt's decayed prefill routing score. Entry fields `il`
    /// and `e` are read; all other fields (slot pointer, flags) travel with
    /// their entry unchanged, so the resident set, slot mapping, batch count,
    /// bytes and epoch schedule are identical when every batch completes.
    /// Returns true iff mode==order and the entry order changed.
    template <class Entry>
    bool reorder_loan_entries(std::vector<Entry>& entries) {
        if (!cfg_.enabled()) return false;
        if (!prompt_open_) return false;
        if (consumed_) {
            note_fallback(Bypass::AlreadyConsumed);
            return false;
        }
        if (shape_bad_) {
            note_fallback(Bypass::ShapeUnsupported);
            return false;
        }
        if (picks_ == 0u || rows_ == 0u) {
            consumed_ = true;
            note_fallback(Bypass::NoPromptData);
            return false;
        }
        if (rows_ < cfg_.min_rows) {
            consumed_ = true;
            note_fallback(Bypass::RowsBelowMin);
            return false;
        }
        if (entries.empty()) {
            consumed_ = true;
            note_fallback(Bypass::EmptyEntries);
            return false;
        }

        const std::size_t n = entries.size();
        std::vector<std::uint32_t> scores(n, 0u);
        std::uint64_t nonzero = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const int il = static_cast<int>(entries[i].il);
            const int e = static_cast<int>(entries[i].e);
            if (il < 0 || il >= layers_ || e < 0 || e >= experts_) {
                consumed_ = true;
                note_fallback(Bypass::ShapeUnsupported);
                return false;
            }
            scores[i] = score(il, e);
            if (scores[i] != 0u) ++nonzero;
        }
        if (nonzero == 0) {
            consumed_ = true;
            note_fallback(Bypass::AllZeroScore);
            return false;
        }

        std::uint64_t distinct = 0;
        for (const Cell& c : cells_) {
            if (c.count != 0u) ++distinct;
        }

        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), std::size_t(0));
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) noexcept {
            return scores[a] > scores[b];
        });

        std::uint64_t moved = 0;
        std::uint64_t first_changed = 0;
        const std::size_t first_cap = std::min(n, kLoanReturnBatch);
        for (std::size_t i = 0; i < n; ++i) {
            const bool changed = order[i] != i;
            if (changed) ++moved;
            if (i < first_cap && changed) ++first_changed;
        }

        std::uint64_t before = kFnvOffset;
        for (const auto& e : entries) before = digest_entry(before, static_cast<int>(e.il), static_cast<int>(e.e));
        std::uint64_t after = kFnvOffset;
        for (std::size_t i = 0; i < n; ++i) {
            const auto& e = entries[order[i]];
            after = digest_entry(after, static_cast<int>(e.il), static_cast<int>(e.e));
        }

        ++t_.plans;
        t_.planned_entries += n;
        t_.planned_moved += moved;
        t_.planned_first_batch += first_changed;
        t_.last_distinct = distinct;
        t_.last_rows = rows_;
        t_.last_picks = picks_;
        t_.last_before_fnv = before;
        t_.last_after_fnv = after;
        consumed_ = true;

        if (cfg_.observe_only()) {
            ++t_.observe_plans;
            return false;
        }
        if (moved == 0) {
            ++t_.noop_plans;
            return false;
        }
        std::vector<Entry> reordered;
        reordered.reserve(n);
        for (std::size_t i = 0; i < n; ++i) reordered.push_back(entries[order[i]]);
        entries.swap(reordered);
        ++t_.applied;
        t_.applied_entries += n;
        t_.applied_moved += moved;
        t_.applied_first_batch += first_changed;
        return true;
    }

    void reset_telemetry() noexcept { t_ = Telemetry{}; }

    /// Record an external allocation/other failure as a safe fallback.
    void note_failure() noexcept { note_fallback(Bypass::Other); }

    /// One-line deterministic summary for teardown/tests. Units: rows=prompt
    /// token rows per layer; picks=router expert selections; entries=experts;
    /// state_bytes=host tracker bytes (8 B/cell).
    void render_report(char* buf, std::size_t cap) const noexcept {
        if (buf == nullptr || cap == 0) return;
        buf[0] = '\0';
        std::size_t used = 0;
        auto append = [&](const char* fmt, ...) noexcept {
            if (used + 1 >= cap) return;
            va_list ap;
            va_start(ap, fmt);
            const int n = std::vsnprintf(buf + used, cap - used, fmt, ap);
            va_end(ap);
            if (n > 0) used = std::min(cap - 1, used + static_cast<std::size_t>(n));
        };
        append("moe-turbo: residency_bootstrap mode=%s half_rows=%u min_rows=%u state_bytes=%zu "
               "requests=%llu prompt_rows=%llu picks=%llu plans=%llu planned_entries=%llu planned_moved=%llu "
               "planned_first64=%llu applied=%llu applied_entries=%llu applied_moved=%llu applied_first64=%llu "
               "noop=%llu observe=%llu fallback=%llu last_rows=%llu last_picks=%llu last_distinct=%llu "
               "before_fnv=%016llx after_fnv=%016llx",
               mode_name(cfg_.mode), cfg_.half_rows, cfg_.min_rows, state_bytes(),
               static_cast<unsigned long long>(t_.requests), static_cast<unsigned long long>(t_.prompt_rows),
               static_cast<unsigned long long>(t_.picks), static_cast<unsigned long long>(t_.plans),
               static_cast<unsigned long long>(t_.planned_entries),
               static_cast<unsigned long long>(t_.planned_moved),
               static_cast<unsigned long long>(t_.planned_first_batch),
               static_cast<unsigned long long>(t_.applied), static_cast<unsigned long long>(t_.applied_entries),
               static_cast<unsigned long long>(t_.applied_moved),
               static_cast<unsigned long long>(t_.applied_first_batch),
               static_cast<unsigned long long>(t_.noop_plans),
               static_cast<unsigned long long>(t_.observe_plans),
               static_cast<unsigned long long>(t_.fallback_calls),
               static_cast<unsigned long long>(t_.last_rows), static_cast<unsigned long long>(t_.last_picks),
               static_cast<unsigned long long>(t_.last_distinct),
               static_cast<unsigned long long>(t_.last_before_fnv),
               static_cast<unsigned long long>(t_.last_after_fnv));
        append(" fallbacks={");
        bool first = true;
        for (std::size_t i = 1; i < static_cast<std::size_t>(Bypass::Count); ++i) {
            const auto c = t_.fallback_reason[i];
            if (c == 0) continue;
            append("%s%s:%llu", first ? "" : ",", bypass_name(static_cast<Bypass>(i)),
                   static_cast<unsigned long long>(c));
            first = false;
        }
        append("}\n");
    }

    void report(std::FILE* out = stderr) const noexcept {
        if (!cfg_.enabled() || out == nullptr) return;
        char line[1024];
        render_report(line, sizeof(line));
        if (line[0] != '\0') std::fputs(line, out);
    }

private:
    void record_prompt_totals() noexcept {
        if (!prompt_open_ || shape_bad_) return;
        t_.prompt_rows += rows_;
        t_.picks += picks_;
    }

    void note_fallback(Bypass why) noexcept {
        if (why == Bypass::None) return;
        ++t_.fallback_calls;
        const std::size_t i = static_cast<std::size_t>(why);
        if (i < static_cast<std::size_t>(Bypass::Count)) ++t_.fallback_reason[i];
    }

    void clear_prompt_state() noexcept {
        if (!cells_.empty()) std::fill(cells_.begin(), cells_.end(), Cell{});
        if (!rows_seen_.empty()) std::fill(rows_seen_.begin(), rows_seen_.end(), 0u);
        picks_ = 0;
        rows_ = 0;
        // Keep layers_/experts_/cell allocation for cheap reuse within this request
        // object; begin_prompt always clears before collecting a new request.
    }

    Config cfg_{};
    Telemetry t_{};
    std::vector<Cell> cells_{};
    std::vector<std::uint32_t> rows_seen_{};
    int layers_ = 0;
    int experts_ = 0;
    bool prompt_open_ = false;
    bool consumed_ = true;
    bool shape_bad_ = false;
    std::uint32_t picks_ = 0;
    std::uint32_t rows_ = 0;
};

}  // namespace moe_turbo::residency::bootstrap
