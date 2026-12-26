#pragma once

#include "../domain/ports.hpp"
#include "../domain/types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace moe_turbo::residency::epoch {

constexpr uint64_t fnv_mix_u32(uint64_t h, uint32_t v) noexcept {
    return (h ^ static_cast<uint64_t>(v)) * kFnvPrime;
}

constexpr uint64_t fnv_mix_u64(uint64_t h, uint64_t v) noexcept {
    h = fnv_mix_u32(h, static_cast<uint32_t>(v & 0xffffffffULL));
    return fnv_mix_u32(h, static_cast<uint32_t>(v >> 32));
}

/// Compute canonical FNV-1a residency digest across all MoE layers.
/// `set_fnv` matches `Engine::fill_expert_cache()`'s FNV-1a convention over `(il, e)` pairs.
/// `slot_fnv` additionally hashes relative VRAM offset `(slot - exp_base)` so physical layout
/// drift (which affects `shrink_cache()`'s tail cut) is also observable.
template <class Layers>
inline ResidencyDigest compute_residency_digest(const Layers& layers,
                                                int n_expert,
                                                const uint8_t* exp_base,
                                                const uint8_t* coming,
                                                std::size_t coming_size) noexcept {
    ResidencyDigest d{};
    if (n_expert <= 0) return d;
    const std::size_t ne = static_cast<std::size_t>(n_expert);
    for (std::size_t il = 0; il < layers.size(); ++il) {
        const auto& slots = layers[il].slot;
        const std::size_t limit = slots.size() < ne ? slots.size() : ne;
        for (std::size_t e = 0; e < limit; ++e) {
            const uint8_t* const s = slots[e];
            if (s != nullptr) {
                ++d.cached;
                d.set_fnv = fnv_mix_u32(fnv_mix_u32(d.set_fnv, static_cast<uint32_t>(il)),
                                        static_cast<uint32_t>(e));
                const auto address = reinterpret_cast<std::uintptr_t>(s);
                const auto base = reinterpret_cast<std::uintptr_t>(exp_base);
                const uint64_t rel = (base != 0 && address >= base) ? address - base : 0ULL;
                d.slot_fnv = fnv_mix_u64(
                    fnv_mix_u32(fnv_mix_u32(d.slot_fnv, static_cast<uint32_t>(il)),
                                static_cast<uint32_t>(e)),
                    rel);
            }
            const std::size_t idx = il * ne + e;
            if (coming != nullptr && idx < coming_size && coming[idx] != 0) {
                ++d.coming;
                d.coming_fnv = fnv_mix_u32(fnv_mix_u32(d.coming_fnv, static_cast<uint32_t>(il)),
                                           static_cast<uint32_t>(e));
            }
        }
    }
    return d;
}

/// Canonical ordered FNV-1a digest of a post-prefill `LoanEntry` list.
template <class Entries>
inline uint64_t compute_loan_digest(const Entries& entries) noexcept {
    uint64_t h = kFnvOffsetBasis;
    for (const auto& le : entries) {
        h = fnv_mix_u32(h, static_cast<uint32_t>(le.il));
        h = fnv_mix_u32(h, static_cast<uint32_t>(le.e));
    }
    return h;
}

inline const char* mode_name(Mode m) noexcept {
    switch (m) {
        case Mode::off: return "off";
        case Mode::observe: return "observe";
        case Mode::gated: return "gated";
    }
    return "off";
}

/// The set, slot and in-flight digests contain no timestamps. Readiness and rank
/// counters may differ even if every step consumes the same residency table.
template <DigestSink Sink>
class ResidencyDigestEmitter {
public:
    static void emit_init(Sink& sink, const Config& cfg, std::size_t vpool_mib,
                          std::size_t arena_mib, const ResidencyDigest& d, Stats& stats) noexcept {
        char buf[320];
        std::snprintf(
            buf, sizeof(buf),
            "MTRES kind=init mode=%s loan_batches=%u loan_init=%u swap_lag=%u "
            "init_cap=%u pool_cap_mib=%u vpool_mib=%zu arena_mib=%zu "
            "cached=%u set_fnv=%016llx slot_fnv=%016llx",
            mode_name(cfg.mode),
            cfg.loan_batches,
            cfg.loan_init,
            cfg.swap_lag,
            cfg.init_experts,
            cfg.pool_mib,
            vpool_mib,
            arena_mib,
            d.cached,
            static_cast<unsigned long long>(d.set_fnv),
            static_cast<unsigned long long>(d.slot_fnv));
        sink.write_line(buf);
        ++stats.digest_lines;
    }

    static void emit_shrink(Sink& sink, uint64_t global_epoch, uint64_t req_idx,
                            std::size_t req_bytes, int cached_before, int cached_after,
                            const ResidencyDigest& d, Stats& stats) noexcept {
        char buf[256];
        std::snprintf(
            buf, sizeof(buf),
            "MTRES kind=shrink seq=%llu req=%llu req_bytes=%zu cached=%d->%d "
            "set_fnv=%016llx slot_fnv=%016llx",
            static_cast<unsigned long long>(global_epoch),
            static_cast<unsigned long long>(req_idx),
            req_bytes,
            cached_before,
            cached_after,
            static_cast<unsigned long long>(d.set_fnv),
            static_cast<unsigned long long>(d.slot_fnv));
        sink.write_line(buf);
        ++stats.digest_lines;
    }

    static void emit_loan_begin(Sink& sink, uint64_t global_epoch, uint64_t req_idx,
                                std::size_t total, std::size_t batches, uint64_t loan_fnv,
                                const ResidencyDigest& d, Stats& stats) noexcept {
        char buf[256];
        std::snprintf(
            buf, sizeof(buf),
            "MTRES kind=loan_begin seq=%llu req=%llu entries=%zu batches=%zu loan_fnv=%016llx "
            "cached=%u coming=%u set_fnv=%016llx",
            static_cast<unsigned long long>(global_epoch),
            static_cast<unsigned long long>(req_idx),
            total,
            batches,
            static_cast<unsigned long long>(loan_fnv),
            d.cached,
            d.coming,
            static_cast<unsigned long long>(d.set_fnv));
        sink.write_line(buf);
        ++stats.digest_lines;
    }

    static void emit_epoch(Sink& sink, uint64_t global_epoch, uint64_t req_idx, uint64_t req_epoch,
                           int64_t pos, int rows, std::size_t loan_pub, std::size_t loan_tot,
                           const EpochStepCounts& step, const ResidencyDigest& d,
                           Stats& stats) noexcept {
        char buf[320];
        std::snprintf(
            buf, sizeof(buf),
            "MTRES kind=epoch seq=%llu req=%llu step=%llu pos=%lld rows=%d "
            "cached=%u coming=%u loan=%zu/%zu swap_land=%u swap_disp=%u swap_held=%u rank_hit=%d "
            "set_fnv=%016llx slot_fnv=%016llx coming_fnv=%016llx",
            static_cast<unsigned long long>(global_epoch),
            static_cast<unsigned long long>(req_idx),
            static_cast<unsigned long long>(req_epoch),
            static_cast<long long>(pos),
            rows,
            d.cached,
            d.coming,
            loan_pub,
            loan_tot,
            step.swap_landed,
            step.swap_dispatched,
            step.swap_held,
            static_cast<int>(step.rank_hit),
            static_cast<unsigned long long>(d.set_fnv),
            static_cast<unsigned long long>(d.slot_fnv),
            static_cast<unsigned long long>(d.coming_fnv));
        sink.write_line(buf);
        ++stats.digest_lines;
    }

    static void emit_reset(Sink& sink, uint64_t global_epoch, uint64_t next_req_idx,
                           const ResidencyDigest& d, Stats& stats) noexcept {
        char buf[224];
        std::snprintf(
            buf, sizeof(buf),
            "MTRES kind=reset seq=%llu next_req=%llu cached=%u coming=%u set_fnv=%016llx",
            static_cast<unsigned long long>(global_epoch),
            static_cast<unsigned long long>(next_req_idx),
            d.cached,
            d.coming,
            static_cast<unsigned long long>(d.set_fnv));
        sink.write_line(buf);
        ++stats.digest_lines;
    }

    static void emit_summary(Sink& sink, const Config& cfg, const Stats& stats,
                             const ResidencyDigest& d) noexcept {
        char buf[384];
        std::snprintf(
            buf, sizeof(buf),
            "MTRES kind=summary mode=%s epochs=%llu resets=%llu shrinks=%llu "
            "loans=%llu/%llu loan_batches=%llu loan_held=%llu loan_waits=%llu loan_fallback=%llu loan_fail=%llu "
            "swaps_disp=%llu swaps_land=%llu swaps_held=%llu swaps_drain=%llu init_fallback=%llu "
            "final_cached=%u final_set_fnv=%016llx",
            mode_name(cfg.mode),
            static_cast<unsigned long long>(stats.epochs),
            static_cast<unsigned long long>(stats.resets),
            static_cast<unsigned long long>(stats.shrinks),
            static_cast<unsigned long long>(stats.loans_completed),
            static_cast<unsigned long long>(stats.loans_started),
            static_cast<unsigned long long>(stats.loan_batches_committed),
            static_cast<unsigned long long>(stats.loan_batches_held),
            static_cast<unsigned long long>(stats.loan_sync_waits),
            static_cast<unsigned long long>(stats.loan_sync_fallbacks),
            static_cast<unsigned long long>(stats.loan_partial_failures),
            static_cast<unsigned long long>(stats.swaps_dispatched),
            static_cast<unsigned long long>(stats.swaps_committed),
            static_cast<unsigned long long>(stats.swaps_held),
            static_cast<unsigned long long>(stats.swaps_force_drained),
            static_cast<unsigned long long>(stats.init_fallbacks),
            d.cached,
            static_cast<unsigned long long>(d.set_fnv));
        sink.write_line(buf);
    }
};

}  // namespace moe_turbo::residency::epoch
