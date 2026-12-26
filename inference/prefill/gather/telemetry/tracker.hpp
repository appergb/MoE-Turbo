#pragma once

// Lock-free atomic telemetry tracker for opt-in CUDA prefill MoE gather-add.

#include "../domain/ports.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace moe_turbo::prefill::gather {

class GatherTelemetryTracker final : public IGatherTelemetry {
public:
    void record_launch(const EligibilityDecision& dec, int n_embd, int n_tok, int n_rows) noexcept override {
        fast_launches_.fetch_add(1u, std::memory_order_relaxed);
        if (dec.fast_512) {
            fast_512_launches_.fetch_add(1u, std::memory_order_relaxed);
        } else {
            fast_generic_launches_.fetch_add(1u, std::memory_order_relaxed);
        }
        if (n_tok > 0) total_tokens_dispatched_.fetch_add(static_cast<std::uint64_t>(n_tok), std::memory_order_relaxed);
        if (n_rows > 0) total_rows_dispatched_.fetch_add(static_cast<std::uint64_t>(n_rows), std::memory_order_relaxed);
        last_n_embd_.store(n_embd, std::memory_order_relaxed);
        last_n_tok_.store(n_tok, std::memory_order_relaxed);
        last_n_rows_.store(n_rows, std::memory_order_relaxed);
        last_variant_.store(static_cast<std::uint32_t>(dec.variant), std::memory_order_relaxed);
        last_cache_.store(static_cast<std::uint32_t>(dec.cache), std::memory_order_relaxed);
        last_order_.store(static_cast<std::uint32_t>(dec.order), std::memory_order_relaxed);
    }

    void record_fallback(FallbackReason reason) noexcept override {
        fallback_calls_.fetch_add(1u, std::memory_order_relaxed);
        last_fallback_.store(static_cast<std::uint32_t>(reason), std::memory_order_relaxed);
        switch (reason) {
            case FallbackReason::Disabled:
                fallback_disabled_.fetch_add(1u, std::memory_order_relaxed);
                break;
            case FallbackReason::MalformedEnv:
                fallback_malformed_.fetch_add(1u, std::memory_order_relaxed);
                break;
            case FallbackReason::UnalignedDim:
                fallback_unaligned_dim_.fetch_add(1u, std::memory_order_relaxed);
                break;
            case FallbackReason::UnalignedPointer:
                fallback_unaligned_ptr_.fetch_add(1u, std::memory_order_relaxed);
                break;
            case FallbackReason::ComputeCapability:
                fallback_compute_cap_.fetch_add(1u, std::memory_order_relaxed);
                break;
            default:
                fallback_other_.fetch_add(1u, std::memory_order_relaxed);
                break;
        }
    }

    void record_csr_sort(CsrSortMethod method, int sub_n_tok) noexcept override {
        if (method == CsrSortMethod::kNone) return;
        csr_sort_calls_.fetch_add(1u, std::memory_order_relaxed);
        if (sub_n_tok > 0) csr_sort_tokens_.fetch_add(static_cast<std::uint64_t>(sub_n_tok), std::memory_order_relaxed);
        switch (method) {
            case CsrSortMethod::kDenseLinearScan:
                csr_sort_linear_scans_.fetch_add(1u, std::memory_order_relaxed);
                break;
            case CsrSortMethod::kRadix2Pass8Bit:
                csr_sort_radix_sorts_.fetch_add(1u, std::memory_order_relaxed);
                break;
            case CsrSortMethod::kStdSort:
                csr_sort_std_sorts_.fetch_add(1u, std::memory_order_relaxed);
                break;
            case CsrSortMethod::kNone:
                break;
        }
    }

    TelemetrySnapshot snapshot() const noexcept override {
        TelemetrySnapshot s{};
        s.fast_launches = fast_launches_.load(std::memory_order_relaxed);
        s.fast_512_launches = fast_512_launches_.load(std::memory_order_relaxed);
        s.fast_generic_launches = fast_generic_launches_.load(std::memory_order_relaxed);
        s.total_tokens_dispatched = total_tokens_dispatched_.load(std::memory_order_relaxed);
        s.total_rows_dispatched = total_rows_dispatched_.load(std::memory_order_relaxed);
        s.fallback_calls = fallback_calls_.load(std::memory_order_relaxed);
        s.fallback_disabled = fallback_disabled_.load(std::memory_order_relaxed);
        s.fallback_malformed = fallback_malformed_.load(std::memory_order_relaxed);
        s.fallback_unaligned_dim = fallback_unaligned_dim_.load(std::memory_order_relaxed);
        s.fallback_unaligned_ptr = fallback_unaligned_ptr_.load(std::memory_order_relaxed);
        s.fallback_compute_cap = fallback_compute_cap_.load(std::memory_order_relaxed);
        s.fallback_other = fallback_other_.load(std::memory_order_relaxed);
        s.csr_sort_calls = csr_sort_calls_.load(std::memory_order_relaxed);
        s.csr_sort_tokens = csr_sort_tokens_.load(std::memory_order_relaxed);
        s.csr_sort_linear_scans = csr_sort_linear_scans_.load(std::memory_order_relaxed);
        s.csr_sort_radix_sorts = csr_sort_radix_sorts_.load(std::memory_order_relaxed);
        s.csr_sort_std_sorts = csr_sort_std_sorts_.load(std::memory_order_relaxed);
        s.last_fallback = static_cast<FallbackReason>(last_fallback_.load(std::memory_order_relaxed));
        s.last_n_embd = last_n_embd_.load(std::memory_order_relaxed);
        s.last_n_tok = last_n_tok_.load(std::memory_order_relaxed);
        s.last_n_rows = last_n_rows_.load(std::memory_order_relaxed);
        s.last_variant = static_cast<KernelVariant>(last_variant_.load(std::memory_order_relaxed));
        s.last_cache = static_cast<CachePolicy>(last_cache_.load(std::memory_order_relaxed));
        s.last_order = static_cast<DispatchOrder>(last_order_.load(std::memory_order_relaxed));
        return s;
    }

    void reset() noexcept override {
        fast_launches_.store(0u, std::memory_order_relaxed);
        fast_512_launches_.store(0u, std::memory_order_relaxed);
        fast_generic_launches_.store(0u, std::memory_order_relaxed);
        total_tokens_dispatched_.store(0u, std::memory_order_relaxed);
        total_rows_dispatched_.store(0u, std::memory_order_relaxed);
        fallback_calls_.store(0u, std::memory_order_relaxed);
        fallback_disabled_.store(0u, std::memory_order_relaxed);
        fallback_malformed_.store(0u, std::memory_order_relaxed);
        fallback_unaligned_dim_.store(0u, std::memory_order_relaxed);
        fallback_unaligned_ptr_.store(0u, std::memory_order_relaxed);
        fallback_compute_cap_.store(0u, std::memory_order_relaxed);
        fallback_other_.store(0u, std::memory_order_relaxed);
        csr_sort_calls_.store(0u, std::memory_order_relaxed);
        csr_sort_tokens_.store(0u, std::memory_order_relaxed);
        csr_sort_linear_scans_.store(0u, std::memory_order_relaxed);
        csr_sort_radix_sorts_.store(0u, std::memory_order_relaxed);
        csr_sort_std_sorts_.store(0u, std::memory_order_relaxed);
        last_fallback_.store(static_cast<std::uint32_t>(FallbackReason::Disabled), std::memory_order_relaxed);
        last_n_embd_.store(0, std::memory_order_relaxed);
        last_n_tok_.store(0, std::memory_order_relaxed);
        last_n_rows_.store(0, std::memory_order_relaxed);
        last_variant_.store(static_cast<std::uint32_t>(KernelVariant::k256x2), std::memory_order_relaxed);
        last_cache_.store(static_cast<std::uint32_t>(CachePolicy::kStreamingCs), std::memory_order_relaxed);
        last_order_.store(static_cast<std::uint32_t>(DispatchOrder::kForward), std::memory_order_relaxed);
    }

    static int format_summary(const TelemetrySnapshot& s, char* buf, std::size_t cap) noexcept {
        if (!buf || cap == 0u) return 0;
        return std::snprintf(
            buf, cap,
            "[prefill-gather] fast=%llu (n4_512=%llu generic=%llu) toks=%llu rows=%llu "
            "fallback=%llu (disabled=%llu malformed=%llu dim=%llu ptr=%llu cc=%llu other=%llu last=%s) "
            "sort=%llu (toks=%llu scan=%llu radix=%llu std=%llu) last=(mode=%s cache=%s order=%s n_embd=%d n_tok=%d)",
            static_cast<unsigned long long>(s.fast_launches),
            static_cast<unsigned long long>(s.fast_512_launches),
            static_cast<unsigned long long>(s.fast_generic_launches),
            static_cast<unsigned long long>(s.total_tokens_dispatched),
            static_cast<unsigned long long>(s.total_rows_dispatched),
            static_cast<unsigned long long>(s.fallback_calls),
            static_cast<unsigned long long>(s.fallback_disabled),
            static_cast<unsigned long long>(s.fallback_malformed),
            static_cast<unsigned long long>(s.fallback_unaligned_dim),
            static_cast<unsigned long long>(s.fallback_unaligned_ptr),
            static_cast<unsigned long long>(s.fallback_compute_cap),
            static_cast<unsigned long long>(s.fallback_other),
            fallback_reason_name(s.last_fallback),
            static_cast<unsigned long long>(s.csr_sort_calls),
            static_cast<unsigned long long>(s.csr_sort_tokens),
            static_cast<unsigned long long>(s.csr_sort_linear_scans),
            static_cast<unsigned long long>(s.csr_sort_radix_sorts),
            static_cast<unsigned long long>(s.csr_sort_std_sorts),
            kernel_variant_name(s.last_variant),
            cache_policy_name(s.last_cache),
            dispatch_order_name(s.last_order),
            s.last_n_embd,
            s.last_n_tok);
    }

private:
    std::atomic<std::uint64_t> fast_launches_{0u};
    std::atomic<std::uint64_t> fast_512_launches_{0u};
    std::atomic<std::uint64_t> fast_generic_launches_{0u};
    std::atomic<std::uint64_t> total_tokens_dispatched_{0u};
    std::atomic<std::uint64_t> total_rows_dispatched_{0u};
    std::atomic<std::uint64_t> fallback_calls_{0u};
    std::atomic<std::uint64_t> fallback_disabled_{0u};
    std::atomic<std::uint64_t> fallback_malformed_{0u};
    std::atomic<std::uint64_t> fallback_unaligned_dim_{0u};
    std::atomic<std::uint64_t> fallback_unaligned_ptr_{0u};
    std::atomic<std::uint64_t> fallback_compute_cap_{0u};
    std::atomic<std::uint64_t> fallback_other_{0u};
    std::atomic<std::uint64_t> csr_sort_calls_{0u};
    std::atomic<std::uint64_t> csr_sort_tokens_{0u};
    std::atomic<std::uint64_t> csr_sort_linear_scans_{0u};
    std::atomic<std::uint64_t> csr_sort_radix_sorts_{0u};
    std::atomic<std::uint64_t> csr_sort_std_sorts_{0u};
    std::atomic<std::uint32_t> last_fallback_{static_cast<std::uint32_t>(FallbackReason::Disabled)};
    std::atomic<int> last_n_embd_{0};
    std::atomic<int> last_n_tok_{0};
    std::atomic<int> last_n_rows_{0};
    std::atomic<std::uint32_t> last_variant_{static_cast<std::uint32_t>(KernelVariant::k256x2)};
    std::atomic<std::uint32_t> last_cache_{static_cast<std::uint32_t>(CachePolicy::kStreamingCs)};
    std::atomic<std::uint32_t> last_order_{static_cast<std::uint32_t>(DispatchOrder::kForward)};
};

}  // namespace moe_turbo::prefill::gather
