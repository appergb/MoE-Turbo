#pragma once

#include "types.hpp"

#include <concepts>
#include <cstdint>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif

namespace moe_turbo::runahead {

/// Clean Architecture output port for issuing advisory cache-line read hints.
/// Production uses HardwarePrefetchSink (zero overhead, inlined _mm_prefetch);
/// offline tests inject recording/verifying sinks to assert exact address bounds.
template <class T>
concept PrefetchSink = requires(const T& sink, const uint8_t* ptr, HintLevel hint) {
    { sink.prefetch(ptr, hint) } noexcept;
};

/// Clean Architecture input port for querying an expert's current host backing
/// without coupling runahead domain logic to Engine internals.
template <class T>
concept BackingResolver = requires(const T& resolver, int layer, int expert) {
    { resolver.resolve(layer, expert) } noexcept -> std::same_as<BackingView>;
};

/// Clean Architecture preemption signal checked between micro-bursts so idle
/// workers yield immediately when foreground CPU expert work arrives.
template <class T>
concept PreemptSignal = requires(const T& sig) {
    { sig() } noexcept -> std::convertible_to<bool>;
};

/// Zero-overhead hardware advisory prefetch adapter.
/// Compatible with MSVC x64/x86 (AVX2/VNNI/hybrid), GCC/Clang x86, and ARM64.
struct HardwarePrefetchSink {
    void prefetch(const uint8_t* ptr, HintLevel hint) const noexcept {
        if (!ptr) return;
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        const char* p = reinterpret_cast<const char*>(ptr);
        switch (hint) {
            case HintLevel::t0:  _mm_prefetch(p, _MM_HINT_T0); break;
            case HintLevel::t1:  _mm_prefetch(p, _MM_HINT_T1); break;
            case HintLevel::t2:  _mm_prefetch(p, _MM_HINT_T2); break;
            case HintLevel::nta: _mm_prefetch(p, _MM_HINT_NTA); break;
        }
#elif defined(__x86_64__) || defined(__i386__)
        const char* p = reinterpret_cast<const char*>(ptr);
        switch (hint) {
            case HintLevel::t0:  _mm_prefetch(p, _MM_HINT_T0); break;
            case HintLevel::t1:  _mm_prefetch(p, _MM_HINT_T1); break;
            case HintLevel::t2:  _mm_prefetch(p, _MM_HINT_T2); break;
            case HintLevel::nta: _mm_prefetch(p, _MM_HINT_NTA); break;
        }
#elif defined(__GNUC__) || defined(__clang__)
        switch (hint) {
            case HintLevel::t0:  __builtin_prefetch(ptr, 0, 3); break;
            case HintLevel::t1:  __builtin_prefetch(ptr, 0, 2); break;
            case HintLevel::t2:  __builtin_prefetch(ptr, 0, 1); break;
            case HintLevel::nta: __builtin_prefetch(ptr, 0, 0); break;
        }
#else
        (void) hint;
#endif
    }
};

static_assert(PrefetchSink<HardwarePrefetchSink>);

}  // namespace moe_turbo::runahead
