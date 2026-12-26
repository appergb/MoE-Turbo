#pragma once

#include "moe_turbo_kv_policy.hpp"
#include "inference/kv/spill/dispatch.hpp"

namespace strata::poly {

void moe_hk_translate(const int32_t* ids, int cap, const int32_t* count, int rows, int32_t* out_ids,
                      long long ring_lo, const long long* at, int n_call, int slack, int ring, int ring_base,
                      int cache_base, int slots, int bypass, const uint32_t* epoch, const Q4HkSharedLayer& layer,
                      const Q4HkScratch& scratch, void* stream, moe::kv::Ahead ahead,
                      moe::kv::MissResolver disk = {});

void moe_hk_prefetch(const int32_t* ids, int cap, const int32_t* count, int rows,
                     long long position, const long long* at, int n_call, int slack, int ring,
                     int cache_base, int slots, const uint32_t* epoch, const Q4HkSharedLayer& layer,
                     const Q4HkScratch& scratch, void* stream, moe::kv::Ahead ahead);

void moe_hk_probe_cold_hints(const int32_t* ids, const int32_t* count, int cap, int rows,
                             long long ring_lo, int slots, const uint32_t* epoch,
                             const Q4HkSharedLayer& layer, int max_hints, int32_t* out,
                             void* stream);

}  // namespace strata::poly
