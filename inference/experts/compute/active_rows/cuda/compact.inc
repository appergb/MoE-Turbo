// ---- Kernel 0: Active-Hot + Cold/Invalid Compaction Planner (1 CTA, NT in {64, 128}) ----

template <int NT>
__global__ void __launch_bounds__(NT)
active_rows_plan_kernel(ArDispatchTable table_, const int32_t* ids_, int rr, int n_used,
                        arp::ActiveRowsPlan* plan_, bool trace) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    pdl_trigger();
    pdl_wait();
    const void* const* STRATA_PDL_RESTRICT table = table_.slots;
    const void* const cpu_placeholder = table_.cpu_placeholder;
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    arp::ActiveRowsPlan* __restrict__ plan = plan_;

    constexpr int NW = NT / 32;
    __shared__ int32_t s_hot_e[NT];
    __shared__ uint32_t s_cold_mask[NW];
    __shared__ int s_inv_cnt[NW];
    __shared__ uint32_t s_multi_mask[NW];
    __shared__ uint32_t s_single_mask[NW];
    __shared__ uint16_t s_grp[NT];
    __shared__ uint16_t s_cnt[NT];
    __shared__ uint16_t s_base[NT];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int32_t my_e = -1;
    bool is_hot = false;
    bool is_cold = false;
    bool is_invalid = false;
    if (tid < rr) {
        my_e = ids[tid];
        if (my_e < 0) {
            is_cold = true;
            is_invalid = true;
        } else {
            const void* blob = table[my_e];
            if (blob == nullptr) {
                is_cold = true;
                is_invalid = true;
            } else if (cpu_placeholder != nullptr && blob == cpu_placeholder) {
                is_cold = true;
            } else {
                is_hot = true;
            }
        }
    }

    const uint32_t cold_wm = __ballot_sync(0xffffffffu, is_cold);
    const uint32_t inv_wm = __ballot_sync(0xffffffffu, is_invalid);
    if (lane == 0) {
        s_cold_mask[warp] = cold_wm;
        s_inv_cnt[warp] = __popc(inv_wm);
    }
    s_hot_e[tid] = is_hot ? my_e : -1;
    __syncthreads();

    if (is_cold) {
        int cpos = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) {
                cpos += __popc(s_cold_mask[w]);
            } else if (w == warp) {
                const uint32_t below = (lane == 0) ? 0u : ((1u << lane) - 1u);
                cpos += __popc(s_cold_mask[w] & below);
            }
        }
        plan->cold_slot[cpos] = static_cast<uint16_t>(tid);
    }

    int prev = 0;
    int lead = tid;
    int cnt = 0;
    bool is_multi_lead = false;
    bool is_single_lead = false;
    if (is_hot) {
        for (int k = 0; k < tid; ++k) {
            if (s_hot_e[k] == my_e) {
                if (prev == 0) lead = k;
                ++prev;
            }
        }
        if (prev == 0) {
            lead = tid;
            cnt = 1;
            for (int k = tid + 1; k < rr; ++k) {
                if (s_hot_e[k] == my_e) ++cnt;
            }
            is_multi_lead = (cnt >= 2);
            is_single_lead = (cnt == 1);
        }
    }

    const uint32_t multi_wm = __ballot_sync(0xffffffffu, is_multi_lead);
    const uint32_t single_wm = __ballot_sync(0xffffffffu, is_single_lead);
    if (lane == 0) {
        s_multi_mask[warp] = multi_wm;
        s_single_mask[warp] = single_wm;
    }
    __syncthreads();

    int n_multi = 0;
    int n_single = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        n_multi += __popc(s_multi_mask[w]);
        n_single += __popc(s_single_mask[w]);
    }
    const int n_hot_groups = n_multi + n_single;

    if (is_multi_lead || is_single_lead) {
        int g = is_multi_lead ? 0 : n_multi;
        const uint32_t* masks = is_multi_lead ? s_multi_mask : s_single_mask;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) {
                g += __popc(masks[w]);
            } else if (w == warp) {
                const uint32_t below = (lane == 0) ? 0u : ((1u << lane) - 1u);
                g += __popc(masks[w] & below);
            }
        }
        s_grp[tid] = static_cast<uint16_t>(g);
        s_cnt[g] = static_cast<uint16_t>(cnt);
        plan->hot_expert[g] = my_e;
    }
    __syncthreads();

    if (warp == 0) {
        uint32_t carry = 0u;
        for (int base = 0; base < n_hot_groups; base += 32) {
            const int g = base + lane;
            const uint32_t val = (g < n_hot_groups) ? static_cast<uint32_t>(s_cnt[g]) : 0u;
            uint32_t inc = val;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off) inc += up;
            }
            const uint32_t exc = carry + (inc - val);
            if (g < n_hot_groups) {
                plan->hot_start[g] = static_cast<uint16_t>(exc);
                s_base[g] = static_cast<uint16_t>(exc);
            }
            carry += __shfl_sync(0xffffffffu, inc, 31);
        }
        if (lane == 0) {
            plan->hot_start[n_hot_groups] = static_cast<uint16_t>(carry);
            int n_cold = 0;
            int n_inv = 0;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                n_cold += __popc(s_cold_mask[w]);
                n_inv += s_inv_cnt[w];
            }
            plan->gu_cursor = 0u;
            plan->dn_cursor = 0u;
            plan->n_hot_groups = n_hot_groups;
            plan->n_hot_entries = static_cast<int32_t>(carry);
            plan->n_cold_slots = n_cold;
            plan->n_invalid_slots = n_inv;
            plan->total_slots = rr;
            plan->reserved = 0u;
            if (trace) {
                atomicAdd(&g_dev_counters.plan_execs, 1ull);
                atomicAdd(&g_dev_counters.hot_groups_sum, static_cast<unsigned long long>(n_hot_groups));
                atomicAdd(&g_dev_counters.hot_entries_sum, static_cast<unsigned long long>(carry));
                atomicAdd(&g_dev_counters.cold_slots_sum, static_cast<unsigned long long>(n_cold));
                atomicAdd(&g_dev_counters.invalid_slots_sum, static_cast<unsigned long long>(n_inv));
                if (n_hot_groups == 0) atomicAdd(&g_dev_counters.all_cold_execs, 1ull);
                if (n_cold == 0) atomicAdd(&g_dev_counters.all_hot_execs, 1ull);
            }
        }
    }
    __syncthreads();

    if (is_hot) {
        const int g = static_cast<int>(s_grp[lead]);
        const int pos = static_cast<int>(s_base[g]) + prev;
        plan->hot_slot[pos] = static_cast<uint16_t>(tid);
        plan->hot_tok[pos] = static_cast<uint16_t>(tid / n_used);
    }
#else
    (void) table_;
    (void) ids_;
    (void) rr;
    (void) n_used;
    (void) plan_;
    (void) trace;
#endif
}
