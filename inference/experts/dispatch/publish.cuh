// Included beside PolyStrata's bell implementation for native CUDA builds.
// Compact only the already selected cold jobs, in token/route order.
__global__ void publish_cold_jobs(const void* const* __restrict__ slots,
                                  const int32_t* __restrict__ ids, const float* __restrict__ weights,
                                  int experts, int layer, const float* x, float* hx, int channels, int rows,
                                  ExpertBell* bell, uint32_t* sequence, int32_t* uses) {
    constexpr unsigned lanes = 32;
    constexpr unsigned warps = 8;
    static_assert(kBellJobs <= lanes * warps);
    __shared__ int count[warps];
    __shared__ int aborted;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u, warp = tid >> 5;
    if (tid == 0) aborted = bell_peek(&bell->abort) != 0;
    const bool valid = tid < static_cast<unsigned>(8 * rows);
    const int id = valid ? ids[tid] : -1;
    if (uses && id >= 0 && id < experts) atomicAdd(uses + id, 1);
    const bool cold = id >= 0 && id < experts && !slots[id];
    const unsigned present = __ballot_sync(0xffffffffu, cold);
    if (!lane) count[warp] = __popc(present);
    __syncthreads();
    int total = 0;
    int index = __popc(present & ((1u << lane) - 1u));
#pragma unroll
    for (unsigned i = 0; i < warps; ++i) {
        total += count[i];
        if (i < warp) index += count[i];
    }
    if (aborted || total == 0) {
        if (tid == 0) sequence[1] = 0;
        return;
    }
    if (cold) {
        bell->e[index] = id;
        bell->row[index] = static_cast<int>(tid >> 3);
        bell->w[index] = weights[tid];
    }
    if (tid == 0) {
        bell->layer = layer;
        bell->n = total;
        bell->rows = rows;
    }
    for (unsigned i = tid; i < static_cast<unsigned>(rows * channels); i += blockDim.x)
        hx[i] = x[i];
    // Every producer fences its own writes before lane zero publishes the ring.
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        uint32_t s = ++sequence[0];
        if (!s) s = ++sequence[0];
        bell_poke(&bell->ring, s);
        __threadfence_system();
        sequence[1] = s;
    }
}

void publish_and_count(const void* const* slots, const int32_t* ids, const float* weights,
                       int experts, int layer, const float* x, float* hx, int channels, int rows,
                       ExpertBell* bell, uint32_t* sequence, int32_t* uses, void* stream) {
    publish_cold_jobs<<<1, 256, 0, cs(stream)>>>(slots, ids, weights, experts, layer, x, hx,
                                                 channels, rows, bell, sequence, uses);
    if (const auto status = cudaGetLastError(); status != cudaSuccess)
        throw std::runtime_error(std::string("publish_and_count: ") + cudaGetErrorString(status));
}

static bool parallel_bell_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("MOE_TURBO_PARALLEL_BELL");
        return value && *value == '1';
    }();
    return enabled;
}
