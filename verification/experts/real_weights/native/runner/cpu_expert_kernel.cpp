#include "runner/cpu_expert_kernel.hpp"

#include "cpu_experts.hpp"
#include "cpu_iq_avx2_8row.hpp"
#include "cpu_q4k_compute.hpp"
#include "cpu_q6k_compute.hpp"
#include "moe_turbo_host_tiles.hpp"
#include "moe_turbo_team.hpp"
#include "moe_turbo_wave.hpp"
#include "strata/quant/isa.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace moe_turbo::real_weights {
namespace {

std::string env_or_empty(const char* name) {
#if defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || !buf) return {};
    std::string out(buf);
    std::free(buf);
    return out;
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
#endif
}

}  // namespace

CpuExpertKernel::CpuExpertKernel(int threads, const std::string& pin_workers) {
    if (threads < 1 || threads > 256) {
        throw std::runtime_error("threads must be in 1..256, got " + std::to_string(threads));
    }
    workers_ = std::make_unique<strata::poly::Workers>(threads);

    if (pin_workers.empty() || pin_workers == "none") {
        pinned_count_ = 0;
    } else if (pin_workers == "auto") {
        const auto order = strata::poly::worker_cpu_order(strata::poly::cpu_slots());
        pinned_count_ = workers_->pin(order);
    } else {
        std::vector<int> cpus;
        if (!strata::poly::parse_cpu_list(pin_workers, cpus)) {
            throw std::runtime_error("Invalid --pin-workers CPU list: '" + pin_workers +
                                     "' (expected 'none', 'auto', or e.g. '2,4,6-15')");
        }
        pinned_count_ = workers_->pin(cpus);
    }
}

CpuExpertKernel::~CpuExpertKernel() = default;

int CpuExpertKernel::threads() const noexcept { return workers_->threads(); }

ActiveFlags CpuExpertKernel::active_flags() const {
    ActiveFlags f{};
    f.isa = strata::quant::isa_name(strata::quant::best_isa());
    f.arith = strata::quant::arith_name(strata::quant::default_arith());
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
    f.have_cpu_iq8 = true;
#else
    f.have_cpu_iq8 = false;
#endif
#if defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
    f.have_cpu_iq8_vnni = true;
#else
    f.have_cpu_iq8_vnni = false;
#endif
    f.cold_wave = moe_turbo::scheduling::wave_enabled();
    f.cold_team = moe_turbo::scheduling::cold_team_enabled();
    f.stripe_prefetch = moe_turbo::stripe_prefetch();
    f.q4k_compute = strata::poly::moe_turbo_q4k::enabled_mode();
    f.q4k_prefetch = strata::poly::moe_turbo_q4k::prefetch_mode();
    f.q4k_vnni = strata::poly::moe_turbo_q4k::vnni_requested();
    f.q4k_per = strata::poly::moe_turbo_q4k::task_rows_override();
    f.q4k_dper = strata::poly::moe_turbo_q4k::down_task_rows_override();
    f.q6k_compute = strata::poly::moe_turbo_q6k::enabled_mode();
    f.q6k_prefetch = strata::poly::moe_turbo_q6k::prefetch_mode();
    f.q6k_vnni = strata::poly::moe_turbo_q6k::vnni_requested();
    f.cpu_iq8 = strata::poly::cpu_iq8_enabled();
    f.cpu_iq8_min_m_env = env_or_empty("STRATA_POLY_CPU_IQ8_MIN_M");
    f.worker_tail_env = env_or_empty("MOE_TURBO_WORKER_TAIL");
    f.cpu_spin_us_env = env_or_empty("STRATA_POLY_CPU_SPIN_US");
    f.down_multirow_env = env_or_empty("STRATA_EXPERIMENT_DOWN_MULTIROW");
    f.force_isa_env = env_or_empty("STRATA_FORCE_ISA");
    return f;
}

bool CpuExpertKernel::is_wave_eligible(const LayerWeightView& layer, int rows, int unique_experts,
                                       int n_embd, int n_ff) const noexcept {
    const bool dependent = moe_turbo::scheduling::cold_team_enabled();
    return moe_turbo::scheduling::wave_eligible(n_embd, n_ff, rows, unique_experts, dependent,
                                                layer.gate_type, layer.up_type, layer.down_type);
}

void CpuExpertKernel::execute(const KernelCall& call) {
    if (!call.layer || !call.jobs || !call.x || !call.out || call.n_jobs <= 0 || call.rows <= 0) {
        throw std::runtime_error("CpuExpertKernel::execute received invalid KernelCall");
    }
    scratch_jobs_.resize(static_cast<size_t>(call.n_jobs));
    for (int i = 0; i < call.n_jobs; ++i) {
        const auto& src = call.jobs[i];
        strata::poly::CpuExpert dst{};
        dst.gate = src.gate;
        dst.up = src.up;
        dst.down = src.down;
        dst.weight = src.weight;
        dst.row = src.row;
        dst.gate_scale = 1.0f;
        dst.up_scale = 1.0f;
        scratch_jobs_[static_cast<size_t>(i)] = dst;
    }

    strata::poly::cpu_experts(*workers_, scratch_jobs_.data(), call.n_jobs, call.rows,
                              call.layer->gate_type, call.layer->up_type, call.layer->down_type,
                              call.n_embd, call.n_ff, call.x, call.clamp_limit, /*gelu=*/false,
                              call.out, /*meanwhile=*/nullptr, /*late=*/nullptr, /*wait=*/nullptr,
                              /*situ_beta=*/0.0f, /*situ_lb=*/0.0f, /*ungated_sqrelu=*/false,
                              call.warm_next);
}

uint64_t CpuExpertKernel::flush_caches(uint8_t* scratch, size_t bytes, uint64_t epoch) {
    if (!scratch || bytes < 64u) return 0u;
    const int n_chunks = std::max(workers_->threads() * 2, 1);
    const size_t chunk_bytes = (bytes / static_cast<size_t>(n_chunks)) & ~static_cast<size_t>(63u);
    if (chunk_bytes < 64u) return 0u;

    const uint8_t tag = static_cast<uint8_t>((epoch * 37u + 13u) & 0xFFu);
    std::atomic<uint64_t> acc{0u};
    workers_->run(n_chunks, [&](int cid) {
        uint8_t* const p = scratch + static_cast<size_t>(cid) * chunk_bytes;
        uint64_t local = 0u;
        for (size_t off = 0; off < chunk_bytes; off += 64u) {
            const uint8_t v = static_cast<uint8_t>(p[off] ^ tag);
            p[off] = v;
            local += v;
        }
        acc.fetch_add(local, std::memory_order_relaxed);
    });
    return acc.load(std::memory_order_relaxed);
}

}  // namespace moe_turbo::real_weights
