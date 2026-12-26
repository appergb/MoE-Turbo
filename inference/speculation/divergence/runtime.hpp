#pragma once

#include "inference/speculation/divergence/adapters/env_config.hpp"
#include "inference/speculation/divergence/adapters/jsonl_writer.hpp"
#include "inference/speculation/divergence/diagnostics/round_recorder.hpp"
#include "inference/speculation/divergence/domain/types.hpp"
#include "inference/speculation/divergence/policy/comparator.hpp"
#include "inference/speculation/divergence/policy/diverge_policy.hpp"

#include <cstdio>

namespace moe_turbo::speculation::divergence {

// Single Composition Root for the divergence verification slice.
class DivergenceRuntime {
public:
    DivergenceRuntime()
        : cfg_(load_diverge_config(env_source_)),
          sink_(cfg_.capture_path),
          recorder_(cfg_, cfg_.capture_enabled() ? static_cast<IRoundSink*>(&sink_) : nullptr) {
        if (cfg_.any_active()) {
            std::fprintf(
                stderr,
                "moe-turbo: branch-diverge: cfg[conv_fma_sym=%d q80_mma=%s capture=%s "
                "pos=[%lld,%lld) max_rounds=%d max_layers=%d main_only=%d]\n",
                cfg_.conv_fma_sym ? 1 : 0, q80_mma_mode_name(cfg_.q80_mma),
                cfg_.capture_enabled() ? cfg_.capture_path.c_str() : "off",
                static_cast<long long>(cfg_.pos_min), static_cast<long long>(cfg_.pos_max),
                cfg_.max_rounds, cfg_.max_layers, cfg_.main_only ? 1 : 0);
        }
    }

    ~DivergenceRuntime() {
        const bool close_ok = sink_.close();
        if (cfg_.capture_enabled() && (!close_ok || !sink_.healthy() || !recorder_.sink_healthy())) {
            std::fprintf(
                stderr,
                "moe-turbo: branch-diverge: ERROR capture incomplete (write_failures=%lld sink_failures=%lld path=%s)\n",
                static_cast<long long>(recorder_.write_failures()),
                static_cast<long long>(sink_.write_failures()), cfg_.capture_path.c_str());
        }
    }

    const DivergeConfig& config() const noexcept { return cfg_; }
    RoundRecorder& recorder() noexcept { return recorder_; }
    const RoundRecorder& recorder() const noexcept { return recorder_; }

private:
    EnvConfigSource env_source_;
    DivergeConfig cfg_;
    FileJsonlSink sink_;
    RoundRecorder recorder_;
};

inline DivergenceRuntime& process_runtime() {
    static DivergenceRuntime instance;
    return instance;
}

inline const DivergeConfig& active_config() { return process_runtime().config(); }

inline bool capture_configured() { return active_config().capture_enabled(); }

inline bool active_conv_fma_tree_ordered(bool linear_ordered, bool tree_ordered) {
    return resolve_conv_fma_tree_ordered(linear_ordered, tree_ordered, active_config().conv_fma_sym);
}

inline bool active_q80_mma_narrow(bool allow_narrow_q80, int ggml_type, int ncols, int n_in, int k_wide_q8k) {
    return resolve_q80_mma_narrow(active_config().q80_mma, allow_narrow_q80, ggml_type, ncols, n_in, k_wide_q8k);
}

}  // namespace moe_turbo::speculation::divergence
