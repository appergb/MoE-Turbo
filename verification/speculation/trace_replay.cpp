// Real-trace replay & model-fit verification against .work/reports/z*.jsonl & y*.jsonl.
//
// IMPORTANT: This harness validates (1) streaming warmup retention vs legacy swap-delta starvation,
// (2) OnlineVerifyCostModel prediction accuracy against actual Windows RTX 4070 Laptop 8GB traces,
// and (3) boundedness/monotonicity/bucket invariants on real measured latency curves.
// It is an offline diagnostic & replay check — NOT a substitute for real Windows throughput benchmarks.
//
// Build example:
//   c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -I. verification/speculation/trace_replay.cpp -o trace_replay
//   ./trace_replay .work/reports/z0.jsonl .work/reports/z1.jsonl .work/reports/z3.jsonl .work/reports/z5.jsonl .work/reports/y1.jsonl .work/reports/y2.jsonl

#include "inference/speculation/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace moe_turbo::speculation;

struct DecodeWindowSample {
    int steps = 0;
    int tokens = 0;
    int drafts_offered = 0;
    int drafts_accepted = 0;
    int graph_rebuilds = 0;
    int swapped_experts = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double dur_ms = 0.0;
};

struct TraceReport {
    std::string path;
    int cached_experts = 0;
    int total_experts = 0;
    std::vector<DecodeWindowSample> windows;
};

bool extract_number_after(const std::string& obj, const char* key, double& out) {
    const std::string pat = std::string("\"") + key + "\":";
    const std::size_t pos = obj.find(pat);
    if (pos == std::string::npos) return false;
    const char* p = obj.c_str() + pos + pat.size();
    while (*p == ' ' || *p == '\t') ++p;
    char* end = nullptr;
    const double v = std::strtod(p, &end);
    if (end == p || !std::isfinite(v)) return false;
    out = v;
    return true;
}

TraceReport parse_jsonl_report(const std::string& path) {
    TraceReport rep;
    rep.path = path;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open report: " + path);

    std::string line;
    while (std::getline(in, line)) {
        if (line.find("\"phase\": \"trace\"") == std::string::npos &&
            line.find("\"phase\":\"trace\"") == std::string::npos) {
            continue;
        }
        // Extract cached_experts / total_experts from dispatch_summary if present.
        const std::size_t dpos = line.find("\"dispatch_summary\"");
        if (dpos != std::string::npos && rep.total_experts == 0) {
            const std::size_t end = line.find("}", dpos);
            const std::string slice = line.substr(dpos, end == std::string::npos ? 512 : (end - dpos));
            double ce = 0.0, te = 0.0;
            if (extract_number_after(slice, "cached_experts", ce) &&
                extract_number_after(slice, "total_experts", te)) {
                rep.cached_experts = static_cast<int>(ce);
                rep.total_experts = static_cast<int>(te);
            }
        }
        // Extract all decode_window objects on this trace line.
        std::size_t cur = 0;
        while (true) {
            const std::size_t wpos = line.find("\"decode_window\"", cur);
            if (wpos == std::string::npos) break;
            const std::size_t obj_start = line.rfind('{', wpos);
            const std::size_t obj_end = line.find('}', wpos);
            if (obj_start == std::string::npos || obj_end == std::string::npos) break;
            const std::string obj = line.substr(obj_start, obj_end - obj_start + 1);
            DecodeWindowSample w{};
            double v = 0.0;
            if (extract_number_after(obj, "steps", v)) w.steps = static_cast<int>(v);
            if (extract_number_after(obj, "tokens", v)) w.tokens = static_cast<int>(v);
            if (extract_number_after(obj, "drafts_offered", v)) w.drafts_offered = static_cast<int>(v);
            if (extract_number_after(obj, "drafts_accepted", v)) w.drafts_accepted = static_cast<int>(v);
            if (extract_number_after(obj, "graph_rebuilds", v)) w.graph_rebuilds = static_cast<int>(v);
            if (extract_number_after(obj, "swapped_experts", v)) w.swapped_experts = static_cast<int>(v);
            if (extract_number_after(obj, "draft_ms", v)) w.draft_ms = v;
            if (extract_number_after(obj, "verify_ms", v)) w.verify_ms = v;
            if (extract_number_after(obj, "dur_ms", v)) w.dur_ms = v;
            if (w.steps > 0 && w.verify_ms > 0.0) {
                rep.windows.push_back(w);
            }
            cur = obj_end + 1;
        }
    }
    return rep;
}

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        throw std::runtime_error(msg);
    }
}

void replay_report(const TraceReport& rep) {
    check(!rep.windows.empty(), "report must contain decode_window events");
    const double cache_frac =
        (rep.total_experts > 0) ? (static_cast<double>(rep.cached_experts) / static_cast<double>(rep.total_experts))
                                : 0.20;
    const PolicyConfig cfg = parse_policy_config("adaptive,live=1");
    Runtime rt(cfg);
    // Match Session::configure_spec() cpu_scale mapping.
    const float spill = static_cast<float>(1.0 - cache_frac);
    const float frac = std::clamp((spill - 0.15f) / 0.65f, 0.0f, 1.0f);
    rt.set_cpu_scale(1.0f + 0.5f * frac);

    int legacy_kept = 0;
    int streaming_kept = 0;
    int total_steps = 0;
    double abs_err_sum = 0.0;
    double rel_err_sum = 0.0;
    int pred_eval_n = 0;

    std::int64_t step_idx = 0;
    std::int64_t swaps_cum = 0;

    for (const auto& w : rep.windows) {
        const double avg_t = static_cast<double>(w.drafts_offered) / static_cast<double>(w.steps) + 1.0;
        const int t_round = std::clamp(static_cast<int>(std::llround(avg_t)), 1, 8);
        const double step_v = w.verify_ms / static_cast<double>(w.steps);
        const double step_d = w.draft_ms / static_cast<double>(w.steps);
        const double step_tok = static_cast<double>(w.tokens) / static_cast<double>(w.steps);
        const int swaps_per_step = (w.swapped_experts + w.steps / 2) / w.steps;
        const bool had_rebuild = w.graph_rebuilds > 0;

        for (int s = 0; s < w.steps; ++s) {
            ++step_idx;
            ++total_steps;
            const std::int64_t swaps0 = swaps_cum;
            swaps_cum += swaps_per_step;

            const bool legacy_warm = (swaps_cum > swaps0);
            const bool stream_warm = is_streaming_warmup(cfg, step_idx, swaps_cum, swaps0);
            if (!legacy_warm && !had_rebuild) ++legacy_kept;
            if (!stream_warm && !had_rebuild) ++streaming_kept;

            const bool recorded = had_rebuild && (s == 0);
            (void) rt.begin(true, /*policy_fixed=*/false, /*all_cached=*/false, 1.0);

            // Evaluate 1-step-ahead verify prediction accuracy on clean steady-state steps after initial convergence.
            if (!stream_warm && !recorded && rt.snapshot().verify_samples >= 12) {
                const double pred_v = rt.estimate_window_ms(t_round, 0.0);
                abs_err_sum += std::fabs(pred_v - step_v);
                rel_err_sum += std::fabs(pred_v - step_v) / (std::max)(1.0, step_v);
                ++pred_eval_n;
            }

            // Record ask_ms and verify outcome.
            const float dummy_p[7] = {0.85f, 0.80f, 0.75f, 0.70f, 0.65f, 0.60f, 0.55f};
            const int chosen_k = rt.choose_block(dummy_p, 7, step_d, false);
            check(chosen_k >= 0 && chosen_k <= 7, "replay choose_block within [0, 7]");
            const int committed = (std::max)(1, static_cast<int>(std::llround(step_tok)));
            rt.end(t_round, committed, step_v + step_d, step_d, true, recorded, false, stream_warm);
        }
    }

    const RuntimeSnapshot snap = rt.snapshot();
    const double mae = pred_eval_n > 0 ? (abs_err_sum / static_cast<double>(pred_eval_n)) : 0.0;
    const double mape = pred_eval_n > 0 ? (100.0 * rel_err_sum / static_cast<double>(pred_eval_n)) : 0.0;

    std::printf("  %-28s cache=%.3f steps=%3d kept(legacy=%3d -> stream=%3d) V1=%.2fms slope=%.2fms/tok (%.3f) ask=%.2fms MAE=%.2fms (%.1f%%) warm=0x%x gate=%d\n",
                rep.path.c_str(), cache_frac, total_steps, legacy_kept, streaming_kept,
                snap.base_verify_ms, snap.slope_ms, snap.slope_ms / (std::max)(1e-6, snap.base_verify_ms),
                snap.ask_ms, mae, mape, snap.warm_width_mask, snap.gate_pays ? 1 : 0);

    // Core verification invariants on real Windows traces:
    check(streaming_kept > legacy_kept, "streaming warmup filter must retain strictly more steady-state samples than legacy swap-delta");
    check(snap.verify_samples >= 50, "online verify model must gather steady-state samples from real trace");
    check(snap.base_verify_ms > 8.0 && snap.base_verify_ms < 45.0, "fitted V(1) in plausible hardware range");
    check(snap.slope_ms > 0.5 && snap.slope_ms < 10.0, "fitted marginal slope in plausible hardware range");
    check(snap.ask_ms > 0.5 && snap.ask_ms < 10.0, "fitted ask_ms in plausible DFlash2 range");
    check(snap.gate_pays, "gate remains enabled on real code traces where DFlash2 strongly wins");
    check(mape < 20.0, "1-step-ahead verify prediction MAPE under 20% on real noisy traces");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <report1.jsonl> [report2.jsonl ...]\n", argv[0]);
        return 2;
    }
    std::printf("trace_replay (offline model-fit & warmup-retention check on real RTX 4070 Laptop traces):\n");
    for (int i = 1; i < argc; ++i) {
        const TraceReport rep = parse_jsonl_report(argv[i]);
        replay_report(rep);
    }
    std::printf("trace_replay: ALL %d REAL TRACE REPLAYS PASSED\n", argc - 1);
    return 0;
}
