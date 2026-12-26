// Single C++ Composition Root for real_weight_cpu_bench.
// Wires concrete GGUF mmap store, JSON manifest reader, strata::poly::cpu_experts kernel,
// and JSONL sink into BenchmarkService.
#include "domain/types.hpp"
#include "gguf/gguf_weight_store.hpp"
#include "manifest/json_manifest_reader.hpp"
#include "output/jsonl_sink.hpp"
#include "runner/benchmark_service.hpp"
#include "runner/cpu_expert_kernel.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace moe_turbo::real_weights;

void print_usage(std::ostream& os) {
    os << "usage: real_weight_cpu_bench --model <shard.gguf> --manifest <manifest.json> [options]\n"
       << "options:\n"
       << "  --threads N              Worker thread count including caller (default: hw_concurrency or 4)\n"
       << "  --pin-workers SPEC       none | auto | CPU list e.g. 2,4,6-15 (default: none)\n"
       << "  --warm-next 0|1          Pass warm_next hint to cpu_experts (default: 0)\n"
       << "  --cache-regime MODE      both | page_warmed_pool | short_cache (default: both)\n"
       << "  --iters N                Timed iterations per case per regime (default: 15)\n"
       << "  --warmup N               Warmup iterations per case (default: 3)\n"
       << "  --llc-flush-mib M        Scratch buffer MiB swept across workers before each page_warmed_pool call (default: 96)\n"
       << "  --max-pool-mib M         32GB RAM safety cap on unique GGUF expert bytes warmed (default: 2048; 0=unlimited)\n"
       << "  --limit FLOAT            SwiGLU clamp limit (default: 10.0)\n"
       << "  --rows CSV               Filter cases by row counts e.g. 1,2,4,8\n"
       << "  --layers CSV             Filter cases by layer indices e.g. 0,24,39\n"
       << "  --case-prefix STR        Filter cases by case_id prefix\n"
       << "  --jsonl-out FILE         Write JSONL to FILE instead of stdout\n"
       << "  --contract-layers L      Override expected layer count (default: 40; testing only)\n"
       << "  --contract-experts E     Override expected experts/layer (default: 256; testing only)\n"
       << "  --contract-embd D        Override expected n_embd (default: 2048; testing only)\n"
       << "  --contract-ff F          Override expected n_ff (default: 512; testing only)\n"
       << "  --help                   Show this help\n";
}

int parse_positive_int(const std::string& flag, const std::string& val, int min_v) {
    size_t pos = 0;
    const int x = std::stoi(val, &pos);
    if (pos != val.size() || x < min_v) {
        throw std::runtime_error(flag + " requires integer >= " + std::to_string(min_v) +
                                 ", got '" + val + "'");
    }
    return x;
}

size_t parse_size_t(const std::string& flag, const std::string& val) {
    size_t pos = 0;
    const unsigned long long x = std::stoull(val, &pos);
    if (pos != val.size()) {
        throw std::runtime_error(flag + " requires non-negative integer, got '" + val + "'");
    }
    return static_cast<size_t>(x);
}

std::vector<int> parse_int_csv(const std::string& flag, const std::string& val) {
    std::vector<int> out;
    std::stringstream ss(val);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) throw std::runtime_error(flag + " has empty CSV element in '" + val + "'");
        out.push_back(parse_positive_int(flag, item, 0));
    }
    if (out.empty()) throw std::runtime_error(flag + " requires at least one integer");
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string model_path;
        std::string manifest_path;
        std::string jsonl_out_path;
        ModelContract contract = ModelContract::qwen4_35b_a3b();
        BenchConfig cfg{};
        const unsigned hw = std::thread::hardware_concurrency();
        cfg.threads = hw > 0u ? static_cast<int>(hw) : 4;

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next_val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing value after " + a);
                return argv[++i];
            };
            if (a == "--help" || a == "-h") {
                print_usage(std::cout);
                return 0;
            } else if (a == "--model") {
                model_path = next_val();
            } else if (a == "--manifest") {
                manifest_path = next_val();
            } else if (a == "--threads") {
                cfg.threads = parse_positive_int(a, next_val(), 1);
            } else if (a == "--pin-workers") {
                cfg.pin_workers = next_val();
            } else if (a == "--warm-next") {
                const std::string v = next_val();
                if (v == "0") cfg.warm_next = false;
                else if (v == "1") cfg.warm_next = true;
                else throw std::runtime_error("--warm-next must be 0 or 1, got '" + v + "'");
            } else if (a == "--cache-regime") {
                const std::string v = next_val();
                if (v == "both") cfg.regime_mode = RegimeMode::both;
                else if (v == "page_warmed_pool") cfg.regime_mode = RegimeMode::page_warmed_pool;
                else if (v == "short_cache") cfg.regime_mode = RegimeMode::short_cache;
                else throw std::runtime_error("--cache-regime must be both, page_warmed_pool, or short_cache");
            } else if (a == "--iters") {
                cfg.iters = parse_positive_int(a, next_val(), 1);
            } else if (a == "--warmup") {
                cfg.warmup_iters = parse_positive_int(a, next_val(), 0);
            } else if (a == "--llc-flush-mib") {
                cfg.llc_flush_mib = parse_size_t(a, next_val());
            } else if (a == "--max-pool-mib") {
                cfg.max_pool_mib = parse_size_t(a, next_val());
            } else if (a == "--limit") {
                cfg.clamp_limit = std::stof(next_val());
            } else if (a == "--rows") {
                cfg.filter_rows = parse_int_csv(a, next_val());
            } else if (a == "--layers") {
                cfg.filter_layers = parse_int_csv(a, next_val());
            } else if (a == "--case-prefix") {
                cfg.filter_case_prefix = next_val();
            } else if (a == "--jsonl-out") {
                jsonl_out_path = next_val();
            } else if (a == "--contract-layers") {
                contract.num_layers = parse_positive_int(a, next_val(), 1);
            } else if (a == "--contract-experts") {
                contract.experts_per_layer = parse_positive_int(a, next_val(), 1);
            } else if (a == "--contract-embd") {
                contract.n_embd = parse_positive_int(a, next_val(), 256);
            } else if (a == "--contract-ff") {
                contract.n_ff = parse_positive_int(a, next_val(), 256);
            } else {
                throw std::runtime_error("Unknown option: " + a);
            }
        }

        if (model_path.empty() || manifest_path.empty()) {
            print_usage(std::cerr);
            return 2;
        }

        // Composition root: construct concrete adapters and inject into BenchmarkService.
        GgufWeightStore weights(model_path, contract);
        JsonManifestReader manifest_reader;
        const Manifest manifest = manifest_reader.load(manifest_path, contract);
        CpuExpertKernel kernel(cfg.threads, cfg.pin_workers);

        std::ofstream file_out;
        std::ostream* out_stream = &std::cout;
        if (!jsonl_out_path.empty()) {
            file_out.open(jsonl_out_path, std::ios::binary | std::ios::trunc);
            if (!file_out) {
                throw std::runtime_error("Cannot open --jsonl-out file: " + jsonl_out_path);
            }
            out_stream = &file_out;
        }

        JsonlSink sink(*out_stream);
        BenchmarkService service(weights, kernel, sink);
        (void)service.run(manifest, cfg);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "real_weight_cpu_bench error: " << ex.what() << "\n";
        return 1;
    }
}
