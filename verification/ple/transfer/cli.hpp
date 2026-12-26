// verification/ple/transfer/cli.hpp - command-line parsing for ple_transfer_bench.
#pragma once

#include "benchmark.hpp"

#include <string>

namespace moe_turbo::ple::transfer {

struct CliResult {
    bool ok = false;
    bool help = false;
    BenchmarkConfig config;
    std::string error;
};

CliResult parse_cli(int argc, const char* const* argv);
const char* usage_text();

}  // namespace moe_turbo::ple::transfer
