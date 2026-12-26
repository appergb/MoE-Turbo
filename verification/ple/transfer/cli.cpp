#include "cli.hpp"

#include "direct_reader.hpp"
#include "native_reader.hpp"
#include "plan.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <string>
#include <vector>

namespace moe_turbo::ple::transfer {

namespace {

std::string lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

bool parse_u64(const std::string& text, uint64_t& out) {
    if (text.empty()) return false;
    uint64_t base = 10;
    size_t i = 0;
    if (text.size() >= 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
        base = 16;
        i = 2;
        if (i == text.size()) return false;
    }
    uint64_t value = 0;
    for (; i < text.size(); ++i) {
        const char c = text[i];
        uint64_t digit = 0;
        if (c >= '0' && c <= '9') {
            digit = static_cast<uint64_t>(c - '0');
        } else if (base == 16 && c >= 'a' && c <= 'f') {
            digit = static_cast<uint64_t>(c - 'a' + 10);
        } else if (base == 16 && c >= 'A' && c <= 'F') {
            digit = static_cast<uint64_t>(c - 'A' + 10);
        } else {
            return false;
        }
        if (digit >= base) return false;
        if (value > (std::numeric_limits<uint64_t>::max() - digit) / base) return false;
        value = value * base + digit;
    }
    out = value;
    return true;
}

bool parse_bool(const std::string& text, bool& out) {
    const std::string s = lower_ascii(text);
    if (s == "on" || s == "true" || s == "1" || s == "yes") {
        out = true;
        return true;
    }
    if (s == "off" || s == "false" || s == "0" || s == "no") {
        out = false;
        return true;
    }
    return false;
}

std::vector<std::string> split_commas(const std::string& text) {
    std::vector<std::string> parts;
    size_t begin = 0;
    for (;;) {
        const size_t comma = text.find(',', begin);
        if (comma == std::string::npos) {
            parts.push_back(text.substr(begin));
            break;
        }
        parts.push_back(text.substr(begin, comma - begin));
        begin = comma + 1;
    }
    return parts;
}

}  // namespace

const char* usage_text() {
    return
        "PLE 真实权重文件只读 I/O 队列校准\n"
        "\n"
        "用法:\n"
        "  ple_transfer_bench --file PATH [options]\n"
        "\n"
        "输入与表几何（只读打开，不解析 GGUF，不写任何文件）:\n"
        "  --file PATH                 真实权重文件（必填，只读打开）\n"
        "  --table-offset BYTES        PLE 表第 0 行的字节偏移（十进制或 0x 十六进制，默认 0）\n"
        "  --table-rows N              PLE 表总行数（默认按文件大小推导）\n"
        "  --row-bytes N               每行字节数，1..4096（默认 72）\n"
        "\n"
        "确定性工作负载:\n"
        "  --rows N                    本次工作负载请求的行数，1..4294967295（默认 131072）\n"
        "  --seed U64                  SplitMix64 随机种子（默认 1）\n"
        "  --sort-rows on|off          分组前把随机行号升序排序（默认 on）\n"
        "\n"
        "对照臂:\n"
        "  --arms native|direct|both   运行哪些臂，也可写 native,direct（默认 both）\n"
        "  --native-inflight N         原生 PleReader max_inflight，1..1024（默认 256）\n"
        "  --native-io-thread on|off   原生 PleReader io_thread（默认 on）\n"
        "  --qd N[,N...]               精简直读臂队列深度，每项 1..512（默认 256）\n"
        "\n"
        "测量与输出:\n"
        "  --repeats N                 测量重复次数，>=1（默认 1）\n"
        "  --warmup N                  不计入输出的预热重复次数，>=0（默认 0）\n"
        "  --json                      输出 JSON Lines（config/plan/run 记录）到 stdout\n"
        "  -h, --help                  显示本帮助\n"
        "\n"
        "退出码: 0 成功；1 运行或字节/计数校验失败；2 参数错误。\n";
}

CliResult parse_cli(int argc, const char* const* argv) {
    CliResult result;
    BenchmarkConfig& cfg = result.config;
    auto fail = [&](const std::string& message) {
        result.ok = false;
        result.error = message;
        return result;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string raw = argv[i];
        if (raw.size() < 2 || raw[0] != '-') return fail("unexpected positional argument: " + raw);

        std::string name = raw;
        std::string inline_value;
        bool has_inline = false;
        if (raw.rfind("--", 0) == 0) {
            const size_t eq = raw.find('=');
            if (eq != std::string::npos) {
                name = raw.substr(0, eq);
                inline_value = raw.substr(eq + 1);
                has_inline = true;
            }
        }

        auto value_for = [&](std::string& value) -> bool {
            if (has_inline) {
                value = inline_value;
                has_inline = false;
                return true;
            }
            if (i + 1 >= argc) {
                result.error = "option " + name + " requires a value";
                return false;
            }
            value = argv[++i];
            return true;
        };

        if (name == "--help" || name == "-h") {
            if (has_inline) return fail("option " + name + " does not take a value");
            result.help = true;
            result.ok = true;
            return result;
        }
        if (name == "--json") {
            if (has_inline) return fail("option --json does not take a value");
            cfg.json = true;
            continue;
        }

        std::string text;
        if (name == "--file") {
            if (!value_for(text)) return fail(result.error);
            if (text.empty()) return fail("--file must not be empty");
            cfg.file = text;
        } else if (name == "--table-offset") {
            if (!value_for(text)) return fail(result.error);
            if (!parse_u64(text, cfg.table_offset)) return fail("invalid --table-offset: " + text);
        } else if (name == "--table-rows") {
            if (!value_for(text)) return fail(result.error);
            uint64_t value = 0;
            if (!parse_u64(text, value)) return fail("invalid --table-rows: " + text);
            if (value == 0 || value > std::numeric_limits<uint32_t>::max()) {
                return fail("--table-rows must be 1..4294967295");
            }
            cfg.table_rows = value;
        } else if (name == "--row-bytes") {
            if (!value_for(text)) return fail(result.error);
            uint64_t value = 0;
            if (!parse_u64(text, value) || value == 0 || value > kMaxRowBytes) {
                return fail("--row-bytes must be 1..4096");
            }
            cfg.row_bytes = static_cast<uint32_t>(value);
        } else if (name == "--rows") {
            if (!value_for(text)) return fail(result.error);
            uint64_t value = 0;
            if (!parse_u64(text, value) || value == 0 || value > std::numeric_limits<uint32_t>::max()) {
                return fail("--rows must be 1..4294967295");
            }
            cfg.rows = value;
        } else if (name == "--seed") {
            if (!value_for(text)) return fail(result.error);
            if (!parse_u64(text, cfg.seed)) return fail("invalid --seed: " + text);
        } else if (name == "--sort-rows") {
            if (!value_for(text)) return fail(result.error);
            if (!parse_bool(text, cfg.sort_rows)) return fail("--sort-rows expects on|off, got: " + text);
        } else if (name == "--arms") {
            if (!value_for(text)) return fail(result.error);
            bool run_native = false;
            bool run_direct = false;
            for (const std::string& part : split_commas(text)) {
                const std::string token = lower_ascii(part);
                if (token == "native") {
                    run_native = true;
                } else if (token == "direct") {
                    run_direct = true;
                } else if (token == "both") {
                    run_native = true;
                    run_direct = true;
                } else {
                    return fail("--arms expects native, direct, or both, got: " + text);
                }
            }
            if (!run_native && !run_direct) return fail("--arms selected no arm");
            cfg.run_native = run_native;
            cfg.run_direct = run_direct;
        } else if (name == "--native-inflight") {
            if (!value_for(text)) return fail(result.error);
            uint64_t value = 0;
            if (!parse_u64(text, value) || value < kMinNativeInflight || value > kMaxNativeInflight) {
                return fail("--native-inflight must be 1..1024");
            }
            cfg.native_inflight = static_cast<uint32_t>(value);
        } else if (name == "--native-io-thread") {
            if (!value_for(text)) return fail(result.error);
            if (!parse_bool(text, cfg.native_io_thread)) return fail("--native-io-thread expects on|off, got: " + text);
        } else if (name == "--qd") {
            if (!value_for(text)) return fail(result.error);
            std::vector<uint32_t> qds;
            for (const std::string& part : split_commas(text)) {
                uint64_t value = 0;
                if (!parse_u64(part, value) || value < kMinQd || value > kMaxQd) {
                    return fail("--qd values must be 1..512, got: " + text);
                }
                const uint32_t q = static_cast<uint32_t>(value);
                if (std::find(qds.begin(), qds.end(), q) != qds.end()) {
                    return fail("--qd contains duplicate value: " + std::to_string(q));
                }
                qds.push_back(q);
            }
            if (qds.empty()) return fail("--qd requires at least one value");
            cfg.qd_list = qds;
        } else if (name == "--repeats") {
            if (!value_for(text)) return fail(result.error);
            uint64_t value = 0;
            if (!parse_u64(text, value) || value == 0 || value > 10000) {
                return fail("--repeats must be 1..10000");
            }
            cfg.repeats = static_cast<uint32_t>(value);
        } else if (name == "--warmup") {
            if (!value_for(text)) return fail(result.error);
            uint64_t value = 0;
            if (!parse_u64(text, value) || value > 10000) {
                return fail("--warmup must be 0..10000");
            }
            cfg.warmup = static_cast<uint32_t>(value);
        } else {
            return fail("unknown option: " + name);
        }
    }

    if (cfg.file.empty()) return fail("missing required option --file");
    if (!cfg.run_native && !cfg.run_direct) return fail("no arm selected");
    if (cfg.qd_list.empty()) return fail("--qd requires at least one value");
    result.ok = true;
    return result;
}

}  // namespace moe_turbo::ple::transfer
