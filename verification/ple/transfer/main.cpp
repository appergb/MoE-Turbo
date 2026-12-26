// verification/ple/transfer/main.cpp - composition root for the PLE I/O calibration CLI.
#include "cli.hpp"
#include "benchmark.hpp"

#include <exception>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

namespace {

int run_cli(const std::vector<std::string>& args) {
    try {
        std::vector<const char*> ptrs;
        ptrs.reserve(args.size() + 1);
        for (const std::string& arg : args) ptrs.push_back(arg.c_str());
        ptrs.push_back(nullptr);
        const int argc = static_cast<int>(args.size());
        const moe_turbo::ple::transfer::CliResult cli = moe_turbo::ple::transfer::parse_cli(argc, ptrs.data());
        if (cli.help) {
            std::cout << moe_turbo::ple::transfer::usage_text();
            return 0;
        }
        if (!cli.ok) {
            std::cerr << "error: " << cli.error << "\nTry --help.\n";
            return 2;
        }
        std::string err;
        if (!moe_turbo::ple::transfer::run_calibration(cli.config, std::cout, err)) {
            std::cerr << "error: " << err << "\n";
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    } catch (...) {
        std::cerr << "error: unknown exception\n";
        return 1;
    }
}

#if defined(_WIN32)
bool wide_to_utf8(const wchar_t* text, std::string& out) {
    out.clear();
    const int need = ::WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text, -1, nullptr, 0, nullptr, nullptr);
    if (need <= 0) return false;
    std::vector<char> buffer(static_cast<size_t>(need));
    const int wrote =
        ::WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text, -1, buffer.data(), need, nullptr, nullptr);
    if (wrote != need) return false;
    out.assign(buffer.data(), static_cast<size_t>(need - 1));
    return true;
}
#endif

}  // namespace

#if defined(_WIN32)
int main() {
    // Convert the full UTF-16 command line to UTF-8 so non-ASCII weight paths open correctly.
    int argc = 0;
    LPWSTR* wide_argv = ::CommandLineToArgvW(::GetCommandLineW(), &argc);
    if (wide_argv == nullptr) {
        std::cerr << "error: cannot read the Windows command line\n";
        return 2;
    }
    std::vector<std::string> args;
    args.reserve(static_cast<size_t>(argc > 0 ? argc : 0));
    bool converted = true;
    for (int i = 0; i < argc; ++i) {
        std::string arg;
        if (!wide_to_utf8(wide_argv[i], arg)) {
            converted = false;
            break;
        }
        args.push_back(std::move(arg));
    }
    ::LocalFree(wide_argv);
    if (!converted) {
        std::cerr << "error: cannot convert command line arguments to UTF-8\n";
        return 2;
    }
    return run_cli(args);
}
#else
int main(int argc, char** argv) {
    std::vector<std::string> args;
    args.reserve(static_cast<size_t>(argc > 0 ? argc : 0));
    for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
    return run_cli(args);
}
#endif
