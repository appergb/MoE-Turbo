#pragma once

#include "inference/speculation/divergence/domain/ports.hpp"

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>

namespace moe_turbo::speculation::divergence {

class FileJsonlSink final : public IRoundSink {
public:
    explicit FileJsonlSink(std::string path) noexcept : path_(std::move(path)) {}

    ~FileJsonlSink() override { close(); }

    FileJsonlSink(const FileJsonlSink&) = delete;
    FileJsonlSink& operator=(const FileJsonlSink&) = delete;

    bool write_line(const std::string& line) override {
        std::lock_guard<std::mutex> lock(mu_);
        if (path_.empty() || failed_) {
            mark_failed_locked();
            return false;
        }
        if (!opened_) {
            fp_ = std::fopen(path_.c_str(), "wb");
            opened_ = true;
        }
        if (!fp_) {
            mark_failed_locked();
            return false;
        }
        const bool wrote =
            (std::fwrite(line.data(), 1, line.size(), fp_) == line.size()) && (std::fputc('\n', fp_) != EOF);
        const bool flushed = wrote && (std::fflush(fp_) == 0) && (std::ferror(fp_) == 0);
        if (!flushed) {
            mark_failed_locked();
            if (fp_) {
                std::fclose(fp_);
                fp_ = nullptr;
            }
            return false;
        }
        return true;
    }

    bool close() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        if (!fp_) return !failed_;
        const bool ok = (std::fflush(fp_) == 0) && (std::ferror(fp_) == 0) && (std::fclose(fp_) == 0);
        fp_ = nullptr;
        if (!ok) mark_failed_locked();
        return ok;
    }

    bool healthy() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return !failed_;
    }

    int64_t write_failures() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return write_failures_;
    }

private:
    void mark_failed_locked() noexcept {
        failed_ = true;
        ++write_failures_;
    }

    std::string path_;
    mutable std::mutex mu_;
    std::FILE* fp_ = nullptr;
    bool opened_ = false;
    bool failed_ = false;
    int64_t write_failures_ = 0;
};

}  // namespace moe_turbo::speculation::divergence
