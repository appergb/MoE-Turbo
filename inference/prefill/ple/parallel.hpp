#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

namespace moe_turbo::prefill::ple {

// One engine produces and consumes tickets. Only the existing reader workers
// perform file I/O. A page always belongs to one worker, even across requests.
template<class Reader>
class ParallelReader {
    using Ticket = typename Reader::Ticket;
    struct Part {
        std::vector<std::uint32_t> ids, positions;
        std::unique_ptr<std::uint8_t[]> data;
        Ticket ticket{};
    };
    struct Request {
        std::vector<Part> parts;
        std::uint8_t* destination = nullptr;
        Ticket direct{};
        std::size_t footprint = 0;
    };

public:
    explicit ParallelReader(unsigned count) : requested_(count) {}
    ParallelReader(const ParallelReader&) = delete;
    ParallelReader& operator=(const ParallelReader&) = delete;

    bool open(const std::string& path, std::uint64_t offset, std::uint64_t rows, std::uint32_t depth,
              std::uint64_t cache, std::string& err, bool io_thread, std::uint32_t width) {
        close();
        if (!width || width > 4096 || !depth || depth > 1024 ||
            rows > (UINT64_MAX - offset) / width) {
            err = "Invalid PLE file geometry or queue depth";
            return false;
        }
        page_offset_ = offset % 4096;
        width_ = width;
        auto start = [&](unsigned count) {
            for (unsigned i = 0; i < count; ++i) {
                auto reader = std::make_unique<Reader>();
                const auto per_lane = depth / count + (i < depth % count);
                if (!reader->open(path, offset, rows, per_lane, cache / count, err, io_thread, width))
                    return false;
                readers_.push_back(std::move(reader));
            }
            return true;
        };
        if (io_thread && requested_ <= depth &&
            (requested_ == 2 || requested_ == 4 || requested_ == 8)) {
            try {
                if (start(requested_)) return true;
            } catch (const std::bad_alloc&) {
                // Release partially opened workers before trying the native path.
            } catch (const std::system_error&) {
                // DirectFile can fail while constructing its submission thread pool.
            }
            close();
            err.clear();
        }
        return start(1);
    }

    bool is_open() const noexcept { return !readers_.empty() && readers_.front()->is_open(); }
    std::size_t lanes() const noexcept { return readers_.size(); }
    std::uint64_t cache_capacity() const {
        std::uint64_t total = 0;
        for (const auto& r : readers_) total += r->cache_capacity();
        return total;
    }
    void set_keepalive(double period, double window) {
        if (is_open()) readers_.front()->set_keepalive(period, window);
    }

    Ticket issue(const std::uint32_t* rows, std::size_t n, std::uint8_t* out) {
        if (n && (!rows || !out)) throw std::invalid_argument("Missing PLE row storage");
        if (requested_ == 1) return readers_.at(0)->issue(rows, n, out);
        std::lock_guard<std::mutex> lock(mutex_);
        if (!is_open()) throw std::runtime_error("PLE input is closed");
        if (lanes() == 1) return readers_.front()->issue(rows, n, out);
        do { ++next_; } while (!next_ || pending_.count(next_));
        auto& req = pending_[next_];
        try {
            const std::size_t row_cost = width_ + 2 * sizeof(std::uint32_t);
            if (n > (scratch_limit - used_) / row_cost) {
                // Keep very long, concurrent prompt windows within the memory budget.
                req.direct = readers_[0]->issue(rows, n, out);
                ++bypassed_;
                return {next_};
            }
            req.parts.resize(lanes());
            req.destination = out;
            std::size_t counts[8]{};
            for (std::size_t i = 0; i < n; ++i) ++counts[lane(rows[i])];
            for (std::size_t i = 0; i < lanes(); ++i) {
                auto& part = req.parts[i];
                if (!counts[i]) continue;
                part.ids.reserve(counts[i]);
                part.positions.reserve(counts[i]);
                part.data.reset(new std::uint8_t[counts[i] * width_]);
            }
            for (std::uint32_t i = 0; i < n; ++i) {
                auto& part = req.parts[lane(rows[i])];
                part.ids.push_back(rows[i]);
                part.positions.push_back(i);
            }
            for (std::size_t i = 0; i < lanes(); ++i) {
                auto& part = req.parts[i];
                if (part.ids.empty()) continue;
                part.ticket = readers_[i]->issue(part.ids.data(), part.ids.size(), part.data.get());
            }
            req.footprint = n * row_cost;
            used_ += req.footprint;
            peak_ = (std::max)(peak_, used_);
            parallel_rows_ += n;
            return {next_};
        } catch (...) {
            close();
            throw;
        }
    }

    bool collect(Ticket ticket, std::string& err) {
        if (requested_ == 1) return readers_.at(0)->collect(ticket, err);
        std::lock_guard<std::mutex> lock(mutex_);
        if (lanes() == 1) return readers_.front()->collect(ticket, err);
        auto item = pending_.find(ticket.id);
        if (item == pending_.end()) {
            err = "Unknown PLE ticket";
            return false;
        }
        auto& req = item->second;
        try {
            if (req.direct.id) {
                if (!readers_[0]->collect(req.direct, err)) return failed();
            } else {
                for (std::size_t i = 0; i < lanes(); ++i) {
                    const auto& part = req.parts[i];
                    if (!part.ids.empty() && !readers_[i]->collect(part.ticket, err)) return failed();
                }
                for (const auto& part : req.parts) {
                    for (std::size_t i = 0; i < part.positions.size(); ++i) {
                        auto* dst = req.destination + std::size_t(part.positions[i]) * width_;
                        std::memcpy(dst, part.data.get() + i * width_, width_);
                    }
                }
            }
        } catch (...) {
            close();
            throw;
        }
        used_ -= req.footprint;
        pending_.erase(item);
        return true;
    }

    auto snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto sum = readers_.at(0)->snapshot();
        for (std::size_t i = 1; i < lanes(); ++i) {
            auto s = readers_[i]->snapshot();
            sum.requests += s.requests;
            sum.cache_hits += s.cache_hits;
            sum.dedup_rows += s.dedup_rows;
            sum.reads += s.reads;
            sum.bytes += s.bytes;
            sum.wait_us += s.wait_us;
            sum.submit_us += s.submit_us;
            sum.read_us_sum += s.read_us_sum;
            sum.late_injected += s.late_injected;
            sum.keepalive_reads += s.keepalive_reads;
            sum.keepalive_us_max = (std::max)(sum.keepalive_us_max, s.keepalive_us_max);
            sum.read_us.insert(sum.read_us.end(), s.read_us.begin(), s.read_us.end());
        }
        return sum;
    }
    std::uint64_t parallel_rows() const noexcept { return parallel_rows_; }
    std::uint64_t bypassed() const noexcept { return bypassed_; }
    std::size_t peak_scratch() const noexcept { return peak_; }

private:
    std::size_t lane(std::uint32_t row) const noexcept {
        return ((page_offset_ + std::uint64_t(row) * width_) / 4096) & (lanes() - 1);
    }
    void close() {
        readers_.clear();
        pending_.clear();
        used_ = peak_ = parallel_rows_ = bypassed_ = 0;
    }
    bool failed() {
        close();
        return false;
    }
    static constexpr std::size_t scratch_limit = 64ull << 20;
    unsigned requested_;
    std::uint32_t width_ = 0, next_ = 0;
    std::uint64_t page_offset_ = 0, parallel_rows_ = 0, bypassed_ = 0;
    std::size_t used_ = 0, peak_ = 0;
    mutable std::mutex mutex_;
    // Destruction is in reverse order. Readers drain before their destinations die.
    std::unordered_map<std::uint32_t, Request> pending_;
    std::vector<std::unique_ptr<Reader>> readers_;
};

} // namespace moe_turbo::prefill::ple
