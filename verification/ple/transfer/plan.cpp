#include "plan.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace moe_turbo::ple::transfer {

namespace {

struct SplitMix64 {
    uint64_t state;

    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

struct Miss {
    uint64_t first = 0;
    uint32_t length = 0;
    uint32_t row = 0;
    uint32_t in_page = 0;
    uint32_t input = 0;
};

}  // namespace

std::vector<uint32_t> generate_rows(const WorkloadSpec& spec) {
    if (spec.table_rows == 0 || spec.table_rows > std::numeric_limits<uint32_t>::max() || spec.rows == 0) return {};
    std::vector<uint32_t> rows;
    rows.reserve(static_cast<size_t>(spec.rows));
    SplitMix64 rng{spec.seed};
    for (uint64_t i = 0; i < spec.rows; ++i) {
        rows.push_back(static_cast<uint32_t>(rng.next() % spec.table_rows));
    }
    if (spec.sort_rows) std::sort(rows.begin(), rows.end());
    return rows;
}

bool build_plan(const std::vector<uint32_t>& rows, uint64_t table_offset, uint32_t row_bytes, PagePlan& out,
                std::string& err) {
    err.clear();
    out = PagePlan{};
    if (row_bytes == 0 || row_bytes > kMaxRowBytes) {
        err = "build_plan: row_bytes must be 1..4096";
        return false;
    }
    if (rows.size() > std::numeric_limits<uint32_t>::max()) {
        err = "build_plan: more than 2^32-1 rows in one workload";
        return false;
    }
    out.table_offset = table_offset;
    out.row_bytes = row_bytes;
    out.requests = rows.size();
    out.uses.reserve(rows.size());
    out.jobs.reserve(rows.size());

    std::vector<Miss> misses;
    misses.reserve(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        const uint64_t row = rows[i];
        const uint64_t off = row * static_cast<uint64_t>(row_bytes);
        if (row != 0 && off / row_bytes != row) {
            err = "build_plan: row offset multiplication overflow at input row " + std::to_string(i);
            return false;
        }
        if (table_offset > std::numeric_limits<uint64_t>::max() - off) {
            err = "build_plan: table_offset + row offset overflow at input row " + std::to_string(i);
            return false;
        }
        const uint64_t at = table_offset + off;
        if (at > std::numeric_limits<uint64_t>::max() - row_bytes ||
            at + row_bytes > std::numeric_limits<uint64_t>::max() - (kPageBytes - 1)) {
            err = "build_plan: row end overflow at input row " + std::to_string(i);
            return false;
        }
        const uint64_t end = at + row_bytes;
        const uint64_t first = (at / kPageBytes) * kPageBytes;
        const uint64_t aligned_end = ((end + (kPageBytes - 1)) / kPageBytes) * kPageBytes;
        const uint64_t length = aligned_end - first;
        if (length != kPageBytes && length != 2ull * kPageBytes) {
            err = "build_plan: row span is not 1 or 2 pages at input row " + std::to_string(i);
            return false;
        }
        Miss m;
        m.first = first;
        m.length = static_cast<uint32_t>(length);
        m.row = rows[i];
        m.in_page = static_cast<uint32_t>(at - first);
        m.input = static_cast<uint32_t>(i);
        misses.push_back(m);
    }

    // Same ordering as upstream PleReader::issue: aligned start offset, then input order.
    std::sort(misses.begin(), misses.end(), [](const Miss& a, const Miss& b) {
        return a.first != b.first ? a.first < b.first : a.input < b.input;
    });

    out.dedup_rows = 0;
    for (size_t k = 0; k < misses.size();) {
        const uint64_t first = misses[k].first;
        size_t end = k + 1;
        uint32_t length = misses[k].length;
        while (end < misses.size() && misses[end].first == first) {
            length = std::max(length, misses[end].length);
            ++out.dedup_rows;
            ++end;
        }
        ReadJob job;
        job.offset = first;
        job.length = length;
        job.first_use = static_cast<uint32_t>(out.uses.size());
        for (size_t j = k; j < end; ++j) {
            out.uses.push_back(RowUse{misses[j].input, misses[j].row, misses[j].in_page});
        }
        job.use_count = static_cast<uint32_t>(end - k);
        out.jobs.push_back(job);
        out.total_bytes += length;
        if (length > kPageBytes) ++out.cross_page_jobs;
        k = end;
    }
    return true;
}

bool validate_plan(const PagePlan& plan, std::string& err) {
    err.clear();
    if (plan.row_bytes == 0 || plan.row_bytes > kMaxRowBytes) {
        err = "validate_plan: row_bytes must be 1..4096";
        return false;
    }
    if (plan.uses.size() != plan.requests) {
        err = "validate_plan: uses count does not equal requests";
        return false;
    }
    if (plan.jobs.size() > plan.requests) {
        err = "validate_plan: more jobs than requests";
        return false;
    }
    std::vector<uint8_t> seen(static_cast<size_t>(plan.requests), 0);
    uint64_t total_bytes = 0;
    uint64_t cross_page = 0;
    size_t use_cursor = 0;
    uint64_t prev_offset = 0;
    bool have_prev = false;
    for (size_t ji = 0; ji < plan.jobs.size(); ++ji) {
        const ReadJob& job = plan.jobs[ji];
        if ((job.offset % kPageBytes) != 0) {
            err = "validate_plan: job " + std::to_string(ji) + " offset is not 4 KiB aligned";
            return false;
        }
        if (job.length != kPageBytes && job.length != 2ull * kPageBytes) {
            err = "validate_plan: job " + std::to_string(ji) + " length is not 1 or 2 pages";
            return false;
        }
        if (job.offset > std::numeric_limits<uint64_t>::max() - job.length) {
            err = "validate_plan: job " + std::to_string(ji) + " offset+length overflows";
            return false;
        }
        if (have_prev && job.offset <= prev_offset) {
            err = "validate_plan: job offsets are not strictly ascending";
            return false;
        }
        have_prev = true;
        prev_offset = job.offset;
        if (job.first_use != use_cursor) {
            err = "validate_plan: uses are not contiguous at job " + std::to_string(ji);
            return false;
        }
        if (job.use_count == 0 || job.use_count > plan.uses.size() - job.first_use) {
            err = "validate_plan: bad use range at job " + std::to_string(ji);
            return false;
        }
        for (uint32_t u = 0; u < job.use_count; ++u) {
            const RowUse& use = plan.uses[job.first_use + u];
            if (use.in_page >= kPageBytes) {
                err = "validate_plan: in_page out of range at job " + std::to_string(ji);
                return false;
            }
            if (static_cast<uint64_t>(use.in_page) + plan.row_bytes > job.length) {
                err = "validate_plan: row use exceeds job length at job " + std::to_string(ji);
                return false;
            }
            if (use.input_index >= plan.requests) {
                err = "validate_plan: input_index out of range at job " + std::to_string(ji);
                return false;
            }
            if (seen[use.input_index] != 0) {
                err = "validate_plan: input row appears more than once";
                return false;
            }
            seen[use.input_index] = 1;
        }
        use_cursor += job.use_count;
        total_bytes += job.length;
        if (job.length > kPageBytes) ++cross_page;
    }
    if (use_cursor != plan.uses.size()) {
        err = "validate_plan: trailing uses not attached to a job";
        return false;
    }
    if (plan.jobs.empty() && plan.requests != 0) {
        err = "validate_plan: requests without jobs";
        return false;
    }
    if (total_bytes != plan.total_bytes) {
        err = "validate_plan: total_bytes mismatch";
        return false;
    }
    if (cross_page != plan.cross_page_jobs) {
        err = "validate_plan: cross_page_jobs mismatch";
        return false;
    }
    if (plan.dedup_rows != plan.requests - plan.jobs.size()) {
        err = "validate_plan: dedup_rows mismatch";
        return false;
    }
    return true;
}

bool validate_direct_request(const PagePlan& plan, size_t out_size, std::string& err) {
    err.clear();
    if (plan.row_bytes == 0 || plan.row_bytes > kMaxRowBytes) {
        err = "direct request: row_bytes must be 1..4096";
        return false;
    }
    for (size_t ji = 0; ji < plan.jobs.size(); ++ji) {
        const ReadJob& job = plan.jobs[ji];
        if ((job.offset % kPageBytes) != 0) {
            err = "direct request: job " + std::to_string(ji) + " offset is not 4 KiB aligned";
            return false;
        }
        if (job.length != kPageBytes && job.length != 2ull * kPageBytes) {
            err = "direct request: job " + std::to_string(ji) + " length is not 1 or 2 pages";
            return false;
        }
        if (job.offset > std::numeric_limits<uint64_t>::max() - job.length) {
            err = "direct request: job " + std::to_string(ji) + " offset+length overflows";
            return false;
        }
        if (job.first_use > plan.uses.size() || job.use_count > plan.uses.size() - job.first_use) {
            err = "direct request: job " + std::to_string(ji) + " use range is invalid";
            return false;
        }
        for (uint32_t u = 0; u < job.use_count; ++u) {
            const RowUse& use = plan.uses[job.first_use + u];
            if (use.in_page >= kPageBytes ||
                static_cast<uint64_t>(use.in_page) + plan.row_bytes > job.length) {
                err = "direct request: row use exceeds job " + std::to_string(ji) + " bytes";
                return false;
            }
            const uint64_t out_end =
                static_cast<uint64_t>(use.input_index) * plan.row_bytes + plan.row_bytes;
            if (out_end > static_cast<uint64_t>(out_size)) {
                err = "direct request: output buffer too small for input row " + std::to_string(use.input_index);
                return false;
            }
        }
    }
    return true;
}

uint32_t job_required_bytes(const PagePlan& plan, const ReadJob& job) {
    uint32_t need = 0;
    const size_t end = static_cast<size_t>(job.first_use) + job.use_count;
    for (size_t i = job.first_use; i < end; ++i) {
        const uint32_t n = plan.uses[i].in_page + plan.row_bytes;
        if (n > need) need = n;
    }
    return need;
}

void assemble_job(const PagePlan& plan, const ReadJob& job, const uint8_t* page_bytes, uint8_t* out) {
    const size_t end = static_cast<size_t>(job.first_use) + job.use_count;
    for (size_t i = job.first_use; i < end; ++i) {
        const RowUse& use = plan.uses[i];
        std::memcpy(out + static_cast<size_t>(use.input_index) * plan.row_bytes, page_bytes + use.in_page,
                    plan.row_bytes);
    }
}

uint64_t expected_transfer_bytes(const PagePlan& plan, uint64_t file_size) {
    uint64_t total = 0;
    for (const ReadJob& job : plan.jobs) {
        if (job.offset >= file_size) continue;
        const uint64_t available = file_size - job.offset;
        total += available < job.length ? available : job.length;
    }
    return total;
}

void record_latency(std::vector<float>& samples, size_t& next_pos, double us) {
    const float value = static_cast<float>(us);
    if (samples.size() < kLatencyRing) {
        samples.push_back(value);
        next_pos = samples.size() % kLatencyRing;
    } else {
        samples[next_pos % kLatencyRing] = value;
        next_pos = (next_pos + 1) % kLatencyRing;
    }
}

LatencySummary summarize_latencies(const std::vector<float>& samples) {
    LatencySummary out;
    if (samples.empty()) return out;
    std::vector<float> sorted(samples.begin(), samples.end());
    std::sort(sorted.begin(), sorted.end());
    auto pick = [&](double q) -> double {
        const double pos = q * static_cast<double>(sorted.size() - 1) + 0.5;
        size_t k = pos <= 0.0 ? 0 : static_cast<size_t>(pos);
        if (k >= sorted.size()) k = sorted.size() - 1;
        return static_cast<double>(sorted[k]);
    };
    out.p50_us = pick(0.50);
    out.p95_us = pick(0.95);
    out.p99_us = pick(0.99);
    return out;
}

uint64_t fnv1a64(const uint8_t* data, size_t size) {
    uint64_t hash = 14695981039346656037ull;
    for (size_t i = 0; i < size; ++i) {
        hash ^= static_cast<uint64_t>(data[i]);
        hash *= 1099511628211ull;
    }
    return hash;
}

OffsetSplit split_offset(uint64_t offset) {
    OffsetSplit split;
    split.low = static_cast<uint32_t>(offset & 0xFFFFFFFFull);
    split.high = static_cast<uint32_t>((offset >> 32) & 0xFFFFFFFFull);
    return split;
}

}  // namespace moe_turbo::ple::transfer
