#pragma once

#include "../domain/ports.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace moe_turbo::speculation {

/// Pure, stateless, O(kMaxWidth) verification window width selector.
///
/// Strictly lossless: only selects how many proposed drafts k in [0, avail] (verify window
/// width t = 1 + k in [1, 1 + avail]) are handed to the main model for verification.
/// Maximizes expected single-request effective tokens/ms:
///     R(k) = (1 + sum_{j=1..k} prod_{i=0..j-1} p_hat_i) / (ask_ms + V(1 + k) + cap_pen(1 + k))
/// over configured widths/buckets with safe fallback when available drafts are narrower than
/// the smallest configured bucket.
class WindowSelector final : public IWindowPolicy {
public:
    WindowDecision select(const PolicyConfig& cfg,
                          const float* probs,
                          int avail,
                          bool prefetched,
                          const IVerifyCostModel& cost,
                          const IAcceptanceCalibrator& calibrator,
                          const IGraphCaptureTracker& graph) const noexcept override {
        WindowDecision out{};
        if (!probs || avail <= 0) {
            const double v1 = (std::max)(1e-6, cost.predict_verify_ms(1));
            out.drafts = 0;
            out.width = 1;
            out.expected_tokens = 1.0;
            out.expected_ms = v1;
            out.expected_rate = 1.0 / v1;
            return out;
        }

        const int max_width = std::clamp(cfg.max_width, 1, kMaxWidth);
        const int max_k = std::clamp(avail, 0, (std::min)(kMaxDrafts, max_width - 1));
        const int max_t = 1 + max_k;

        std::array<double, kMaxWidth + 1> verify_ms{};
        cost.predict_verify_curve(max_t, verify_ms);
        const double v1 = (std::max)(1e-6, verify_ms[1]);
        const double ask_ms = (std::max)(0.0, cost.ask_overhead_ms(prefetched));

        std::array<double, kMaxWidth + 1> exp_tokens{};
        exp_tokens[1] = 1.0;
        double joint = 1.0;
        for (int k = 1; k <= max_k; ++k) {
            const double pk = calibrator.calibrated_prob(k - 1, probs[k - 1]);
            joint *= pk;
            exp_tokens[static_cast<std::size_t>(1 + k)] = exp_tokens[static_cast<std::size_t>(k)] + joint;
        }

        auto evaluate = [&](bool enforce_buckets) noexcept -> WindowDecision {
            WindowDecision best{};
            bool found = false;
            for (int k = 0; k <= max_k; ++k) {
                const int t = 1 + k;
                if (t == 1) {
                    if (!cfg.allow_fallback_t1) continue;
                    if (enforce_buckets && !cfg.allows_width(1)) continue;
                } else {
                    if (enforce_buckets) {
                        if (t < cfg.min_width || !cfg.allows_width(t)) continue;
                    }
                }
                const double pen = graph.amortized_penalty_ms(t, v1);
                const double denom = (std::max)(1e-6, ask_ms + verify_ms[static_cast<std::size_t>(t)] + pen);
                const double etok = exp_tokens[static_cast<std::size_t>(t)];
                const double rate = etok / denom;
                if (!found || rate > best.expected_rate) {
                    found = true;
                    best.drafts = k;
                    best.width = t;
                    best.expected_tokens = etok;
                    best.expected_ms = denom;
                    best.expected_rate = rate;
                }
            }
            if (!found) {
                best.drafts = 0;
                best.width = 1;
                best.expected_tokens = 1.0;
                best.expected_ms = (std::max)(1e-6, ask_ms + v1);
                best.expected_rate = 1.0 / best.expected_ms;
            }
            return best;
        };

        // Check whether at least one candidate width satisfies the configured bucket/min_width mask.
        bool any_eligible = false;
        for (int k = 0; k <= max_k; ++k) {
            const int t = 1 + k;
            if (t == 1) {
                if (cfg.allow_fallback_t1 && cfg.allows_width(1)) {
                    any_eligible = true;
                    break;
                }
            } else if (t >= cfg.min_width && cfg.allows_width(t)) {
                any_eligible = true;
                break;
            }
        }

        out = evaluate(/*enforce_buckets=*/any_eligible);
        out.drafts = std::clamp(out.drafts, 0, avail);
        out.width = 1 + out.drafts;
        return out;
    }
};

}  // namespace moe_turbo::speculation
