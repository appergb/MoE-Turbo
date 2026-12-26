"""Long-trace performance tests for parsing, observe, replay, and prediction."""

from __future__ import annotations

import time
from pathlib import Path

from verification.experts.residency.adapters import MthotLogReader
from verification.experts.residency.domain.models import (
    PolicyConfig,
    PredictConfig,
    ReplayConfig,
)
from verification.experts.residency.observe import analyze_trace_observed
from verification.experts.residency.predict import evaluate_prediction
from verification.experts.residency.replay import run_replay

from .fixtures import make_synthetic_workload_rounds, write_mthot_log


def test_long_trace_5000_rounds_performance(tmp_path: Path):
    # 5,000 rounds x 40 layers x 8 experts = 1.6M entries (~13 MB MTHOT log)
    rounds = make_synthetic_workload_rounds(
        5000,
        seed=123,
        num_layers=40,
        experts_per_layer=256,
        top_k=8,
        rows_per_round=1,
        hot_set_size=24,
        shift_at=2500,
    )
    log_path = write_mthot_log(tmp_path / "long_5000.log", rounds)

    t0 = time.perf_counter()
    trace = MthotLogReader().read(log_path)
    t_parse = time.perf_counter() - t0
    assert trace.num_rounds == 5000
    assert trace.metadata.total_entries == 5000 * 40 * 8

    t0 = time.perf_counter()
    obs = analyze_trace_observed(trace, warmup=200)
    t_obs = time.perf_counter() - t0
    assert obs.evaluated_rounds == 4800

    t0 = time.perf_counter()
    rep_global = run_replay(
        trace,
        ReplayConfig(
            scope="global",
            total_budget=1408,
            policy=PolicyConfig(half_life=128, duplicate_discount=0, trades_per_round=64),
            warmup=200,
        ),
    )
    t_rep_global = time.perf_counter() - t0
    assert rep_global.evaluated_rounds == 4800

    t0 = time.perf_counter()
    rep_layer = run_replay(
        trace,
        ReplayConfig(
            scope="per-layer",
            total_budget=1400,
            policy=PolicyConfig(half_life=128, duplicate_discount=0, trades_per_round=64),
            warmup=200,
        ),
    )
    t_rep_layer = time.perf_counter() - t0
    assert rep_layer.evaluated_rounds == 4800

    t0 = time.perf_counter()
    pred = evaluate_prediction(
        trace,
        PredictConfig(
            scope="per-layer",
            total_budget=320,
            predictors=("recency-ewma", "last-round", "markov"),
            warmup=200,
        ),
    )
    t_pred = time.perf_counter() - t0
    assert pred.evaluated_rounds == 4800

    # Generous CI-safe upper bounds confirming O(entries + trades log N) scalability
    assert t_parse < 10.0, f"parse took {t_parse:.2f}s"
    assert t_obs < 10.0, f"observe took {t_obs:.2f}s"
    assert t_rep_global < 10.0, f"global replay took {t_rep_global:.2f}s"
    assert t_rep_layer < 10.0, f"per-layer replay took {t_rep_layer:.2f}s"
    assert t_pred < 15.0, f"predict took {t_pred:.2f}s"
