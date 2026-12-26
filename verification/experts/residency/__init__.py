"""Offline expert residency trace analysis slice (``python -m verification.experts.residency``)."""

from .domain import (
    CorruptTraceError,
    ObservedReport,
    PolicyConfig,
    PredictConfig,
    PredictReport,
    ReplayConfig,
    ReplayReport,
    ReportWriter,
    SweepReport,
    TraceData,
    TraceReader,
)
from .observe import analyze_observed_file, analyze_trace_observed
from .predict import evaluate_prediction, evaluate_prediction_file
from .replay import run_replay, run_replay_file, run_sweep, run_sweep_file

__all__ = [
    "CorruptTraceError",
    "ObservedReport",
    "PolicyConfig",
    "PredictConfig",
    "PredictReport",
    "ReplayConfig",
    "ReplayReport",
    "ReportWriter",
    "SweepReport",
    "TraceData",
    "TraceReader",
    "analyze_observed_file",
    "analyze_trace_observed",
    "evaluate_prediction",
    "evaluate_prediction_file",
    "run_replay",
    "run_replay_file",
    "run_sweep",
    "run_sweep_file",
]
