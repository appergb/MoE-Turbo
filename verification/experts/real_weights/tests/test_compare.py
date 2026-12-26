"""Offline tests for multi-process comparison, bitwise parity checks, and native e2e."""

from __future__ import annotations

import json
import os
import struct
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from verification.experts.real_weights.adapters import SubprocessBenchRunner
from verification.experts.real_weights.cli import run_cli
from verification.experts.real_weights.compare import (
    VALID_PRESETS,
    JsonlParseError,
    build_preset_arms,
    load_arms_from_json,
    parse_jsonl_output,
    verify_and_compare,
)
from verification.experts.real_weights.domain.models import BenchProcessResult, CompareArm

REPO_ROOT = Path(__file__).resolve().parents[4]


def _make_jsonl(
    *,
    sha_map: dict[tuple[str, str], str],
    us_scale: float = 1.0,
    is_model_tps: bool = False,
) -> str:
    lines = [
        json.dumps(
            {
                "record": "session_meta",
                "schema_version": 1,
                "is_model_tps_estimate": is_model_tps,
                "runtime": {"threads": 4, "isa": "neon", "arith": "neon"},
                "page_warm": {"unique_experts": 4, "unique_bytes": 1000000, "elapsed_ms": 1.2},
            }
        )
    ]
    for (cid, regime), sha in sorted(sha_map.items()):
        med = 1000.0 * us_scale if regime == "page_warmed_pool" else 400.0 * us_scale
        lines.append(
            json.dumps(
                {
                    "record": "case_result",
                    "case_id": cid,
                    "source_name": "routed-code-01.mthot.gz",
                    "round_index": 1,
                    "profile": "heavy_jobs",
                    "layer": 0,
                    "rows": 4,
                    "cache_regime": regime,
                    "quant": {
                        "gate": "Q4_K",
                        "up": "Q4_K",
                        "down": "Q6_K",
                        "gate_id": 12,
                        "up_id": 12,
                        "down_id": 14,
                        "fused_gate_up": False,
                    },
                    "shape": {"n_embd": 2048, "n_ff": 512, "rows": 4},
                    "jobs": 12,
                    "unique": 6,
                    "max_multiplicity": 3,
                    "reuse_factor": 2.0,
                    "wave_eligible": True,
                    "logical_bytes": {
                        "gate_per_expert": 589824,
                        "up_per_expert": 589824,
                        "down_per_expert": 860160,
                        "expert_bytes": 2039808,
                        "unique_weight_bytes": 6 * 2039808,
                        "job_weight_bytes": 12 * 2039808,
                    },
                    "timing_us": {
                        "iters": 10,
                        "min_us": med * 0.9,
                        "median_us": med,
                        "mean_us": med * 1.02,
                        "p95_us": med * 1.1,
                        "max_us": med * 1.2,
                    },
                    "derived_metrics": {
                        "unique_gb_per_s": (6 * 2039808) / (med * 1e3),
                        "us_per_unique_expert": med / 6.0,
                        "us_per_job": med / 12.0,
                        "is_model_tps_estimate": False,
                    },
                    "output_check": {
                        "sha256": sha,
                        "output_bytes": 4 * 2048 * 4,
                        "all_finite": True,
                        "nonzero": True,
                        "iters_bitwise_identical": True,
                    },
                }
            )
        )
    lines.append(
        json.dumps(
            {
                "record": "session_summary",
                "is_model_tps_estimate": False,
                "total_case_records": len(sha_map),
                "total_unique_weight_bytes_warmed": 6 * 2039808,
                "all_outputs_bitwise_consistent": True,
                "by_regime_rows": [],
            }
        )
    )
    return "\n".join(lines) + "\n"


class _FakeBenchRunner:
    def __init__(self, payloads: dict[str, tuple[int, str, str]]) -> None:
        self._payloads = payloads
        self.invocations: list[CompareArm] = []

    def run_arm(
        self,
        arm: CompareArm,
        *,
        bench_bin: Path,
        model_path: Path,
        manifest_path: Path,
        extra_args: Sequence[str],
        jsonl_out: Path | None = None,
        timeout_seconds: float | None = None,
    ) -> BenchProcessResult:
        self.invocations.append(arm)
        code, stdout, stderr = self._payloads[arm.arm_id]
        if jsonl_out is not None:
            jsonl_out.parent.mkdir(parents=True, exist_ok=True)
            jsonl_out.write_text(stdout, encoding="utf-8")
        return BenchProcessResult(
            arm_id=arm.arm_id,
            command=(str(bench_bin),),
            exit_code=code,
            stdout_text=stdout,
            stderr_text=stderr,
            wall_seconds=0.12,
        )


def test_presets_and_custom_matrix_json(tmp_path: Path) -> None:
    for preset in VALID_PRESETS:
        arms = build_preset_arms(preset, base_threads=12, pin_workers="auto")
        assert len(arms) >= 4
        assert len({a.arm_id for a in arms}) == len(arms)

    custom_path = tmp_path / "matrix.json"
    custom_path.write_text(
        json.dumps(
            {
                "arms": [
                    {"arm_id": "a0", "label": "base", "threads": 4},
                    {
                        "arm_id": "a1",
                        "label": "wave",
                        "threads": 4,
                        "warm_next": True,
                        "env": {"MOE_TURBO_COLD_WAVE": "1"},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = load_arms_from_json(custom_path)
    assert [a.arm_id for a in loaded] == ["a0", "a1"]
    assert loaded[1].warm_next is True
    assert loaded[1].env == {"MOE_TURBO_COLD_WAVE": "1"}


def test_jsonl_parser_and_bitwise_parity_gate(tmp_path: Path) -> None:
    good_sha = "a" * 64
    bad_sha = "a" * 63 + "b"
    base_map = {
        ("c1", "page_warmed_pool"): good_sha,
        ("c1", "short_cache"): good_sha,
    }
    bad_map = {
        ("c1", "page_warmed_pool"): bad_sha,
        ("c1", "short_cache"): good_sha,
    }

    arm_ref = CompareArm(arm_id="ref", label="ref", threads=4)
    arm_fast = CompareArm(arm_id="fast", label="fast", threads=8, env={"MOE_TURBO_COLD_WAVE": "1"})
    arm_broken = CompareArm(arm_id="broken", label="broken", threads=8)

    # Parser rejects claiming model tok/s.
    with pytest.raises(JsonlParseError, match="is_model_tps_estimate"):
        parse_jsonl_output(
            arm_ref, _make_jsonl(sha_map=base_map, is_model_tps=True), wall_seconds=0.1
        )

    # Exact parity passes and computes speedup cleanly.
    r0 = parse_jsonl_output(arm_ref, _make_jsonl(sha_map=base_map, us_scale=1.0), wall_seconds=0.2)
    r1 = parse_jsonl_output(arm_fast, _make_jsonl(sha_map=base_map, us_scale=0.5), wall_seconds=0.1)
    rep_ok = verify_and_compare([r0, r1])
    assert rep_ok.all_arms_bitwise_equal is True
    assert rep_ok.parity_mismatches == ()
    assert rep_ok.to_dict()["is_model_tps_estimate"] is False
    pool_row = next(g for g in rep_ok.by_regime_rows if g["cache_regime"] == "page_warmed_pool")
    fast_entry = next(a for a in pool_row["arms"] if a["arm_id"] == "fast")
    assert fast_entry["speedup_vs_ref"] == pytest.approx(2.0)

    # 1-bit SHA-256 mismatch is caught and causes CLI exit code 3.
    fake = _FakeBenchRunner(
        {
            "ref": (0, _make_jsonl(sha_map=base_map, us_scale=1.0), ""),
            "broken": (0, _make_jsonl(sha_map=bad_map, us_scale=0.8), ""),
        }
    )
    matrix_file = tmp_path / "m.json"
    matrix_file.write_text(json.dumps([arm_ref.to_dict(), arm_broken.to_dict()]), encoding="utf-8")
    report_out = tmp_path / "report.json"
    rc = run_cli(
        [
            "compare",
            "--bench-bin",
            str(tmp_path / "fake_bin"),
            "--model",
            str(tmp_path / "fake.gguf"),
            "--manifest",
            str(tmp_path / "fake_manifest.json"),
            "--matrix-json",
            str(matrix_file),
            "--json-out",
            str(report_out),
        ],
        bench_runner=fake,
    )
    assert rc == 3
    report_data = json.loads(report_out.read_text(encoding="utf-8"))
    assert report_data["all_arms_bitwise_equal"] is False
    assert report_data["parity_mismatch_count"] == 1
    assert report_data["parity_mismatches"][0]["arm_id"] == "broken"


def test_subprocess_runner_scrubs_inherited_engine_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A tiny python script stands in for real_weight_cpu_bench to verify env isolation.
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import json, os, sys\n"
        "env = {k: v for k, v in os.environ.items() if k.startswith(('MOE_TURBO_', 'STRATA_'))}\n"
        "print(json.dumps({'argv': sys.argv[1:], 'env': env}))\n",
        encoding="utf-8",
    )
    if sys.platform == "win32":
        wrapper = tmp_path / "probe.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{probe}" %*\r\n', encoding="utf-8")
    else:
        wrapper = tmp_path / "probe.sh"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{probe}" "$@"\n', encoding="utf-8")
        wrapper.chmod(0o755)

    monkeypatch.setenv("MOE_TURBO_COLD_WAVE", "1")
    monkeypatch.setenv("STRATA_FORCE_ISA", "avx")
    runner = SubprocessBenchRunner()
    arm = CompareArm(
        arm_id="clean_arm",
        label="clean",
        threads=4,
        pin_workers="none",
        env={"MOE_TURBO_Q4K_PER": "16"},
    )
    res = runner.run_arm(
        arm,
        bench_bin=wrapper,
        model_path=tmp_path / "m.gguf",
        manifest_path=tmp_path / "mf.json",
        extra_args=("--iters", "1"),
    )
    assert res.exit_code == 0
    seen = json.loads(res.stdout_text)
    assert seen["env"] == {"MOE_TURBO_Q4K_PER": "16"}
    assert "--threads" in seen["argv"]


def _write_tiny_gguf(path: Path, *, n_layers: int, n_exp: int, n_embd: int, n_ff: int) -> None:
    """Write a minimal valid single-shard GGUF v3 with Q4_K gate/up + Q6_K down."""
    buf = bytearray()

    def put_str(s: str) -> None:
        raw = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(raw)))
        buf.extend(raw)

    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, "qwen4exp"),
        ("qwen4exp.block_count", 4, n_layers),
        ("qwen4exp.expert_count", 4, n_exp),
        ("qwen4exp.embedding_length", 4, n_embd),
        ("qwen4exp.expert_feed_forward_length", 4, n_ff),
    ]
    tensors: list[tuple[str, tuple[int, int, int], int, int]] = []
    for l in range(n_layers):
        tensors.append((f"blk.{l}.ffn_gate_exps.weight", (n_embd, n_ff, n_exp), 12, 144))
        tensors.append((f"blk.{l}.ffn_up_exps.weight", (n_embd, n_ff, n_exp), 12, 144))
        tensors.append((f"blk.{l}.ffn_down_exps.weight", (n_ff, n_embd, n_exp), 14, 210))

    buf.extend(struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kvs)))
    for k, t, v in kvs:
        put_str(k)
        buf.extend(struct.pack("<I", t))
        if t == 8:
            put_str(str(v))
        else:
            buf.extend(struct.pack("<I", int(v)))

    offsets: list[int] = []
    sizes: list[int] = []
    cursor = 0
    for name, shape, qtype, bbytes in tensors:
        elems = shape[0] * shape[1] * shape[2]
        nbytes = (elems // 256) * bbytes
        put_str(name)
        buf.extend(struct.pack("<I", 3))
        for d in shape:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", qtype, cursor))
        offsets.append(cursor)
        sizes.append(nbytes)
        cursor = (cursor + nbytes + 31) // 32 * 32

    data_start = (len(buf) + 31) // 32 * 32
    buf.extend(b"\x00" * (data_start - len(buf)))

    for idx, (_, _, qtype, bbytes) in enumerate(tensors):
        pad = data_start + offsets[idx] - len(buf)
        if pad > 0:
            buf.extend(b"\x00" * pad)
        nblocks = sizes[idx] // bbytes
        block = bytearray([0x55 + (idx % 17)] * bbytes)
        scale_bytes = struct.pack("<H", 0x2600)
        if qtype == 14:
            block[208:210] = scale_bytes
        else:
            block[0:2] = scale_bytes
            block[2:4] = struct.pack("<H", 0x2200)
        buf.extend(bytes(block) * nblocks)

    path.write_bytes(bytes(buf))


def _find_local_bench_binary() -> Path | None:
    candidates = [
        Path(os.environ["REAL_WEIGHT_CPU_BENCH"])
        if "REAL_WEIGHT_CPU_BENCH" in os.environ
        else None,
        REPO_ROOT / ".work/replay-bench-dev/build/real_weight_cpu_bench",
        REPO_ROOT / "build/real_weight_cpu_bench",
        REPO_ROOT / "build/real_weight_cpu_bench.exe",
        REPO_ROOT / "build/Release/real_weight_cpu_bench.exe",
        REPO_ROOT / "build-rw/real_weight_cpu_bench.exe",
    ]
    for p in candidates:
        if p is not None and p.is_file():
            return p
    return None


def test_real_native_independent_subprocesses_bitwise_parity(tmp_path: Path) -> None:
    bench_bin = _find_local_bench_binary()
    if bench_bin is None:
        pytest.skip("real_weight_cpu_bench binary not built locally")

    model_path = tmp_path / "synth_qwen4.gguf"
    _write_tiny_gguf(model_path, n_layers=2, n_exp=4, n_embd=512, n_ff=256)

    manifest_path = tmp_path / "manifest.json"
    manifest_payload = {
        "schema_version": 1,
        "kind": "cpu_cold_expert_real_weight_manifest",
        "model_contract": {
            "num_layers": 2,
            "experts_per_layer": 4,
            "n_embd": 512,
            "n_ff": 256,
            "top_k": 4,
        },
        "cases": [
            {
                "case_id": "l0_r1",
                "source_name": "synth.mthot.gz",
                "round_index": 0,
                "layer": 0,
                "rows": 1,
                "profile": "decode",
                "activation_seed": 202604351,
                "unique_experts": 2,
                "total_jobs": 2,
                "max_multiplicity": 1,
                "experts": [
                    {"idx": 0, "expert": 0, "multiplicity": 1},
                    {"idx": 2, "expert": 2, "multiplicity": 1},
                ],
                "jobs": [
                    {"row": 0, "idx": 0, "expert": 0},
                    {"row": 0, "idx": 2, "expert": 2},
                ],
            },
            {
                "case_id": "l1_r4",
                "source_name": "synth.mthot.gz",
                "round_index": 1,
                "layer": 1,
                "rows": 4,
                "profile": "reuse",
                "activation_seed": 202604352,
                "unique_experts": 3,
                "total_jobs": 7,
                "max_multiplicity": 4,
                "experts": [
                    {"idx": 4, "expert": 0, "multiplicity": 4},
                    {"idx": 5, "expert": 1, "multiplicity": 2},
                    {"idx": 7, "expert": 3, "multiplicity": 1},
                ],
                "jobs": [
                    {"row": 0, "idx": 4, "expert": 0},
                    {"row": 0, "idx": 5, "expert": 1},
                    {"row": 1, "idx": 4, "expert": 0},
                    {"row": 1, "idx": 5, "expert": 1},
                    {"row": 2, "idx": 4, "expert": 0},
                    {"row": 2, "idx": 7, "expert": 3},
                    {"row": 3, "idx": 4, "expert": 0},
                ],
            },
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    report_path = tmp_path / "compare_report.json"
    jsonl_dir = tmp_path / "jsonl"
    rc = run_cli(
        [
            "compare",
            "--bench-bin",
            str(bench_bin),
            "--model",
            str(model_path),
            "--manifest",
            str(manifest_path),
            "--preset",
            "offline_smoke",
            "--iters",
            "3",
            "--warmup",
            "1",
            "--llc-flush-mib",
            "2",
            "--max-pool-mib",
            "64",
            "--jsonl-dir",
            str(jsonl_dir),
            "--json-out",
            str(report_path),
            "--extra-arg=--contract-layers",
            "--extra-arg=2",
            "--extra-arg=--contract-experts",
            "--extra-arg=4",
            "--extra-arg=--contract-embd",
            "--extra-arg=512",
            "--extra-arg=--contract-ff",
            "--extra-arg=256",
        ]
    )
    assert rc == 0
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["all_arms_bitwise_equal"] is True
    assert rep["is_model_tps_estimate"] is False
    assert len(rep["arms"]) == 4
    assert (jsonl_dir / "t1_ref.jsonl").is_file()
    assert (jsonl_dir / "t4_wave.jsonl").is_file()
    assert (jsonl_dir / "t4_team.jsonl").is_file()
    regimes = {g["cache_regime"] for g in rep["by_regime_rows"]}
    assert regimes == {"page_warmed_pool", "short_cache"}
