"""Tests for raw binary store guards, poly_logits_dump command builder, capture, and FrozenReference."""

from __future__ import annotations

import array
import importlib
import json
import sys
import types
from pathlib import Path
from typing import Self

import pytest

from verification.reference.continuations.adapters.backends import (
    POLY_REFERENCE_ENV,
    LlamaSequentialBackend,
    PolyLogitsDumpBackend,
    TransformersCpuBackend,
    build_poly_logits_dump_command,
)
from verification.reference.continuations.adapters.raw_store import (
    RawContinuationSource,
    inspect_and_hash_raw_f32,
)
from verification.reference.continuations.capture.service import CaptureService
from verification.reference.continuations.domain.models import ContinuationThresholds
from verification.reference.continuations.domain.verifier import run_continuation_comparison
from verification.reference.continuations.tests.fixtures import (
    deterministic_row,
    make_provenance,
    make_synthetic_suite,
    pack_f32_rows,
    sha256_label,
    write_raw_capture,
)
from verification.reference.logits import LogitThresholds
from verification.reference.streams import ComparisonSpec


def test_poly_logits_dump_command_prevents_legacy_single_row_and_sanitizes_env(
    tmp_path: Path,
) -> None:
    suite = make_synthetic_suite(vocab_size=16, positions_per_task=24)
    case = suite.cases[0]
    args, env = build_poly_logits_dump_command(
        exe=tmp_path / "poly_logits_dump.exe",
        model_path=tmp_path / "model.gguf",
        tokens_file=tmp_path / "case.ids",
        out_file=tmp_path / "out.tmp.f32",
        case=case,
        kv="q8_0",
        chunk_size=64,
        base_env={
            "PATH": "/usr/bin",
            "STRATA_POLY_CUDA_GDN_STATE_BF16": "1",
            "STRATA_ROUTE_TAIL_SKIP": "4",
            "MOE_TURBO_STATE_PROBE_DIR": "/tmp/probe",
        },
    )
    assert args[2:] == [
        "--tokens-file",
        str(tmp_path / "case.ids"),
        "--format",
        "raw",
        "--out",
        str(tmp_path / "out.tmp.f32"),
        "--vocab",
        str(case.vocab_size),
        "--max-context",
        "4096",
        "--chunk-size",
        "64",
        "--kv",
        "q8_0",
        "--eval-from",
        str(case.eval_from),
        "--eval-count",
        str(case.eval_count),
        "--tail-skip",
        "0",
        "--defer-rank",
        "off",
    ]
    assert "STRATA_ROUTE_TAIL_SKIP" not in env
    assert "MOE_TURBO_STATE_PROBE_DIR" not in env
    for key, val in POLY_REFERENCE_ENV.items():
        assert env[key] == val

    with pytest.raises(ValueError, match="extension"):
        build_poly_logits_dump_command(
            exe=tmp_path / "poly_logits_dump.exe",
            model_path=tmp_path / "model.gguf",
            tokens_file=tmp_path / "case.ids",
            out_file=tmp_path / "dir_without_ext",
            case=case,
            kv="q8_0",
        )


def test_poly_backend_capture_resume_and_rejects_single_row_legacy_dump(tmp_path: Path) -> None:
    suite = make_synthetic_suite(vocab_size=16, positions_per_task=24)
    prov = make_provenance(
        suite,
        variant="candidate",
        model_family="heretic",
        weights_group="weights",
        precision="ud-q4-k-xl",
        compute_dtype="quantized_gguf",
        kv_dtype="q8_0",
        backend="poly_logits_dump",
        capture_mode="poly_eval_all_logits_raw",
        runtime_flags={"chunk_size": 64, "tail_skip": 0, "defer_rank": "off", **POLY_REFERENCE_ENV},
        synthetic=True,
    )
    calls: list[list[str]] = []
    by_id = suite.by_id()

    def good_runner(args: list[str], *, env: dict[str, str], check: bool) -> None:
        assert check is True
        assert env["STRATA_POLY_CUDA_GDN_STATE_BF16"] == "0"
        calls.append(args)
        out_path = Path(args[args.index("--out") + 1])
        tokens_path = Path(args[args.index("--tokens-file") + 1])
        eval_from = int(args[args.index("--eval-from") + 1])
        eval_count = int(args[args.index("--eval-count") + 1])
        sid = tokens_path.stem
        case = by_id[sid]
        assert eval_from == case.eval_from
        assert eval_count == case.eval_count
        rows = [deterministic_row(case, step) for step in range(eval_count)]
        out_path.write_bytes(pack_f32_rows(rows))

    out_dir = tmp_path / "cand_capture"
    backend = PolyLogitsDumpBackend(
        exe=tmp_path / "poly_logits_dump.exe",
        model_path=tmp_path / "model.gguf",
        kv="q8_0",
        provenance=prov,
        chunk_size=64,
        runner=good_runner,
    )
    service = CaptureService(suite)

    # Capture 2 cases first, then resume the remaining 2 without rerunning the first 2.
    first_res = service.run(backend, out_dir, only=["code_case", "zh_case"])
    assert first_res["errors"] == 0
    assert len(calls) == 2
    assert list((out_dir / "logits").glob("*.tmp.f32")) == []

    # Without --resume or --overwrite, refuses to overwrite existing manifest.
    with pytest.raises(FileExistsError):
        service.run(backend, out_dir)

    resumed = service.run(backend, out_dir, resume=True)
    assert resumed["errors"] == 0
    assert len(calls) == 4  # Only the 2 missing cases ran.
    assert sorted(p.name for p in (out_dir / "logits").glob("*.f32")) == [
        "code_case.f32",
        "logic_case.f32",
        "tool_case.f32",
        "zh_case.f32",
    ]

    # Resume with different kv_dtype must be rejected.
    incompatible_prov = make_provenance(
        suite,
        variant="candidate",
        model_family="heretic",
        weights_group="weights",
        precision="ud-q4-k-xl",
        compute_dtype="quantized_gguf",
        kv_dtype="fp16",
        backend="poly_logits_dump",
        capture_mode="poly_eval_all_logits_raw",
        synthetic=True,
    )
    bad_resume_backend = PolyLogitsDumpBackend(
        exe=tmp_path / "poly_logits_dump.exe",
        model_path=tmp_path / "model.gguf",
        kv="fp16",
        provenance=incompatible_prov,
        runner=good_runner,
    )
    with pytest.raises(ValueError, match="Cannot resume capture: kv_dtype differs"):
        service.run(bad_resume_backend, out_dir, resume=True)

    # Simulate broken runner that mistakenly writes ONLY 1 row (legacy last-row bug).
    def one_row_bug_runner(args: list[str], *, env: dict[str, str], check: bool) -> None:
        del env, check
        out_path = Path(args[args.index("--out") + 1])
        out_path.write_bytes(pack_f32_rows([[0.1] * suite.vocab_size]))

    bug_dir = tmp_path / "bug_capture"
    bug_backend = PolyLogitsDumpBackend(
        exe=tmp_path / "poly_logits_dump.exe",
        model_path=tmp_path / "model.gguf",
        kv="q8_0",
        provenance=prov,
        runner=one_row_bug_runner,
    )
    with pytest.raises(ValueError, match="only 1 row"):
        service.run(bug_backend, bug_dir, only=["code_case"])
    assert not (bug_dir / "logits" / "code_case.f32").exists()
    manifest = json.loads((bug_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["samples"][0]["status"] == "error"


def test_raw_store_detects_tampering_wrong_bytes_nan_truncation_and_traversal(
    tmp_path: Path,
) -> None:
    suite = make_synthetic_suite(vocab_size=16, positions_per_task=24)
    prov_ref = make_provenance(suite, variant="ref")
    prov_cand = make_provenance(suite, variant="cand", precision="fp16", compute_dtype="float16")
    ref_dir = write_raw_capture(tmp_path / "ref", suite, prov_ref)
    spec = ComparisonSpec("precision_conversion", "ref", "cand")
    loose = ContinuationThresholds(
        logits=LogitThresholds(
            max_kl=10.0, max_mean_kl=10.0, min_top1_agreement=0.0, max_abs_logprob_diff=10.0
        )
    )

    # 1. Tamper 1 float in cand_dir without updating manifest raw_sha256.
    tampered_dir = write_raw_capture(tmp_path / "tampered", suite, prov_cand)
    f32_path = tampered_dir / "logits" / "code_case.f32"
    buf = bytearray(f32_path.read_bytes())
    buf[0] ^= 0x01
    f32_path.write_bytes(bytes(buf))
    report = run_continuation_comparison(
        {
            "ref": RawContinuationSource("ref", ref_dir),
            "cand": RawContinuationSource("cand", tampered_dir),
        },
        [spec],
        thresholds=loose,
        suite=suite,
    )
    assert report["verdict"] == "incomplete"
    assert report["exit_code"] == 2
    assert report["comparisons"][0]["verdict"] == "incomplete"
    assert "raw_sha256_mismatch" in report["issues"]["counts"]

    # 2. Replace 24-row file with 1-row file -> caught before pairing.
    one_row_dir = write_raw_capture(tmp_path / "one_row", suite, prov_cand)
    (one_row_dir / "logits" / "code_case.f32").write_bytes(pack_f32_rows([[0.0] * 16]))
    report_one = run_continuation_comparison(
        {
            "ref": RawContinuationSource("ref", ref_dir),
            "cand": RawContinuationSource("cand", one_row_dir),
        },
        [spec],
        thresholds=loose,
        suite=suite,
    )
    assert report_one["verdict"] == "incomplete"
    assert report_one["comparisons"][0]["coverage"]["invalid"] == 24
    assert any("only 1 row" in ex["message"] for ex in report_one["issues"]["examples"])

    # 3. Non-finite NaN inside raw file rejected by inspect_and_hash_raw_f32.
    nan_path = tmp_path / "nan.f32"
    nan_vals = [0.0] * 16
    nan_vals[3] = float("nan")
    nan_path.write_bytes(pack_f32_rows([nan_vals]))
    with pytest.raises(ValueError, match="non-finite"):
        inspect_and_hash_raw_f32(nan_path, expected_rows=1, vocab_size=16)

    # 4. Forbidden truncation metadata and path traversal in manifest rejected.
    trunc_dir = write_raw_capture(tmp_path / "trunc", suite, prov_cand)
    m_path = trunc_dir / "manifest.json"
    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    m_data["samples"][0]["top_k"] = 8
    m_path.write_text(json.dumps(m_data), encoding="utf-8")
    report_trunc = run_continuation_comparison(
        {
            "ref": RawContinuationSource("ref", ref_dir),
            "cand": RawContinuationSource("cand", trunc_dir),
        },
        [spec],
        thresholds=loose,
        suite=suite,
    )
    assert report_trunc["verdict"] == "incomplete"
    assert report_trunc["comparisons"][0]["coverage"]["invalid"] == 24

    trav_dir = write_raw_capture(tmp_path / "trav", suite, prov_cand)
    tm_path = trav_dir / "manifest.json"
    tm_data = json.loads(tm_path.read_text(encoding="utf-8"))
    tm_data["samples"][0]["logits_file"] = "../ref/logits/code_case.f32"
    tm_path.write_text(json.dumps(tm_data), encoding="utf-8")
    report_trav = run_continuation_comparison(
        {
            "ref": RawContinuationSource("ref", ref_dir),
            "cand": RawContinuationSource("cand", trav_dir),
        },
        [spec],
        thresholds=loose,
        suite=suite,
    )
    assert report_trav["verdict"] == "incomplete"
    assert any("escapes" in ex["message"] for ex in report_trav["issues"]["examples"])


def test_transformers_cpu_and_llama_backends_with_stubbed_engines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite = make_synthetic_suite(vocab_size=16, positions_per_task=24)
    case = suite.cases[0]

    # 1. Verify TransformersCpuBackend passes logits_to_keep=eval_count in a single call.
    seen_calls: list[tuple[list[int], int]] = []

    class FakeFrozenRef:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def run(self, ids: list[int], logits_to_keep: int = 1) -> bytes:
            seen_calls.append((list(ids), logits_to_keep))
            rows = [deterministic_row(case, step) for step in range(logits_to_keep)]
            return pack_f32_rows(rows)

    prov_tf = make_provenance(suite, variant="official_bf16", synthetic=True)
    tf_backend = TransformersCpuBackend(FakeFrozenRef, prov_tf)
    out_tf = tmp_path / "tf_out"
    res_tf = CaptureService(suite).run(tf_backend, out_tf, only=[case.sample_id])
    assert res_tf["errors"] == 0
    assert seen_calls == [(list(case.input_ids), case.eval_count)]

    # 2. Verify LlamaSequentialBackend feeds exact causal prefixes [0..pos] for all positions.
    llama_prefixes: list[list[int]] = []

    class FakeLlama:
        def continuation_logits(self, ids, first):
            for pos in range(first, len(ids)):
                llama_prefixes.append(list(ids[: pos + 1]))
                yield pack_f32_rows([deterministic_row(case, pos - first)])

        def close(self) -> None:
            return None

    prov_llama = make_provenance(
        suite,
        variant="llama-cuda",
        model_family="heretic",
        weights_group="weights",
        precision="ud-q4-k-xl",
        compute_dtype="quantized_gguf",
        kv_dtype="q8_0",
        backend="llama-cuda",
        capture_mode="cold_prefix_incremental_decode",
        synthetic=True,
    )
    llama_backend = LlamaSequentialBackend(FakeLlama, prov_llama)
    out_llama = tmp_path / "llama_out"
    res_llama = CaptureService(suite).run(llama_backend, out_llama, only=[case.sample_id])
    assert res_llama["errors"] == 0
    assert len(llama_prefixes) == case.eval_count
    assert llama_prefixes[0] == list(case.prompt_ids)
    assert llama_prefixes[-1] == list(case.input_ids)

    # 3. Verify FrozenReference.run(ids, logits_to_keep=...) in transformers_cpu.py directly via stub.
    _verify_transformers_cpu_run_contract(monkeypatch)


def _verify_transformers_cpu_run_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise verification.reference.transformers_cpu.FrozenReference.run without torch."""

    class _FakeArray:
        def __init__(self, rows: list[list[float]]) -> None:
            self._rows = rows

        def astype(self, _dtype: str, copy: bool = False) -> _FakeArray:
            del copy
            return self

        def tobytes(self) -> bytes:
            return pack_f32_rows(self._rows)

    class _FakeTensor:
        def __init__(self, data: list[list[list[float]]], *, finite: bool = True) -> None:
            self._data = data
            self._finite = finite
            self.shape = (len(data), len(data[0]), len(data[0][0]))

        def __getitem__(self, idx: int) -> _FakeTensor:
            assert idx == 0
            return _FakeTensor([self._data[0]], finite=self._finite)

        def to(self, _dtype: object) -> _FakeTensor:
            return self

        def contiguous(self) -> _FakeTensor:
            return self

        def numpy(self) -> _FakeArray:
            return _FakeArray(self._data[0])

        def all(self) -> bool:
            return self._finite

    fake_torch = types.ModuleType("torch")
    fake_torch.nn = types.SimpleNamespace(Module=object, Parameter=lambda v, requires_grad=False: v)
    fake_torch.long = "long"
    fake_torch.float32 = "float32"
    fake_torch.float16 = "float16"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.inference_mode = lambda: lambda fn: fn
    fake_torch.tensor = lambda data, dtype=None: data
    fake_torch.isfinite = lambda tensor: tensor

    fake_safetensors = types.ModuleType("safetensors")
    fake_safetensors.safe_open = lambda *a, **kw: None

    fake_cfg_mod = types.ModuleType("transformers.models.qwen4_moe.configuration_qwen4_moe")
    fake_cfg_mod.Qwen4MoeTextConfig = object
    fake_model_mod = types.ModuleType("transformers.models.qwen4_moe.modeling_qwen4_moe")
    fake_model_mod.Qwen4MoeForCausalLM = object
    fake_model_mod.Qwen4MoeTextRotaryEmbedding = object

    for name, mod in (
        ("torch", fake_torch),
        ("safetensors", fake_safetensors),
        ("transformers", types.ModuleType("transformers")),
        ("transformers.models", types.ModuleType("transformers.models")),
        ("transformers.models.qwen4_moe", types.ModuleType("transformers.models.qwen4_moe")),
        ("transformers.models.qwen4_moe.configuration_qwen4_moe", fake_cfg_mod),
        ("transformers.models.qwen4_moe.modeling_qwen4_moe", fake_model_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "verification.reference.transformers_cpu", raising=False)

    tcpu = importlib.import_module("verification.reference.transformers_cpu")
    recorded_keep: list[int] = []

    class _StubModel:
        config = types.SimpleNamespace(vocab_size=4)
        finite = True
        override_keep: int | None = None

        def __call__(self, *, input_ids, use_cache, logits_to_keep, return_dict):
            assert use_cache is False and return_dict is True
            recorded_keep.append(logits_to_keep)
            k = self.override_keep if self.override_keep is not None else logits_to_keep
            rows = [[float(r * 4 + c) for c in range(4)] for r in range(k)]
            return types.SimpleNamespace(logits=_FakeTensor([rows], finite=self.finite))

    ref = object.__new__(tcpu.FrozenReference)
    ref.model = _StubModel()

    # Backward-compatible default: run(ids) -> logits_to_keep=1 -> 4 * 4 bytes.
    b1 = ref.run([1, 2, 3])
    assert recorded_keep[-1] == 1
    assert len(b1) == 4 * 4

    # Multi-position tail: logits_to_keep=3 -> 3 * 4 * 4 bytes, exact row order.
    b3 = ref.run([1, 2, 3, 4], logits_to_keep=3)
    assert recorded_keep[-1] == 3
    assert len(b3) == 3 * 4 * 4
    arr = array.array("f")
    arr.frombytes(b3)
    if sys.byteorder != "little":
        arr.byteswap()
    assert list(arr) == [float(i) for i in range(12)]

    # Bounds and type validation.
    with pytest.raises(TypeError):
        ref.run([1, 2], logits_to_keep=True)
    with pytest.raises(ValueError):
        ref.run([1, 2], logits_to_keep=0)
    with pytest.raises(ValueError):
        ref.run([1, 2], logits_to_keep=3)

    # Shape mismatch and non-finite guards.
    ref.model.override_keep = 1
    with pytest.raises(ValueError, match="incomplete"):
        ref.run([1, 2, 3], logits_to_keep=2)
    ref.model.override_keep = None
    ref.model.finite = False
    with pytest.raises(ValueError, match="Non-finite"):
        ref.run([1, 2, 3], logits_to_keep=2)
    assert sha256_label("ok")


def test_fixed_placement_capture_requires_proof_of_loaded_experts(tmp_path: Path) -> None:
    import subprocess

    suite = make_synthetic_suite()
    case = suite.cases[0]
    flags = {"chunk_size": 64, "resident": 1024, "threads": 16, **POLY_REFERENCE_ENV}
    prov = make_provenance(
        suite,
        variant="candidate",
        model_family="heretic",
        weights_group="weights",
        precision="ud-q4-k-xl",
        compute_dtype="quantized_gguf",
        kv_dtype="fp16",
        backend="poly_logits_dump",
        capture_mode="poly_eval_all_logits_raw",
        runtime_flags=flags,
        synthetic=True,
    )
    report = b"loaded: 480 MiB VRAM free, 1024 of 10240 experts cached (all_cached=false)"

    def runner(args, *, env, check, stderr):
        assert stderr == subprocess.PIPE and check
        assert args[-5:] == ["--freeze-experts", "--gpu-experts", "1024", "--threads", "16"]
        assert env["STRATA_FREEZE_EXPERTS"] == "1"
        Path(args[args.index("--out") + 1]).write_bytes(
            pack_f32_rows([deterministic_row(case, step) for step in range(case.eval_count)])
        )
        return subprocess.CompletedProcess(args, 0, stderr=report)

    backend = PolyLogitsDumpBackend(
        exe=tmp_path / "dump.exe",
        model_path=tmp_path / "model.gguf",
        kv="fp16",
        provenance=prov,
        chunk_size=64,
        runner=runner,
    )
    dest = tmp_path / "sample.tmp.f32"
    backend.capture_case_to_raw(case, dest)
    assert dest.stat().st_size == case.eval_count * case.vocab_size * 4
    for log in (
        b"",
        report + b"\n" + report,
        report.replace(b"1024 ", b"768 "),
        b"loaded: unknown",
    ):
        report = log
        with pytest.raises(RuntimeError, match="resident"):
            backend.capture_case_to_raw(case, dest)


@pytest.mark.parametrize(
    ("resident", "threads"), [(10241, 1), (-1, 8), (False, 8), (0, 0), (128, None), (None, 8)]
)
def test_capture_rejects_partial_or_invalid_fixed_placement(tmp_path, resident, threads):
    with pytest.raises(ValueError):
        build_poly_logits_dump_command(
            exe=tmp_path / "dump.exe",
            model_path=tmp_path / "model",
            tokens_file=tmp_path / "ids",
            out_file=tmp_path / "out.f32",
            case=make_synthetic_suite().cases[0],
            kv="fp16",
            resident=resident,
            threads=threads,
        )
