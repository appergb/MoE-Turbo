"""Host-side static, C++, real-Qwen4-vocabulary, and patch re-entrancy verification suite."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PATCH_PATH = ROOT / "upstream/patches/draft-vocabulary.patch"
SLICE_DIR = ROOT / "inference/speculation/vocabulary"
CONTRACT_CPP = ROOT / "verification/speculation/vocabulary/contract.cpp"
UPSTREAM_POLY = ROOT / ".work/polystrata/engine/src/poly"
if not UPSTREAM_POLY.is_dir():
    UPSTREAM_POLY = ROOT / ".work/upstream/polystrata/engine/src/poly"
ENCODER_DIR = ROOT / ".runtime/model/encoder"

ALLOWED_PATCH_FILES = {
    "engine/src/poly/dflash2_poly.cu",
    "engine/src/poly/dflash2_poly.hpp",
    "engine/src/poly/draft_head_screen.cu",
    "engine/src/poly/draft_head_screen.hpp",
}


def _compile_and_run(tmp_path: Path, std: str) -> str:
    compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("No C++ compiler found on host")
    binary = tmp_path / f"vocab_contract_{std}"
    cmd = [
        compiler,
        f"-std={std}",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
        f"-I{ROOT}",
        str(CONTRACT_CPP),
        "-o",
        str(binary),
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Compile ({std}) failed:\n{res.stderr}"
    run = subprocess.run([str(binary)], cwd=ROOT, capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Contract ({std}) failed:\n{run.stdout}\n{run.stderr}"
    assert "ALL " in run.stdout and "CHECKS PASSED" in run.stdout
    return run.stdout


@pytest.mark.parametrize("std", ["c++17", "c++20"])
def test_cpp_contract_suite(tmp_path: Path, std: str) -> None:
    out = _compile_and_run(tmp_path, std)
    if (ENCODER_DIR / "tiktoken.model").is_file():
        assert "real Qwen4 tiktoken load:" in out
        assert "tail=[7751,7753)" in out


def test_patch_scope_safety_and_reentrancy(tmp_path: Path) -> None:
    assert PATCH_PATH.is_file(), "draft-vocabulary.patch must exist"
    text = PATCH_PATH.read_text(encoding="utf-8")
    touched = set(re.findall(r"^diff --git a/(\S+) b/\S+$", text, flags=re.MULTILINE))
    assert touched == ALLOWED_PATCH_FILES, f"Unexpected patch file scope: {touched}"

    added_lines = [
        line[1:]
        for line in text.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ]
    added_blob = "\n".join(added_lines)

    # Runtime safety invariants: no synchronous D2H copies introduced in runtime path,
    # no edits to sampler/verify/routing/GDN/mask token values, no device lambdas.
    assert "cudaMemcpyDeviceToHost" not in added_blob
    assert "cudaDeviceSynchronize" not in added_blob
    assert "verify_leviathan" not in added_blob
    assert "mask_token_id =" not in added_blob
    assert "draft_head_screen_topk_range" in added_blob
    assert "df2_vocab_mega_step_kernel" in added_blob
    assert "MOE_TURBO_DRAFT_VOCAB" in added_blob

    # Verify clean apply -> reverse-check (re-entrancy) -> reverse -> re-apply against pristine upstream files.
    if not UPSTREAM_POLY.is_dir():
        pytest.skip(".work/polystrata not present")

    stage = tmp_path / "stage"
    poly = stage / "engine/src/poly"
    poly.mkdir(parents=True)
    for rel in ALLOWED_PATCH_FILES:
        name = Path(rel).name
        shutil.copyfile(UPSTREAM_POLY / name, poly / name)

    def run_git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(stage), *args], capture_output=True, text=True, check=False
        )

    assert run_git("init", "--quiet").returncode == 0
    assert run_git("config", "core.autocrlf", "false").returncode == 0
    if run_git("apply", "--reverse", "--check", str(PATCH_PATH)).returncode == 0:
        assert run_git("apply", "--reverse", str(PATCH_PATH)).returncode == 0
    assert run_git("apply", "--whitespace=error", "--check", str(PATCH_PATH)).returncode == 0
    assert run_git("apply", "--whitespace=error", str(PATCH_PATH)).returncode == 0
    # Re-entrancy check used by upstream/prepare.py:
    assert run_git("apply", "--reverse", "--whitespace=error", "--check", str(PATCH_PATH)).returncode == 0
    assert run_git("apply", "--reverse", "--whitespace=error", str(PATCH_PATH)).returncode == 0
    assert run_git("apply", "--whitespace=error", "--check", str(PATCH_PATH)).returncode == 0

    # Also compile-check patched host headers (draft_head_screen.hpp & dflash2_poly.hpp) with slice headers!
    assert run_git("apply", "--whitespace=error", str(PATCH_PATH)).returncode == 0
    compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if compiler:
        # Mirror upstream/prepare.py header copy into stage/engine/src/poly/inference/speculation/vocabulary/
        for hdr in SLICE_DIR.rglob("*.hpp"):
            dest = poly / hdr.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(hdr, dest)
        shutil.copyfile(UPSTREAM_POLY / "poly_tree.hpp", poly / "poly_tree.hpp")

        probe = tmp_path / "header_compile_probe.cpp"
        probe.write_text(
            '#include "draft_head_screen.hpp"\n'
            '#include "dflash2_poly.hpp"\n'
            '#include "inference/speculation/vocabulary/runtime.hpp"\n'
            "int main() {\n"
            "  strata::poly::DraftScreenRange r{65536, 7751, 7753, 1};\n"
            "  moe_turbo::speculation::vocabulary::VocabularyRuntime rt;\n"
            "  return (sizeof(r) == 16 && !rt.active()) ? 0 : 1;\n"
            "}\n",
            encoding="utf-8",
        )
        out_bin = tmp_path / "header_probe"
        compile_res = subprocess.run(
            [
                compiler,
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                "-Werror",
                f"-I{poly}",
                str(probe),
                "-o",
                str(out_bin),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_res.returncode == 0, f"Patched header compile failed:\n{compile_res.stderr}"
        assert subprocess.run([str(out_bin)], check=False).returncode == 0


def test_nvcc_no_host_lambda_in_hd_functions() -> None:
    """Ensure no __host__ __device__ function in the slice contains a C++ lambda (NVCC without --extended-lambda)."""
    for hdr in SLICE_DIR.rglob("*.hpp"):
        text = hdr.read_text(encoding="utf-8")
        # Scan every MOE_TURBO_VOCAB_HD function body by brace depth.
        for match in re.finditer(r"MOE_TURBO_VOCAB_HD\b[^{;]*\{", text):
            depth = 1
            i = match.end()
            while i < len(text) and depth > 0:
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    depth -= 1
                i += 1
            body = text[match.end() : i]
            assert not re.search(r"\[[^\]]*\]\s*\(", body), (
                f"Lambda found inside __host__ __device__ function in {hdr}"
            )


def test_real_qwen4_multilingual_and_code_replay() -> None:
    """Replay real Qwen4 tokenized EN code, ZH docs, CJK/non-Latin scripts, and code-switching."""
    tiktoken = pytest.importorskip("tiktoken")
    from tiktoken.load import load_tiktoken_bpe

    tik_file = ENCODER_DIR / "tiktoken.model"
    cfg_file = ENCODER_DIR / "tokenizer_config.json"
    if not tik_file.is_file() or not cfg_file.is_file():
        pytest.skip("Qwen4 encoder assets not present")

    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    ranks = load_tiktoken_bpe(str(tik_file))
    id_to_bytes = {v: k for k, v in ranks.items()}
    known = {int(k): v["content"] for k, v in cfg["added_tokens_decoder"].items()}
    special = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(len(ranks), 248320)}
    enc = tiktoken.Encoding(
        name="qwen4",
        pat_str=cfg["pretokenize_regex"],
        mergeable_ranks=ranks,
        special_tokens=special,
        explicit_n_vocab=248320,
    )

    # Classify identically to C++ unicode_classifier + band_planner.
    narrow_rows = 65536
    ctrl_lo, ctrl_hi = 7751 * 32, 7753 * 32

    def classify(tid: int) -> str:
        if tid in known:
            return "CONTROL"
        raw = id_to_bytes.get(tid)
        if not raw:
            return "UNKNOWN"
        if all(b < 128 for b in raw):
            return "NARROW_ASCII" if tid < narrow_rows else "WIDE_ASCII"
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            return "PARTIAL_UTF8"
        return "NON_ASCII"

    def replay(ids: list[int], block_step: int = 4) -> tuple[float, float]:
        band = "WIDE"
        cooldown = 0
        confirm = 0
        wide_ascii = 0
        confirmed_once = False
        narrow_r = 0
        wide_r = 0
        oov_misses = 0
        checked = 0
        idx = 0
        while idx < len(ids):
            c = classify(ids[idx])
            if c in ("NON_ASCII", "PARTIAL_UTF8", "UNKNOWN"):
                band, cooldown, confirm, wide_ascii = "WIDE", 64, 0, 0
            elif c == "WIDE_ASCII":
                wide_ascii += 1
                if wide_ascii >= 3:
                    band, cooldown, confirm, wide_ascii = "WIDE", 64, 0, 0
            elif c == "NARROW_ASCII":
                wide_ascii = 0
                if band == "WIDE":
                    if cooldown > 0:
                        cooldown -= 1
                    else:
                        confirm += 1
                        if confirm >= 2:
                            band = "NARROW"
                            confirmed_once = True
            else:
                wide_ascii = 0
                if not confirmed_once:
                    band = "WIDE"

            if band == "NARROW":
                narrow_r += 1
            else:
                wide_r += 1

            step = 0
            for j in range(1, block_step + 1):
                if idx + j >= len(ids):
                    break
                nxt = ids[idx + j]
                checked += 1
                step = j
                if band == "NARROW" and not (nxt < narrow_rows or ctrl_lo <= nxt < ctrl_hi):
                    oov_misses += 1
                    break
            idx += max(1, step)
        return narrow_r / max(1, narrow_r + wide_r), oov_misses / max(1, checked)

    en_code = (ENCODER_DIR / "encoding_qwen4.py").read_text(encoding="utf-8")
    en_narrow, en_oov = replay(enc.encode_ordinary(en_code))
    assert en_narrow >= 0.85, f"Expected >=85% narrow on Python code, got {en_narrow:.2%}"
    assert en_oov <= 0.02, f"Expected <=2% OOV on Python code, got {en_oov:.2%}"

    zh_doc = (ROOT / "docs/architecture/INFERENCE.md").read_text(encoding="utf-8")
    zh_narrow, zh_oov = replay(enc.encode_ordinary(zh_doc))
    assert zh_narrow <= 0.01, f"Expected <=1% narrow on ZH doc, got {zh_narrow:.2%}"
    assert zh_oov <= 0.001, f"Expected <=0.1% OOV on ZH doc, got {zh_oov:.3%}"

    for label, text in [
        ("Japanese", "東京は日本の首都であり、政治・経済・文化の中心地です。" * 20),
        ("Korean", "서울은 대한민국의 수도이며 가장 큰 도시입니다." * 20),
        ("Russian", "Москва является столицей Российской Федерации." * 20),
        ("Arabic", "القاهرة هي عاصمة جمهورية مصر العربية." * 20),
        ("CJK Ext-B", "𠀀𠀁𠀂𠀃𠀄𠀅测试罕见汉字扩展区字符。" * 20),
    ]:
        n_frac, oov_frac = replay(enc.encode_ordinary(text))
        assert n_frac == 0.0, f"{label} should remain 100% wide, got narrow={n_frac:.2%}"
        assert oov_frac == 0.0, f"{label} should have 0 OOV misses, got {oov_frac:.2%}"

    mixed = (
        ("def compute(x):\n    return x * 2 + 1\n" * 40)
        + ("请详细介绍量子计算的基本原理和纠错码机制。" * 20)
        + ("for idx in range(64):\n    total += idx\n" * 50)
    )
    mix_narrow, mix_oov = replay(enc.encode_ordinary(mixed))
    assert 0.55 <= mix_narrow <= 0.85, f"Expected dynamic transition on EN->ZH->EN, got {mix_narrow:.2%}"
    assert mix_oov <= 0.005, f"Expected <=0.5% OOV on EN->ZH->EN, got {mix_oov:.3%}"
