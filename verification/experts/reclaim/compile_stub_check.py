"""Host C++17 MSVC-macro-stress and header hygiene check for residency/reclaim."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
SLICE_DIR = ROOT / "inference/experts/residency/reclaim"
VERIFY_DIR = ROOT / "verification/experts/reclaim"


def check_hygiene() -> None:
    headers = sorted(SLICE_DIR.rglob("*.hpp"))
    assert headers, f"No headers found under {SLICE_DIR}"
    forbidden = ("cuda_runtime.h", "cuda.h", "windows.h", "Windows.h", "hip_runtime.h")
    for path in headers:
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {path}"
        text = raw.decode("utf-8")
        for inc in forbidden:
            assert inc not in text, f"Forbidden platform header {inc} in {path}"
        assert "std::min(" not in text and "std::max(" not in text, (
            f"Bare std::min/std::max (NOMINMAX unsafe) found in {path}"
        )


def check_host_compile_with_windows_macros() -> None:
    stub = """
// Simulate hostile Windows <windows.h> macros without NOMINMAX.
#define min(a, b) (((a) < (b)) ? (a) : (b))
#define max(a, b) (((a) > (b)) ? (a) : (b))

#include "inference/experts/residency/reclaim/runtime.hpp"

int main() {
    auto cfg = moe_turbo::residency::reclaim::parse_config("workspace,trace=0");
    moe_turbo::residency::reclaim::ResidencyReclaimRuntime rt(cfg);
    return rt.active() ? 0 : 1;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = pathlib.Path(td) / "win_macro_stub.cpp"
        exe = pathlib.Path(td) / "win_macro_stub"
        src.write_text(stub, encoding="utf-8")
        cmd = [
            "clang++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{ROOT}",
            str(src),
            "-o",
            str(exe),
        ]
        res = subprocess.run(cmd, check=False, text=True, capture_output=True)
        assert res.returncode == 0, f"Macro-stress compile failed:\n{res.stderr}"
        run = subprocess.run([str(exe)], check=False, text=True, capture_output=True)
        assert run.returncode == 0, f"Macro-stress run failed: {run.stderr}"


def main() -> int:
    check_hygiene()
    check_host_compile_with_windows_macros()
    print("compile_stub_check: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
