"""Offline Clang CUDA front-end syntax check for the verify-q8 prefetch kernel.

Not an NVCC/MSVC build: stages a private copy, provides minimal fake CUDA
headers and checks host and sm_89 device front-end passes.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / ".work/verify-q8" / "stub"

COMPAT = r"""
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline
#define __launch_bounds__(...)
"""

CUDA_RUNTIME = r"""
#pragma once
#include <cstddef>
#include <cstdint>
typedef struct CUstream_st* cudaStream_t;
struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1) : x(a), y(b), z(c) {} };
typedef enum cudaError { cudaSuccess = 0, cudaErrorInvalidValue = 1 } cudaError_t;
cudaError_t cudaGetLastError();
const char* cudaGetErrorString(cudaError_t);
extern "C" int cudaConfigureCall(dim3, dim3, std::size_t = 0, cudaStream_t = nullptr);
template <class T> cudaError_t cudaMemcpyFromSymbol(void*, const T&, std::size_t, std::size_t = 0, int = 0);
struct __mt_dim { unsigned x, y, z; };
inline constexpr __mt_dim threadIdx{0, 0, 0};
inline constexpr __mt_dim blockIdx{0, 0, 0};
inline constexpr __mt_dim blockDim{512, 1, 1};
inline constexpr __mt_dim gridDim{1, 1, 1};
__device__ void __syncthreads();
__device__ int atomicAdd(int*, int);
__device__ int atomicExch(int*, int);
__device__ int __shfl_sync(unsigned, int, int);
__device__ void __threadfence_system();
__device__ unsigned long long atomicAdd(unsigned long long*, unsigned long long);
"""

DRIVER = r"""
#include <cstdint>
namespace strata::poly {
struct ExpertBell { volatile unsigned ack; volatile unsigned abort; };
__device__ __forceinline__ void bell_wait(const ExpertBell*, std::uint32_t) {}
}
#include "inference/speculation/projection/verify_q8_prefetch.cuh"

// Force both host launchers and the report function through codegen.
void verify_q8_stub_entry(const strata::poly::ExpertBell* bell, const std::uint32_t* seq, const float* hy,
                          float* acc, int n, const moe_turbo::speculation::projection::PrefetchDesc& d,
                          void* stream) {
    (void)strata::poly::verify_q8_bell_add(bell, seq, hy, acc, n, d, stream);
    (void)strata::poly::verify_q8_prefetch_only(d, stream);
    strata::poly::verify_q8_report_telemetry();
}
"""


def main() -> int:
    clang = shutil.which("clang++")
    if clang is None:
        print("SKIP: clang++ not found")
        return 0
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="stub-", dir=WORK) as td:
        base = Path(td)
        slice_dir = base / "inference/speculation/projection"
        shutil.copytree(ROOT / "inference/speculation/projection", slice_dir)
        fake = base / "fakecuda"
        fake.mkdir()
        (fake / "compat.h").write_text(COMPAT, "utf-8")
        (fake / "cuda_runtime.h").write_text(CUDA_RUNTIME, "utf-8")
        (base / "verify_q8_stub_driver.cu").write_text(DRIVER, "utf-8")

        common = [
            clang,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-x",
            "cuda",
            "-nocudainc",
            "-nocudalib",
            "-include",
            str(fake / "compat.h"),
            "-I",
            str(fake),
            "-I",
            str(base),
            "-fsyntax-only",
            str(base / "verify_q8_stub_driver.cu"),
        ]
        for name, extra in (
            ("host", ["--cuda-host-only"]),
            ("device-sm89", ["--cuda-device-only", "--cuda-gpu-arch=sm_89"]),
        ):
            proc = subprocess.run(
                common[:7] + extra + common[7:], text=True, capture_output=True, check=False
            )
            if proc.returncode != 0:
                sys.stderr.write(
                    f"CUDA stub {name} syntax check failed:\n{proc.stdout}{proc.stderr}\n"
                )
                return proc.returncode
            print(f"[PASS] verify-q8 CUDA stub {name} syntax/instantiation check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
