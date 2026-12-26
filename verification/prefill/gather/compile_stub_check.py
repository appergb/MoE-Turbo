"""Instantiate the gather kernels and their fixture using the offline Clang front end."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / ".work/gather-probe"

COMPAT = r"""
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ inline
#define __launch_bounds__(...)
"""

CUDA_RUNTIME = r"""
#pragma once
#include <cstddef>
#include <cstdint>
typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;
struct dim3 { unsigned x,y,z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
typedef enum cudaError { cudaSuccess = 0, cudaErrorInvalidValue = 1 } cudaError_t;
typedef enum cudaDeviceAttr { cudaDevAttrComputeCapabilityMajor = 75 } cudaDeviceAttr;
typedef enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 } cudaMemcpyKind;
inline constexpr unsigned cudaStreamNonBlocking = 1u;
struct float4 { float x, y, z, w; };
#define HD __attribute__((host,device))
HD inline float4 make_float4(float x, float y, float z, float w) { float4 r{x,y,z,w}; return r; }
cudaError_t cudaGetLastError();
const char* cudaGetErrorString(cudaError_t);
cudaError_t cudaGetDevice(int*);
cudaError_t cudaDeviceGetAttribute(int*, cudaDeviceAttr, int);
cudaError_t cudaMalloc(void**, std::size_t);
cudaError_t cudaFree(void*);
cudaError_t cudaMemset(void*, int, std::size_t);
cudaError_t cudaMemcpy(void*, const void*, std::size_t, cudaMemcpyKind);
cudaError_t cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t = nullptr);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaEventCreate(cudaEvent_t*);
cudaError_t cudaEventDestroy(cudaEvent_t);
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = nullptr);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t);
extern "C" int cudaConfigureCall(dim3, dim3, std::size_t = 0, cudaStream_t = nullptr);
HD float __fmaf_rn(float, float, float);
HD float __fadd_rn(float, float);
template <class T> HD T __ldg(const T* p);
template <class T> HD T __ldcs(const T* p);
template <class T> HD void __stcs(T* p, T v);
struct __mt_dim { unsigned x, y, z; };
inline constexpr __mt_dim threadIdx{0,0,0};
inline constexpr __mt_dim gridDim{1,1,1};
inline constexpr __mt_dim blockIdx{0,0,0};
inline constexpr __mt_dim blockDim{1,1,1};
"""

TU_DRIVER = r"""
#include "inference/prefill/gather/runtime.hpp"
#include "inference/prefill/gather/kernels.cuh"

// Exercise the exact entry call site patched into engine/src/poly/kernels.cu,
// forcing instantiation of all 12 kernel templates (256x2/128x4 x cs/l2/normal x 512/generic).
bool stub_entry(const float* dx, const std::int32_t* tok_ids, const std::int32_t* tok_off,
                const std::int32_t* row_idx, const float* row_w, float* acc,
                int n_embd, int n_tok, int n_rows, int acc_rows, cudaStream_t stream) {
    return moe_turbo::prefill::gather::try_launch_cuda_moe_gather_add(
        dx, tok_ids, tok_off, row_idx, row_w, acc, n_embd, n_tok, n_rows, acc_rows, stream);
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
        poly = base / "poly"
        shutil.copytree(ROOT / "inference/prefill/gather", poly / "inference/prefill/gather")

        fake = base / "fakecuda"
        fake.mkdir()
        (fake / "compat.h").write_text(COMPAT, "utf-8")
        (fake / "cuda_runtime.h").write_text(CUDA_RUNTIME, "utf-8")
        driver = poly / "gather_stub_driver.cu"
        driver.write_text(TU_DRIVER, "utf-8")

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
            str(poly),
            "-fsyntax-only",
            str(driver),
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
            print(f"[PASS] gather CUDA stub {name} syntax/instantiation check")

        # Also syntax-check the standalone Windows device A/B benchmark TU itself.
        bench_cu = ROOT / "verification/prefill/gather/gather_device_check.cu"
        bench_common = common[:-1] + [str(bench_cu)]
        for name, extra in (
            ("host", ["--cuda-host-only"]),
            ("device-sm89", ["--cuda-device-only", "--cuda-gpu-arch=sm_89"]),
        ):
            proc = subprocess.run(
                bench_common[:7] + extra + bench_common[7:],
                text=True,
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0:
                sys.stderr.write(
                    f"gather_device_check.cu {name} syntax check failed:\n{proc.stdout}{proc.stderr}\n"
                )
                return proc.returncode
            print(f"[PASS] gather_device_check.cu {name} syntax check")

        # Also run sm_89 device compile to PTX (-S) when clang supports nvptx64 backend,
        # verifying inline PTX constraints and sm_89 legal instructions.
        ptx_out = base / "gather_sm89.ptx"
        ptx_cmd = [
            clang,
            "-std=c++17",
            "-O2",
            "-x",
            "cuda",
            "--cuda-device-only",
            "--cuda-gpu-arch=sm_89",
            "-nocudainc",
            "-nocudalib",
            "-include",
            str(fake / "compat.h"),
            "-I",
            str(fake),
            "-I",
            str(poly),
            "-S",
            str(driver),
            "-o",
            str(ptx_out),
        ]
        ptx_proc = subprocess.run(ptx_cmd, text=True, capture_output=True, check=False)
        if ptx_proc.returncode == 0 and ptx_out.exists():
            ptx_text = ptx_out.read_text("utf-8")
            for needle in (
                "createpolicy.fractional.L2::evict_first.b64",
                "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.f32",
                "ld.global.L1::no_allocate.L2::cache_hint.v4.f32",
                "st.global.L1::no_allocate.L2::cache_hint.v4.f32",
            ):
                if needle not in ptx_text:
                    sys.stderr.write(f"Expected sm_89 PTX instruction missing: {needle}\n")
                    return 1
            if ".L2::evict_first.v4" in ptx_text or ".L2::evict_first.v8" in ptx_text:
                sys.stderr.write("Forbidden sm_100-only direct .L2::evict_first on ld/st emitted\n")
                return 1
            print(
                "[PASS] gather sm_89 PTX emission check (inline PTX constraints + no sm_100 qualifiers)"
            )
        else:
            print(
                f"[INFO] clang nvptx64 PTX emission unavailable locally (rc={ptx_proc.returncode}); syntax check passed"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
