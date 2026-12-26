"""Offline syntax/instantiation check for the assembled striped GDN TU.

NOT an NVCC/CUDA 12.8 build. It stages a private copy under
.work/striped-gdn-work/, applies upstream/patches/gdn-striped.patch to the
pinned qwen4_gdn_prompt.cu, copies the striped headers, and
runs the local clang CUDA front-end (host + sm_89 device passes) with small
fake CUDA headers and a stub qwen4_kernels.hpp.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from verification.prefill.gdn_fixture import local_source, stage_gdn

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / ".work/striped-gdn-work"
PATCH = ROOT / "upstream/patches/gdn-striped.patch"

COMPAT = r"""
#include <cmath>
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __align__(n)
#define log1pf mt_log1pf
#define fmaf mt_fmaf
"""

CUDA_RUNTIME = r"""
#pragma once
#include <cstddef>
#include <cstdint>
typedef struct CUstream_st* cudaStream_t;
struct dim3 { unsigned x,y,z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
typedef enum cudaError { cudaSuccess = 0, cudaErrorInvalidValue = 1 } cudaError_t;
typedef enum cudaDeviceAttr { cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrMaxSharedMemoryPerBlockOptin = 97, cudaDevAttrMultiProcessorCount = 16 } cudaDeviceAttr;
typedef enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 8, cudaFuncAttributePreferredSharedMemoryCarveout = 9 } cudaFuncAttribute;
struct uint4 { unsigned x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
#define HD __attribute__((host,device))
HD inline float2 make_float2(float x, float y) { float2 r{x,y}; return r; }
HD inline int min(int a, int b) { return a < b ? a : b; }
cudaError_t cudaGetLastError();
const char* cudaGetErrorString(cudaError_t);
int cudaGetDevice(int*);
int cudaDeviceGetAttribute(int*, cudaDeviceAttr, int);
template<class T> inline cudaError_t cudaFuncSetAttribute(T*, cudaFuncAttribute, int) { return cudaSuccess; }
extern "C" int cudaConfigureCall(dim3, dim3, std::size_t = 0, cudaStream_t = nullptr);
HD unsigned __cvta_generic_to_shared(const void*);
HD float __expf(float);
HD float __fmaf_rn(float, float, float);
HD float __fmul_rn(float, float);
HD unsigned __float_as_uint(float);
HD float __uint_as_float(unsigned);
HD unsigned __byte_perm(unsigned, unsigned, unsigned);
HD float __shfl_sync(unsigned, float, int, int = 32);
HD float __shfl_xor_sync(unsigned, float, int, int = 32);
HD float __shfl_up_sync(unsigned, float, int, int = 32);
HD void __syncwarp();
__device__ void __syncthreads();
HD float rsqrtf(float);
HD float mt_log1pf(float);
HD float mt_fmaf(float, float, float);
struct __mt_dim { unsigned x, y, z; };
inline constexpr __mt_dim threadIdx{0,0,0};
inline constexpr __mt_dim gridDim{1,1,1};
inline constexpr __mt_dim blockIdx{0,0,0};
inline constexpr __mt_dim blockDim{1,1,1};
"""

CUDA_BF16 = r"""
#pragma once
#include <cstdint>
struct __nv_bfloat16 { std::uint16_t x; };
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
#define HD __attribute__((host,device))
HD __nv_bfloat162 __floats2bfloat162_rn(float, float);
HD __nv_bfloat16 __float2bfloat16_rn(float);
HD float __bfloat162float(__nv_bfloat16);
"""


def main() -> int:
    clang = shutil.which("clang++")
    if clang is None:
        print("SKIP: clang++ not found")
        return 0
    if not local_source() or not shutil.which("git"):
        print("SKIP: pinned engine and Git required")
        return 0
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="stub-", dir=WORK) as td:
        base = Path(td)
        src = stage_gdn(base, "gdn-striped").parent
        for family in ("gdn", "striped_gdn"):
            shutil.copytree(ROOT / "inference/prefill" / family, src / family)

        fake = base / "fakecuda"
        fake.mkdir()
        (fake / "compat.h").write_text(COMPAT, "utf-8")
        (fake / "cuda_runtime.h").write_text(CUDA_RUNTIME, "utf-8")
        (fake / "cuda_bf16.h").write_text(CUDA_BF16, "utf-8")
        stub = base / "fake_inc"
        stub.mkdir()
        (stub / "qwen4_kernels.hpp").write_text("#pragma once\n", "utf-8")

        common = [
            clang,
            "-std=c++17",
            "-x",
            "cuda",
            "-nocudainc",
            "-nocudalib",
            "-include",
            str(fake / "compat.h"),
            "-I",
            str(fake),
            "-I",
            str(stub),
            "-fsyntax-only",
            str(src / "qwen4_gdn_prompt.cu"),
        ]
        for name, extra in (
            ("host", ["--cuda-host-only"]),
            ("device-sm89", ["--cuda-device-only", "--cuda-gpu-arch=sm_89"]),
        ):
            proc = subprocess.run(
                common[:4] + extra + common[4:], text=True, capture_output=True, check=False
            )
            if proc.returncode != 0:
                sys.stderr.write(
                    f"CUDA stub {name} syntax check failed\n{proc.stdout}{proc.stderr}"
                )
                return proc.returncode
            print(f"[PASS] assembled TU stub {name} syntax/instantiation check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
