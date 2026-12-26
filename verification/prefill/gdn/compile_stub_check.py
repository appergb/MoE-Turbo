"""Local, CUDA-SDK-free syntax/instantiation guard for the new CUDA header.

This is NOT a substitute for NVCC with the CUDA 12.8 toolkit: it uses the
host clang CUDA front-end with small stub headers to parse both the host and
the sm_89 device pass (including explicit run_prefill<32>/<48> instantiations)
on machines without CUDA. Run from anywhere:

    python3 verification/prefill/gdn/compile_stub_check.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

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
int cudaDeviceGetAttribute(int*, cudaDeviceAttr, int);
template<class T> cudaError_t cudaFuncSetAttribute(T*, cudaFuncAttribute, int);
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

PROBE = r"""
#include "inference/prefill/gdn/kernels.cuh"
namespace gdn = moe_turbo::prefill::gdn;
template bool gdn::run_prefill<32>(float*, float*, const float*, int, const float*, const float*, int, const float*,
                                   const float*, int, const float*, const float*, const float*, float*, void*,
                                   std::size_t, int, float, bool, int, cudaStream_t);
template bool gdn::run_prefill<48>(float*, float*, const float*, int, const float*, const float*, int, const float*,
                                   const float*, int, const float*, const float*, const float*, float*, void*,
                                   std::size_t, int, float, bool, int, cudaStream_t);
"""


def main() -> int:
    clang = shutil.which("clang++")
    if clang is None:
        print("SKIP: clang++ not found")
        return 0
    with tempfile.TemporaryDirectory(prefix="gdn-cuda-stub-") as td:
        tmp = Path(td)
        fake = tmp / "fake"
        fake.mkdir()
        (fake / "compat.h").write_text(COMPAT, "utf-8")
        (fake / "cuda_runtime.h").write_text(CUDA_RUNTIME, "utf-8")
        (fake / "cuda_bf16.h").write_text(CUDA_BF16, "utf-8")
        probe = tmp / "probe.cu"
        probe.write_text(PROBE, "utf-8")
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
            str(ROOT),
            "-fsyntax-only",
            str(probe),
        ]
        for name, extra in (
            ("host", ["--cuda-host-only"]),
            ("device-sm89", ["--cuda-device-only", "--cuda-gpu-arch=sm_89"]),
        ):
            cmd = common[:1] + common[1:5] + extra + common[5:]
            proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
            if proc.returncode != 0:
                sys.stderr.write(
                    f"CUDA stub {name} syntax check failed\n{proc.stdout}{proc.stderr}"
                )
                return proc.returncode
            print(f"[PASS] CUDA stub {name} syntax/instantiation check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
