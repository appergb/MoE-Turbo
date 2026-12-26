"""Offline Clang CUDA front-end syntax check for the residual GR kernels.

This is not an NVCC/MSVC 14.42 CUDA 12.8 build. It stages a private copy of
inference/prefill/residual under .work/residual-probe/stub, provides minimal
fake CUDA headers, and runs clang's CUDA front end for both the host and
sm_89 device passes.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / ".work/residual-probe" / "stub"

COMPAT = r"""
#include <cmath>
#define fabsf(x) __builtin_fabsf(x)
#define fmaxf(a, b) __builtin_fmaxf(a, b)
#define fminf(a, b) __builtin_fminf(a, b)
#define fmaf(a, b, c) __builtin_fmaf(a, b, c)
#define expf(x) __builtin_expf(x)
#define rintf(x) __builtin_rintf(x)
#define rsqrtf(x) mt_rsqrtf(x)
#define isnan(x) __builtin_isnan(x)
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __align__(n)
"""

CUDA_FP16 = r"""
#pragma once
struct half2 { unsigned short x, y; };
"""

CUDA_RUNTIME = r"""
#pragma once
#include <cstddef>
#include <cstdint>
typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;
struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1) : x(a), y(b), z(c) {} };
typedef enum cudaError { cudaSuccess = 0, cudaErrorInvalidValue = 1 } cudaError_t;
#define HD __attribute__((host,device))
struct float4 { float x, y, z, w; };
HD inline float4 make_float4(float x, float y, float z, float w) { float4 r{x, y, z, w}; return r; }
HD inline float mt_rsqrtf(float x) { return 1.0f / __builtin_sqrtf(x); }
cudaError_t cudaGetLastError();
const char* cudaGetErrorString(cudaError_t);
extern "C" int cudaConfigureCall(dim3, dim3, std::size_t = 0, cudaStream_t = nullptr);
HD int __float2int_rn(float);
HD float __shfl_xor_sync(unsigned, float, int, int = 32);
template <class T> HD T __ldg(const T*);
struct __mt_dim { unsigned x, y, z; };
inline constexpr __mt_dim threadIdx{0, 0, 0};
inline constexpr __mt_dim gridDim{1, 1, 1};
inline constexpr __mt_dim blockIdx{0, 0, 0};
inline constexpr __mt_dim blockDim{256, 1, 1};
__device__ void __syncthreads();
"""

Q81_FINITE = r"""
#pragma once
#include <cstdint>
#include <cuda_fp16.h>
namespace strata::kernels {
__device__ __forceinline__ float q8_1_finite(float v) { return v; }
__device__ __forceinline__ float q81_div(float a, float b) { return a / b; }
__device__ __forceinline__ int8_t q8_1_quant(float xi, float d, float amax) {
    return amax == 0.0f ? int8_t(0) : int8_t(xi / d);
}
__device__ __forceinline__ half2 q8_1_ds(float d, float sum) {
    half2 h{};
    (void)d; (void)sum;
    return h;
}
}  // namespace strata::kernels
"""

DRIVER = r"""
#include "inference/prefill/residual/exact_gr.cuh"

// Force host-wrapper and kernel launch instantiation in both front-end passes.
void residual_stub_entry(float* r, const float* block_out, const float* prev, const float* wn, float* xn,
                         float* rs, float* lo, float* inject, float* mixed, void* xq, void* act,
                         const float* src, int rows, float eps, void* stream) {
    using namespace moe_turbo::prefill::residual;
    (void)write_norm_grouped_2048(r, block_out, prev, wn, xn, rows, eps, stream);
    (void)norm_q8act_2048(r, block_out, prev, wn, rs, act, rows, eps, stream);
    (void)silu_q8act_256(src, lo, inject, 4, rows, true, act, stream);
    (void)silu_q8act_256(src, nullptr, nullptr, 4, rows, false, act, stream);
    (void)gate_mean_vector_2048(xn, prev, mixed, xq, rows, stream);
    (void)gate_mean_recompute_scalar_2048(r, rs, wn, prev, mixed, xq, rows, stream);
    (void)gate_mean_recompute_vector_2048(r, rs, wn, prev, mixed, xq, rows, stream);
}
"""

ORCH_STUB = r"""
#include <cstddef>
#include <cstdint>
#include <memory>
namespace strata::poly {
struct Dev { const void* p = nullptr; int type = 0; float scale = 0.0f; int n_in = 0; int n_out = 0; };
class DenseTc {
public:
    bool supported(int, int, int, int) const noexcept { return false; }
    void* prepare_q8_act(int, int, int, void*) noexcept { return nullptr; }
    bool mul_q8_prepared(int, const void*, float, int, int, float*, int, void*) { return false; }
};
class Qwen4 {
public:
    struct GrWeights { Dev norm, down_inject, down, up, inject; };
    bool try_gr_residual_up_q8(const GrWeights&, const float*, float*, int, bool, const void*, bool);
    bool try_gr_residual_exact(const GrWeights&, float*, const float*, const float*, float*, void*, float*, int, bool);
protected:
    struct Options { bool dump = false; } opt_;
    bool recording_ = false, draft_graph_rec_ = false, in_step_ = false;
    int buf_rows_ = 1, n_embd_ = 0, hc_ = 0, hc_lr_ = 0, hc_dim_ = 0;
    float rms_eps_ = 0.0f;
    void* st_ = nullptr;
    void* blas_ = nullptr;
    std::unique_ptr<DenseTc> dense_tc_;
    float *gr_xn_ = nullptr, *gr_lo_inj_ = nullptr, *gr_lo_ = nullptr, *gr_gate_ = nullptr;
    bool mat_uses_q8_1(const Dev&, int) const noexcept { return false; }
    void gr_finish(const GrWeights&, bool, float*, void*, float*, int, const float* = nullptr,
                   const float* = nullptr, bool = false, bool = false) {}
    void lin(const Dev&, const float*, float*, int, const void*) {}
    bool cuda_step_r64_active() const noexcept { return false; }
    int cuda_step_r64_cap() const noexcept { return 0; }
    bool hc_fp8_active() const noexcept { return false; }
};
inline const float* fp(const Dev&) { return nullptr; }
inline bool q4_gr_planes_mma_enabled() { return false; }
inline bool q4_cuda_gr_prefill_opt_enabled() { return false; }
inline bool gr_norm_q8_fused_enabled() { return false; }
void q4_gr_split_silu_quant(const float*, float*, void*, float*, int, int, int, void*, unsigned short* = nullptr);
void q4_gr_silu_quant(float*, void*, int, int, int, void*, unsigned short* = nullptr);
void q4_gr_gate_mean_quant(const float*, const float*, float*, void*, int, int, int, void*);
}
#include "orchestration.hpp"
"""


def main() -> int:
    clang = shutil.which("clang++")
    if clang is None:
        print("SKIP: clang++ not found")
        return 0
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="stub-", dir=WORK) as td:
        base = Path(td)
        slice_dir = base / "inference/prefill/residual"
        shutil.copytree(ROOT / "inference/prefill/residual", slice_dir)

        fake = base / "fakecuda"
        fake.mkdir()
        (fake / "compat.h").write_text(COMPAT, "utf-8")
        (fake / "cuda_fp16.h").write_text(CUDA_FP16, "utf-8")
        (fake / "cuda_runtime.h").write_text(CUDA_RUNTIME, "utf-8")
        (fake / "strata/kernels").mkdir(parents=True)
        (fake / "strata/kernels/q8_1_finite.hpp").write_text(Q81_FINITE, "utf-8")
        (base / "residual_stub_driver.cu").write_text(DRIVER, "utf-8")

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
            str(base / "residual_stub_driver.cu"),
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
            print(f"[PASS] residual CUDA stub {name} syntax/instantiation check")

        orch_cpp = base / "orchestration_stub.cpp"
        orch_cpp.write_text(ORCH_STUB, "utf-8")
        orch = subprocess.run(
            [
                clang,
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsyntax-only",
                "-I",
                str(slice_dir),
                str(orch_cpp),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        if orch.returncode != 0:
            sys.stderr.write(
                f"orchestration stub syntax check failed:\n{orch.stdout}{orch.stderr}\n"
            )
            return orch.returncode
        print("[PASS] residual orchestration host syntax check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
