"""Offline Clang C++17 & CUDA front-end syntax/instantiation check for prefill/streaming."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / ".work/prefill-streaming-lab"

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
typedef enum cudaError {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorNotReady = 600
} cudaError_t;
typedef enum cudaMemcpyKind {
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3
} cudaMemcpyKind;
inline constexpr unsigned cudaStreamNonBlocking = 1u;
inline constexpr unsigned cudaEventDisableTiming = 2u;
#define HD __attribute__((host,device))
cudaError_t cudaGetLastError();
const char* cudaGetErrorString(cudaError_t);
cudaError_t cudaGetDevice(int*);
cudaError_t cudaSetDevice(int);
cudaError_t cudaMalloc(void**, std::size_t);
cudaError_t cudaFree(void*);
cudaError_t cudaMallocHost(void**, std::size_t);
cudaError_t cudaFreeHost(void*);
cudaError_t cudaMemset(void*, int, std::size_t);
cudaError_t cudaMemsetAsync(void*, int, std::size_t, cudaStream_t = nullptr);
cudaError_t cudaMemcpy(void*, const void*, std::size_t, cudaMemcpyKind);
cudaError_t cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t = nullptr);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned = 0);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned);
cudaError_t cudaEventDestroy(cudaEvent_t);
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = nullptr);
cudaError_t cudaEventQuery(cudaEvent_t);
cudaError_t cudaEventSynchronize(cudaEvent_t);
extern "C" int cudaConfigureCall(dim3, dim3, std::size_t = 0, cudaStream_t = nullptr);
HD float __fmaf_rn(float, float, float);
HD float __fadd_rn(float, float);
HD int atomicAdd(int*, int);
struct __mt_dim { unsigned x, y, z; };
inline constexpr __mt_dim threadIdx{0,0,0};
inline constexpr __mt_dim gridDim{1,1,1};
inline constexpr __mt_dim blockIdx{0,0,0};
inline constexpr __mt_dim blockDim{1,1,1};
"""

ENGINE_ADAPTER_STUB = r"""
// Mirrors the exact Engine member types & patched hook expressions in upstream/patches/prefill-streaming.patch
// to catch signature/type/macro mismatches offline (including simulated Windows min/max macros).
#define min(a,b) (((a) < (b)) ? (a) : (b))
#define max(a,b) (((a) > (b)) ? (a) : (b))

#include "inference/prefill/streaming/runtime.hpp"

#undef min
#undef max

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

namespace strm = moe_turbo::prefill::streaming;

struct StubCudaAggRingSlotChunk {
    int slot = 0;
    int offset = 0;
    int count = 0;
};

struct StubCudaAggRingStageHooks {
    int num_chunks = 0;
    std::size_t slot_stride = 0;
    std::function<void(bool)> before_cached;
    std::function<StubCudaAggRingSlotChunk(int, bool)> acquire_chunk;
    std::function<void(int, bool)> release_chunk;
    std::function<void()> before_overflow;
};

void exercise_engine_hook_types() {
    auto& rt = strm::process_runtime();
    strm::StageCapRequest creq{};
    creq.cuda_backend = true;
    creq.cuda_agg_plan_ok = true;
    creq.win_outer_or_single = true;
    creq.has_upload_stream = true;
    creq.natural_wide_bytes = 550ull << 20;
    creq.narrow_bytes = 64ull << 20;
    creq.max_expert_bytes = 2260992u;
    (void) rt.resolve_stage_cap(creq);

    strm::WindowEligibilityRequest wreq{};
    wreq.cuda_backend = true;
    wreq.win_outer = true;
    wreq.win_is_agg = true;
    wreq.has_stage = true;
    wreq.has_upload_stream = true;
    wreq.has_host_bounce = true;
    wreq.n_layers = 40;
    wreq.stage_addr = 0x100000u;
    wreq.stage_bytes = 192ull << 20;
    const auto wdec = rt.evaluate_window(wreq);
    (void) wdec;

    strm::LayerEligibilityRequest lreq{};
    lreq.is_moe = true;
    lreq.has_mmq = true;
    lreq.ring_slots = 3;
    lreq.slot_stride = 64ull << 20;
    lreq.gu_step = 1507328u;
    lreq.d_bytes = 753664u;
    lreq.chunk_bytes = 64ull << 20;
    (void) rt.evaluate_layer(lreq);

    StubCudaAggRingStageHooks hooks{};
    hooks.num_chunks = 1;
    hooks.slot_stride = 64ull << 20;
    (void) hooks;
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
        shutil.copytree(ROOT / "inference/prefill/streaming", poly / "inference/prefill/streaming")
        (poly / "verification/prefill").mkdir(parents=True)
        shutil.copyfile(
            ROOT / "verification/prefill/gdn_timing.hpp",
            poly / "verification/prefill/gdn_timing.hpp",
        )
        shutil.copytree(
            ROOT / "verification/prefill/streaming",
            poly / "verification/prefill/streaming",
        )

        # 1. Host C++17 strict compile check with simulated Windows min/max macro hazard
        adapter_cpp = poly / "engine_adapter_stub.cpp"
        adapter_cpp.write_text(ENGINE_ADAPTER_STUB, "utf-8")
        proc_host = subprocess.run(
            [
                clang,
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                "-Werror",
                "-I",
                str(poly),
                "-fsyntax-only",
                str(adapter_cpp),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        if proc_host.returncode != 0:
            sys.stderr.write(
                f"Host adapter stub check failed:\n{proc_host.stdout}{proc_host.stderr}\n"
            )
            return proc_host.returncode
        print("[PASS] streaming host C++17 + Windows min/max macro-safety check")

        # 2. CUDA host + sm_89 device syntax check of standalone streaming_device_check.cu
        fake = base / "fakecuda"
        fake.mkdir()
        (fake / "compat.h").write_text(COMPAT, "utf-8")
        (fake / "cuda_runtime.h").write_text(CUDA_RUNTIME, "utf-8")
        bench_cu = poly / "verification/prefill/streaming/streaming_device_check.cu"

        for name, extra in (
            ("host", ["--cuda-host-only"]),
            ("device-sm89", ["--cuda-device-only", "--cuda-gpu-arch=sm_89"]),
        ):
            cmd = [
                clang,
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-x",
                "cuda",
                *extra,
                "-nocudainc",
                "-nocudalib",
                "-include",
                str(fake / "compat.h"),
                "-I",
                str(fake),
                "-I",
                str(poly),
                "-fsyntax-only",
                str(bench_cu),
            ]
            proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
            if proc.returncode != 0:
                sys.stderr.write(
                    f"streaming_device_check.cu {name} syntax check failed:\n{proc.stdout}{proc.stderr}\n"
                )
                return proc.returncode
            print(f"[PASS] streaming_device_check.cu {name} syntax check")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
