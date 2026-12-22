#!/bin/bash
# Build the Qwen4 native engine for the detected CUDA architecture and the CPU vision encoder on Linux.
# Needs: CUDA 12.x toolkit (nvcc), cmake>=3.24, ninja, and gcc-13 / g++-13 (nvcc 12.4 rejects gcc>=14).
# usage: deploy/linux/build-engine.sh <PolyStrata-source-dir> [<repo-dir>]
set -euo pipefail
SRC="${1:?PolyStrata source dir (the patched PolyStrata-main tree)}"
REPO="${2:-$(cd "$(dirname "$0")/../.." && pwd)}"
BUILD="${QWEN_BUILD_DIR:-$HOME/qwen4/build}"
JOBS="${QWEN_BUILD_JOBS:-$(nproc)}"
if [[ ! -s "$SRC/engine/src/poly/prefill_prof.hpp" ]]; then
  echo "Missing prefill_prof.hpp. Run deploy/linux/prepare-source.sh with a new directory first." >&2
  exit 1
fi
export CC=gcc-13 CXX=g++-13
RAW_ARCH="${QWEN_CUDA_ARCH:-}"
if [[ -z "$RAW_ARCH" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  RAW_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits | sed -n '1p')"
fi
RAW_ARCH="${RAW_ARCH#sm}"
if [[ "$RAW_ARCH" == *.* ]]; then
  RAW_ARCH="${RAW_ARCH/./}"
fi
if [[ ! "$RAW_ARCH" =~ ^[0-9]{2,3}$ ]]; then
  RAW_ARCH=89
fi
ENGINE_NAME="qwen4-sm${RAW_ARCH}"
cmake -G Ninja -S "$SRC/engine" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${RAW_ARCH}-real" -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13
cmake --build "$BUILD" --target strata-poly --parallel "$JOBS"
cmake -G Ninja -S "$SRC/terminal/tools/vision" -B "$BUILD-vision" -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_PORTABLE=ON -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13
cmake --build "$BUILD-vision" --target strata-vision --parallel "$JOBS"
mkdir -p "$REPO/lowbit/poly" "$REPO/native"
cp "$BUILD/strata-poly" "$REPO/lowbit/poly/$ENGINE_NAME"
cp "$BUILD-vision/bin/strata-vision" "$REPO/lowbit/poly/strata-vision"
SHA=$(sha256sum "$REPO/lowbit/poly/$ENGINE_NAME" | cut -d' ' -f1)
INFO="{\"upstream\":\"5d1dc8a09b4fb8dacd18886c2c6e1a72d9dd0c30\",\"platform\":\"linux-x86_64\",\"target_arch\":\"sm_${RAW_ARCH}\",\"cuda_version\":\"$(nvcc --version | sed -n 's/.*release \\([0-9.]*\\),.*/\\1/p')\",\"host_compiler\":\"g++-13\",\"installed_path\":\"lowbit/poly/$ENGINE_NAME\",\"installed_sha256\":\"$SHA\"}"
printf '%s\n' "$INFO" > "$REPO/native/build-info-linux-sm${RAW_ARCH}.json"
printf '%s\n' "$INFO" > "$REPO/native/build-info-linux.json"
echo "engine sha256: $SHA"
echo "engine architecture: sm_$RAW_ARCH ($ENGINE_NAME)"
