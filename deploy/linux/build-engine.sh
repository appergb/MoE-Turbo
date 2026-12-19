#!/bin/bash
# Build the Qwen4 SM89 engine (qwen4-sm89) and the CPU vision encoder (strata-vision) on Linux.
# Needs: CUDA 12.x toolkit (nvcc), cmake>=3.24, ninja, and gcc-13 / g++-13 (nvcc 12.4 rejects gcc>=14).
# usage: deploy/linux/build-engine.sh <PolyStrata-source-dir> [<repo-dir>]
set -euo pipefail
SRC="${1:?PolyStrata source dir (the patched PolyStrata-main tree)}"
REPO="${2:-$(cd "$(dirname "$0")/../.." && pwd)}"
BUILD="${QWEN_BUILD_DIR:-$HOME/qwen4/build}"
export CC=gcc-13 CXX=g++-13
cmake -G Ninja -S "$SRC/engine" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89-real -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13
cmake --build "$BUILD" --target strata-poly --parallel "$(nproc)"
cmake -G Ninja -S "$SRC/terminal/tools/vision" -B "$BUILD-vision" -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_PORTABLE=ON -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13
ninja -C "$BUILD-vision" strata-vision
mkdir -p "$REPO/lowbit/poly"
cp "$BUILD/strata-poly" "$REPO/lowbit/poly/qwen4-sm89"
cp "$BUILD-vision/bin/strata-vision" "$REPO/lowbit/poly/strata-vision"
SHA=$(sha256sum "$REPO/lowbit/poly/qwen4-sm89" | cut -d' ' -f1)
cat > "$REPO/native/build-info-linux.json" <<J
{"upstream":"5d1dc8a09b4fb8dacd18886c2c6e1a72d9dd0c30","platform":"linux-x86_64","target_arch":"sm_89","cuda_version":"$(nvcc --version | sed -n 's/.*release \([0-9.]*\),.*/\1/p')","host_compiler":"g++-13","installed_path":"lowbit/poly/qwen4-sm89","installed_sha256":"$SHA"}
J
echo "engine sha256: $SHA"
