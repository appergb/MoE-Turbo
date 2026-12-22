#!/bin/bash
# Build the Qwen4 native engine for the detected CUDA architecture and the CPU vision encoder on Linux.
# Needs: CUDA 12.x toolkit (nvcc), cmake>=3.24, ninja, and gcc-13 / g++-13 (nvcc 12.4 rejects gcc>=14).
# usage: deploy/linux/build-engine.sh <PolyStrata-source-dir> [<repo-dir>]
set -euo pipefail
SRC="${1:?PolyStrata source dir (the patched PolyStrata-main tree)}"
REPO="${2:-$(cd "$(dirname "$0")/../.." && pwd)}"
SCRIPT_REPO="$(cd "$(dirname "$0")/../.." && pwd)"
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
VISION_SHA=$(sha256sum "$REPO/lowbit/poly/strata-vision" | cut -d' ' -f1)
CUDA_VERSION="$(nvcc --version | sed -n 's/.*release \([0-9.]*\),.*/\1/p')"
python3 - "$SCRIPT_REPO/native/build-info.json" \
  "$REPO/native/build-info-linux-sm${RAW_ARCH}.json" \
  "$REPO/native/build-info-linux.json" \
  "$ENGINE_NAME" "$SHA" "$VISION_SHA" "sm_${RAW_ARCH}" "$CUDA_VERSION" <<'PY'
import datetime
import json
import platform
import sys
from pathlib import Path

source = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
payload = {
    "upstream": source["upstream"],
    "upstream_repo": source["upstream_repo"],
    "platform": "linux-" + platform.machine(),
    "target_arch": sys.argv[7],
    "cuda_version": sys.argv[8],
    "host_compiler": "g++-13",
    "built_at": datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds"),
    "installed_path": f"lowbit/poly/{sys.argv[4]}",
    "installed_sha256": sys.argv[5],
    "vision_path": "lowbit/poly/strata-vision",
    "vision_sha256": sys.argv[6],
    "patch_path": source["patch_path"],
    "patch_sha256": source["patch_sha256"],
    "patched_tree": source["patched_tree"],
}
text = json.dumps(payload, indent=2) + "\n"
for dest in sys.argv[2:4]:
    Path(dest).write_text(text, encoding="utf-8")
PY
echo "engine sha256: $SHA"
echo "vision sha256: $VISION_SHA"
echo "engine architecture: sm_$RAW_ARCH ($ENGINE_NAME)"
echo "build metadata: $REPO/native/build-info-linux.json"
