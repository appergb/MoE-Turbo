#!/usr/bin/env bash
# Run the real Agent benchmark while collecting native GPU telemetry.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON="${QWEN_PYTHON:-$REPO/../venv/bin/python}"
BASE_URL="${1:-http://127.0.0.1:8051}"
OUT_DIR="${QWEN_PROFILE_DIR:-$REPO/runtime/profiles}"
CONTEXTS="${QWEN_AGENT_CONTEXTS:-256k,1m}"
CONCURRENCY="${QWEN_AGENT_CONCURRENCY:-4}"
TASKS="${QWEN_AGENT_TASKS:-coding,reasoning,tool_call,long_context}"

if [[ -z "${QWEN_API_KEY:-}" ]]; then
  echo 'QWEN_API_KEY must be set in the environment.' >&2
  exit 2
fi
mkdir -p "$OUT_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUTPUT="$OUT_DIR/agent-e2e-$STAMP.json"
TRACE="$OUT_DIR/gpu-dmon-$STAMP.log"
MONITOR_PID=""
cleanup() {
  if [[ -n "$MONITOR_PID" ]]; then
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi dmon -s pucm -d 1 -o DT >"$TRACE" 2>&1 &
  MONITOR_PID=$!
fi

exec "$PYTHON" "$REPO/benchmarks/agent_e2e.py" \
  --base-url "$BASE_URL" \
  --api-key "$QWEN_API_KEY" \
  --tasks "$TASKS" \
  --contexts "$CONTEXTS" \
  --concurrency "$CONCURRENCY" \
  --output "$OUTPUT"
