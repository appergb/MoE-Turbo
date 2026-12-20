# Agent benchmark

`agent_e2e.py` exercises the public Responses API with real Agent-shaped work.
It records request timing, cache reuse, generated throughput, tool-call state,
long-context recall checks, and a compact output digest.

Run it against a live service with a production key.

```bash
python benchmarks/agent_e2e.py \
  --base-url http://127.0.0.1:8051 \
  --api-key "$QWEN_API_KEY" \
  --contexts 256k,1m \
  --concurrency 4 \
  --output runtime/agent-e2e.json
```

The exact `1m` target fills the entire native window and may leave too little
room for a useful answer. For a practical 1M-context Agent check, use
`--contexts 1048000`, which leaves a 256-token response budget.

The benchmark does not turn output checks into a model-quality score. Review
the recorded responses and compare the same workload across engine versions.
The long-context builder uses `/v1/responses/input_tokens` to reach the target
token count instead of estimating tokens from character count.

On Linux, the wrapper also records `nvidia-smi dmon` output.

```bash
QWEN_API_KEY="$QWEN_API_KEY" deploy/linux/profile-agent.sh http://127.0.0.1:8051
```

## Reproducible 3-4 Agent matrix

Run the same workload at one and four workers. Each matrix cell is an
independent process, so a failed cell can be rerun without losing earlier
results.

```bash
python benchmarks/agent_matrix.py \
  --base-url http://127.0.0.1:8051 \
  --api-key "$QWEN_API_KEY" \
  --contexts 64k,256k \
  --concurrencies 1,4 \
  --repeats 2 \
  --output-dir runtime/agent-matrix
```

For the production 8 GB machine, use `--contexts 64k,160k,256k` first. Run
`1048000` only as a separate 1M-capacity experiment because it consumes most
of the native window and makes answer generation less useful.

The primary metrics are completed-request rate, failure rate, p50/p95/p99
end-to-end latency, TTFT, output tokens per second, input tokens, cached
tokens, prefill time, and long-context needle recall. `requests_per_second`
uses the whole batch wall clock, while per-request latency includes the full
HTTP response. Cache efficiency is `cached_tokens / input_tokens` when both
values are present. Compare concurrency 1 with 4 at the same context target,
and report the median of repeated cells.

The matrix is safe to validate on macOS without a live engine:

```bash
python -m py_compile benchmarks/agent_e2e.py benchmarks/agent_matrix.py
python benchmarks/agent_e2e.py --help
python benchmarks/agent_matrix.py --help
```
