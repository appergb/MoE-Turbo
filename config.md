# Qwen4 runtime configuration

This file is the versioned source of non-secret runtime configuration. The JSON
block is parsed and validated before the gateway starts. Paths are relative to
the repository root. API key material stays in the file named by
`paths.api_keys_file` and is never stored here.

The DFlash2 screen vocabulary uses `0` for the full model vocabulary. This
preserves CJK and other high-ID tokens. A smaller language-specific vocabulary
may be tested later as an explicit benchmarked override.

For a controlled A/B run, `QWEN_DF2_SCREEN_VOCAB=98304` is accepted as an
explicit process override. It is not used by the default production profile.

Runtime precedence is explicit CLI override, then documented compatibility
environment override, then this file. `config/context.txt` remains the user
editable context override and takes precedence over `model.context_default`.
Secrets are loaded from `paths.api_keys_file` or explicit secret inputs and are
never written into this file.

```json
{
  "schema_version": 1,
  "paths": {
    "context_file": "config/context.txt",
    "api_keys_file": "config/api_keys.txt",
    "runtime_dir": "runtime",
    "prefix_cache_dir": "runtime/prefix-cache",
    "conversation_cache_dir": "runtime/conv-cache",
    "response_store_file": "runtime/responses.json"
  },
  "server": {
    "host": "0.0.0.0",
    "port": 8051,
    "max_queue": 64,
    "cors_origins": "*",
    "parallel": 1,
    "threads": 24,
    "idle_seconds": 0,
    "warm": false,
    "max_body_mib": 128,
    "keepalive_seconds": 8,
    "request_timeout_seconds": 90,
    "body_read_timeout_seconds": 45,
    "startup_timeout_seconds": 300,
    "cancel_timeout_seconds": 35
  },
  "model": {
    "backend": "q4",
    "context_default": 262144,
    "max_context": 1048576,
    "ple": "q8_0",
    "draft": "df2",
    "default_reasoning_effort": null,
    "default_max_output_tokens": 131072
  },
  "native": {
    "dense_requant": "q6_k",
    "snap_dtype": "f32",
    "checkpoint_dtype": "q8_0",
    "draw_temp": 0.7,
    "cold_lut": "off",
    "cold_lut_ram_mib": 0,
    "eos_ids": [248044, 248046],
    "window": 6,
    "prompt_batch_single": 2048,
    "prompt_batch_multi": 1536,
    "stage_ahead": 512,
    "stage_ring": 1,
    "stage_next": 0,
    "tail_skip": 0,
    "defer_rank": "off",
    "radix_fork_min": 64,
    "shared_prefix_mib": 512,
    "conversation_cache_mib": 1024,
    "conversation_cache_slots_min": 8,
    "conversation_cache_slots_multiplier": 2,
    "conversation_cache_min_tokens": 256,
    "conversation_cache_min_free_mib": 2048,
    "conversation_cache_disk_mib": 24576,
    "conversation_cache_disk_min_tokens": 512,
    "admission_output_reserve_tokens": 4096,
    "kv_block_cache_threshold": 65536,
    "kv_block_cache_size": 4096,
    "kv_block_stage_above": 0,
    "progress_timeout_seconds": 300,
    "cancel_ack_timeout_seconds": 30,
    "vram_reserve_mib": {
      "linux": 192,
      "windows_single_short": 448,
      "windows_multi_short": 384,
      "windows_long": 512
    },
    "environment_defaults": {
      "STRATA_POLY_DF2_CB_UVA": "1",
      "STRATA_POLY_OUTPUT_UVA": "1",
      "STRATA_POLY_MOE_SKIP_NULL": "1",
      "STRATA_POLY_SKIP_COUNT_PICKS": "1",
      "STRATA_POLY_PROFILE_RO": "1",
      "STRATA_POLY_HYBRID_COLD_PCT": "0",
      "STRATA_POLY_TARGET_SCREEN": "1",
      "STRATA_POLY_DF2_SCREEN_VOCAB": "0",
      "STRATA_POLY_DF2_GEMM_TC": "1",
      "STRATA_POLY_OMNI_TREE": "0",
      "STRATA_POLY_LOOKUP_AIMD": "0",
      "STRATA_POLY_STACK_LIMIT": "256",
      "STRATA_PLE_CACHE_ROWS": "8388608",
      "STRATA_QWEN4_PLE_AHEAD": "0",
      "STRATA_DCUT": "0",
      "STRATA_POLY_HYBRID_MEGA": "0",
      "STRATA_POLY_GR_FUSED": "1",
      "STRATA_POLY_PASS_GRAPHS": "16",
      "STRATA_POLY_WIDE_MMA": "1",
      "STRATA_POLY_STOCHASTIC_MTP": "1",
      "QWEN_KV_DEVICE_ROWS": "16384",
      "QWEN_KV_INDEX_BF16": "1",
      "QWEN_QSA_STAGE_MIB": "64",
      "STRATA_POLY_READ_MIB": "256",
      "STRATA_QSA_V3": "1",
      "STRATA_POLY_PREFILL_FAST": "1",
      "STRATA_POLY_HC_UP_FUSED": "1",
      "STRATA_POLY_HC_NATIVE": "1"
    }
  },
  "monitoring": {
    "enabled": true,
    "metrics_path": "/v1/metrics",
    "dashboard_path": "/dashboard",
    "poll_interval_ms": 1000
  }
}
```
