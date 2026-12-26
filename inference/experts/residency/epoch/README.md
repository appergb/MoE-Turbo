# Deterministic Epoch-Gated Asynchronous Expert Residency (`inference/experts/residency/epoch`)

Opt-in deterministic commit boundary for asynchronous post-prefill expert loan returns,
asynchronous swap arrivals, and optional deterministic initial VRAM/pool sizing without
freezing dynamic expert residency or disabling CPU/GPU/PCIe overlap.

## Guarantees

- **Default OFF**: `MOE_TURBO_RESIDENCY_EPOCH` unset or `0` leaves `Engine` completely untouched.
- **Exact model routing & weights**: never modifies router logits, selected expert IDs, weights,
  or kernel arithmetic; governs only *when* completed H2D residency promotions become visible.
- **Preserves async overlap**:
  - Post-prefill `loan_ret_.worker` continues uploading 64-expert batches asynchronously on `up_`
    while Decode runs; only the batch visibility frontier advances on a deterministic verify-epoch
    schedule (`loan_init` batches at epoch 0 / Token 1, then `loan_batches` per verify iteration).
  - `follower_` continues uploading swap pairs asynchronously on `swap_st_` overlapped with
    GPU/CPU decode; arrivals become visible strictly at `commit_epoch = dispatch_epoch + swap_lag`.
  - `async_rank_` remains active and predicts exact `next_epoch` residency (including `swap_lag > 1`).
- **CPU/GPU index consistency**: every `L.slot` mutation executes exclusively on the main thread
  at the single epoch boundary before `card_moe()` refreshes `d_slots_` and `d_zslots_`.
- **Safe fallback & deadlock-free exit**: forced drain (`shrink_cache`, `read`, `take_prompt`,
  `reset`, `~Engine`, and CUDA/worker failure paths) bypasses epoch holds unconditionally, joins
  all background threads, and releases `coming_` cleanly.

## Environment Switch (`MOE_TURBO_RESIDENCY_EPOCH`)

| Value | Effect |
| --- | --- |
| unset / `0` / `off` | Disabled (default) |
| `1` / `on` / `gated` | Enable deterministic epoch-gated residency visibility |
| `observe` | Observe-only mode (no scheduling change; emits `MTRES` residency digests, default `digest=2`) |

Optional comma-separated overrides (fail-closed on invalid syntax or out-of-range values):

```text
MOE_TURBO_RESIDENCY_EPOCH=1,loan_batches=1,loan_init=0,swap_lag=1,init_experts=1920,pool_mib=4096,strict_init=0,digest=2
```

| Key | Range / Values | Default | Meaning |
| --- | --- | --- | --- |
| `mode` | `off\|observe\|gated` | `gated` (when enabled) | Operating mode |
| `loan_batches` / `loan` | `1..64` | `1` | 64-expert post-prefill loan batches made visible per verify epoch (`>= 1`) |
| `loan_init` | `0..64` | `0` | 64-expert loan batches made visible at epoch 0 (Token 1 after `end_read()`) |
| `swap_lag` / `lag` | `1..8` | `1` | Verify epochs from swap dispatch (`E`) to arrival visibility (`E + swap_lag`) |
| `init_experts` / `init` | `0..65536` | `0` (auto) | Deterministic initial GPU expert count cap without freezing swaps |
| `pool_mib` / `pool` | `0..131072` | `0` (auto) | Deterministic `--vram-pool` claim ceiling (MiB) for repeatable prefill borrow/reclaim |
| `strict_init` / `strict` | `0\|1` | `0` | Fail fast if available VRAM cannot satisfy `init_experts` / `pool_mib` (else warn & fallback) |
| `digest` / `trace` | `0\|1\|2` | `0` (`2` for `observe`) | Emit zero-timestamp `MTRES` digests (`1`: init/shrink/loan/reset/summary; `2`: every verify epoch) |

## Reused Upstream Switches (Not Duplicated)

- `STRATA_SPEC_FIXED=1` (`--fixed-costs`): eliminates wall-clock adaptive speculation window jitter.
- `STRATA_POLY_CUDA_AGG_ASYNC_RETURN=0` (`sync-return`): drains post-prefill loan synchronously in `end_read()`.
- `STRATA_POLY_ASYNC_SWAP=1` (default): overlapped `async_rank_` already verifies exact input equality against `rank_swaps_fast()`.

## Vertical Slice Layout

- `domain/types.hpp` — Pure POD config, epoch state, residency digest, invariant report, and stats
- `domain/ports.hpp` — `DigestSink` concept + `FileDigestSink` / `NullDigestSink`
- `adapters/env_config.hpp` — MSVC `_dupenv_s`-safe fail-closed parser + `ScopedEnvOverride`
- `policy/budget_policy.hpp` — Deterministic initial-cache / vpool budget planner, `shrink_cache` total-order comparator, and CPU/GPU index invariant checker
- `policy/epoch_schedule.hpp` — Pure deterministic epoch state machine (zero OS/GPU dependencies)
- `sync/loan_signal.hpp` — Leaf-lock `mutex` + `condition_variable` progress signal with lock-free fast path
- `observe/residency_digest.hpp` — Canonical FNV-1a residency/layout/coming/loan digest + `MTRES` formatter
- `runtime.hpp` — Single Composition Root (`ResidencyEpochRuntime`)
