# Residency Epoch Offline Verification (`verification/experts/residency/epoch`)

Standalone host C++20 verification for `inference/experts/residency/epoch/`.
Runs completely offline without CUDA, GPUs, SSH, or GGUF model weights.

## What `contract.cpp` Verifies

1. **Environment Parser (`MOE_TURBO_RESIDENCY_EPOCH`)**: default OFF, `1`/`gated`, `observe`,
   all parameter overrides and aliases, fail-closed invalid/overflow/range rejection, and RAII `ScopedEnvOverride`.
2. **Initial & Reclaim Budget Policy**: `init_experts` and `pool_mib` deterministic ceilings,
   precedence of upstream `STRATA_GPU_EXPERTS`, graceful VRAM shortfall fallback vs `strict_init=1`,
   `shrink_cache()` strict total-order tie-breaking, and CPU/GPU `L.slot`/`coming_`/`d_slots_`/`d_zslots_` invariant checks.
3. **Epoch Schedule State Machine**: `loan_init=0` (zero-stall Token #1), `loan_batches=1..N`,
   within-epoch `finish_async_loan_return(false)` idempotence, `swap_lag=1..8`, `will_swap_commit_next_epoch()`,
   and RAII `ForceDrainGuard`.
4. **Low-Overhead Residency Digest (`MTRES`)**: canonical FNV-1a set & physical-layout digests
   and zero-timestamp diffable formatting via `DigestSink`.
5. **Multi-Threaded Adversarial Determinism & Safety**:
   - Full 40x256 expert residency engine replica with real `loan_worker`, `swap follower`, and `async_ranker` threads.
   - Reproduces stock ungated divergence under fast-worker vs slow-worker timing skew (including Token #1).
   - Proves `MOE_TURBO_RESIDENCY_EPOCH=1` produces bit-identical per-epoch `set_fnv`, `slot_fnv`,
     `coming_fnv`, `cached`, GPU slot mirrors, and `MTRES` logs for both `swap_lag=1` and `swap_lag=2`.
   - Verifies graceful partial loan failure fallback, swap error propagation, and deadlock-free
     immediate teardown while batches and swaps are in flight.

## Build & Run Commands (macOS / Linux, Scratch Outputs in `.work/epoch-task/`)

```bash
mkdir -p .work/epoch-task

# 1. AddressSanitizer + UndefinedBehaviorSanitizer
clang++ -std=c++20 -O2 -g -Wall -Wextra -Wpedantic -Werror -fsanitize=address,undefined \
  -I. verification/experts/residency/epoch/contract.cpp -o .work/epoch-task/residency_epoch_contract_asan
.work/epoch-task/residency_epoch_contract_asan

# 2. ThreadSanitizer (multi-threaded race & lock-order verification)
clang++ -std=c++20 -O2 -g -Wall -Wextra -Wpedantic -Werror -fsanitize=thread \
  -I. verification/experts/residency/epoch/contract.cpp -o .work/epoch-task/residency_epoch_contract_tsan
.work/epoch-task/residency_epoch_contract_tsan
```

## Patch and on-device trace verification

```powershell
python -m pytest verification/experts/residency/epoch -q
ctest --test-dir build/contracts -R residency_epoch_contract --output-on-failure
python -m verification.experts.residency.epoch .work/state-probe/ref/engine.log .work/state-probe/alt/engine.log
```

Choose `residency-observe` for passive logging, `residency-trace` for the fixed publication schedule with logging, or `residency-epoch` for the same schedule without logging. Use `residency-two-batches` to publish at most two batches on each new eligible step. These switches are mutually exclusive.

Compare two completed captures of the same prompt. The trace reader compares the ordered visible, in-flight and slot digests, transfer counts, positions and verification widths. It excludes rank-worker ready times and uncommitted worker progress. Exit code 0 indicates equal observed digests, 1 indicates a difference and 2 indicates a malformed or incomplete trace. Run the separate exact state check as well. Identical residency digests alone cannot establish numeric parity.
