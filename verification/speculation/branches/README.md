# CUDA 16K Sparse Single-Branch Verification (`MOE_TURBO_BRANCH_VERIFY=1`)

> **Offline scope statement**: Local tests on macOS validate C++20 contracts, `PolyTreeSpec` ABI parity, CPU bit-exact QSA/GDN/PLE/KV parent-child commit/rollback simulation, and clean `git apply --whitespace=error` patch application against `.work/polyv10/engine`. **No CUDA execution, speedup, or GPU numerical equivalence is claimed prior to Windows RTX 4070 Laptop testing.**

## 1. Architecture & Switch Contract

- **Vertical Slice (`inference/speculation/branches/`)**:
  - `domain/types.hpp`, `domain/ports.hpp`: value objects and DI ports (`IBranchEligibilityGate`, `IBranchCostEstimator`, `IBranchPlanner`, `IBranchTelemetry`).
  - `adapters/env_config.hpp`: allocation-free parser for `MOE_TURBO_BRANCH_VERIFY` (default OFF, fail-closed on malformed values).
  - `eligibility/gate.hpp`: strict fail-closed CUDA 16K single-request + greedy `T=0` + DFlash2 + GDN-RO + full-QSA gate (allows partial expert residency `!all_cached()`).
  - `topology/single_branch.hpp`: single-branch DFS invariants, canonical `PolyTreeSpec` construction, greedy commit walk, compaction invariants, and shared QSA speculative block span / KV index remapping specification.
  - `planner/tail_replacer.hpp`: high-entropy sparse single-branch planner that strictly replaces low-value deep spine tail slots (`selected_nodes <= linear_budget <= 8`) rather than widening.
  - `telemetry/tracker.hpp`, `runtime.hpp`: allocation-free telemetry and single Composition Root.
- **Engine Patch (`upstream/patches/branch-verification.patch`)**:
  - Adds CUDA B<=8 sparse QSA tree kernels (`q4_tree_idx_stash_pool`, `q4_tree_qsa_score_spec`, `q4_tree_remap_sel_ids`) wired with existing `q4_qsa_topk_seg`, `q4_qsa_attend_v3`, `q4_gdn_decode_fused_ro_tree`, `q4_ple_conv_res_ro_tree`, and `commit_ro_verify_tree`.
  - Allocates 4.1 KiB (`qsa_tree_spec_pool_` + `d_tree_at_`) only when `MOE_TURBO_BRANCH_VERIFY=1` on single-request CUDA.
  - Extends `DFlash2Drafter::select_tree_kernel` with `BranchSelectParams` (stock defaults bit-exact when OFF; single-branch + conditional edge probabilities when `MOE_TURBO_BRANCH_VERIFY=1`).
  - Integrates `branches::Runtime` into `main.cpp` while leaving all existing linear, lookup, grammar, Leviathan, batch, and default-OFF paths untouched.

### Switch Syntax

- Default OFF: unset, `0`, `off`, `false`, `none` (zero behavior change, zero extra VRAM).
- Enable: `MOE_TURBO_BRANCH_VERIFY=1`
- Optional 4-stage diagnostic summary (stderr only): `MOE_TURBO_BRANCH_VERIFY=1,trace=1`
  - Emits two summary lines distinguishing **eligibility** (`elig_fail`, `first_elig_reject`, `post_elig`), **drafter selection** (`sel_tree`, `sel_lin`, `sel_off`, `guard_skip`, `topo_err`), **entropy gate & window budget** (`gate_depth`, `gate_ent`, `budget_small`), and **cost/rate** (`cost_rate`), plus `avg_lin`, `avg_budget`, `root_p1[avg,min]`, and `alt_p[n,avg,max]`.
- Optional sweep overrides (no rebuild needed):
  `MOE_TURBO_BRANCH_VERIFY=1,max_w=8,max_depth=2,max_branch=3,parent_cap=0.68,min_alt=0.16,sel_pen=0.72,penalty=0.08,min_gain=1.02,replace_only=1,trace=1`
- **Stress-validation-only mode (`probe=1` / `stress=1`, default OFF)**:
  `MOE_TURBO_BRANCH_VERIFY=1,probe=1,trace=1` (or combined with `parent_cap=0.90,min_alt=0.05,penalty=0,min_gain=1,probe=1,trace=1`).
  Strictly preserves every safety/eligibility boundary (`CUDA`, single-seq, `T=0`, DFlash2, GDN-RO, GPU-KV-only, full QSA ready, `<= 8`, `pos + t <= max_context`, distinct siblings, real target routing and KV/GDN/PLE/QSA adjudication) while prioritizing construction and verification of a valid non-linear single-branch tree so Gate B can confirm `branched > 0` and `alt_hits > 0` even under `fixed_costs=true`.

## 2. Incremental verification hook

The [engine preparation step](../../../upstream/prepare.py) applies
`branch-verification.patch` before `branch-probe.patch`. The exact predecessors
are pinned in [the source manifest](../../../upstream/polystrata.toml).
Use `--experiments branch-probe` only for coverage. The acceptance reader rejects
instrumented runs. A trace with `branched=0` leaves the nonlinear path untested.
Require at least one `alt_hits` entry before evaluating compaction.

## 3. Offline Verification (No GPU)

```bash
.venv/bin/python -m pytest verification/speculation/branches -v
.venv/bin/ruff check verification/speculation/branches
```

## 3. Windows 集成

`upstream/prepare.py` 自动安装头文件并应用 `branch-verification.patch`，文件摘要在 `upstream/polystrata.toml` 中维护。使用 `.\MoE-Turbo.cmd rebuild` 重新编译。根目录 CTest 的 `branch_contract` 可以单独运行。

通过 Windows 启动器或 Python 接口，在原始执行计划的 `experiments` 中选用以下策略之一。启动器清理外部同名环境变量。原生调试参数见第 1 节。

| 选择 | 用途 |
| --- | --- |
| 不指定分叉实验 | 保持默认线性验证 |
| `branch-verify` | 默认收益门槛，记录命中与提交计数 |
| `branch-stress` | 增大分叉概率，验证备选分支提交及回滚。不得用作默认配置 |

## 4. Reproducible Windows RTX 4070 Laptop 8GB Gating Suite

Run all four gates on the same binary, same weights (`Heretic-v3 UD-Q4_K_XL`), and `T=0`:

### Gate A — Default-OFF Regression & Zero-Change Check
- Run fixed-residency (`--expert-swaps 0 --resident 1408`) with `MOE_TURBO_BRANCH_VERIFY` unset vs `0`:
  - `verification.state_probe` (`state.bin`, `rows.bin`) and output token SHA-256 must be byte-identical to pre-patch baseline.

### Gate B — 16K Exactness, Rollback & Parent-Child State Commit Gate (Fixed Residency)
- Context `>= 16384` (forcing sparse QSA `pos + t > 2048` across all `pos % 4` phases!), `--expert-swaps 0 --resident 1408`, `--window 8`, `T=0`, `FP16` KV (and repeat with `Q8_0` KV and `STRATA_POLY_IDX_POOL_FP16=1`):
  - Baseline: `MOE_TURBO_BRANCH_VERIFY=0` (with `--no-draft` and linear DFlash2).
  - Diagnostic observation (no probe): `MOE_TURBO_BRANCH_VERIFY=1,parent_cap=0.90,min_alt=0.05,sel_pen=1.0,penalty=0,min_gain=1,trace=1` (compare `fixed_costs=true` vs `fixed_costs=false` and `replace_only=0` vs `1` via the new `branch-diag` breakdown!).
  - Stress-probe exactness gate (guaranteed non-linear branches + alt-branch compaction): `MOE_TURBO_BRANCH_VERIFY=1,probe=1,trace=1` (works even under `fixed_costs=true`, still strictly inside all safety bounds!).
  - Assert:
    1. `branch-diag` confirms `elig_fail == 0`, `branched > 0`, and `alt_hits > 0` (proving non-identity KV/GDN/PLE/QSA compaction executed!).
    2. Output tokens (`output_sha256`) match linear baseline **100% identically**.
    3. `verification.state_probe` (`state.bin` GDN/conv/PLE/QSA-ring/idx_pool + `rows.bin` KV rows `0..pos-1`) matches baseline without corruption or sibling leakage.
    4. CUDA Graph mode (`graphs=on`) and eager mode (`--no-graphs`) produce identical outputs and states.

### Gate C — Unsafe-Case Fail-Closed Gate
- Verify `MOE_TURBO_BRANCH_VERIFY=1,trace=1` cleanly falls back (`branched == 0`, zero errors) on:
  - Stochastic sampling (`temperature > 0`, `--leviathan`)
  - Grammar-constrained generation (JSON schema recall)
  - Batch / multi-seq (`--batch 2`)
  - HostKV / chunked KV (`--kv-block-cache 2048`)
  - Near-`max_context` boundary (`prompt_tokens = context - 4`)

### Gate D — 16K+512 Cold Single-Stream Throughput & Cost A/B Gate
- Same config as `balanced-fp16` (`Heretic UD-Q4_K_XL`, 16K cold input, 512 output, `FP16` KV, dynamic residency, DFlash2 `window=8`, `T=0`):
  - Compare `MOE_TURBO_BRANCH_VERIFY=0` vs `MOE_TURBO_BRANCH_VERIFY=1,trace=1` via `verification.acceptance compare`.
  - Measure:
    1. `committed/step` (`output_tokens / decode_steps`) and `alt_hits`, `alt_tok`.
    2. `verify_ms/step` (confirm replacing deep tail does NOT inflate verify latency or cold-expert misses).
    3. `avg_nodes` vs `avg_budget` (confirm `avg_nodes <= avg_budget <= 8`).
    4. End-to-end single-stream `decode_tps` (repeat mean and `total_tokens_per_s`) + sweep `parent_cap in {0.60, 0.68, 0.75}`, `penalty in {0.04, 0.08, 0.12}`, `max_branch in {1, 2, 3}` if initial defaults under- or over-branch.
