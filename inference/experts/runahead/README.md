# Cold-Expert Runahead (`inference/experts/runahead`)

Opt-in, zero-allocation, lock-free CPU cold-expert DRAM latency hiding and next-layer
multi-candidate LLC runahead for the Bell doorbell cold-expert path.

## Guarantees

- **Default OFF**: `MOE_TURBO_COLD_RUNAHEAD` unset or `0` leaves stock execution untouched.
- **Bit-exact math & routing**: purely advisory read-only `_mm_prefetch` hints; never alters
  router picks, cold/hot VRAM residency ownership, execution order, or FP32 reduction order.
- **Physical-mapping safety**: rejects VRAM-resident experts (`L.slot[e] != nullptr`), T-MAC LUT
  experts, `pool_`/`stage_uncached_`/`soft_mmap_`/`host_dropped_` entries, and any mmap-backed
  range not strictly contained inside a live mapped `FileView`.
- **Zero foreground stall / zero extra locks**: next-layer hints publish post-`bell->ack` into a
  quad-buffered lock-free `RunaheadChannel` on `Workers` and preempt within `<= 16` cache lines
  when the next foreground batch arrives.

## Environment Switch (`MOE_TURBO_COLD_RUNAHEAD`)

| Value | Effect |
| --- | --- |
| unset / `0` / `off` | Disabled (default) |
| `1` / `on` / `both` | Enable both next-layer idle-gap LLC runahead and same-layer DRAM hiding |
| `next` | Next-layer multi-candidate idle-gap LLC runahead only (A/B isolation) |
| `same` | Deterministic same-layer GU/down DRAM hiding only (A/B isolation) |

Optional comma-separated overrides (fail-closed on invalid syntax/range):

```text
MOE_TURBO_COLD_RUNAHEAD=1,k=4,budget_kib=4096,expert_kib=1280,readers=6,hint=t2,min_hit=25,window=32,cooldown=80,trace=1
```

| Key | Range / Values | Default | Meaning |
| --- | --- | --- | --- |
| `mode` | `off\|both\|next\|same` | `both` (when enabled) | Active mechanisms |
| `k` / `candidates` | `1..8` | `4` | Max next-layer cold candidates per layer |
| `budget_kib` | `64..16384` | `4096` | Max speculative bytes planned per layer gap (KiB) |
| `expert_kib` | `64..4096` | `1280` | Max bytes per candidate (KiB) |
| `readers` | `1..32` | `6` | Max concurrent idle-gap worker readers |
| `hint` | `t2\|t1\|t0\|nta` | `t2` | Next-layer cache hint (`t2` = LLC/L3) |
| `same_hint` | `t1\|t2\|t0\|nta` | `t1` | Same-layer cache hint (`t1` = L2+L3) |
| `min_conf` | `1..16` | `2` | Minimum predictor confidence score |
| `down` | `0\|1` | `0` | Also include `down` in next-layer idle-gap budget |
| `pinned_only` | `0\|1` | `0` | Restrict next-layer hints strictly to `mirror`/`bulk_pin` |
| `p_priority` | `0\|1` | `1` | Hybrid-core P-core priority for idle-gap reader slots |
| `same_gu_kib` | `0..64` | `8` | Same-layer GU jump / next-expert stripe cap (KiB) |
| `same_wave_kib` | `0..512` | `128` | Same-layer GU-to-Down wave-0 warm-up cap (KiB) |
| `same_down_kib` | `0..32` | `8` | Same-layer Down `u -> u+1` paced L2 cap per expert (KiB) |
| `min_hit` | `0..100` | `25` | Circuit-breaker min hit rate % (`0` disables breaker) |
| `window` | `4..512` | `32` | Resolved candidates per circuit-breaker window |
| `bad_windows` | `1..16` | `2` | Consecutive low-hit windows before tripping Open |
| `cooldown` | `1..1024` | `80` | Initial Open cooldown in layers (exponential backoff to `640`) |
| `probe` | `4..128` | `16` | Half-open recovery probe candidate count |
| `trace` | `0\|1` | `0` | Emit summary line on engine teardown |

## Slice Architecture

- `domain/types.hpp` — POD config, backing view, plan, segment, and conserved stats (`issued == hit + waste + pending`)
- `domain/ports.hpp` — `PrefetchSink`, `BackingResolver`, `PreemptSignal`, and portable `HardwarePrefetchSink`
- `adapters/env_config.hpp` — MSVC `_dupenv_s`-safe fail-closed env parser + RAII test override
- `predictor/multi_row_history.hpp` — Allocation-free multi-row EWMA/recency + 2-way cross-layer predictor
- `guard/circuit_breaker.hpp` — 3-state (`Closed`/`Open`/`HalfOpen`) circuit breaker + soft throttling
- `guard/validator.hpp` — Strict cold/physical-mapping validator, coalescer, and per-step dedup
- `execution/channel.hpp` — Quad-buffered lock-free preemptible `Workers` idle-gap channel
- `execution/same_layer.hpp` — Deterministic same-layer GU/down DRAM latency hider
- `runtime.hpp` — Single Composition Root (`ColdRunaheadRuntime`)
