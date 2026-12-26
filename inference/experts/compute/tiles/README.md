# GPU Q4_K-Family Grouped MoE Tiles (`MOE_TURBO_Q4_TILES=1`)

Toggleable CUDA SM80+ optimization candidate for the routed-expert GPU grouped kernels
(`poly_gu_fused_kernel` and `poly_down_lds_kernel`) in `engine/src/poly/moe_grouped.cu`.
Default **OFF**; opt in with `MOE_TURBO_Q4_TILES=1`.

## 1. Profile Evidence (`verification/evidence/rtx4070-laptop/profile-kernels.json`)

On the RTX 4070 Laptop 8 GB (`sm_89`, 36 SMs, measured VRAM D2D `237.45 GB/s`, 32 MiB L2)
running Qwen4-35B-A3B Heretic UD-Q4_K_XL (`n_embd=2048, n_ff=512, n_used=8, n_expert=256`,
40 layers: 24 layers `Q4_K` gate/up + `Q6_K` down, 16 layers `Q5_K` gate/up + `Q5_K` down;
`Q4_K_Pure` uses `Q4_K` + `Q4_K` on all 40 layers):

| Kernel (`moe_grouped.cu`, baseline `NT=256, MAX_CN=4`) | Calls | Total ms | Mean us | Max us |
| --- | ---: | ---: | ---: | ---: |
| `poly_gu_fused_kernel<12 (Q4_K), 256, 4, false>` | 1,632 | 133.11 | 81.56 | 177.28 |
| `poly_gu_fused_kernel<13 (Q5_K), 256, 4, false>` | 1,088 | 92.48 | 85.00 | 165.37 |
| `poly_down_lds_kernel<14 (Q6_K), 256, 4, false>` | 1,632 | 90.70 | 55.58 | 103.81 |
| `poly_down_lds_kernel<13 (Q5_K), 256, 4, false>` | 1,088 | 57.66 | 53.00 | 106.91 |
| `MAX_CN=1` single-token calls (`12/13` GU + `14/13` DN) | 160 | 4.75 | 20.7–41.7 | 52.16 |
| **Total GPU routed-expert compute** | **5,600** | **378.70** | — | — |

Routed-expert GPU compute accounts for **21.6%** of `kernel_union_ms` (`1756.66 ms`).
Real routing traces (`routed-code-01.mthot.gz`) show:
- Average `cn` per GPU expert group is `1.90` (`51.7%` at `cn=1`, `76.4%` at `cn<=2`, `5.0%` at `cn=5..8`).
- At `cn=1..2`, `Q4_K` (`0.5625 B/weight`) has arithmetic intensity `< 7 OP/byte`, far below SM89's
  `dp4a` compute roof (`~160 OP/byte`). Tensor Core `m16n8k32` was deliberately **rejected** because
  (a) it fuses all 32 elements of a sub-block in `int32` before scaling and therefore breaks bit-exact
  parity with baseline's 8-element per-lane `float` accumulation, and (b) it wastes 75%–87.5% of
  its `N=8` columns at `cn=1..2`.

## 2. Root Causes Targeted & Design

On SM89 with 36 SMs (`sm_nt512_tier()` requires `mp >= 64`, so RTX 4070 Laptop always runs `NT=256, MAX_CN=4`),
baseline `moe_grouped.cu` loses efficiency to five concrete microarchitectural bottlenecks, all addressed
while keeping **0-ULP bit-for-bit parity**:

1. **Coalesced vectorized cooperative weight loads (`__ldcg` L2-cached / L1-bypass)**:
   - Baseline `Split<12/13/14>::load` issues 8–14 narrow `LDG.U16`/`LDG.S8` loads per row per step
     via `get_int_b2`, `k_scale_min`, and byte-wise `Q6_K` scale reads.
   - `TileCodec<12>` (`Q4_K`, 144 B/block): 1× `LDG.64` (`uint2` covering all 128 B of `qs` contiguously,
     reconstructed via 1× `__shfl_xor_sync(..., 1)`) + 1× `LDG.32` (`dm` + `scales[12]` across each 4-lane quad).
     **2 loads/row instead of 8.**
   - `TileCodec<13>` (`Q5_K`, 176 B/block): 2× `LDG.64` (`qs` + `qh`) + 1× `LDG.32` (`dm` + `scales[12]`).
     **3 loads/row instead of 12.**
   - `TileCodec<14>` (`Q6_K`, 420 B per 2-block pair = 105 `uint32_t`): 4× coalesced `LDG.32` +
     `__shfl_sync` + `__funnelshift_r(..., 16)` for block 1 at byte offset +210.
     **4 loads per 2-block pair instead of 14 narrow loads.**
2. **Precomputed activation fragments shared across row pairs**:
   - Loads `block_q8_1` (`u`, `d8`) and computes weight-independent `dot2 = dp4a(0x01010101, ...)` once per
     `(step, token)` and reuses it across both rows (`w0`, `w1`) in each warp pass.
3. **Full software pipelining across `k`-steps, row passes `p -> p+1`, and SMEM activation staging**:
   - Pass-0 step-0 weight loads are issued *before* vectorized `int4` staging of `xq`/`hq` into shared memory
     and `__syncthreads()`.
   - Within every pass, the next `step` (or `(p + 1, step = 0)` on the final `step` of pass `p`) is prefetched
     into the dead `raw_cur` registers immediately after unpacking, hiding GDDR6 latency across both the token
     dot loop and `warp_sum` — particularly critical for `n_ff=512` down projections where `steps == 1`.
4. **`MAX_CN = 8` for `n_tok >= 5` + register-compact `cn` loop + `__launch_bounds__(256, 4)`**:
   - Eliminates double-pass weight re-reads and hot-expert CTA stragglers when `cn = 5..8` in DFlash2 window 5..8
     (dynamic SMEM is 18 KiB for `n_embd=2048` and 4.5 KiB for `n_ff=512`, capped to `MAX_CN=4` when
     `n_in > 2048` so per-CTA SMEM stays `<= 20 KiB` dynamic for `>= 4` CTAs/SM on SM80/86/89/120).
   - Replaces the 4/8-way `switch (cn)` template duplication with `#pragma unroll` + `if (j >= cn) break;`
     keeping accumulators in scalar SSA registers with no switch code-size blowup.
5. **Coalesced `down` epilogue stores**:
   - Deposits the 64 warp-reduced floats per token into `s_out[MAX_CN][64]` (1–2 KiB) and writes out with
     64 contiguous threads (`2× 128 B` coalesced transactions/token instead of 64 scalar lane-0 stores).

### Exactness & Safety Invariants

- **Formula & reduction order**: Identical `dp4a` operands, `vec_dot_q4_K` / `vec_dot_q5_K` / `Split<14>`
  float expressions, ascending `k` loop-carried accumulation (`s0[j] += ...`), 32-lane `warp_sum` XOR tree
  (`16, 8, 4, 2, 1`), SwiGLU + clamp + `q8_1_quant` epilogue, and `cpu_placeholder` handling.
- **Safe fallback**: Disabled by default (`MOE_TURBO_Q4_TILES != "1"`). Safely falls back to baseline
  `poly_gu_fused_kernel` / `poly_down_lds_kernel` on HIP, `< sm_80` devices or `< sm_80` compiled PTX,
  unsupported quant types, odd superblock counts (`n_in % 512 != 0`), invalid dimensions, or misaligned
  `up_off`/`down_off`/`xq`/`hq`. Misaligned individual `table[e]` pointers fall back cleanly in-kernel.
- **Independent GU/DN dispatch**: If only one of GU or DN is eligible (e.g. mixed quant types or asymmetric
  `n_embd`/`n_ff`), the eligible phase uses `q4_tiles` and the other runs the exact baseline dispatcher.

## 3. Files in This Slice

- [policy.hpp](policy.hpp) — pure C++20 switch (`MOE_TURBO_Q4_TILES=1`), eligibility predicates, `chunk_nt`
  selection, test-only override (`set_override`), and atomic launch telemetry (`gu_launches`, `down_launches`,
  `fallback_gu_launches`, `fallback_down_launches`).
- [layout.hpp](layout.hpp) — portable `__host__ __device__` cooperative load/unpack index math shared by
  the CUDA kernel and the offline host verification test.
- [q4_tiles.cuh](q4_tiles.cuh) — SM80+ CUDA kernels (`q4_tiles_gu_kernel`, `q4_tiles_down_kernel`),
  device readiness probe (`ensure_q4_tiles_ready`), and `try_launch_q4_tiles` dispatcher.
- `upstream/patches/q4-tiles.patch` — 9-line minimal hook patch on `engine/src/poly/moe_grouped.cu`
  (input SHA-256: `a9842099b1d75ad2d12dc1e69f3a05ca843b9bf9ccc24a0dd8079ab22521c7df`).
- `verification/gpu/device/tiles_offline_test.cpp` — offline host test (policy + 2,196 32-lane simulated
  bit-exact `Q4_K`/`Q5_K`/`Q6_K` row checks).
- `verification/gpu/device/tiles_check.cpp` — C++20 GPU device parity & CUDA Graph replay test + timing bench.
- `verification/gpu/device/tiles_check.cu` — standalone CUDA GPU loader unit test + misaligned-blob + graph replay check.

## 4. 集成与回退

安装器通过 `upstream/prepare.py` 注册增量补丁，并把该目录的头文件安装到固定版本的引擎。修改后运行 `.\MoE-Turbo.cmd rebuild`。生产计划默认关闭分块。测试时在现有 `experiments` 数组中增加 `q4-tiles`，或者给原生基准传入 `--experiments q4-tiles`。回退时从计划中移除该项并重新启动实例。Python 执行器会清理外部环境中的 `MOE_TURBO_*`，直接运行原生二进制时才使用 `MOE_TURBO_Q4_TILES=1`。

## 5. 验证

在安装 MSVC、CUDA 和 CMake 的项目目录中，用相同的架构构建引擎和设备测试。以下示例针对 RTX 4070 Laptop。

```bat
call .work\tools\msvc\setup_x64.bat
cmake -S verification\gpu\device -B build\device-tests -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89-real
cmake --build build\device-tests --parallel 4
ctest --test-dir build\device-tests -R tiles_check -V --output-on-failure
```

- `tiles_offline_contract` 是根目录 CTest 中的 32 通道布局检查。离线检查只验证元素寻址、重排和适用条件。
- `tiles_check_0`、`tiles_check_1` 在相同输入下比较专家输出、累加残差、前后保护区和图重放。残差上传与初始化共用同一个非阻塞流。
- `tiles_check_cuda` 附加验证设备端加载、分块命中计数、表指针偏移两字节的回退。基线使用相同字节的自然对齐副本。Q4_K 和 Q5_K 的未对齐路径按两个 16 位分量读取缩放头，禁止直接加载 32 位的 `half2`。
- 实机验证还需同时检查 `kernel_dispatch` 的触发统计和同精度状态快照。设备测试的微秒数与单请求吞吐分别记录。
