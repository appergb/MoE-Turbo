# 首次 Decode 专家预取次序（`residency-bootstrap`）

## 1. 原始数据与当前策略诊断

固定时序 `fixed13` 对照（`.work/reports/fixed13-origin.jsonl`，16,384 输入 /
512 输出，请求 2，诊断 trace）解码 4,790.3 ms（106.88 tok/s）。按 `decode_window`
事件累计：

| 区间 | 输出词元 | 解码耗时 | 占全解码 | 备注 |
| --- | ---: | ---: | ---: | --- |
| 前 3 个窗口 | 67 | 804.3 ms（11.9 ms/tok） | 16.8% | 前 24 词元窗口 268.3 ms，H2D 1.268 GB，`swapped_experts=448`（窗口 7 个 step，含 loan/swap 发布计数）；前 3 窗 H2D ≈2.43 GB |
| 前 6 个窗口 | 154 | 1,585.1 ms（10.3 ms/tok） | 33.1% | 占约 30% 词元却占 1/3 时间；后 358 词元 3,205 ms（8.95 ms/tok） |
| 全部 | 512 | 4,790.3 ms | 100% | 前 128~154 词元是明确冷启动等待区 |

`fixed13` 计划含 `residency-epoch`（`loan_batches=1, loan_init=0`）与 CUDA
aggregate async return。`end_read()` 归还的 598 个专家分 10 个 64-专家批由
`loan_ret_.worker` 在 `up_` 上异步搬运，epoch 每步最多发布一批；归还条目的
顺序直接决定首批 64 个专家是哪些。

当前 CUDA 路径的返还选择/次序（冻结基线 `engine/src/poly/engine.cpp`
`grow_cache()`）：

```cpp
double used = prior_[i] + use_[i];
if (use_async_loan) {
    if (i < prompt_use_.size()) used += 10.0 * prompt_use_[i];
    if (i < recent_.size()) used += recent_[i];
}
cands.push_back({il, e, used / L.slot_bytes});
```

但 `prompt_use_` 只在 `if (pool_)` 时累加；专门的 `end_read_prompt_use_`
只在 Metal 的 `metal_end_read_reseed_enabled()` 下记录。因此 CUDA 固定配置的
异步返还排序主要依赖内置 `prior_` + 跨请求累计 `use_` + `recent_`，没有把
**当前请求 prefill 的真实路由**单独作为排序依据，且历史/预热请求会影响选择与
前缀次序，不符合“不跨请求泄漏 prompt”的设计目标。

上游 `MTHOT` 记录中，槽位非空记为 1。下表为三个记录中每轮按使用次数加权的 GPU 驻留率，再对观察轮次取平均。最后一列只统计尚未驻留的不同专家。

| 路由记录 | 轮数 | 验证行数 | 前 16 轮驻留率 | 全程驻留率 | 前 16 轮平均冷专家数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| routed-code-01.mthot.gz | 173 | 684 | 54.39% | 70.34% | 372.75 |
| routed-code-pure.mthot.gz | 166 | 641 | 66.94% | 78.02% | 256.00 |
| routed-zh-01.mthot.gz | 206 | 637 | 54.41% | 66.70% | 244.62 |

[因果重放](../../../evidence/rtx4070-laptop/early-routing14c.json)只用之前的轮次预测下一轮。每轮先打分、后更新，每条记录只学习一次。每层打分，再按层轮转取前 128 或 598 个不同专家。下表记录它们覆盖下一轮实际专家集合的比例。日志缺少轮内先后顺序，故同轮按末行折算衰减。

| 预测 | code-01 @128 / @598 | code-pure @128 / @598 | zh-01 @128 / @598 |
| --- | ---: | ---: | ---: |
| 历史频数 | 0.123 / 0.390 | 0.119 / 0.374 | 0.121 / 0.376 |
| 衰减 16 行 | 0.142 / 0.449 | 0.143 / 0.444 | 0.150 / 0.446 |
| 衰减 32 行 | 0.136 / 0.434 | 0.137 / 0.426 | 0.144 / 0.435 |
| 衰减 64 行 | 0.131 / 0.420 | 0.130 / 0.405 | 0.138 / 0.419 |
| 仅上一轮 | 0.077 / 0.395 | 0.080 / 0.403 | 0.088 / 0.410 |

在这三份解码记录中，16 行衰减的下一轮去重召回最高。这个结果不能证明预填充后的第一轮也适用，更不能换算为缓存命中率或推理速度。

## 2. 候选：只改异步归还条目的搬运先后

`MOE_TURBO_RESIDENCY_BOOTSTRAP` 默认关闭。启用后：

1. `Engine::read()` 首次进入一个请求的 prompt 时 `begin_prompt(n_layer, n_expert)`
   清空并开始当前请求的观测；同一请求的多段 `read()` 继续累计。`end_read()`
   作用域结束（含异常/提前返回）或 `reset()` 时清空，绝不跨请求保留。
2. 在三处 prefill 真实路由计数循环后（`moe_rows`、`moe_rows_agg`、
   `cuda_moe_rows_agg`）调用 `observe_layer(il, rows, ids, n_used)`，只读取
   router 选出的专家 ID（`id`），对每层每个专家维护：
   - `count`：确定性整数衰减频数；
   - `epoch`：上次写入的半衰期纪元 `row / half_rows`。
   每遇到新纪元右移 `count >>= (epoch - last_epoch)`；读取分数时再按
   `last_prompt_epoch = (rows_seen - 1) / half_rows` 衰减，`shift >= 32` 归零。
   无浮点、无时间戳、无随机数、无 prompt 文本/词元/权重读取。行号按层单调
   累计，跨 prefill 分块/窗口保持同一坐标系。
3. 在 `grow_cache(..., later=true)` 构造完既有 `loan_ret_.entries`（已选定专家、
   已分配 `slot` 指针、已置 `coming_`）之后、`begin_async_loan_return()` 之前，
   调用 `reorder_loan_entries(entries)`：
   - 仅对现有 entries 按 `(score DESC)` 做**稳定**排序；同分保持原顺序，保证
     确定性。每个 entry 的 `il/e/slot/mirror/mapped` 原样随条目移动，**不改变
     选中集合、槽位指针配对、批次数、每批 64 专家、总字节数、VMM 映射、路由、
     权重、内核算术、epoch 发布规则或同步点**。
   - `observe` 模式只计算计划、统计与前后 FNV 摘要，完全不修改 entries，适合
     先做隔离诊断/对照；`0/off` 不构造运行时对象。
   - 未命中时安全回退并保留原顺序：无当前 prompt 观测、行数不足、空 entries、
     形状超界（>48 层或 >256 专家）、全零分、重复调用、分配失败异常、以及
     `end_read` 未走到异步 loan 分支（`NoLoanPath`）。专家未在 loan 中时仍由
     原有真实路由 bell/CPU/swap 补齐（未改变任何路由或回退链）。
4. 不新增任何设备同步、GPU 内存、线程或 CUDA 调用；只在主机主线程操作。

### 环境参数（严格 fail-closed）

`MOE_TURBO_RESIDENCY_BOOTSTRAP`：

- 未设置/空/`0`/`off`：关闭（默认，Engine 不构造 runtime，热路径仅判空指针）。
- `1`/`on`/`order`：启用归还重排。
- `observe`/`obs`：仅观测/计划，不修改条目。
- 逗号键值：
  - `mode=off|observe|order|1|0`
  - `half_rows=N`（别名 `window=N`、`half=N`），1..4096，默认 **32** 行
  - `min_rows=N`，0..65536，默认 **1** 行（低于此值回退并计数）
- 非法/重复 mode/越界/未知键整体失效回退关闭。

### 预算与计数单位

- **主机状态预算**：每 `(layer, expert)` 8 B（`uint32 count + uint32 epoch`）；
  40×256 = **81,920 B**，上限 48×256 = **98,304 B**；仅启用时分配，无 GPU/显存预算。
- **观测计算预算**：每个 prefill 路由选中的专家 ID 一次整数更新；16,384 词元
  40 层 ×8 专家/层 = **5,242,880 次更新**（另每层每行一次整数除法求纪元）；
  禁用时三个 hook 仅指针判空，无额外循环/原子/分配。
- **排序预算**：每次归还 O(N log N)（N 为既有 loan entries，固定配置 598）+
  O(层×专家) 扫描；不发生设备同步。
- **退出汇总（stderr）**
  `moe-turbo: residency_bootstrap mode=... half_rows=... min_rows=... state_bytes=...
  requests=... prompt_rows=... picks=... plans=... planned_entries=...
  planned_moved=... planned_first64=... applied=... applied_entries=...
  applied_moved=... applied_first64=... noop=... observe=... fallback=...
  last_rows=... last_picks=... last_distinct=... before_fnv=... after_fnv=...
  fallbacks={reason:count,...}`
  单位：`requests`=prompt 请求数；`prompt_rows`=各请求每层 prompt 行数之和（行）；
  `picks`=观测到的 router 选中专家 ID 次数（次）；`planned/applied_entries`=归还
  专家条目数（专家）；`moved/first64`=位置变化条目数（专家，first64 为前 64 位）；
  `noop`=计划移动 0 条；`observe`=只观测计划数；`fallback`=回退钩子次数（按
  `bypass_name` 分项）；`state_bytes`=主机状态字节；`distinct`=最后计划中
  非零衰减分专家数（专家）。

## 3. 文件与补丁

- `inference/experts/residency/bootstrap/policy.hpp`：严格环境解析、模式/旁路名、预算常量。
- `inference/experts/residency/bootstrap/runtime.hpp`：纯主机跟踪器、确定性衰减、
  稳定重排、FNV 摘要、遥测/退出报告。
- `upstream/patches/residency-bootstrap.patch`：仅修改 `engine.hpp` / `engine.cpp`：
  - 构造/析构（启用时构造、退出打印汇总）、`reset()` 清理；
  - `read()` 首次进入 prompt 调 `begin_prompt`（异常守卫 `abort_prompt`）；
  - `end_read()` 作用域守卫 `end_prompt`；
  - `grow_cache()` 异步 loan 分支调 `reorder_loan_entries`（异常回退 `note_failure`）；
  - 三处 prefill 路由计数循环后 `observe_layer`（`moe_rows`/`moe_rows_agg`/`cuda_moe_rows_agg`）。
- `verification/experts/residency/bootstrap/contract.cpp`：离线主机合约（解析、衰减、
  纪元边界、稳定排序、槽位配对/多重集不变、observe 不变性、全部旁路原因、
  跨请求隔离、前 64 位/移动计数、退出格式）。
- `verification/experts/residency/bootstrap/trace_eval.py`：只读 `MTHOT` 行的
  因果反事实重放工具（隐私过滤、非硬件速率结论）。
- `verification/experts/residency/bootstrap/test_bootstrap_slice.py`：pytest
  （布局/LF/主机-only、C++17/C++20/ASan+UBSan、合成 trace 隐私检查、
  冻结基线副本补丁正反向 `--check --whitespace=error`）。

## 4. 构建和复测

`upstream/prepare.py` 已在锁定的依赖上挂接补丁。主机测试为 `residency_bootstrap_contract`。实验开关四选一，可与 `residency-epoch` 叠加。

| 名称 | 作用 |
| --- | --- |
| `loan-observe` | 只记录候选顺序和变动计数 |
| `loan-recent-16` | 每 16 行衰减 |
| `loan-recent` | 每 32 行衰减 |
| `loan-recent-64` | 每 64 行衰减 |

从仓库根目录执行 `python -m verification.experts.residency.bootstrap.trace_eval` 并附上三个 `.mthot.gz` 文件，可复算表格。验证命令为 `python -m pytest verification/experts/residency/bootstrap -q`。

实机需要同时启用预填充临时借用空间、异步归还和自动选择驻留数。固定驻留数可能根本不会触发归还，须核对 `plans`、`applied_entries` 和 `planned_first64`，再分析结果。不同归还时机可能改变同一专家在哪个设备执行，应检查输出和内部状态。
