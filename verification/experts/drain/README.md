# 冷专家 Wave 调度的按需细粒度收尾 (`cold-drain`)

默认关闭的新候选，只接管生产 `cold-wave` 已生效的原始 Q4_K/Q5_K/Q6_K 路径：
在共享 `Workers` 线程池上用 **按 P/E 核服务能力自适应的块大小** 和
**引导式最后一波细化** 领取行单元，缩短 GU + Down 串行等待和慢线程拖尾。不修改
各行数值顺序、专家/词元累加顺序、路由、精度、屏障或 hidden 就绪协议。

## 原有分工

`--threads 16` 时由 15 个常驻线程和一个调用线程共同执行。Gate 和 Up 每次领取 4 至 32 行，下投影通常每次领取 16 行。最后几个专家交给较慢核心时，GPU 可能等待 CPU 完成。本实验保留行内点积和累加顺序，只调整线程领取的行数。效果取决于频率、内存带宽和任务分布。

## 新调度做什么

`inference/experts/drain/{policy,plan,runtime}.hpp` + `cold-drain.patch`：

1. **行单元与按需抢任务**：把 GU 的 `n_ff` 行和 Down 的 `n_embd` 行按
   `fine` 行（默认 8；可选 4/16）切成连续单元。每次领取只做一次
   `fetch_add(relaxed)`，返回唯一区间并裁剪到总单元数；无计时、无 CAS 循环、无每
   单元遥测原子（`trace=1` 才开低负载计数）。单元按 run 边界切段执行；每段只计算
   自己的行区间，输出写入互不重叠。
2. **P/E 服务能力自适应块大小**：`runtime.hpp` 在首批惰性构造一次 Windows
   `GetLogicalProcessorInformationEx(RelationProcessorCore)` 拓扑缓存；
   每个 wrapper 入口用 `GetCurrentProcessorNumberEx` 判断当前是否 E 核（只读一次，
   不在每任务里查询）。快/P 核领取原粗块（GU `per` 行、Down `d_per` 行）；
   慢/E 核领取 `fast/slow_div`（默认 1/2）大小的块，使快慢核单块墙钟时间接近，
   慢核不再拿着与快核同样大的尾块拖住屏障。同构 CPU 上所有块保持原粗粒度。
3. **动态细粒度最后一波**：当某阶段剩余未领取单元不超过
   `participants * fast_chunk * tail_factor`（默认 `participants=workers.threads()`、
   `tail_factor=1`；GU 约最后 1 个专家 run、Down 约最后 1/8 输出行）时，所有线程
   的领取块自动缩为 1 个单元（默认 8 行）；快核多领、慢核少领，由实际服务能力
   自然分摊剩余工作。无需静态预留核心或固定 cut-off。
4. **屏障与依赖安全**：仍用一次 `Workers::run(participants, wrapper)` 调用；每个
   wrapper 重复领取 GU 单元直到队列空，再领取 Down 单元。GU 的最后一个段用
   `leftp[u].fetch_sub(units, acq_rel) == units` 触发与原来相同的
   `publish_hidden`；Down 仍用 `wait_hidden`/acquire。由于 GU 单元全部被领取后
   Down 才进入队列，且未领取单元由仍在运行的 wrapper 完成，不产生死锁；`Workers::run`
   的 `b.left`/`busy_` 屏障原样等待全部 wrapper 结束。
5. **数值顺序不变**：`gu_rows(slot,r0,r1,units)` 与原 `gu_task` 使用同一
   `products`/balance 内核调用序列和同一行区间；`down_rows(r0,r1)` 与原
   `down_task` 使用同一按 4 行分块和专家顺序求和。拆分边界都落在 `fine` 的整数倍
   （默认 4/8/16 行），每个输出行的门控/升维/降维计算、激活顺序和 `one[]` 专家
   求和顺序与原来逐位一致。关闭时 `gu_task`/`down_task` 仍按原 task 编号调用
   `units=1` 的同一路径。

### 开关与回退

`MOE_TURBO_COLD_DRAIN`（严格解析，首次缓存；非法值回退关闭）：

| 值 | 行为 |
| --- | --- |
| 未设置 / 空 / `0` / `off` / `false` / `no` | 关闭，原路径 |
| `1` / `on` / `drain` / `true` / `yes` | 启用自适应单元调度 |
| `observe` / `obs` / `shadow` | 只按计划计算并记录单元/块统计，不改变路径 |

可选键（逗号分隔，重复/未知/空值关闭）：

- `fine=4|8|16`：基础行单元（默认 8；需整除 `n_ff`、`n_embd`、`per`、`d_per`，
  否则计划无效回退）。
- `slow=1..4`：快/慢核块大小除数（默认 2；`1` 关闭 P/E 块差异）。
- `tail=0..4`：最后一波窗口乘数（默认 1；`0` 关闭细化）。
- `gu=0|1` / `down=0|1`：分别隔离两阶段的自适应（默认都开；关闭某阶段时该阶段
  使用原粗块且无细化）。
- `trace=0|1`：低负载每领取/每 worker 计数（默认关；生产 On 模式无每任务原子）。

钩子只在 `wave == true` 时进入（`wave` 本身已排除 late/wait/meanwhile/LUT/TMAC/
NVFP4/ungated/capture/team，并限定模型形状/类型）；额外要求 `!same_ra && !stripe`
（runahead/stripe 开启时直接走原 wave）。检测到 `MOE_TURBO_WORKER_TAIL` 或
`MOE_TURBO_COLD_RUNAHEAD` 非空时 `probe_enabled()` 返回 false，让既有 tail/runahead
路径独占，避免两套领取策略叠加；其余 wave 不满足或计划形状不合法的调用全部精确
回退原 `run_wave`。关闭时只增加一次 `wave && probe_enabled()` 判断。

### 计数与单位

退出时若环境开启且无 legacy 冲突，打印一行 `moe-turbo: cold_drain ...`：

- `calls` / `active_calls` / `invalid`：进入 drain 探测、实际启用、计划无效次数
  （每次 `cpu_experts` 调用最多几条 relaxed 计数）。
- `gu_units` / `down_units`、`gu_fast` / `gu_slow`、`gu_tail_units` 与 down 对应项：
  每次实际（或 observe 计划）累加的单元总数、P/E 单元块和细化阈值。
- 仅在 `trace=1` 时：`gu_claims` / `down_claims`（每次 `fetch_add` 领取区间数）、
  `slow_workers` / `fast_workers`、`slow_claims` / `fast_claims`、
  `gu_done` / `down_done`、`slow_done` / `fast_done`（领取单元数，用于无误差核对）。

## Windows 验证

在已构建原生后端的测试机运行 `cold_drain_contract` 与 `cold_drain_parity`。后者将相同输入交给原调度和细粒度调度，比较输出字节、线程池提交和回退路径。测试实例使用四个 worker，真实模型运行的线程数由计划指定。

记录计划时，在 `cold-wave` 上增加 `drain-observe`。观察实际分工时使用 `cold-drain` 和 `drain-trace`。正式测速去掉 `drain-trace`。可分别切换 `drain-fine`、`drain-coarse`、`drain-uniform`、`drain-static`、`drain-gate`、`drain-down`。不支持的层或行数回到原调度。核类型辨识失败时仍有动态领取机制。

工作单元数只能用于验证覆盖范围。更小的分块增加领取次数，实际延迟应从同一输入的冷前缀与单请求输出测量。参见[实机记录](../../../docs/RESULTS.md)。
