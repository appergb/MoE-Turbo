# 长预填充的专家搬运

[实现](../../../inference/prefill/streaming/)复用原生专家分块和子批次计划。[适配补丁](../../../upstream/patches/prefill-streaming.patch)连接 CUDA 上传流。在 8 GB 显卡上，一批专家的部分权重可已在锁页内存，另一部分仍需通过普通主机内存中转。

上传线程先提交锁页区的直接传输，再让主机线程整理其余权重。主线程继续在计算流上执行上一批专家。槽位收到消费完成事件后才可覆盖。跨层预读需要确认下一层的实际分块计划，发生溢出时回退。运行时不改变路由、权重、专家累加顺序和输入位置。

## 调度对照

默认关闭。以下策略互斥，不能与 `aggregate-ring` 同时启用。

| 实验 | 目的 |
| --- | --- |
| `stream-experts` | 保持原有暂存区大小，开启混合内存搬运和跨层预读 |
| `stream-local` | 只在同一层内重叠传输 |
| `stream-no-kick` | 关闭额外的 WDDM 事件查询 |
| `stream-compact` | 仅在原生暂存区已经符合上限时使用混合搬运 |

先用 `stream-trace` 查看 `prefill_streaming` 计数，确认窗口数、分块类型和主线程等待。测速时去掉诊断选项。单窗口与多窗口的结果分开列报。

[分组保护](../../../upstream/patches/stream-parity.patch)要求原引擎已经采用环形分块，并沿用其排序、槽数、步长和容量。未锁页的整层分组会显示 `bypass=whole_layer`。显存上限与实际暂存区冲突时显示 `bypass=cap`。回退只能证明原生路径可用。验证预取必须另查 `layers`、`chunks` 与实际搬运的字节数。

## 回归范围

`streaming_contract` 验证主机状态机与并发顺序。`streaming_device_check` 在 CUDA 设备上检验上传内容、槽位所有权和事件衔接。执行完整模型时还要核对各请求的输入摘要、生成 ID 和状态，参见[实测记录](../../../docs/RESULTS.md)。
