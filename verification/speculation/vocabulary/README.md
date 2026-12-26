# DFlash2 动态草稿词表

默认使用完整词表。`--draft-vocabulary dynamic` 只影响草稿模型的 2-bit 初筛，目标模型仍在全词表上验证候选。窄词表和宽词表使用相同的 CUDA Graph 缓冲区和启动形状。初筛范围通过设备内存传入。

## 范围切换

- `classification` 与 `sources` 从经过校验的 Qwen4 词表生成分类表，区分 ASCII、中文等非 ASCII 内容、控制词元及未知字节。
- `hysteresis` 按会话维护状态。连续确认 ASCII 后才允许收窄。进入宽词表后设置冷却期。新会话、回滚和上下文切换会重新检查状态。
- `planner` 计算行区间。默认窄区间为前 65,536 行，并保留控制词元所在的尾部区间。中文、未知输入及随机采样走完整范围。最终状态由真实提交的词元推进。
- `upstream/prepare.py` 按锁定摘要接入 `draft-vocabulary.patch`。生产计划从 `inference/execute/polystrata.py` 传递校验过的词表路径。草稿截断不能限制目标模型的输出词表或专家路由。

## 验证

`draft_vocabulary_contract` 检查分类、开关、边界和状态转换。`verification/gpu/device/screen_range.cpp` 在同一张图内切换窄、宽范围并与独立打分结果对照。

在项目目录运行两个独立进程。保持权重、KV、专家放置、请求顺序和随机种子不变。

```powershell
$common = @("bench", "--context", "32768", "--tasks", "code", "zh", "--lengths", "3072", "--limit", "256", "--warmup", "1", "--repeat", "1", "--prefix-mib", "0", "--draft", "dflash2", "--draft-screen", "--window", "8", "--resident", "1408", "--expert-swaps", "0", "--save-ids")
.venv\Scripts\python -m windows.launch @common --name vocab-full --draft-vocabulary full
.venv\Scripts\python -m windows.launch @common --name vocab-dynamic --draft-vocabulary dynamic
```

[实机对照](../../../docs/RESULTS.md#逐位核对与误差)中，固定放置的两份短样本在动态筛选后输出摘要发生变化。不同批量下的目标验证仍可能改变数值结果。在能力对照完成前保持显式选择。
