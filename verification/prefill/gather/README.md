# 预填充专家结果合并

[单请求诊断](../../evidence/rtx4070-laptop/profile12-code-prefill.json)中，原生合并内核在 21,166 个新词元上运行 1,935 次，设备累计用时约 610 ms。候选核提前发起累加缓冲读取，调整线程块覆盖范围、缓存策略和词元遍历方向。每个词元内部仍按原行序逐个执行 FP32 FMA，最后将分组和与累加缓冲相加。

同一时间最多启用一种实验。使用 `--experiments` 选择下列参数。

| 参数 | 实验内容 |
| --- | --- |
| `gather-cs` | 256 线程，流式缓存读取 |
| `gather-l2` | 256 线程，L2 策略 |
| `gather-reverse` | 反向扫描词元，保留每个词元内部顺序 |
| `gather-narrow` | 128 线程，每线程处理四个向量 |
| `gather-order` | 以词元位置重排分组索引，保留组内顺序 |

[准备入口](../../../upstream/prepare.py)把功能包放入固定版本的 CUDA 引擎。未启用、维度或对齐不满足时，仍走上游实现。修改后可运行以下检查。

```powershell
.venv\Scripts\python -m pytest verification/prefill/gather
ctest --test-dir build/contracts -R prefill_gather_contract -V
ctest --test-dir build/device-tests -R gather_check -V
```

设备测试检查结果字节、长尾、负零、非正规数、子批连续累加、回退与计数，并对交错运行取中位数。内核投影用时不计入端到端验收。真实语料还须逐题记录输入摘要、输出、状态和速度。
