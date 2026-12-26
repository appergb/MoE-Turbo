# 聚合预填充的分批上传

目标场景是主存同时容纳专家和 PLE 映射页，无法再为大批专家维护独立锁页镜像的机器。原生 `Engine::cuda_agg_ring_nonblocking_stage()` 在没有镜像时会关闭分批暂存，整层专家传完才能继续。实验路径把固定顺序的计算子批拆成有界传输段，复用原有的两块主机锁页缓冲区。

## 顺序与生命周期

- 真实路由确定每个专家的行数。按上游 `plan_cuda_agg_subbatches` 给出的顺序构建连续切片，分段输出仍放入原先的行偏移。完成同一子批后，使用原有的聚合顺序进行 FP32 加和。
- 一个工作线程准备后续段并提交给上传流。上传流等待槽位释放事件，计算流等待对应的就绪事件。主线程发出释放事件后才允许下一代任务复用该槽位。
- WDDM 下通过事件查询推进提交，不用忙等替换依赖。取消、异常、非聚合层切换和窗口结束时先停止提交，等待工作线程退出对应任务，才可重用宿主指针。
- 检查剩余显存、每槽容量、上传流和锁页暂存。没有可用资源、全量驻留、已经启用原生镜像流水线等情况沿用原路径。代码见 [资格检查](../../../inference/prefill/aggregate/eligibility/gate.hpp) 和 [调度](../../../inference/prefill/aggregate/pipeline/async_ring_scheduler.hpp)。

## 复测

用 `.\MoE-Turbo.cmd rebuild` 安装当前源码。默认关闭。在同一个执行计划中添加或移除 `aggregate-ring` 实验项，启动器对应设置 `MOE_TURBO_AGG_ASYNC_RING=1,trace=1`。选取 `pin_mib=0`、`bulk_pin_mib=0`、`aggregate_stages=3`，分别测试 `aggregate_tokens=20480` 与 `24576`。

1. 运行 `python -m pytest verification/prefill/aggregate` 和根目录 CTest 的 `aggregate_transfer_contract`。离线测试覆盖切片与归约顺序、队列满、取消、应答与异常退场。
2. 固定 1,408 个专家并关闭交换，在 Windows 上对 16K、20K 和 24K 输入比较 `verification.state_probe` 的输出词元、状态、卷积历史及 KV 字节。必须检查实际的上传批数和回退数，确认执行了新路径。
3. 把测试扩展到四组固定源码任务。模型已加载，前缀预算为零，按请求记录冷输入速率、单请求解码速率与答案检查。权重上传字节数、主机复制等待时间和 WDDM 峰值占用分别列出。
4. 在无上传流、完整驻留和有镜像配置下复测回退。出现错读、乱序、未释放缓冲区或输出差异均保留原始失败证据。

操作计数和传输统计用于诊断。实测结论见[实机记录](../../../docs/RESULTS.md)。
