# GPU 热专家小批量执行

[实现](../../../inference/experts/compute/active_rows/)按实际路由区分 GPU 热专家、CPU 占位和无效槽位。CUDA Graph 每次重放都在设备上读取当前表，构建活跃组。多行组先提交，CPU 占位槽位写入零，后续合并 CPU 返回值。矩阵格式、形状或显卡能力不符合要求时沿用原路径。

## 选择执行策略

| 实验名 | 分工 |
| --- | --- |
| `active-rows` | 先按块号分配，剩余任务动态领取 |
| `active-rows-static` | 线程块按固定步长取任务 |
| `active-rows-wide` | 增加同时工作的线程块上限 |

不能与 `short-rows` 或 `q4-tiles` 同时使用。打开 `active-rows-trace` 时单独核对设备执行次数、热专家组和回退原因，关闭后测模型速度。

## 验证

`active_rows_contract` 检查格式解包、分组和任务覆盖。Windows 上运行 `active_rows_cuda_check --no-bench`，覆盖 Q4_K、Q5_K、Q6_K 的目标组合、全热、混合、单命中、全冷、尾行、多流和 CUDA Graph 重放。

若要单独测内核，运行 `active_rows_cuda_check --bench-only --pool-n 48 --layers 40 --reps 25`。先核对权重池与显存余量，再记录冷缓存下的耗时。微基准只覆盖专家矩阵，不计入端到端验收。真实请求需检查逐 token 输出与混合状态。
