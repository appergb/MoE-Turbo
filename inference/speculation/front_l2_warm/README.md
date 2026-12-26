# 在冷专家回传期间预读投影权重

默认关闭。使用真实专家路由和原有求和顺序。等候主机结果时，额外的 warp 可读取下一层注意力投影、QKV 或最后一层的输出权重前缀。仅读取已在设备端的不可变权重，不分配第二份矩阵。收到当前实际门铃的确认才合并结果。中止时沿用原有中止语义。

当前原生后端的一个门铃最多容纳 128 个任务，覆盖每行 8 个专家、1 至 16 行。夹具另测第二个槽位及序号回绕。夹具触发第二槽不能证明模型执行时触发了第二槽。

## 选择与回退

- 对照组沿用 `verify-q8` 和 `projection-ctas-8`。实验组移除这两个选项后选一个 `front-*` 预读模式。保持两侧 `q8-projection` 配置相同。
- `MOE_TURBO_FRONT_L2_WARM` 支持 `sector32`、`sector32_qkv`、`bind128`、`bind256`、`full16`、`prefetch`。设为 `off` 或移除可关闭。
- `MOE_TURBO_FRONT_L2_GRID` 允许 4、8、12、16、24、32 个线程块，默认 16。`MOE_TURBO_FRONT_L2_BUDGET_MIB` 允许 1 至 32，默认 28。`MOE_TURBO_FRONT_L2_WO` 默认关闭。
- 仅诊断时打开 `MOE_TURBO_FRONT_L2_TRACE=1`。计数器中的 `warmed_bytes` 表示遍历地址跨度，`early_exits` 统计第一个线程块观察到的提前结束，`merged_bytes` 表示提交的合并区间，包含中止请求。它们都不能证明实际流量、缓存命中或加速。

## 验证

主机运行 `front_l2_contract`。设备端 `front_l2_warm_cuda_check --no-bench` 核对门铃、数值、计数器和图重放，去掉该参数会追加微基准。真实模型另测逐位置路由、最终状态和单请求冷前缀性能。未通过这些核对时保持实验性。
