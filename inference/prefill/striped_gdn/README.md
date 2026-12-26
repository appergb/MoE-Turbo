# GDN 分条预填充

运行参数 `--experiments gdn-striped` 选择该路径，默认关闭。它与 `gdn-prefill` 互斥。启动时由 [调度适配器](../../execute/tuning.py) 选择引擎开关。

原有卷积、FP32 递推和通道顺序保持不变。分条宽度交给上游 `pick_stripe` 选择，沿用相同的矩阵内核。每次提交三步。

1. 在已有预处理内核中求门值和 beta，保留每一步舍入。
2. 按原分条方案执行递推。前两步都只读上一窗的历史。
3. 原顺序计算输出 RMSNorm，同时每个卷积通道由唯一线程写回历史。短于三个位置时先读完该通道所需旧值。

[策略](policy.hpp)校验设备、头数、形状、对齐和工作区。不满足时，任何状态更新前退出该路径。两个分支直接通过环境变量同时启用时，分条实现让出执行权并记录冲突。实际启动次数见进程结束时的 `gdn_striped` 计数。

[引擎准备](../../../upstream/prepare.py)自动应用锁定的增量补丁。主机检查与 Windows 设备检查分别运行以下命令。

```sh
python -m pytest verification/prefill/striped_gdn
python -m verification.prefill.striped_gdn.compile_stub_check
```

```powershell
ctest --test-dir build/device-tests -R gdn_striped_check -V
build\device-tests\gdn_striped_check_cuda.exe --bench-rows 4096
```

设备测试覆盖 32 和 48 个值头、尾行、全零输入、非零初态及跨窗恢复。主机语法检查无法证明设备结果。完整输入输出和真实速度由[独立状态探针](../../../verification/state_probe/README.md)与[验收任务](../../../docs/MEASUREMENTS.md)分别检验。
