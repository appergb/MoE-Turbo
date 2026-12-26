# BigFatFishEngine 对照与 MoE-Turbo 迭代结论

本文记录对 [BigFatFishEngine](https://github.com/lilipublic/BigFatFishEngine)
公开仓库的工程对照。两套项目的硬件、量化、引擎版本和负载口径不同，不能直接把
对方的 tok/s 当成 MoE-Turbo 的同机成绩。

## 对方采用的关键技术

1. 一个很小的 C# 启动器负责首次下载部署脚本、目录清单和配置文件。重型引擎与
   模型下载由 PowerShell 和 `curl -C -` 完成，支持断点续传和 SHA-256 校验。
2. `catalog/engines.json` 把显卡、显存、上下文档位、引擎、量化和实测成绩登记为
   可选择的配置。默认档位与 256K、512K、1M 档位分开，避免每台机器都直接尝试
   最高上下文。
3. PolyStrata 的 `stage-lend`、`stage-ring` 和 `stage-next` 用空闲 staging 显存
   借给专家缓存，目标是把搬运等待隐藏在计算之后。
4. 低显存档位使用 BasinKV int8 或 wht_int4，把容量与速度档位显式分开。
5. 面板和启动脚本把健康检查、上下文档位和引擎选择放到用户可见入口。
6. 多架构 exe 内嵌多个 CUDA cubin，减少普通用户自行编译的门槛。

## MoE-Turbo 已吸收的部分

- Windows 端现在默认使用 **256K** 上下文。完整 1M 仍可通过显式计划或边界命令
  使用，不再在普通启动时自动占用 1M 的 KV 预算。
- `release/MoE-Turbo-Setup.exe` 是 Windows 一键启动器。首次运行会下载源码，调用
  `MoE-Turbo.cmd setup` 准备 Python、锁定引擎和模型资产，再启动服务。后续双击复用
  已有缓存。
- `MoE-Turbo.cmd desktop` 生成启动和关闭服务的 EXE 快捷方式。快捷方式包装器放在
  项目目录的 `.runtime\\desktop-shortcuts`。
- 当前 8GB 运行计划已经启用 `window=8`、`lookup=3`、`stage-ring=1` 和
  `stage-next=1`。这些参数在 Windows 实机日志中可见，不能只看配置文件猜测。
- 模型、引擎和编码资产仍通过锁定 revision、文件大小和 SHA-256 校验。启动器不会
  把凭据或模型权重打包进 EXE。
- 服务就绪判定已修正为接受 venv re-exec 后的实际 ready 状态，不再要求外层启动
  进程 PID 等于内层服务 PID。

## 不能直接照搬的开关

`snap-dtype fp16`、KV int8、`cache-bias`、`tail-skip`、`dense-requant` 和裁剪专家
集合都会改变数值路径或能力边界。MoE-Turbo 的默认路径保持 FP16 KV、GDN FP32、
敏感归约 FP32 和真实路由，任何混合精度候选都必须通过同一组逐词元、工具调用、长
上下文和速度门禁后才可进入默认计划。

## 下一轮有价值的优化

1. 在 256K FP16 KV 的 RTX 4070 计划上只做 `stage-lend` A/B，固定模型、输入、输出、
   线程、温度和缓存状态，记录冷专家等待、H2D、目标验证和总 Decode 时间。
2. 把已经通过正式门禁的配置登记为机器/上下文目录，自动按显存、RAM 和驱动选择，
   没有实测证据的参数只作为手动实验项。
3. 继续把 CPU Doorbell 和目标验证小批内核作为 Decode 主优化目标。MFlashKV 风格
   分级 KV 的首要验收仍是 256K–1M 的容量、等待隐藏和前缀复用，不预设它能提升 16K
   Decode。
4. 多架构发行版可以复用锁定的上游 exe 或按机器编译，必须分别记录“编译覆盖”和
   “实机验证”，不能把前者写成兼容性结论。

## Windows 4070 初筛结果

在 RTX 4070 Laptop 8GB、FP16 KV、256K 计划、2,048 输入、256 输出、1 次热身和
3 次测量的同机短测中，当前默认 `lend_stage=false` 的 Decode 均值为 **78.80
tok/s**，`lend_stage=true` 为 **73.98 tok/s**，下降约 **6.1%**。Prefill 分别为
521.90 和 528.73 tok/s，提升不足以抵消 Decode 退化。两组输出摘要也不一致，因此
该开关不进入默认计划。这个结果只用于筛选，正式门禁仍按 3 次热身加 10 次独立
16K 输入执行。

同一批次把 KV 改为 `q8_0` 的短测为 **75.25 tok/s**，低于 FP16 KV 的 **78.80
tok/s**，且输出摘要不同。当前硬件上它既没有速度收益，也没有满足默认精度路径的
要求，因此继续保留为手动实验项。

## 参考

- [BigFatFishEngine README](https://github.com/lilipublic/BigFatFishEngine)
- [BigFatFishEngine 一键部署说明](https://github.com/lilipublic/BigFatFishEngine/blob/main/docs/ONECLICK.md)
- [BigFatFishEngine GPU 适配](https://github.com/lilipublic/BigFatFishEngine/blob/main/docs/GPU-SUPPORT.md)
- [MoE-Turbo 迭代计划](ITERATION_PLAN.md)
- [MoE-Turbo 性能结果](RESULTS.md)
