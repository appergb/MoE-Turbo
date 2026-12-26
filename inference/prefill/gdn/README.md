# Qwen4 GDN 预填充

这个可选实现把每次 GDN 预填充的五次 CUDA 发射合并为两次。只有真实执行过新分支、输出与递推状态逐字节相同并且整机测量有收益时，才考虑纳入推荐配置。目前默认关闭。

## 两步计算

1. 每个键头按 16 个词元分块，同时处理门值、卷积、Q/K 归一化、Gram 矩阵和前代求解。每个头的首块负责更新对应的卷积历史。
2. 每个值头由一个线程块处理全部 128 列。它在块内执行递推、更新值卷积历史，并在输出 RMSNorm 前保留原路径的 BF16 舍入点。跨块递推状态保持 FP32。这样可以省掉中间输出的全局写回与重读。

这里的基线来自锁定版本的 `engine/src/poly/qwen4_gdn_prompt.cu`。上游对类似优化的[公开讨论](https://github.com/simplexai-labs/PolyStrata/discussions/567)仅作为研究线索。

## 使用和回退

`upstream/prepare.py` 把 `policy.hpp` 和 `kernels.cuh` 放到原生引擎的 `src/poly/gdn/`，并应用 `gdn-prefill.patch`。在 Windows 上通过 `.\MoE-Turbo.cmd rebuild` 重编。给执行计划的 `experiments` 添加 `gdn-prefill` 进行对照，移除该项并重启进程即可回退。原生引擎读到 `MOE_TURBO_GDN_PREFILL=1` 才尝试新路径。

它要求 SM80 及以上、至少 78,400 字节每块可选动态共享内存、16 个键头、32 或 48 个值头、128 维状态。输入、步长和工作区在启动前检查。条件不满足时沿用原有内核。发射后的执行错误必须上报，避免在已经变动的状态上重复递推。

## 校验

- 根目录 CTest 的 `gdn_policy_contract` 校验开关、回退条件与工作区边界。
- `python -m pytest verification/prefill/gdn` 覆盖块布局、历史更新与舍入顺序。仅通过主机端检查无法确定 CUDA 内核数值一致。
- `ctest --test-dir build/device-tests -R gdn_prefill_check -V` 调用实际入口，在奇数行、16 行边界、1,024 行和多段恢复等情形下比较输出、卷积历史和完整 FP32 状态。需要同时检查新分支发射计数。
- `build\device-tests\gdn_prefill_check_cuda.exe --bench-rows 4096` 补测长批次。48 个值头在 36 个 SM 上可能存在尾部空闲。最终判断使用相同输入、相同驻留、相同精度的整机对照。
