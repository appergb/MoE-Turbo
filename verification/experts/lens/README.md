# 冷专家预测验证

从项目根目录使用 CMake。主机合约覆盖权重布局、抢占、候选核对、失配、请求切换和预读通道。ARM64 构建使用逐指令模拟检查 AVX2 与 AVX-VNNI 的舍入和尾块。Windows x64 构建链接推理引擎内的实际 SIMD 实现，缺少对应指令集时报告跳过。

```powershell
cmake --build build/contracts --target router_lens_contract router_lens_native
ctest --test-dir build/contracts -R router_lens --output-on-failure
cmake --build build/device-tests --target router_lens_cuda_check
ctest --test-dir build/device-tests -R router_lens --output-on-failure
```

设备检查需要先构建原生引擎，并配置 [设备测试工程](../../gpu/device/CMakeLists.txt)。它使用合成路由权重和输入，比较 BF16 路由分数与预测候选，检查 GPU 图重放期间关闭预测、仅测量、允许预读三种模式的输出。离线微基准使用合成数据，单独运行。两者均不能代替整模型测量。

在同一基线计划上先比较相同输入的输出 token、路由、稀疏索引、GDN、卷积、PLE 和 KV，再分别重跑单请求及真实仓库任务。仅测量模式下不应发布读提示。启用预读后需记录预测数、实际发布数、后续真实命中、失配、未决、抢占与 CPU 等待时间。保留没有命中的请求和预读撤销的请求。
