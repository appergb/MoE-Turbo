# 小批量 GPU 热专家

`--experiments short-rows` 选择 Q4_K、Q5_K 和 Q6_K 专家矩阵的短行计算。默认关闭，与 `q4-tiles` 互斥。

[策略](policy.hpp)按设备、格式、维度、指针对齐和当前分组方式判断能否使用。只有满足全部前提才接管对应计算，其余保留原路径。[解包逻辑](codec.hpp)可在主机和 CUDA 设备测试。旧实验对分组数量固定展开，在此前同机的九组形状中均未加速，见[实测记录](../../../../verification/evidence/rtx4070-laptop/device-11.json)。

[内核](short_rows.cuh)针对同一专家只被选一两次的常见情况分别计算。每组保留原路由给出的行号与权重，跨多个输入行时共享已解包的权重。对非向量对齐的块另有窄读取路径。是否能降低寄存器占用、减少本地内存读写需要检查实际生成的设备代码与运行计时。

[组装入口](../../../../upstream/prepare.py)按锁文件应用补丁。Windows 上构建后可运行以下命令。

```powershell
ctest --test-dir build/contracts -R short_rows_offline_contract -V
ctest --test-dir build/device-tests -R short_rows_check -V
```

[设备测试](../../../../verification/experts/compute/short_rows/)对照基线、重放 CUDA Graph，检查错位块、空槽、不同分组和头尾输出。进程退出的 `short_rows` 是主机提交计数，CUDA Graph 已捕获的节点在重放时不会再次经过主机提交。设备分项速度和[端到端验收](../../../../docs/RESULTS.md)分开记录。
