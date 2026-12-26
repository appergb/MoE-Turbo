# Windows 传输校准

在没有推理任务占用显卡时运行。Windows 上的 MSVC、Windows SDK、CUDA 和 Ninja 需要能被当前开发者命令行找到。以下示例按测试机的 SM 89 编译。在其他显卡上可由 CMake 检测架构。

```powershell
cmake -S . -B build/contracts -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89-real
cmake --build build/contracts --target machine_bandwidth machine_transfer
.venv\Scripts\python -m windows.launch calibrate
.venv\Scripts\python -m windows.machine.transfer validate .runtime/transfer_calibration.json
.venv\Scripts\python -m windows.machine.transfer analyze .runtime/transfer_calibration.json --overlap-us 620 --json
```

`calibrate` 先测量主存不同线程数下的带宽，再对当前 CUDA 设备测量传输。设备报告保存在 `.runtime/transfer_calibration.json`。机器或驱动不匹配、测试夹具、校验失败的数据都不能作为本机实测值进入基准。完整报告仅供本机使用，基准记录中只带可比较的速度和延时。

## RTX 4070 Laptop 8 GB 实测

i9-13900HX、两条 DDR5-5600 测试机，驱动 621.47。主存读取以 16 线程最高，达到 53.285 GB/s。下表来自[同一轮校准后的实机记录](../verification/evidence/rtx4070-laptop/balanced-fp16.jsonl.gz)的 `config.environment.transfer`。带宽单位是十进制 GB/s，块大小按 2 MiB 计算。

| 路径 | 持续带宽 | 单块中位耗时 | 单块 P95 |
| --- | ---: | ---: | ---: |
| 锁页主存到显存 | 12.842 GB/s | 168.800 µs | 182.080 µs |
| 可分页主存到显存 | 9.009 GB/s | 334.500 µs | 356.000 µs |
| 显卡直接读取映射主存 | 12.150 GB/s | 186.208 µs | 190.816 µs |
| 显存内复制，读写合计 | 237.449 GB/s | — | — |

## 如何使用

- 每条路径分别测量单块延迟与大负载持续吞吐。可分页路径包含驱动暂存和等待完成的墙钟耗时。锁页 DMA 与映射主存读取用设备事件计时。设备不支持映射时保留跳过原因。
- 显存内复制轮换的工作集至少为 L2 的四倍。一次复制读取并写回相同数据量，因此表中的显存带宽是有效载荷吞吐的两倍。它不能直接与单向 PCIe 载荷相加。
- 原生程序校验输出字节、内存预算和资源释放。`windows/machine/transfer` 负责校验原始 JSON 并按当前设备匹配本地记录。
- `analyze` 接收真实可重叠时间的估计值，结合单块延迟、持续带宽及安全余量估算可预取块数。示例的 620 µs 是演示输入。判断加速必须看相同请求的完整耗时、设备等待、误取流量以及同精度状态。
- 2 MiB 是测量单位。实际专家的门控、升维和降维矩阵可能采用不同的量化格式，搬运预算应以实际字节数为准。
