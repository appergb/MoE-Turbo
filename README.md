# MoE-Turbo

Windows 10/11 x64 上的本地 MoE 推理框架。首个适配模型是 Qwen4-35B-A3B，默认使用 OS-Software Heretic-v3 的 UD-Q4_K_XL 权重。可以直接从 Python 加载模型，也可以在本机启动 OpenAI、Anthropic 和 Gemini 三套流式推理接口。

**当前处于实机调优阶段。** RTX 4070 Laptop 8 GB 的目标是单请求 Decode 均值至少 150 tok/s、冷前缀 Prefill 至少 3,000 tok/s。[实测与限制](docs/RESULTS.md)列出已核对的数据、未通过的项目和复算方法。 [公开方案与迭代计划](docs/ITERATION_PLAN.md)记录协议边界、研究落点和下一轮实验顺序。

新计划默认采用 FP16 KV，保留 FP32 递推状态。已有配置中显式指定的精度继续生效。Q8_0 KV 仍供质量和容量对照使用。磁盘分层按原精度保存每个块，预测落空时等待真实请求的数据就绪。

## Windows 快速开始

在项目根目录双击 `MoE-Turbo.cmd`，也可在 PowerShell 逐步运行。首次安装会校验权重和依赖。测试机的工作根目录是 `D:\MoE-Turbo`。

```powershell
.\MoE-Turbo.cmd setup
.\MoE-Turbo.cmd doctor
.\MoE-Turbo.cmd start
.\MoE-Turbo.cmd status
```

本机凭据存放在 `.runtime\accounts.json`，不要将这个文件加入源码或公开日志。服务默认监听回环地址。内网用户可查看黑色终端面板，启停、排空、重载和清理缓存均由 Windows 本机执行。

| 服务 | 默认访问地址或路径 |
| --- | --- |
| 只读监控 | [http://127.0.0.1:8090/dashboard](http://127.0.0.1:8090/dashboard) |
| OpenAI | `http://127.0.0.1:8091/v1` 下的 Chat Completions 与 Responses |
| Anthropic | `http://127.0.0.1:8092/v1/messages` |
| Gemini | `http://127.0.0.1:8093/v1beta` 下的 GenerateContent 与 Interactions |

## 直接从源码调用

改完 Python 推理代码后重启 Python 进程即可。改动项目内的 CUDA 或 C++ 算子后，先执行 `.\MoE-Turbo.cmd stop`，再执行 `.\MoE-Turbo.cmd rebuild`。它使用当前工作目录内的源码和编译工具增量构建，不重新下载权重。替换已应用的上游补丁时，请先看[本地编译说明](docs/SETUP.md)。

8 GB 显卡上先使用 `.\MoE-Turbo.cmd stop` 释放服务实例。使用本项目的 `.venv\Scripts\python.exe` 运行以下示例。

```python
from moe_turbo import load

with load() as model:
    result = model.generate("请用两句话解释专家路由。", effort="off", max_tokens=128)
    print(result.text)
```

`load(context=65_536)` 和 `load(plan={"context": 65_536})` 等价。加载器按最终窗口、并发数和后端重新计算布局，并保留兼容的本机设置。传入完整的 `Plan` 可以指定独立运行参数。模型的上下文上限、部署时分配的容量、某次实测使用的位置数分别记录。

## 在 4070 Laptop 8 GB 上复测

在本机 PowerShell 运行以下命令。该计划专用于验收，不会替换服务计划。再次执行时换用新的记录名。

```powershell
.\MoE-Turbo.cmd stop
.\MoE-Turbo.cmd bench --acceptance --plan verification\workloads\rtx4070-laptop.json --name laptop-run-01
```

模型加载后先热身 3 轮，再依次运行 10 个独立的 16,384 输入、1,024 输出代码请求。前缀复用和并发均已关闭。每轮原始数据与提交的 token 保存在 `reports\laptop-run-01.jsonl`，速度判定见 `reports\laptop-run-01.speed.json`。任一速度门槛未达标时命令返回非零状态。其他显卡可作本机对照。真实仓库任务、长窗召回、缓存重放和数值质量独立验收，见[实机记录](docs/RESULTS.md)。

## 开发与验证

| 入口 | 责任 |
| --- | --- |
| [安装与运维](docs/SETUP.md) | 权重复用、运行计划、启动、故障诊断 |
| [Python 接口](docs/USAGE.md) | 定制加载、流式输出、取消、多轮工具调用 |
| [系统架构](docs/architecture/README.md) | 垂直切片、端口与适配器、依赖方向 |
| [实现与研究核查](docs/ARCHITECTURE_AND_RESEARCH_AUDIT.md) | 协议公开依据、复用边界、精度事实和下一轮优化顺序 |
| [团队分工与验收](docs/TEAM.md) | 七个角色的工作提示词、交接边界和独立评分规则 |
| [应用组装](windows/launch/composition.py) | 将执行器、编解码、视觉、服务和观测连接至同一实例 |
| [模型清单](models/qwen4_35b_a3b/manifest.json) | 权重、草稿、视觉投影和词表的版本与摘要 |
| [推理内核](inference/) | 专家调度、KV、投机验证、硬件放置与执行适配器 |
| [复用引擎](upstream/) | 固定 PolyStrata 与 llama.cpp 版本，隔离源码补丁和许可证 |
| [性能计量](docs/MEASUREMENTS.md) | 单请求、冷前缀、缓存重放、并发及峰值分列 |
| [能力回归](docs/ABILITY.md) | 完整源码语料、中文推理、工具参数及多轮续写 |
| [数值验证](docs/CONTINUATIONS.md) | 官方与同版 BF16、FP16 转换、量化及后端误差 |

预取只决定何时读数据。实际专家和稀疏 KV 的选择由目标模型决定。实验方案需要通过同精度核对与真实负载验证后才能进入默认路径。
