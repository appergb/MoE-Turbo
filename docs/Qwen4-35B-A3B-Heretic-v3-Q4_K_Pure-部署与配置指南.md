# Qwen4-35B-A3B (Heretic-v3 Q4_K_Pure) Windows 便携生产部署指南

> 本便携包为 **开箱即用的离线生产推理服务**，内置精简版 Python 3.12.10 运行时、CUDA 12.8/13 运行库、定制编译的高性能 SM89 原生引擎、完整无审查 `Q4_K_Pure` 模型权重、DFlash2 投机解码草稿模型、多模态视觉投影器及预热缓存。**目标 Windows 电脑无需安装 Python，也无需安装 CUDA Toolkit，只需装好 NVIDIA 显卡驱动即可直接拉取部署。**

- **夸克网盘（国内单文件整包直下）**：`https://pan.quark.cn/s/e633f08abe26`（夸克网盘 APP 口令：`/~78533d406h~:/`）
- **Hugging Face 官方高速仓库（推荐，支持单文件增量同步与 Xet 加速）**：`https://huggingface.co/TRIPqing/Qwen4-8G-Turbo-Win64`
- **国内免代理镜像站（`hf-mirror.com`）**：`https://hf-mirror.com/TRIPqing/Qwen4-8G-Turbo-Win64`
- **Google 云端硬盘备用分卷目录**：`https://drive.google.com/drive/folders/1bb7ycUwhioXovh3XWQbGbYdIGDiNJ3cL`
- **默认模型 ID（OpenAI 兼容 API）**：`Qwen4-35B-A3B`
- **默认推理强度**：`xhigh`（默认最大输出 `131,072` tokens，可按请求覆盖为 `none` / `low` / `high` / `xhigh`）
- **最大上下文窗口**：`1,048,576` tokens（1M 双层 CUDA VMM `q8_0` KV 缓存）

---

## 最新更新（2026-12-17 硬件带宽极限优化版）与老用户极速升级

> 本次更新已**原地同步**至同一 Google 云端硬盘分享目录（所有原链接与权限保持不变），并专门针对**已经下载过旧版的老用户**提供了免重下 33.6 GiB 的极速升级通道：

- **已解压旧版便携包的老用户（推荐，只需下载 ~27.6 MiB）**：
  1. 仅从云盘下载 **`Qwen4-Update-20261217-Win64.zip`**（`27.56 MiB`）和 **`Apply-Update.ps1`**（可选一并更新 `SHA256SUMS.txt`）到同一目录；
  2. 在该目录打开 PowerShell，将 `-Target` 指向你原有的便携包目录运行一键升级（自动安全停服、备份旧文件、覆盖 12 个升级文件、清理缓存、全量 SHA-256 校验，并自动保留原有权重、桌面快捷方式与 `%LOCALAPPDATA%\Qwen4Local\` 局域网密钥）：
     ```powershell
     powershell -ExecutionPolicy Bypass -File .\Apply-Update.ps1 -Target "D:\Qwen4\Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64"
     ```
- **仍保留旧版 9 个分卷压缩包的用户**：本次打包采用**精确字节偏移对齐**，**`.zip.002` ～ `.zip.008`（共 28.0 GiB）与旧版逐字节完全一致，无需重新下载**；只需重新下载更新后的 **`.zip.001`、`.zip.009`** 和 **`SHA256SUMS.txt`** 即可重新校验解压。
- **全新下载的用户**：直接按原有链接下载 `.zip.001` ～ `.zip.009` + `Extract-Portable.ps1` + `SHA256SUMS.txt` 即自动获取 2026-12-17 最新版。

**本次核心升级亮点（RTX 4070 Laptop 8 GB 实测对比旧版）：**
1. **原生 CUDA / C++ 引擎（`qwen4-sm89.exe` v1.1.1 SHA-256 `686c2931...`）**：
   - **混合 DDR5 冷专家镜像（`STRATA_POLY_MIRROR_PIN_GIB`）— 32 GB Windows 跑满 1M 无损 `q8_0` KV 且零掉速**：全部 `7,477` 个冷专家（`12.5 GiB`）依然完整驻留连续 DDR5 内存以保证 CPU MoE 满速（冷启动首次即达 `119.2–120.1 tok/s`，零 SSD 缺页）；在 32 GB Windows WDDM 宿主上仅对最热 `~3.0 GiB` 做 GPU 锁页注册，将剩余 `~9.5 GiB` 从 WDDM 50% 锁页配额中解放，使 GPU 可写 `HOST_NUMA` Host KV 上限从 `3.25 GiB`（~350K）跃升至 **`11.00 GiB`**（完全覆盖 **1,048,576 百万上下文无损 `q8_0` KV 所需的 `10.29 GiB`**，彻底解决超大上下文 `host KV backing allocation failed` / 503 / 502 错误）；实测 `198K` 大海捞针 100% 召回、`270K` 预填充稳持 `934 tok/s`；
   - 新增单遍 `window=6/8` 寄存器分块 QSA 评分核（`block_scores_rg_kernel<6/8>`）与原生 **BF16 QSA `idx_pool`**（`QWEN_KV_INDEX_BF16=1`，`256 B/block`，体积减半，通过双层 VMM 懒分配至 **1M 全程 100% 常驻显存、零 PCIe 溢出**）；
   - 开启 `64 MiB` CUDA 精确 Q8 Prefill Gather 暂存（`QWEN_QSA_STAGE_MIB=64`），**`143.6K` 超 128K 上下文冷 Prefill 从 `260.0 s`（`552 tok/s`）加速至 `133.0 s`（`1,080 tok/s`，快 `1.96×`）**，热轮次 TTFT 从 `378.2 ms` 降至 **`155.5 ms`（快 `2.43×`）**，超 128K Decode 从 `65.6` 提升至 **`77.1 tok/s`（`+17.5%`）**；
   - 新增可配置锁页残差缓冲上限（`STRATA_POLY_READ_MIB=256`，取代原固定 `2048 MiB`），彻底消除 32 GB Windows 宿主在大上下文下触发 `pinned memory unavailable` 回退可分页内存导致的百秒级卡顿；
   - 开启宽掩码 MMA Decode 核（`STRATA_POLY_WIDE_MMA=1`）与 Tensor-Core DFlash2（`STRATA_POLY_DF2_GEMM_TC=1`），短上下文 Code Decode 从 `111.4` 提升至 **`134.0 tok/s`（`+20.3%`）**，热轮次引擎 TTFT 降至 **`76.0 ms`**。
2. **Python 服务层与多模态（`qwen_local/`）**：
   - 新增 **L1 内存（256 MiB）+ L2 磁盘（`runtime/vision-cache/`，1 GiB）SHA-256 视觉投影缓存**与**常驻 `strata-vision.exe` 守护进程（`--threads 16`）**，并开启多模态轮次 KV 前缀复用：Live HTTP 3 图历史重放 TTFT 从 **`79.41 s` 骤降至 `196 ms`（快 `405×`）**；新增**方案 B 自适应历史图降采样**，多轮超 `8,388,608` 像素预算时保留最新轮次原图并从旧到新等比降采样历史旧图（最小边 `224px`），`5 × 1080p` 多轮对话稳定返回 HTTP 200（复放 `392 ms`、`99.71%` 缓存命中）；
   - 新增有界 BLAKE2b 分段分词缓存（`store=False` 长对话重放分词提速 `2.5×`）与文档解析 LRU 缓存；
   - 对话缓存配置为 **`1024 MiB` 内存 + `24 GiB`（`24576 MiB`）NVMe 磁盘异步溢出**，兼顾多会话零淘汰与 1M Host KV 内存余量。

> **32 GB 内存 Windows 跑 >200K～1M 超长上下文必备系统配置**：由于 Windows WDDM 会为 8 GB 显存分配 1:1 虚拟提交背书，若系统 `pagefile.sys` 过小（默认仅 ~3 GB），会在 150K–200K 撞上 Commit Limit 报错。建议确保虚拟内存页面文件初始大小 **≥ 32 GB**（可在管理员 PowerShell 中给空闲 NVMe 盘增加页面文件，无需重启即时生效）。

---

## 一、整套架构与实测性能

| 项目 | 配置 / 实测结果 |
| :--- | :--- |
| **模型版本** | 无审查版（Uncensored / Abliterated）**Qwen4-35B-A3B (`heretic-v3`)** |
| **量化方案** | 外科手术式 **`Q4_K_Pure`**（40 层 × 256 路由专家全为真 4.5-bit `Q4_K`；共享专家无损 `Q8_0`；`lm_head` 无损 `Q6_K`；Dense Attention/GDN/QSA 运行时 `Q6_K`；HC 为 FP8 E4M3；N-gram PLE 为 `IQ4_NL`；严格 ≥ Q4） |
| **原生引擎** | 定制编译 **`qwen4-sm89.exe`**（基于 `PolyStrata` `5d1dc8a0` + 内置 `native/qwen4-sm89.patch` 补丁，CUDA 12.8.61 + MSVC 14.44） |
| **投机解码** | DFlash2 Q4_0 5 层块草稿模型（`--window 6`，96K + 特殊 token 精筛，`--leviathan --draw-temp 0.7` 精确无损拒绝采样） |
| **前缀与会话缓存** | 内存 Radix 前缀缓存（`512 MiB`）+ 8 槽位内存会话缓存（`2048 MiB`）+ **24 GiB** 磁盘异步溢出缓存（`runtime/conv-cache`）+ 预热 800 万行 PLE 缓存 + **BF16 VRAM 常驻 QSA `idx_pool`** + **双层 SHA-256 视觉缓存** |
| **多模态能力** | 常驻 `strata-vision.exe` 守护进程（`--threads 16`）+ `mmproj-BF16.gguf` + L1/L2 SHA-256 投影缓存（3 图重复轮次 TTFT `196 ms`，快 `405×`）+ 图片/视频/PDF/Office 解析器 |
| **Decode 实测速度** | `130–154 tok/s`（Live HTTP HumanEval `xhigh` 均值 `154.24 tok/s`，峰值 **`186.67 tok/s`**；较未优化基线 `71.38 tok/s` 提升约 `1.84×–2.16×`） |
| **Prefill 实测速度** | 冷启动 `1,730 tok/s`（8K）、`2,231–2,989 tok/s`（16K）、`2,001 tok/s`（32K）、`1,964 tok/s`（48K）、`1,220 tok/s`（64K） |
| **Agent 缓存命中率** | 多轮长上下文 Agent 实测 **`99.01%–99.80%`**（15.7K 上下文热恢复仅 `192.4 ms`） |
| **1M 上下文召回** | 49K（`101.1 tok/s`）、64K（`77 tok/s`）及 **143.6K 超 128K（冷 Prefill `1,080 tok/s`、热 TTFT `155.5 ms`、Decode `77.1 tok/s`）** 跨 GPU GDDR6 / Host VMM 双层针海捞针 **`100%`** 原样召回 |
| **智力与工具调用** | 对比官方 BF16：Code `top1=1.0000` (`KL=0.00072`)、Tool `top1=0.9907` (`KL=0.01803`)；Live HumanEval **`12/12 (100%)`**；30 种子 `temp=1.0` 工具调用 **`30/30`**；实战自主 Agent **`32/32`** 全过、`30/30` 合法工具调用零失误 |

> 以上数据均在同一生产配置下实测于 **RTX 4070 Laptop 8 GB VRAM + Intel i9-13900HX (24C/32T) + 32 GB DDR5-5600** 平台。

---

## 二、硬件与系统要求

- **操作系统**：Windows 10 / 11 64 位（x86_64）
- **显卡（关键）**：**NVIDIA RTX 40 系列（Ada Lovelace / `sm_89`，含桌面与笔记本端 RTX 4060 / 4070 / 4080 / 4090），显存 ≥ 8 GB**
  - 如使用 **RTX 30 系列 (`sm_86`)** 或 **RTX 50 系列 (`sm_120`)**，请参见下方「[七、不同硬件配置与非 SM89 显卡适配](#七不同硬件配置与非-sm89-显卡适配)」，可直接用包内自带的 `native/qwen4-sm89.patch` 一键重编对应架构引擎。
- **显卡驱动**：支持 **CUDA 12.8 及以上** 的 NVIDIA 驱动（建议 R570+；在终端运行 `nvidia-smi` 查看右上角 `CUDA Version >= 12.8`）
- **CPU 与内存**：建议 16–32 线程支持 AVX2 / AVX-VNNI 的现代 CPU，**系统内存 ≥ 32 GB**（用于冷专家锁页镜像、8M 行 PLE 缓存及 1M 上下文 Host KV；16 GB 内存降配方法见第七节）
- **磁盘空间**：
  - 强烈建议解压并运行在 **NVMe SSD** 上
  - **使用 7-Zip 解压（推荐）**：下载目录约 `33.62 GiB` + 解压目录约 `34.0 GiB`（解压完可删分卷包）
  - **纯 Windows 自带工具解压**：合并临时 zip 阶段需额外约 `33.62 GiB` 临时空间（脚本解压完成后会自动删除临时 zip）

---

## 三、云盘文件清单

Google 云端硬盘目录 `Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64-Portable` 内包含以下文件：

| 文件名 | 大小 | 说明 |
| :--- | :--- | :--- |
| `Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-部署与配置指南.md` | — | 本说明文档 |
| `Extract-Portable.ps1` | — | Windows 一键校验 SHA-256 并自动解压脚本（优先调用 7-Zip 省一半空间，无 7-Zip 自动合并并用系统内置 `tar.exe` 解压） |
| `SHA256SUMS.txt` | — | 全部卷与整包 ZIP64 的 SHA-256 校验清单 |
| `Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip.001` ～ `.009` | 共 9 卷，总计 `33.62 GiB` | 完整离线便携包分卷（每卷 4.0 GiB，防止大文件断线重下） |
| `Qwen4-Update-20261217-Win64.zip` | `27.56 MiB` | **【老用户极速升级包】**仅含 2026-12-17 变动的 12 个核心文件（含方案 B 自适应历史图降采样）（新版 `qwen4-sm89.exe` + `qwen_local/*.py` + 补丁与文档），已解压旧版用户无需重下 33.6 GiB |
| `Apply-Update.ps1` | `10.0 KB` | **【老用户一键升级脚本】**配合 `Qwen4-Update-20261217-Win64.zip` 自动校验、备份旧文件、原地覆盖并运行 `Qwen4.cmd check --full` |
| `Qwen4-LAN-client.zip` | `6.9 KB` | 局域网客户端工具包（供同局域网其他电脑连接测试用，含 `client_example.py` 与 `Test-LAN.ps1`） |

> **隐私与安全说明**：本分发包**完全不包含**原主机上的 `runtime/` 运行日志、本地对话缓存、局域网 Bearer 密钥（`lan-key.txt`）或管理令牌（`service.json`）。目标机首次启用服务时，会在本机 `%LOCALAPPDATA%\Qwen4Local\<安装ID>\` 下独立生成专属配置与密钥。

---

## 四、快速部署步骤（约 5 分钟上手）

### 第 0 步（国内推荐）：夸克网盘整包直下 或 Hugging Face 一键增量安装

- **方式 A（夸克网盘单文件整包）**：打开 `https://pan.quark.cn/s/e633f08abe26`（或复制口令 `/~78533d406h~:/` 打开夸克网盘 APP）下载整包 `Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip`。
  > ⚠️ 因压缩包超过 4 GB（ZIP64 格式），请使用 **7-Zip** 或在 PowerShell 中运行 `tar -xf Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip` 解压，切勿使用 Windows 资源管理器右键“全部解压缩”。
- **方式 B（Hugging Face / `hf-mirror.com` 一键安装 & 后续增量更新）**：无需安装 Python、无需手动解压 9 分卷！下载仓库里的 **`Install-From-HuggingFace.ps1`**，在 PowerShell 运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\Install-From-HuggingFace.ps1 -Target "D:\Qwen4\Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64"
```

- 默认自动优先连接 **`https://hf-mirror.com`** 国内高速下载（不可用时自动无缝回退 `https://huggingface.co`），也可加 `-Endpoint "https://huggingface.co"` 强制直连海外官方站；
- 支持断点续传与全量 SHA-256 跳过未变文件，以后发新版重跑同一条命令即只下载改动的小文件；
- 或直接使用 `hf` CLI 拉取：`pip install -U huggingface_hub hf_xet`，设 `$env:HF_ENDPOINT="https://hf-mirror.com"` 后运行 `hf download TRIPqing/Qwen4-8G-Turbo-Win64 --local-dir D:\Qwen4`，再运行 `tar -xf python-runtime.zip` 解压内置 Python 即可。

---

### 第 1 步（备用 Google Drive 分卷方式）：下载全部文件到同一目录

新建一个目录，例如 `D:\Qwen4-Download\`，将 Google 云端硬盘目录中的**所有文件**下载到同一文件夹内：

- **方式 A（浏览器下载）**：打开分享链接，将所有 `.zip.001` ～ `.009`、`Extract-Portable.ps1`、`SHA256SUMS.txt` 逐个或打包下载到 `D:\Qwen4-Download\`（分卷每卷 4 GiB，即使单个断线只需重下那一卷）。
- **方式 B（命令行批量拉取，推荐大文件用户）**：
  - 使用 `gdown`（Python）：
    ```powershell
    pip install -U gdown
    gdown --folder "https://drive.google.com/drive/folders/1bb7ycUwhioXovh3XWQbGbYdIGDiNJ3cL" -O D:\Qwen4-Download
    ```
  - 或使用 `rclone`（支持断线续传与多线程，最稳定）。

### 第 2 步：一键校验完整性并解压

> ⚠️ **重要提示**：**不要**使用 Windows 资源管理器右键的“全部解压缩”，它对超过 4 GB 的 ZIP64 归档会报错或损坏文件。请使用以下任一方法：

#### 方式 A：使用自带脚本一键校验并解压（最省心）

在 `D:\Qwen4-Download\` 打开 PowerShell，运行：

```powershell
# 默认解压到当前目录；也可用 -Destination D:\Qwen4 指定目标盘符和目录
powershell -ExecutionPolicy Bypass -File .\Extract-Portable.ps1 -Destination D:\Qwen4
```

脚本会自动完成：
1. 逐卷比对 `SHA256SUMS.txt`（若某卷下载损坏会精确提示哪一卷，无需重下全部）；
2. 若本机装有 **7-Zip**（`C:\Program Files\7-Zip\7z.exe`），直接从 `.zip.001` 流式解压，**零额外临时空间**；
3. 若未装 7-Zip，自动流式合并为完整 ZIP64、复核整包 SHA-256、调用 Windows 内置 `tar.exe` 解压，并在解压成功后自动删除临时合并文件。

#### 方式 B：手动使用 7-Zip 解压

确认所有 `.zip.001` ～ `.009` 在同一目录后，直接右键 `Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip.001` → **7-Zip** → **提取到当前文件夹**（或目标文件夹 `D:\Qwen4\`）即可。

解压完成后你会得到完整目录：`D:\Qwen4\Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64\`。之后即可删除原下载的分卷包以释放空间。

---

### 第 3 步：首次全量自检并启动生产服务

进入解压后的目录，打开 PowerShell 或命令提示符：

```powershell
cd D:\Qwen4\Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64

# 1. 全量校验权重、引擎、草稿模型、视觉投影器与分词器的 SHA-256（首次约 30–60 秒）
.\Qwen4.cmd check --full

# 2. 启动常驻生产推理服务（冷加载约 20–30 秒，默认 effort=xhigh、1M 上下文、solo 全图极速模式）
.\Qwen4.cmd start

# 3. 查看运行状态、端点地址与实时指标
.\Qwen4.cmd status
```

看到如下类似输出即表示部署成功：

```text
http://127.0.0.1:8051/v1  Qwen4-35B-A3B  Q4_K_Pure  ready  PID <进程号>
```

快速测试一条对话（默认 `xhigh` 思考深度）：

```powershell
.\Qwen4.cmd ask "Explain MVCC snapshot isolation in PostgreSQL."
# 或双击 Run-Qwen4.cmd 进入交互式终端对话
```

停止服务并释放全部显存：

```powershell
.\Qwen4.cmd stop
```

---

### 第 4 步：一键创建桌面「启动 / 退出服务」快捷方式

如果你希望像我们一样，在 Windows 桌面双击即可后台无黑框启停模型服务（带防连点锁和状态弹窗提示，不添加任何开机自启项）：

```powershell
powershell -ExecutionPolicy Bypass -File .\Install-Shortcuts.ps1
```

执行后会在桌面生成两个快捷方式（可按个人习惯重命名为 `启动 Qwen4 推理服务` / `退出 Qwen4 推理服务`）：
- **Start Qwen4 Inference Service**：后台加载模型并启动本机与已启用的局域网 API 服务，就绪后弹窗显示模型规格与服务地址。
- **Stop Qwen4 Inference Service**：等待当前进行中的请求优雅完成后停止服务并完全释放 8 GB 显存。

启停日志位于包内 `runtime\desktop.log`，推理服务主日志位于 `runtime\server.log`。

---

## 五、API 接入与 Agent 工具配置

服务完全兼容 **OpenAI Chat Completions** 与 **OpenAI Responses** 协议：

- **本机 Base URL**：`http://127.0.0.1:8051/v1`
- **Model ID**：`Qwen4-35B-A3B`
- **API Key**：本机 `127.0.0.1` 无需鉴权（客户端若要求必填，填入任意非空字符串如 `local` 即可）
- **主要端点**：
  - `POST /v1/chat/completions`（支持流式 SSE、Function/Tool Calling、JSON Schema 结构化输出、图片/多模态输入）
  - `POST /v1/responses`（支持 `previous_response_id`、文件上传与推理配置）
  - `GET /v1/models`、`GET /v1/capabilities`、`GET /v1/health`、`GET /v1/ready`

### 1. 控制思考强度（Reasoning Effort）

默认已全局设为 **`xhigh`**（最大输出 `131,072` tokens）。如某次调用需要更快响应，可在请求体中按需覆盖：
- `/v1/chat/completions`：传 `"reasoning_effort": "none" | "low" | "high" | "xhigh"`
- `/v1/responses`：传 `"reasoning": {"effort": "none" | "low" | "high" | "xhigh"}`

### 2. Python OpenAI SDK 示例

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8051/v1", api_key="local")

resp = client.chat.completions.create(
    model="Qwen4-35B-A3B",
    messages=[{"role": "user", "content": "用 Python 写一个线程安全的 LRU 缓存。"}],
    # 默认即为 xhigh；可按需改为 "none" / "low" / "high" / "xhigh"
    extra_body={"reasoning_effort": "xhigh"},
)
print(resp.choices[0].message.content)
```

包内还附带了完整示例脚本 `example.py` 与 `client_example.py`。

### 3. 接入编码 Agent / 桌面客户端（Cline / Roo Code / OpenCode / Continue / Cherry Studio 等）

选择 **OpenAI Compatible** 提供商并填写：
- **Base URL**：`http://127.0.0.1:8051/v1`（局域网机器填 `http://<Windows内网IP>:8051/v1`）
- **API Key**：本机填 `local`；局域网填 `lan-key.txt` 中的 `sk-q4-...`
- **Model ID**：`Qwen4-35B-A3B`
- **Context Window**：`1048576`（或按工具需求设 `131072` / `262144`）

> 💡 **Agent 提示词缓存最佳实践**：保持 System Prompt、Tools 定义顺序和历史消息前缀稳定不变，本引擎的 Radix 前缀缓存 + 8 槽位对话缓存 + 24 GiB 磁盘会话缓存可自动实现 **99%+ 命中率**，避免每轮重复 Prefill。

---

## 六、开启局域网可信访问（可选）

默认仅监听 `127.0.0.1:8051`。如需让同一局域网内的 Mac / Linux / 其他 Windows 电脑调用：

1. 在便携包目录右键**以管理员身份运行** `Enable-LAN.cmd`，或在管理员 PowerShell 中执行：
   ```powershell
   .\Qwen4.cmd lan on
   # 若电脑有多张网卡（如同时有网线/Wi-Fi/虚拟网卡），请显式指定物理局域网 IP：
   .\Qwen4.cmd lan on --address 192.168.1.100
   ```
   - 如需启用自签名 HTTPS 传输，可追加 `--transport https`。
   - 脚本会自动：生成专属 Bearer 密钥（`sk-q4-...`）、仅绑定该物理网卡的私网子网，并自动添加仅放行该子网 TCP 8051 端口的 Windows 防火墙入站规则。
2. 查看局域网状态与密钥路径：
   ```powershell
   .\Qwen4.cmd lan status
   ```
   密钥保存在 `%LOCALAPPDATA%\Qwen4Local\<安装ID>\lan-key.txt`。
3. 常用运维命令：
   ```powershell
   .\Qwen4.cmd lan rotate   # 轮换新的 API Key
   .\Qwen4.cmd lan off      # 关闭局域网监听并移除防火墙规则
   ```
4. 在局域网其他机器上，解压云盘中的 `Qwen4-LAN-client.zip`，使用 `Test-LAN.ps1` 或 `client_example.py` 验证连通性：
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\Test-LAN.ps1 -Address <Windows局域网IP>
   ```

---

## 七、不同硬件配置与非 SM89 显卡适配

本包默认参数已针对 **8 GB VRAM RTX 40 系列 (`sm_89`) + 24 线程 CPU + 32 GB RAM** 压榨至硬件天花板。如果你的机器配置不同，可按以下方式调整：

### 1. 显存更大（12 GB / 16 GB / 24 GB，如 RTX 4070 Ti / 4080 / 4090）

- 无需修改即可直接运行（引擎会自动把更多热点 MoE 专家常驻进显存，速度可进一步提升）。
- 如需让更长上下文常驻显存高速层，可在 `qwen_local\lowbit_engine.py` 中调大 `QWEN_KV_DEVICE_ROWS`（默认 `16384`，16 GB+ 显存可设 `32768` 或 `49152`）。
- 如需多请求并发，可改用多槽位启动（会略微降低单流峰值速度）：
  ```powershell
  .\Qwen4.cmd stop
  .\Qwen4.cmd start --parallel 2
  ```

### 2. CPU 线程数不同（如 8 核 / 12 核 / 16 核）

- 默认 `--threads 24`（针对 i9-13900HX 的 8P+16E 24 核设计）。
- 若你的 CPU 逻辑线程数小于 24（例如 16 线程 Ryzen 7 / Core i7），可将 `qwen_local\session.py` 中的默认 `threads=24` 与 `serve.py` 中 `--threads` 默认值改为与你的物理核心数或逻辑核心数匹配的值（如 `16` 或 `12`），可避免线程切换争抢。

### 3. 内存为 16 GB 的机器

- 引擎已内置内存感知限幅（`STRATA_POLY_MIRROR_MAX_GIB` 会按当前可用内存自动裁剪），但 1M 超长上下文的 Host VMM KV 需要较大系统内存。
- 16 GB 内存建议通过 `--context` 限制上限以防触发系统分页：
  ```powershell
  .\Qwen4.cmd start --context 32768
  ```

### 4. 非 RTX 40 系列显卡（RTX 30 系列 `sm_86` / RTX 50 系列 `sm_120` 等）重编引擎

包内完整保留了构建信息（`native\build-info.json`）与全部源码优化补丁（`native\qwen4-sm89.patch`）。如需为其他架构编译：

1. 安装 **Visual Studio 2022 Build Tools（C++ 桌面开发）**、**CMake**、**Ninja** 与 **CUDA Toolkit 12.8+**；
2. 克隆上游 `PolyStrata` 并切换到精确 commit，然后应用包内补丁：
   ```powershell
   git clone https://github.com/simplexai-labs/PolyStrata.git
   cd PolyStrata
   git checkout 5d1dc8a09b4fb8dacd18886c2c6e1a72d9dd0c30
   git apply <便携包路径>\native\qwen4-sm89.patch
   ```
3. 在「x64 Native Tools Command Prompt for VS 2022」中配置并编译（将 `86` 替换为你的显卡算力，如 RTX 30 系填 `86`，RTX 40 系填 `89`，RTX 50 系填 `120`）：
   ```powershell
   cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
   cmake --build build --target strata-poly -j
   ```
4. 将编译生成的 `strata-poly.exe` 覆盖便携包内的 `lowbit\poly\qwen4-sm89.exe`，计算新文件的 SHA-256（`Get-FileHash lowbit\poly\qwen4-sm89.exe -Algorithm SHA256`）并更新 `native\build-info.json` 中的 `"installed_sha256"`，再运行 `.\Qwen4.cmd check --full` 即可。

---

## 八、常见问题排查（FAQ）

1. **首次启动耗时约 20–30 秒正常吗？**
   正常。冷启动需加载 ~20 GB `Q4_K_Pure` 路由权重、预热 800 万行 PLE 缓存并构建 CUDA Graphs。加载完成后只要保持常驻，后续请求即时响应。
2. **报错 `CUDA error: no kernel image is available for execution on the device`？**
   说明你的显卡不是 RTX 40 系列 (`sm_89`)，或驱动版本过旧（低于 CUDA 12.8）。先用 `nvidia-smi` 检查驱动版本；若为 RTX 30 / 50 系列，请按第七节第 4 条应用 `native\qwen4-sm89.patch` 重编对应算力版本。
3. **解压后运行 `Qwen4.cmd check --full` 报错 SHA-256 不一致？**
   大概率是某一分卷下载不完整或使用了 Windows 资源管理器自带解压。请运行 `.\Extract-Portable.ps1` 重新校验各卷，仅重下报错的那一卷即可。
4. **切勿修改哪几项关键生产参数？**
   - 保持 `STRATA_POLY_PROFILE_RO=1`（防止长 prefill 覆写精选的 `heretic-v3-q4k-pure.prof` 专家热力表导致 Decode 掉速）。
   - 保持 `STRATA_POLY_OMNI_TREE=0` 与 `STRATA_POLY_LOOKUP_AIMD=0`（规避上游草稿采样索引缺陷，确保 `temp=1.0` 工具调用 100% 稳定）。
   - 保持 `--vram-reserve-mib 208`（8 GB 显存下防止 WDDM 显存溢出导致速度暴跌）。
5. **如何排查服务启动失败？**
   直接查看包目录下的 `runtime\server.log` 与 `runtime\desktop.log`，或在前台执行 `.\Qwen4.cmd status` 观察具体报错。

---

## 九、SHA-256 完整性参考（2026-12-17 版）

> 完整清单同步保存在云盘根目录的 `SHA256SUMS.txt` 中。**注意：`.zip.002` ～ `.zip.008` 共 28.0 GiB 与 2026-12-16 初版逐字节完全一致。**

| 文件名 | 大小 | SHA-256 | 变更说明 |
| :--- | :--- | :--- | :--- |
| `Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip`（合并后整包） | `33.619 GiB` | `eb8029c64a24f4ebf670c722987609be303fad29efe7b8f6bba3df8f86bf5173` | 已更新 |
| `Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip.001` | `4.000 GiB` | `bc0249d72f16048bd0036ceba3c86a59758fe3a6c01cfa347e532011c6cb7ef5` | **已更新** |
| `Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip.002` | `4.000 GiB` | `9ef7cb19edccaa671c8de202ad3629de3bf0e6954efbb1536ce1e988fa45b652` | 逐字节不变 |
| `Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip.003` | `4.000 GiB` | `860abcb61d52f3d090daef6eeab322b561759d40fd7223ef89013691a9869d74` | 逐字节不变 |
| `Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip.004` | `4.000 GiB` | `64e81217eaaa8159dc43aca87d531e85385c4096707c377c67c55ca4653ebd0c` | 逐字节不变 |
| `Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip.005` | `4.000 GiB` | `13a9cafb7a43a9eb4727449f3872a02bfbef8b12be62c5c85c4f7c4b67f7ac9f` | 逐字节不变 |
| `Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip.006` | `4.000 GiB` | `7ed6ff72a8129ae99e0af16da67f43e403d7dd5907dcf3ca0569c6c44a0ec8af` | 逐字节不变 |
| `Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip.007` | `4.000 GiB` | `d6c02eb1c9f018ff0a5a84c4813323b037a237194b31a60632b2202eb8f376ca` | 逐字节不变 |
| `Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip.008` | `4.000 GiB` | `2b23c7c398311f0dd205a29852e98f1bb453b7e79bd2a2efe2391db82c2d17ab` | 逐字节不变 |
| `Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip.009` | `1.619 GiB` | `bfa7de7396ca0bfdf8b13a16558421947679e87b8148934f8bba0c0c0f8531d6` | **已更新** |
| `Qwen4-Update-20261217-Win64.zip` | `27.56 MiB` | `a7c3310f01cca83ac9d044c406554d556896f32836119babd7cc54105e260a39` | **新增（老用户升级包）** |
| `Apply-Update.ps1` | `10248 B` | `b322ae1208a7e8265e2b9995d1fc943b88c89989a6d2d36916b193a465178e81` | **新增（老用户升级脚本）** |
| `Qwen4-LAN-client.zip` | `7055 B` | `8482d92922f777b77fe820aedf221bfe2669847e927631e46d144cfa9b5045cf` | 不变 |
| `Extract-Portable.ps1` | `7923 B` | `e56217c8fde3e508caa8270129611107be36a8b64f31ce31d34c7a7e6dfc8662` | 不变 |
