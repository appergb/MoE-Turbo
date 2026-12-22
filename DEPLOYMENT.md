# Qwen4-8G-Turbo 源码构建、权重准备与参考接入指南

本文档说明如何在 **Linux** 和 **Windows** 上从源码构建 Qwen4-8G-Turbo 的原生引擎、准备模型权重、验证参考服务，并将引擎接入或改造成自己的使用方式。

> [!NOTE]
> 本仓库不提供官方预编译引擎、便携包或内置模型权重。原生引擎以固定上游 PolyStrata 提交 + [`native/qwen4-sm89.patch`](native/qwen4-sm89.patch) 的形式交付。仓库内的 `serve.py`、`qwen_local/`、`local.py` 和 `deploy/` 是**参考实现**，可以按需修改、替换或绕过。

## 1. 总体结构与交付边界

| 路径 | 说明 | 是否由用户生成 |
| --- | --- | --- |
| `native/build-info.json` | 固定上游提交、补丁哈希、打完补丁后的源码树与历史参考元数据 | 否，仓库固定 |
| `native/qwen4-sm89.patch` | 原生引擎全部 C++/CUDA 改动 | 否，用户可修改 |
| `deploy/linux/prepare-source.sh`、`build-engine.sh` | Linux 源码准备与编译 | 否 |
| `deploy/windows/prepare-source.ps1`、`build-engine.ps1` | Windows 源码准备与编译 | 否 |
| `lowbit/` | 模型权重、辅助文件、编译产物与运行时缓存 | 是（权重自备或下载，引擎自行编译） |
| `native/build-info-linux*.json` | Linux 源码构建结果元数据 | 是，构建脚本生成 |
| `native/build-info-windows*.json` | Windows 源码构建结果元数据 | 是，构建脚本生成 |
| `config.md`、`config/context.txt` | 参考运行时配置 | 可编辑 |
| `config/api_keys.txt` | 本地 API Key 秘密文件（gitignored） | 是，绝不提交 |
| `community-builds/` | 社区构建清单、下载地址与验证记录 | 通过 PR 提交 |

参考服务校验权重与辅助文件时使用 `qwen_local/package.json` 中的 SHA-256（`mmproj-BF16.gguf` 使用下载清单中的固定哈希）。在 Linux 和 Windows 上，原生引擎都使用**当前平台**构建元数据（`native/build-info-<platform>*.json`）中的 `installed_sha256` 校验；`strata-vision` / `strata-vision.exe` 只要求存在，不再固定为历史便携包中的视觉二进制哈希，Windows 也不再要求旧版 `TN\cublas*_13.dll` 哈希。若尚未生成平台构建元数据，参考运行时仍要求引擎与视觉编码器文件存在，但**不会**拿仓库历史 `native/build-info.json` 中旧 Windows `.exe` 的 `installed_sha256` 来校验本地引擎；该文件仅作为上游提交、补丁与源码树信息来源。为获得可复现的哈希校验，请使用 `deploy/linux/build-engine.sh` 或 `deploy/windows/build-engine.ps1` 生成平台元数据。

## 2. 环境要求

| 组件 | Linux 参考环境 | Windows 参考环境 |
| --- | --- | --- |
| GPU / 架构 | NVIDIA SM89（RTX 4070 Laptop 8GB 已验证） | NVIDIA SM89（RTX 4070 Laptop 8GB 参考目标） |
| 系统 | Ubuntu 24.04 / 同类发行版 | Windows 10 / 11 x64 |
| 内存 / 显存 | 32GB 内存推荐，8GB 显存参考档位 | 32GB 内存推荐，8GB 显存参考档位 |
| 编译器 | GCC/G++ 13 | Visual Studio 2022 Build Tools，MSVC 14.44（v143 工具集） |
| CUDA | CUDA 12.x 开发工具包（含 `nvcc`、`nvidia-smi`） | CUDA Toolkit 12.8 |
| 构建工具 | Git、CMake ≥ 3.24、Ninja、Python 3 | Git、CMake ≥ 3.24、Ninja、Python 3、Windows SDK |
| Python | 3.10+（推荐 3.12） | 3.12 |

其他 GPU 架构可调整 `QWEN_CUDA_ARCH` / `-CudaArch` 与 CMake 参数；补丁和参考服务的路径/参数主要围绕 SM89 与当前 heretic-v3 权重编写。若你要支持其他形态，请同步修改应用代码和构建元数据。

## 3. 准备权重

### 3.1 官方下载脚本

在仓库根目录运行。脚本使用分块 Range 请求、断点续传和固定 SHA-256 校验，源码仓库只包含脚本与哈希，不包含权重本体：

```bash
# 查看全部 key、默认集合标记（*）与目标路径
python3 setup_tools/fetch_lowbit.py --list

# 默认下载当前 heretic-v3 参考集成所需的完整 8 个文件
python3 setup_tools/fetch_lowbit.py

# 按需下载或调整并发数
python3 setup_tools/fetch_lowbit.py heretic heretic-ple ple --jobs 8
```

Windows 上使用 `python setup_tools\fetch_lowbit.py`，参数相同。脚本在 Linux 上不会调用 Windows API，目标目录会自动创建。

默认下载集合：

| key | 目标路径 | 来源 |
| --- | --- | --- |
| `heretic` | `lowbit/Heretic-v3-Q4_K_Pure/Qwen4-35B-A3B-Uncensored-Heretic-v3-Q4_K_Pure-00001-of-00002.gguf` | Hugging Face `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF`（固定提交） |
| `heretic-ple` | `lowbit/Heretic-v3-Q4_K_Pure/...-00002-of-00002.gguf` | 同上 |
| `ple` | `lowbit/Qwen4-35B-A3B-ngram-Q8_0.gguf` | Hugging Face `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` |
| `vision` | `lowbit/mmproj-BF16.gguf` | Hugging Face / ModelScope `unsloth/Qwen4-35B-A3B-GGUF` |
| `df2` | `lowbit/df2/model.safetensors` | Hugging Face `RadixArk/Qwen4-35B-A3B-Dflash2` |
| `df2-cfg` | `lowbit/df2/config.json` | 同上 |
| `profile` | `lowbit/poly/profiles/heretic-v3-q4k-pure.prof` | 固定提交的公开辅助资产（SHA-256 已校验） |
| `draft-vocab` | `lowbit/poly/draft_vocab.bin` | 同上 |

`lowbit/poly/ple-cache-q8.bin` / `ple-cache-q4k.bin` 是引擎运行时生成的可选行缓存，不需要下载。

### 3.2 自备权重

如果不使用下载脚本，请将权重按上表的相对路径和文件名放入 `lowbit/`，或修改 `qwen_local/lowbit_engine.py` 的模型路径与 `qwen_local/package.json` 中的哈希清单。参考运行时首先会检查：

```text
lowbit/Heretic-v3-Q4_K_Pure/...00001-of-00002.gguf
lowbit/Heretic-v3-Q4_K_Pure/...00002-of-00002.gguf
lowbit/Qwen4-35B-A3B-ngram-Q8_0.gguf
lowbit/mmproj-BF16.gguf
lowbit/df2/model.safetensors
lowbit/df2/config.json
lowbit/poly/profiles/heretic-v3-q4k-pure.prof
lowbit/poly/draft_vocab.bin
```

然后放入自己编译的 `lowbit/poly/qwen4-sm89`（Windows 为 `.exe`）和 `lowbit/poly/strata-vision`（Windows 为 `.exe`）。所有权重文件在 Linux / Windows 之间通用，不需要重新量化。

## 4. 从源码构建原生引擎

### 4.1 Linux

前置依赖：Git、Python 3、CUDA 12.x 开发工具包、CMake ≥ 3.24、Ninja、`gcc-13` / `g++-13`。

```bash
cd <repo-root>
src="$(mktemp -d)/PolyStrata"
deploy/linux/prepare-source.sh "$src"
QWEN_CUDA_ARCH=89 QWEN_BUILD_JOBS=3 deploy/linux/build-engine.sh "$src"
```

- `prepare-source.sh` 只允许创建**新目录**：按 `native/build-info.json` 固定提交拉取 PolyStrata，校验补丁 SHA-256，应用 `native/qwen4-sm89.patch`，并核对 `git write-tree` 与固定源码树一致。
- `build-engine.sh` 生成 `lowbit/poly/qwen4-sm<arch>`、`lowbit/poly/strata-vision`，并写入 `native/build-info-linux.json` / `native/build-info-linux-sm<arch>.json`（包含上游仓库与提交、补丁路径及 SHA-256、`patched_tree`、引擎与视觉编码器路径/SHA-256、CUDA 与编译器信息）。省略 `QWEN_CUDA_ARCH` 时会尝试检测本机 GPU 架构。
- 可通过 `QWEN_BUILD_DIR` 指定独立构建目录；可传第二个参数指定隔离输出仓库目录（例如 CI 验证）。
- 预填充分阶段计时默认关闭；诊断时设置引擎环境变量 `STRATA_POLY_PREFILL_PROFILE=1`，从标准错误读取 `PREFILL_PROFILE`。计时会同步 CUDA 流，测完请关闭。

### 4.2 Windows

前置依赖：在 **x64 Native Tools / Developer PowerShell** 中确保 `cl.exe`、`cmake.exe`、`ninja.exe`、`git` 和 `nvcc.exe` 可见；建议 MSVC 14.44 + CUDA 12.8 + Windows SDK。

```powershell
cd <repo-root>
$src = Join-Path $env:TEMP "PolyStrata-qwen4"
.\deploy\windows\prepare-source.ps1 $src
.\deploy\windows\build-engine.ps1 $src -CudaArch 89
```

- `prepare-source.ps1` 会校验补丁 SHA-256、拉取固定上游提交、应用补丁并确认源码树哈希。目标目录必须不存在；重跑请换新目录。
- `build-engine.ps1` 使用 Ninja + MSVC + CUDA 构建 `strata-poly` 与 `strata-vision`，复制为 `lowbit\poly\qwen4-sm89.exe` 和 `lowbit\poly\strata-vision.exe`，并写入 `native\build-info-windows.json` 与 `native\build-info-windows-sm89.json`（包含上游/补丁元数据、实际引擎 SHA-256 与视觉编码器 SHA-256）。
- 可用 `-BuildDir` 指定构建目录、`-Jobs` 指定并行度。脚本需要 `cl.exe` 在 PATH 中；未安装依赖时会直接报错，不会静默使用旧包。
- Windows 参考构建的 CUDA DLL 由 CUDA Toolkit 自身提供（`CUDA_PATH\bin` 会在运行时加入 PATH），参考运行时不再校验旧便携包中的 `TN\cublas*_13.dll` 固定哈希；`strata-vision.exe` 只要求存在。

手动等价 CMake 参数（便于你自行修改脚本或构建其他形态）：

```powershell
cmake -G Ninja -S "$src\engine" -B "$env:TEMP\qwen4-build" -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF `
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON `
  -DCMAKE_CUDA_ARCHITECTURES=89-real
cmake --build "$env:TEMP\qwen4-build" --target strata-poly --parallel 8

cmake -G Ninja -S "$src\terminal\tools\vision" -B "$env:TEMP\qwen4-build-vision" `
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=ON
cmake --build "$env:TEMP\qwen4-build-vision" --target strata-vision --parallel 8
```

构建完成后，把可执行文件复制到 `lowbit\poly\qwen4-sm89.exe` 与 `lowbit\poly\strata-vision.exe`，并保证 `native\build-info-windows.json` 的 `installed_sha256` 等于实际引擎文件哈希。若手动构建且没有平台元数据，参考运行时不会用仓库历史 `native/build-info.json` 中旧 Windows `.exe` 的哈希校验本地引擎，但仍要求 `qwen4-sm89.exe` 与 `strata-vision.exe` 存在；建议使用构建脚本或手工生成平台元数据，以便 `local.py check --full` 校验引擎哈希并记录到社区清单。

> Linux CI 覆盖源码准备和可编译性验证。Windows 构建脚本与参数按固定补丁的 Windows 分支、MSVC 14.44 与 CUDA 12.8 参考环境编写；请在目标机器上实际编译并把结果记录到社区构建清单，便于其他用户复现。

## 5. 自行接入或修改

参考实现并不限制你的最终形态；在验证前或接入自己的项目时，可以按需修改：

1. **修改原生引擎**：复制 `native/qwen4-sm89.patch` 或修改 `deploy/linux/`、`deploy/windows/` 脚本，调整 CMake 参数、CUDA 架构、C++/CUDA 代码，重新构建并让 `native/build-info-<platform>*.json` 中的 `installed_sha256`、`vision_sha256` 等与实际产物一致。
2. **替换网关或界面**：`serve.py`、`qwen_local/` 是独立 Python 模块；可以改路由、鉴权、会话存储、前端页面或直接作为库调用。`qwen_local/polystrata.py` 随仓库分发，离线运行不需要另装 PolyStrata；修改上游同步逻辑后可运行 `python3 tools/sync_polystrata.py "$src"` 与 `--check` 校验一致性，保留 [PolyStrata MIT 许可](native/PolyStrata-LICENSE)。
3. **直接调用引擎**：`qwen_local/lowbit_engine.py` 的 `poly_command()` 展示了参考服务传入的原生参数；你可以基于它生成自己的 CLI、批处理或守护进程。若引擎输出路径/名称不同，记得同步 `executable()`、`build_info_path()` 或修改 `lowbit_engine.py`。
4. **更换权重/量化**：修改 `qwen_local/lowbit_engine.py` 中模型路径、`EDITION`/`QUANTIZATION`、`PLE_CACHE` 等，并更新 `qwen_local/package.json` 与下载清单。每次替换文件后运行 `python local.py check --full`。
5. **修改配置**：`config.md` 经过 `qwen_local/config.py` 校验，新增字段时同步更新校验逻辑和测试。

## 6. Python 参考服务环境

Linux：

```bash
python3 -m venv venv
venv/bin/python -m pip install -r setup_tools/requirements-local.txt
```

Windows：

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r setup_tools\requirements-local.txt
```

依赖包含多模态输入解析、OpenAI SDK、鉴权与监控所需组件；如果只使用自己的接入形态，可以只安装实际用到的包。

## 7. 校验、运行与参考 API

### 7.1 配置文件

- [`config.md`](config.md) 是运行时权威配置，服务、模型和原生参数统一在此校验；当前基线包含 `dense_requant: "q6_k"`、`snap_dtype: "f32"`、`kv_format: "q8_0"`、`checkpoint_dtype: "q8_0"`，以及 `STRATA_POLY_DF2_SCREEN_VOCAB=0`、`STRATA_POLY_DF2_TIER_EN=65536` 等生产默认值。修改配置前请先阅读 `qwen_local/config.py` 的校验规则。
- [`config/context.txt`](config/context.txt) 独立控制上下文长度（默认 `262144`）。支持整数 `8192`–`1048576`、`0`（等价 1M）、`128k` / `256k` / `1m` 等简写、`#` 注释与 UTF-8 BOM；重启服务后生效。优先级：显式 `--context` > `config/context.txt` > 环境变量 `QWEN_CONTEXT` > 默认值。
- API Key 放在 `config/api_keys.txt`（每行一个，支持 `#` 注释）或通过 `QWEN_API_KEYS_FILE`、`QWEN_API_KEY`、`QWEN_API_KEYS` 环境变量提供。该文件已 gitignored；请勿写入仓库、日志或提交记录。Linux 建议 `chmod 600 config/api_keys.txt`。`local.py ask` 会自动读取环境变量、托管服务生成的 Key 或该文件中的 Key。本地最小验证可使用 `--allow-anonymous`，但不要暴露到不可信网络。

### 7.2 校验、启动与基本调用

Linux：

```bash
venv/bin/python -B local.py check --full
venv/bin/python -B local.py start --backend q4
```

Windows：

```powershell
.\venv\Scripts\python.exe -B local.py check --full
.\venv\Scripts\python.exe -B local.py start --backend q4
```

`check --full` 会校验原生引擎、权重、辅助文件、DFlash2 草稿权重、tokenizer 与张量形状，并打印当前上下文来源。若缺少运行时文件，命令会列出缺失路径，并提示使用 `setup_tools/fetch_lowbit.py` 下载权重/辅助资产以及用 `deploy/linux/build-engine.sh` / `deploy/windows/build-engine.ps1` 编译引擎，补齐后重跑 `local.py check --full`。`start` 会启动后台参考服务并写入 `runtime/` 状态；未配置 API Key 时会在终端生成一个临时生产 Key，请妥善保存且不要提交。`local.py stop` 停止服务，`local.py status` 查看状态。

基本调用（Windows 将 `venv/bin/python` 换成 `.\venv\Scripts\python.exe`）：

```bash
venv/bin/python -B local.py ask "用一句话介绍你自己"
venv/bin/python -B local.py ask --effort high --max-new 16384 --show-reasoning "解释一下 Q4_K_M"
venv/bin/python -B client_example.py --api-key <YOUR_API_KEY> --prompt "Hello"
```

`client_example.py` 默认 `--effort high`、`--max-output-tokens 16384`，需要更长推理时再显式提高（使用 `xhigh` 时建议同时给足 `131072`）。若响应为 `incomplete`（通常 `incomplete_details.reason=max_output_tokens`）且全部预算耗在 reasoning、没有最终正文，这不是服务崩溃；`local.py ask` / `client_example.py` 会明确区分 reasoning-only 截断和部分正文截断。提高 `--max-new` / `--max-output-tokens` 或降低 `--effort` 即可。

服务默认地址：`http://127.0.0.1:8051/v1`，模型 ID：`Qwen4-35B-A3B`。最小验收：

```bash
python3 deploy/Verify-Production.py --base-url http://127.0.0.1:8051 --api-key <YOUR_API_KEY>
```

脚本依次检查 `/health`、`/v1/ready`、未认证 401、Chat / Messages / Gemini、Responses 流式输出、函数工具调用、`/v1/conversations`、`/v1/metrics` 与 `/dashboard`。

### 7.3 可选的进程服务与公网入口

以下脚本是参考示例，不强依赖于任何预编译分发包：

- Linux systemd：`sudo deploy/linux/install-service.sh <repo> <venv/bin/python>`，注册 `qwen4-responses.service`（崩溃自启）与 `qwen4-tune.service`（CPU 性能调度 + NVIDIA 持久模式）。脚本默认把系统目标切到 `multi-user.target` 以释放桌面显存；恢复桌面用 `sudo systemctl set-default graphical.target`。日志在 `runtime/server.log` 或 `journalctl -u qwen4-responses -f`。
- Windows：以管理员 PowerShell 在已准备好权重、引擎和 `config/api_keys.txt` 的仓库根目录运行 `.\deploy\Install-WindowsProduction.ps1`；它会检查 `local.py check`、关闭接电睡眠、注册 `Qwen4ResponsesAPI` 计划任务/NSSM 服务并运行验收。也可用 `deploy\Manage-ApiKeys.ps1` 管理 Key。所有脚本均为可修改源码，按你的部署形态调整路径与策略即可。
- 公网 HTTPS：可选 `deploy/cloudflared-config.yml`、`deploy/Install-PublicGateway.ps1`（Cloudflare Tunnel / Caddy）或 `deploy/nginx-responses.conf`（Nginx 反代）；务必保持流式转发不缓冲，并启用 Bearer 鉴权。

### 7.4 参考 API 协议摘要

模型名为 `Qwen4-35B-A3B`。所有端点接受 Bearer 鉴权（Anthropic 也接受 `x-api-key`，Gemini 接受 `x-goog-api-key`）；每次请求只选一种鉴权方式，Key 放请求头。

| 协议 | 路径 | 说明 |
| --- | --- | --- |
| OpenAI Responses | `/v1/responses` | 历史续接、会话、后台任务、结构化输出、函数调用 |
| OpenAI Chat | `/v1/chat/completions` | messages、工具、`response_format`、`stream_options.include_usage` |
| OpenAI Completions | `/v1/completions` | 单条文本 prompt |
| Anthropic Messages | `/v1/messages`、`/v1/messages/count_tokens` | `x-api-key`、system、图文、`tool_use`/`tool_result`、thinking 控制 |
| Gemini | `/v1beta/models/Qwen4-35B-A3B:generateContent`、`:streamGenerateContent?alt=sse` | `x-goog-api-key`、contents、inlineData 图片、函数声明 |

OpenAI 兼容前缀 `/openai/v1`、Anthropic 前缀 `/anthropic/v1`；`GET /v1/capabilities` 返回能力表。兼容端点每轮携带完整历史，不创建可查询的 Responses 资源；仅支持单候选生成，不支持托管工具和自定义停止串。

流式请求首包前校验失败返回 HTTP 502，可通过 `error.code` 识别 `invalid_tool_call`、`incomplete_reasoning`、`tool_schema_mismatch`；过载或引擎不可用时按 429/503 的 `Retry-After` 退避。Responses 只以 `response.completed` 为成功，Chat 检查错误/finish_reason/`[DONE]`，Messages 检查错误/stop_reason/`message_stop`，Gemini 检查错误与 finishReason；断流缺少终止事件时不要执行工具或盲目重放有副作用的操作。`X-Request-Id` 可用于关联日志；`X-Qwen-Stream-Mode` 可选 `auto` / `live` / `validated`。

## 8. 提交构建产物与支持列表

社区构建机制见 [`community-builds/README.md`](community-builds/README.md)：

1. Fork 仓库并创建分支。
2. 复制 `community-builds/TEMPLATE.json` 为 `community-builds/<id>.json`（文件名必须与 `id` 一致），填写平台、架构、GPU、源码提交、补丁 SHA-256、工具链、引擎/视觉产物 SHA-256、大小、公开 HTTPS 下载地址和验证结果。
3. 大型产物（引擎、视觉编码器）发布到你自己的 GitHub Release、Hugging Face 或其他公开地址；小型文本构建配方/补丁说明可放到 `community-builds/<id>/`。
4. 不要提交模型权重、二进制压缩包或任何凭据。
5. 在本地运行 `python3 tools/lint_repo.py` 和 `.venv/bin/python -B -m unittest discover -s tests -v`（或你的虚拟环境 Python），然后提交 PR 并附上构建环境与测试结果。维护者审核后合并到支持列表。

## 9. 常见问题

- **为什么客户端显示空回复 / `Localhost: an empty reply ... 167366 tokens`？** 这通常是响应状态 `incomplete`（`incomplete_details.reason` 为 `max_output_tokens`）：模型把全部输出预算用于 reasoning，未生成最终正文就被截断，属于预期行为而非服务崩溃。可检查响应中的 `usage.output_tokens_details.reasoning_tokens`；`local.py ask` 与 `client_example.py` 会对 reasoning-only 截断和部分正文截断分别提示。提高 `--max-new` / `--max-output-tokens`，或降低 `--effort`（例如 `high` / `low`）；`client_example.py` 默认 `high` + `16384`，使用 `xhigh` 时建议配合 `131072` 输出预算。
- **没有 GPU 或不是 SM89？** 可以修改补丁、编译架构和接入代码，或参考社区构建清单寻找已适配的构建；当前参考运行时的权重与路径校验按 SM89 / heretic-v3 配置。
- **构建脚本提示目标目录已存在？** `prepare-source.sh` / `prepare-source.ps1` 设计为每次从干净源码树重建，请换一个新目录；不要复用过期的已打补丁目录。
- **Windows 报缺少 DLL？** 确认 CUDA Toolkit 的 `bin` 在 `PATH`（或 `CUDA_PATH` 正确），并确认 `lowbit\poly\strata-vision.exe` 与 `qwen4-sm89.exe` 已生成；参考运行时不再要求旧便携包的 `TN\cublas*` 文件。
- **修改上下文后没生效？** 编辑 `config/context.txt` 后重启服务，并检查 `runtime/server.log` 中的 `context` / `context_source` 字段。
- **需要保留 API Key、权重或构建缓存吗？** 它们都在 gitignored 路径（`config/api_keys.txt`、`lowbit/`、`runtime/`、`native/build-info-linux*.json`、`native/build-info-windows*.json`），不要强制加入版本控制。
